"""Журнал упреждающей записи для хранилища с одним процессом записи."""

import os
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, model_validator

type Snapshot = dict[str, str | None]


class ConflictError(RuntimeError):
    """Версия файла в хранилище отличается от ожидаемой."""


class _Operation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    before: Snapshot
    after: Snapshot
    retry: str | None

    @model_validator(mode="after")
    def check_paths(self) -> Self:
        if self.before.keys() != self.after.keys():
            raise ValueError("Для каждого файла нужны обе версии.")
        return self


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_directory(path: Path) -> None:
    if not path.exists():
        _ensure_directory(path.parent)
        path.mkdir()
        _sync_directory(path.parent)


def _remove(path: Path) -> None:
    path.unlink()
    _sync_directory(path.parent)


class Journal:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _path(self, name: str, *, internal: bool = False) -> Path:
        relative = Path(name)
        if (
            self.root.resolve() != self.root
            or not relative.parts
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != name
            or (
                not internal
                and Path(*relative.parts[:2]).match("state/operation_*.yaml")
            )
        ):
            raise ValueError(f"Недопустимый путь в хранилище: {name}")
        path = self.root
        for part in relative.parts:
            path /= part
            if path.is_symlink():
                raise ValueError(f"Символическая ссылка в пути: {name}")
        return path

    def _check(self, name: str, *expected: str | None) -> str | None:
        path = self._path(name)
        try:
            actual = path.read_bytes().decode()
        except FileNotFoundError:
            actual = None
        except (UnicodeDecodeError, IsADirectoryError, NotADirectoryError) as error:
            raise ConflictError(f"Файл изменён: {name}") from error
        if actual not in expected:
            raise ConflictError(f"Файл изменён: {name}")
        return actual

    def _replace(self, path: Path, content: str, *expected: str | None) -> None:
        """Проверяет исходную версию после записи временного файла перед заменой."""
        _ensure_directory(path.parent)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
            stream.write(content.encode())
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if expected:
                self._check(path.relative_to(self.root).as_posix(), *expected)
            Path(stream.name).replace(path)
        _sync_directory(path.parent)

    def _apply(self, source: Snapshot, target: Snapshot) -> None:
        for name, content in target.items():
            if content == source[name]:
                continue
            path = self._path(name)
            if content is None:
                self._check(name, source[name])
                _remove(path)
            else:
                self._replace(path, content, source[name])
        for name, content in target.items():
            self._check(name, content)

    def write(self, path: str, content: str) -> None:
        """Атомарно записывает отдельный файл вне транзакции."""
        self._replace(self._path(path), content)

    def _save(self, path: Path, operation: _Operation) -> None:
        # JSON входит в YAML 1.2 и сохраняет текст без преобразования переводов строк.
        self._replace(path, operation.model_dump_json(ensure_ascii=True))

    def _operations(self) -> Iterator[tuple[Path, _Operation]]:
        state = self._path("state")
        for path in sorted(state.glob("operation_*.yaml")):
            self._path(f"state/{path.name}", internal=True)
            yield path, _Operation.model_validate_json(path.read_bytes())

    def commit(
        self, before: Snapshot, after: Snapshot, retry: str | None = None
    ) -> None:
        """Применяет изменения. После сбоя перед следующей записью нужен recover().

        Args:
            before: Исходный текст в UTF-8 по относительным путям, None при отсутствии.
            after: Новые версии тех же файлов, None при удалении.
            retry: Предложение для повторного подтверждения после отката. Для фоновых операций — None.

        Raises:
            ConflictError: Содержимое файла отличается от ожидаемого.
        """
        operation = _Operation(before=before, after=after, retry=retry)
        for name, content in before.items():
            self._check(name, content)
        if before == after:
            return
        log = self._path(f"state/operation_{uuid4().hex}.yaml", internal=True)
        self._save(log, operation)
        self._apply(before, after)
        _remove(log)

    def recover(self) -> list[str]:
        """Фиксирует полные записи, откатывает частичные и возвращает предложения для повтора."""
        pending: list[str] = []
        for log, operation in self._operations():
            before, after = operation.before, operation.after
            if before:
                current = {
                    name: self._check(name, old, after[name])
                    for name, old in before.items()
                }
                if current == after:
                    _remove(log)
                    continue
                self._apply(current, before)
                if operation.retry is None:
                    _remove(log)
                    continue
                # После отката оставляем только предложение, чтобы не затронуть будущие правки.
                self._save(log, _Operation(before={}, after={}, retry=operation.retry))
            if operation.retry is not None:
                pending.append(operation.retry)
        return pending

    def ack(self, retry: str) -> None:
        """Удаляет предложение после его сохранения в состоянии диалога."""
        for log, operation in self._operations():
            if not operation.before and operation.retry == retry:
                _remove(log)
