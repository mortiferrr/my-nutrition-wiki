import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .actions import Records
from .journal import Journal, Snapshot
from .markdown import index, parse, path_for, render
from .models import Record

TEMPLATES = Path(__file__).resolve().parents[2] / "assets"
FOLDERS = ("profiles", "plans", "events", "summaries", "notes")


@dataclass
class Library:
    records: Records
    files: Snapshot

    def owned(self, user: int) -> Records:
        return {
            k: r.model_copy(deep=True)
            for k, r in self.records.items()
            if r.user_id == user
        }

    def version(self, user: int) -> str:
        data = sorted(
            (path_for(r), self.files[path_for(r)])
            for r in self.records.values()
            if r.user_id == user and r.kind != "summary"
        )
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


class Vault:
    def __init__(self, root: Path, templates: Path = TEMPLATES) -> None:
        self.root = root.resolve()
        self.journal = Journal(self.root)
        for folder in (*FOLDERS, "raw", "state"):
            self.path(folder).mkdir(parents=True, exist_ok=True)
        for name in ("SCHEMA.md", "RULES.md", "INDEX.md"):
            if not self.path(name).exists():
                self.journal.write(name, (templates / name).read_text())

    def path(self, name: str) -> Path:
        path = self.root / name
        if not path.is_relative_to(self.root) or path.resolve() != path:
            raise ValueError("Недопустимый путь к записи")
        return path

    def read(self, name: str) -> str | None:
        try:
            return self.path(name).read_bytes().decode()
        except FileNotFoundError:
            return None

    def raw(self, user: int, chat: int, message: int, sent: datetime, text: str) -> str:
        sent = sent.astimezone(UTC)
        key = f"{chat}_{message}"
        path = f"raw/{sent.date()}/raw_{key}.md"
        if self.read(path) is None:
            data = (
                f'---\nraw_id: "{key}"\ntelegram_user_id: {user}\nchat_id: {chat}\n'
                f'message_id: {message}\nsent_at: "{sent.isoformat()}"\ntags: [raw]\n---\n'
            )
            self.journal.write(path, data + text)
        return path

    def load(self) -> Library:
        records: Records = {}
        files: Snapshot = {"INDEX.md": self.read("INDEX.md")}
        for folder in FOLDERS:
            for path in sorted(self.path(folder).rglob("*.md")):
                name = path.relative_to(self.root).as_posix()
                content = self.path(name).read_bytes().decode()
                record = parse(name, content.replace("\r\n", "\n"))
                if record.id in records:
                    raise ValueError(f"Повтор идентификатора {record.id}")
                records[record.id] = record
                files[name] = content
        for record in records.values():
            targets = [
                (record.profile, {"profile"}),
                (record.plan, {"plan"}),
                (record.origin, {"plan"}),
            ]
            targets.extend((key, {"profile", "plan", "event"}) for key in record.links)
            for key, kinds in targets:
                if key and (
                    key not in records
                    or records[key].user_id != record.user_id
                    or records[key].kind not in kinds
                ):
                    raise ValueError("Нарушена связь между записями")
        return Library(records, files)

    def save(
        self,
        library: Library,
        records: Records,
        state: Snapshot,
        retry: str | None = None,
    ) -> None:
        """Сохраняет изменённые заметки и состояние диалога в одной операции."""
        old = library.records
        before: Snapshot = {}
        after: Snapshot = {}
        for key, record in old.items():
            name = path_for(record)
            if key not in records or path_for(records[key]) != name:
                after[name] = None
        for key, record in records.items():
            data = render(record, records)
            if key not in old or render(old[key], old) != data:
                after[path_for(record)] = data
        if after:
            after["INDEX.md"] = index(records)
        for name in after:
            before[name] = library.files.get(name)
        for name, content in state.items():
            before[name] = self.read(name)
            after[name] = content
        self.journal.commit(before, after, retry)


def fill_days(
    records: Records, now: datetime, *, backfill: bool = True
) -> list[Record]:
    """Дополняет все закрытые дни, включая пропущенные при остановке бота."""
    added: list[Record] = []
    existing = {(r.profile, r.day) for r in records.values() if r.kind == "summary"}
    profiles = [r for r in records.values() if r.kind == "profile"]
    for profile in profiles:
        today = now.astimezone(ZoneInfo(profile.timezone)).date()
        days = {
            r.day
            for r in records.values()
            if r.kind == "event"
            and r.profile == profile.id
            and r.day
            and r.day < profile.created_at
            and r.day < today
        }
        if backfill:
            days.update(
                profile.created_at + timedelta(days=offset)
                for offset in range((today - profile.created_at).days)
            )
        for day in sorted(days):
            if (profile.id, day) not in existing:
                key = f"day_{profile.id}_{day.isoformat()}"
                if key in records:
                    raise ValueError("Совпадение идентификаторов сводок")
                summary = Record(
                    id=key,
                    kind="summary",
                    user_id=profile.user_id,
                    author=profile.author,
                    title=f"{profile.title} — {day}",
                    day=day,
                    profile=profile.id,
                    created_at=today,
                    updated_at=today,
                )
                records[key] = summary
                if day == today - timedelta(days=1):
                    added.append(summary)
    return added
