import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from my_nutrition_wiki.journal import ConflictError, Journal

RETRY = '{"id":"42","message":"Обед"}'


@contextmanager
def interrupt_replace(target: Path, *, after: bool = False) -> Iterator[None]:
    """Имитирует остановку процесса непосредственно до или после замены файла."""
    replace = os.replace

    def interrupt(src: Path, dst: Path) -> None:
        if Path(dst) == target:
            if after:
                replace(src, dst)
            raise SystemExit
        replace(src, dst)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(os, "replace", interrupt)
        with pytest.raises(SystemExit):
            yield


def test_commit_creates_replaces_and_deletes(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.write("notes/old.md", "")
    journal.write("INDEX.md", "Старый\r\n")
    journal.commit(
        {"notes/old.md": "", "INDEX.md": "Старый\r\n", "notes/new.md": None},
        {"notes/old.md": None, "INDEX.md": "Новый\n", "notes/new.md": "🍜"},
        RETRY,
    )
    assert not (tmp_path / "notes/old.md").exists()
    assert (tmp_path / "INDEX.md").read_bytes() == "Новый\n".encode()
    assert (tmp_path / "notes/new.md").read_text() == "🍜"
    assert Journal(tmp_path).recover() == []


def test_failed_standalone_replace_preserves_previous_content(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.write("INDEX.md", "old")
    with interrupt_replace(tmp_path / "INDEX.md"):
        journal.write("INDEX.md", "new")
    assert (tmp_path / "INDEX.md").read_text() == "old"


def test_recovery_restores_preimages_and_delivers_retry_until_ack(
    tmp_path: Path,
) -> None:
    journal = Journal(tmp_path)
    journal.write("notes/old.md", "old\r\n")
    journal.write("INDEX.md", "index")
    journal.write("raw/source.md", "original")
    with interrupt_replace(tmp_path / "state/result.yaml"):
        journal.commit(
            {
                "notes/old.md": "old\r\n",
                "notes/new.md": None,
                "INDEX.md": "index",
                "state/result.yaml": None,
            },
            {
                "notes/old.md": None,
                "notes/new.md": "new",
                "INDEX.md": "updated",
                "state/result.yaml": "ok",
            },
            RETRY,
        )
    assert list((tmp_path / "state").glob("operation_*.yaml"))
    assert Journal(tmp_path).recover() == [RETRY]
    assert (tmp_path / "notes/old.md").read_bytes() == b"old\r\n"
    assert not (tmp_path / "notes/new.md").exists()
    assert (tmp_path / "INDEX.md").read_text() == "index"
    assert (tmp_path / "raw/source.md").read_text() == "original"
    journal.write("INDEX.md", "later")
    journal.ack("unrelated")
    assert Journal(tmp_path).recover() == [RETRY]
    journal.ack(RETRY)
    journal.ack(RETRY)
    assert Journal(tmp_path).recover() == []
    assert (tmp_path / "INDEX.md").read_text() == "later"


def test_fully_written_operation_needs_no_retry(tmp_path: Path) -> None:
    with interrupt_replace(tmp_path / "INDEX.md", after=True):
        Journal(tmp_path).commit({"INDEX.md": None}, {"INDEX.md": "new"}, RETRY)
    assert Journal(tmp_path).recover() == []
    assert (tmp_path / "INDEX.md").read_text() == "new"


def test_interrupted_rollback_can_resume_for_background_work(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.write("INDEX.md", "old")
    with interrupt_replace(tmp_path / "summaries/day.md"):
        journal.commit(
            {"INDEX.md": "old", "summaries/day.md": None},
            {"INDEX.md": "new", "summaries/day.md": "day"},
        )
    with interrupt_replace(tmp_path / "INDEX.md", after=True):
        Journal(tmp_path).recover()
    assert Journal(tmp_path).recover() == []
    assert (tmp_path / "INDEX.md").read_text() == "old"
    assert not (tmp_path / "summaries/day.md").exists()


def test_stale_preimage_rejects_entire_commit(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.write("INDEX.md", "external")
    with pytest.raises(ConflictError, match="INDEX.md"):
        journal.commit(
            {"new.md": None, "INDEX.md": "old"},
            {"new.md": "new", "INDEX.md": "updated"},
            RETRY,
        )
    assert not (tmp_path / "new.md").exists()
    assert (tmp_path / "INDEX.md").read_text() == "external"
    assert journal.recover() == []


def test_recovery_preserves_conflict_and_journal_until_resolved(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    with interrupt_replace(tmp_path / "INDEX.md"):
        journal.commit(
            {"event.md": None, "INDEX.md": None},
            {"event.md": "new", "INDEX.md": "index"},
            RETRY,
        )
    event = tmp_path / "event.md"
    event.write_text("external")
    with pytest.raises(ConflictError, match="event.md"):
        Journal(tmp_path).recover()
    assert event.read_text() == "external"
    event.write_text("new")
    assert Journal(tmp_path).recover() == [RETRY]
    assert not event.exists()


@pytest.mark.parametrize(
    "name",
    [
        "",
        "../sibling",
        "/tmp/file",
        "a/../b",
        "state/operation_bad.yaml",
        "state/operation_bad.yaml/child",
    ],
)
def test_invalid_paths_fail_before_any_change(tmp_path: Path, name: str) -> None:
    journal = Journal(tmp_path)
    with pytest.raises(ValueError):
        journal.commit({"ok": None, name: None}, {"ok": "ok", name: "no"})
    assert not (tmp_path / "ok").exists()
    with pytest.raises(ValueError):
        journal.write(name, "no")


def test_symlinks_are_rejected_for_writes_and_recovery(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "state").symlink_to(outside, target_is_directory=True)
    journal = Journal(vault)
    with pytest.raises(ValueError):
        journal.write("state/result.yaml", "no")
    with pytest.raises(ValueError):
        journal.recover()
    assert list(outside.iterdir()) == []


def test_missing_preimages_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Journal(tmp_path).commit({}, {"event.md": "new"})
    assert not (tmp_path / "event.md").exists()


def test_external_edit_while_staging_file_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = Journal(tmp_path)
    journal.write("INDEX.md", "old")
    index = tmp_path / "INDEX.md"
    fsync = os.fsync

    def edit_after_flush(fd: int) -> None:
        fsync(fd)
        if index.read_text() == "old" and any(
            path.is_file() and path.read_bytes() == b"new"
            for path in tmp_path.iterdir()
        ):
            index.write_text("external")

    monkeypatch.setattr(os, "fsync", edit_after_flush)
    with pytest.raises(ConflictError, match="INDEX.md"):
        journal.commit({"INDEX.md": "old"}, {"INDEX.md": "new"})
    assert index.read_text() == "external"


def test_recovery_refuses_redirected_files(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    with interrupt_replace(tmp_path / "INDEX.md"):
        journal.commit(
            {"event.md": None, "INDEX.md": None},
            {"event.md": "new", "INDEX.md": "index"},
            RETRY,
        )
    event = tmp_path / "event.md"
    other = tmp_path / "another"
    event.rename(other)
    event.symlink_to(other)
    with pytest.raises(ValueError):
        Journal(tmp_path).recover()
    assert event.is_symlink()
    assert other.read_text() == "new"


def test_replacing_vault_root_with_symlink_cannot_redirect_writes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "vault"
    outside = tmp_path / "outside"
    root.mkdir()
    journal = Journal(root)
    root.rename(outside)
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        journal.write("INDEX.md", "bad")
    assert not (outside / "INDEX.md").exists()
