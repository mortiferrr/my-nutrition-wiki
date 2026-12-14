from datetime import UTC, date, datetime

import pytest
import yaml

from my_nutrition_wiki.markdown import index, parse, path_for, render
from my_nutrition_wiki.models import Item, Record, Slot

DAY = date(2026, 11, 5)
RAW = "raw/2026-11-05/raw_1.md"


@pytest.fixture
def records() -> dict[str, Record]:
    def record(kind: str, key: str, title: str, **fields: object) -> Record:
        return Record.model_validate(
            dict(
                kind=kind,
                id=key,
                user_id=12,
                author="Иван @ivan",
                title=title,
                created_at=DAY,
                updated_at=DAY,
                **fields,
            )
        )

    rows = [
        record("profile", "ivan", "Иван", plan="base", text="Мой профиль"),
        record(
            "plan",
            "base",
            "Будни",
            goal="Обед до 14:00",
            schedule=[Slot(name="Обед", time="13:00")],
        ),
        record(
            "event",
            "a",
            "Обед",
            profile="ivan",
            items=[
                Item(name="Суп"),
                Item(name="Рис", quantity="150 г", calories=145.5),
            ],
            recorded_at=datetime(2026, 11, 5, 10, 5, tzinfo=UTC),
            day=DAY,
            sources=[RAW],
        ),
        record("summary", "s", "Сводка", day=DAY, profile="ivan"),
        record(
            "note",
            "n",
            "Пожелания",
            text="Побольше овощей\n\n## Связи\n[текст](../notes/n.md)",
            links=["ivan", "base", "a"],
            tags=["овощи"],
            sources=[RAW],
        ),
    ]
    return {row.id: row for row in rows}


def frontmatter(text: str) -> dict[str, object]:
    return yaml.safe_load(text.split("---\n")[1])


def test_records_roundtrip(records: dict[str, Record]) -> None:
    for row in records.values():
        text = render(row, records)
        assert parse(path_for(row), text) == row
        assert row.kind in frontmatter(text)["tags"]


def test_schedule_and_backlinks(records: dict[str, Record]) -> None:
    profile = records["ivan"]
    plan = records["base"]
    assert path_for(profile) == "profiles/ivan.md"
    assert "**Активный план питания** [Будни](../plans/base.md)" in render(
        profile, records
    )
    text = render(plan, records)
    assert frontmatter(text)["total_active_profiles"] == 1
    assert "[Иван](../profiles/ivan.md)" in text
    assert "| Обед | 13:00 |" in text
    edited = text.replace("| Обед | 13:00 |", "| Обед | 12:45 |\n| Ужин | 18:00 |")
    assert parse(path_for(plan), edited).schedule == [
        Slot(name="Обед", time="12:45"),
        Slot(name="Ужин", time="18:00"),
    ]
    records["ivan"] = profile.model_copy(update={"plan": None})
    assert "**Активный план питания** null" in render(records["ivan"], records)
    assert frontmatter(render(plan, records))["total_active_profiles"] == 0


def test_event_frontmatter_table_and_sources(records: dict[str, Record]) -> None:
    event = records["a"]
    assert path_for(event) == "events/2026-11-05/event_a.md"
    text = render(event, records)
    meta = frontmatter(text)
    assert meta["event_id"] == "a"
    assert meta["user_id"] == 12
    assert meta["meal_date"] == DAY
    assert meta["meal_time"] is meta["meal_type"] is None
    assert meta["total_raws"] == 1
    assert "**Профиль** [Иван](../../profiles/ivan.md)" in text
    assert "| Суп | null | null |" in text
    assert "| Рис | 150 г | 145.5 |" in text
    assert f"(../../{RAW})" in text.split("## Исходные сообщения")[1]
    edited = text.replace("| Суп | null | null |", "| Суп | 1 порция | 250 |")
    assert parse(path_for(event), edited).items[0] == Item(
        name="Суп", quantity="1 порция", calories=250
    )


def test_table_delimiters_and_entities(records: dict[str, Record]) -> None:
    event = records["a"].model_copy(
        update={"items": [Item(name="A | B &amp; C", quantity="1 | 2")]},
    )
    assert parse(path_for(event), render(event, records)) == event


def test_reject_inconsistent_path_and_invalid_table(records: dict[str, Record]) -> None:
    event = records["a"]
    text = render(event, records)
    with pytest.raises(ValueError):
        parse("events/2026-11-06/event_a.md", text)
    with pytest.raises(ValueError):
        parse(path_for(event), text.replace("145.5", "много"))
    with pytest.raises(ValueError):
        parse(path_for(event), text.replace("../../profiles/", "../../../profiles/"))


def test_note_links_are_relative_and_follow_event_moves(
    records: dict[str, Record],
) -> None:
    note = records["n"]
    records["a"] = records["a"].model_copy(update={"day": date(2026, 11, 6)})
    text = render(note, records)
    assert "(../events/2026-11-06/event_a.md)" in text
    assert "(../profiles/ivan.md)" in text
    assert "(../plans/base.md)" in text
    assert "(../notes/n.md)" not in text
    assert parse(path_for(note), text) == note


def test_summary_filters_by_profile_and_day(records: dict[str, Record]) -> None:
    summary = records["s"]
    assert path_for(summary) == "summaries/2026-11-05/summary_s.md"
    records["b"] = records["a"].model_copy(update={"id": "b", "profile": "other"})
    records["c"] = records["a"].model_copy(update={"id": "c", "day": date(2026, 11, 6)})
    text = render(summary, records)
    assert "(../../profiles/ivan.md)" in text
    assert "(../../events/2026-11-05/event_a.md)" in text
    assert "Суп" in text and "Рис" in text
    assert "event_b" not in text and "event_c" not in text
    del records["a"]
    assert "За день нет записей" in render(summary, records)


def test_index_has_sections_dates_descriptions_and_no_sources(
    records: dict[str, Record],
) -> None:
    text = index(records)
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## Профили",
        "## Планы питания",
        "## События",
        "## Сводки",
        "## Заметки",
    ]
    assert text.count("### 2026-11-05") == 2
    for row in records.values():
        assert f"[{row.title}]({path_for(row)})" in text
    assert "Мой профиль" in text and "Рис" in text
    assert "raw/" not in text and "state/" not in text


def test_multi_profile_note_with_hyphenated_ids(records: dict[str, Record]) -> None:
    records["ivan-2"] = records["ivan"].model_copy(
        update={"id": "ivan-2", "title": "Пёс [Рекс]"}
    )
    records["event-b-1"] = records["a"].model_copy(
        update={"id": "event-b-1", "profile": "ivan-2"}
    )
    note = records["n"].model_copy(
        update={
            "id": "note-123-0",
            "links": ["ivan", "ivan-2", "event-b-1"],
            "title": "Предпочтения ---",
        }
    )
    text = render(note, records)
    assert path_for(note) == "notes/note_note-123-0.md"
    assert "(../events/2026-11-05/event_event-b-1.md)" in text
    assert "(../profiles/ivan-2.md)" in text
    assert parse(path_for(note), text) == note


def test_copied_plan_keeps_its_origin_after_deletion(
    records: dict[str, Record],
) -> None:
    copy = records["base"].model_copy(
        update={"id": "base-2", "title": "Выходные", "origin": "base"}
    )
    text = render(copy, records)
    assert "**Исходный план** [Будни](base.md)" in text
    assert parse(path_for(copy), text) == copy
    copy.origin = None
    copy.origin_title = records.pop("base").title
    text = render(copy, records)
    assert "**Исходный план** Будни" in text
    assert "base.md" not in text
    assert parse(path_for(copy), text) == copy


def test_late_meal_with_unknown_time_is_listed_last(records: dict[str, Record]) -> None:
    records["event-early"] = records["a"].model_copy(
        update={"id": "event-early", "time": "07:30", "items": [Item(name="Банан")]}
    )
    text = render(records["s"], records)
    assert text.index("07:30") < text.index("Суп")
    assert "ккал" in text
