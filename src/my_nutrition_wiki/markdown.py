"""Чтение и построение заметок Obsidian без обращения к файловой системе."""

import html
import posixpath
import re
from datetime import date
from itertools import groupby
from pathlib import PurePosixPath
from typing import Any

import yaml
from markdown_it import MarkdownIt

from .models import Kind, Record

_SECTIONS: dict[Kind, str] = {
    "profile": "Профили",
    "plan": "Планы питания",
    "event": "События",
    "summary": "Сводки",
    "note": "Заметки",
}
_TEXT: dict[Kind, str] = {
    "profile": "Описание профиля",
    "plan": "Описание плана питания",
    "event": "Описание",
    "note": "Текст заметки",
}
_MD = MarkdownIt().enable("table")
_ITEM_COLUMNS = ("name", "quantity", "calories")
_MACRO_COLUMNS = ("protein_g", "fat_g", "carbs_g")
_RAW = re.compile(r"raw/\d{4}-\d{2}-\d{2}/raw_[\w-]+\.md")
_ESCAPE = str.maketrans({c: f"&#{ord(c)};" for c in r"\|#[]()*_`~"})


def path_for(record: Record) -> str:
    if record.kind in ("profile", "plan"):
        return f"{record.kind}s/{record.id}.md"
    if record.kind == "note":
        return f"notes/note_{record.id}.md"
    if record.day is None:
        raise ValueError("Не задана местная дата")
    folder = "events" if record.kind == "event" else "summaries"
    return f"{folder}/{record.day}/{record.kind}_{record.id}.md"


def _escape(text: str) -> str:
    return html.escape(text, quote=False).translate(_ESCAPE)


def _link(target: Record, base: str = ".") -> str:
    path = posixpath.relpath(path_for(target), base)
    return f"[{_escape(target.title)}]({path})"


def _events(records: dict[str, Record], profile: str, day: date) -> list[Record]:
    return sorted(
        (
            event
            for event in records.values()
            if event.kind == "event" and event.profile == profile and event.day == day
        ),
        key=lambda event: (event.time or "24:00", event.id),
    )


def _meal(event: Record) -> str:
    details: list[str] = []
    for item in event.items:
        attrs = ", ".join(filter(None, (item.quantity, *item.nutrition_labels())))
        details.append(f"{item.name} ({attrs})" if attrs else item.name)
    return " ".join(filter(None, (event.time, event.meal_type, ", ".join(details))))


def daily_text(records: dict[str, Record], profile: str, day: date) -> str:
    """Возвращает дневник без разметки и без предположений о пропущенных данных."""
    events = _events(records, profile, day)
    return "\n".join(_meal(event) for event in events) or "За день нет записей"


def _metadata(record: Record) -> dict[str, Any]:
    meta = record.model_dump(include={"title", "author", "created_at", "updated_at"})
    # Obsidian должен видеть отдельные даты даже при совпадении объектов в памяти.
    meta["updated_at"] = record.updated_at.replace()
    meta["user_id" if record.kind == "event" else "telegram_user_id"] = record.user_id
    meta["tags"] = [record.kind, *record.tags]
    if record.kind not in ("profile", "plan"):
        meta[f"{record.kind}_id"] = record.id
    if record.kind in ("profile", "event") or record.timezone != "Europe/Moscow":
        meta["iana_tz"] = record.timezone
    if record.kind in ("event", "summary"):
        meta["meal_date"] = record.day.replace() if record.day else None
    if record.kind == "event":
        meta.update(
            meal_time=record.time,
            meal_type=record.meal_type,
            recorded_at=record.recorded_at.isoformat() if record.recorded_at else None,
        )
    if record.kind != "summary":
        meta["total_raws"] = len(set(record.sources))
    return meta


def _plan(
    record: Record, records: dict[str, Record], base: str, meta: dict[str, Any]
) -> list[str]:
    parts: list[str] = []
    if record.origin:
        parts.append(f"**Исходный план** {_link(records[record.origin], base)}")
        if record.origin_title:
            meta["origin_title"] = record.origin_title
    elif record.origin_title:
        parts.append(f"**Исходный план** {_escape(record.origin_title)}")
    if record.goal:
        parts.extend(["## Цель плана питания", _escape(record.goal)])
    table = ["| Приём пищи | Время |", "| --- | --- |"]
    table.extend(f"| {_escape(slot.name)} | {slot.time} |" for slot in record.schedule)
    active = sorted(
        _link(row, base)
        for row in records.values()
        if row.kind == "profile" and row.plan == record.id
    )
    meta["total_active_profiles"] = len(active)
    parts.extend(
        [
            "## Ежедневный график",
            "\n".join(table),
            "## Профили с текущим планом питания",
            "\n".join(f"- {link}" for link in active) or "[]",
        ]
    )
    return parts


def _diary(record: Record, records: dict[str, Record], base: str) -> list[str]:
    if not record.profile or not record.day:
        raise ValueError("Не указан профиль или дата")
    parts = [f"**Профиль** {_link(records[record.profile], base)}"]
    if record.kind == "summary":
        events = _events(records, record.profile, record.day)
        parts.append(
            f"Приёмов пищи за день — {len(events)}" if events else "За день нет записей"
        )
        parts.extend(
            f"- {_link(event, base)} — {_escape(_meal(event))}" for event in events
        )
    else:
        parts.extend(["## Состав приёма пищи", _item_table(record)])
    return parts


def _item_table(record: Record) -> str:
    has_macros = any(
        value is not None
        for item in record.items
        for value in (item.protein_g, item.fat_g, item.carbs_g)
    )
    headers = ["Блюдо или продукт", "Количество", "Калорийность, ккал"]
    if has_macros:
        headers.extend(("Белки, г", "Жиры, г", "Углеводы, г"))
    rows = [headers, ["---"] * len(headers)]
    for item in record.items:
        quantity = _escape(item.quantity) if item.quantity else "null"
        if item.quantity == "null":
            quantity = "&#110;ull"
        values = [item.calories]
        if has_macros:
            values.extend((item.protein_g, item.fat_g, item.carbs_g))
        rows.append(
            [
                _escape(item.name),
                quantity,
                *("null" if value is None else str(value) for value in values),
            ]
        )
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def render(record: Record, records: dict[str, Record]) -> str:
    """Строит Markdown по записи и текущим целям ссылок в хранилище."""
    meta = _metadata(record)
    base = posixpath.dirname(path_for(record))
    parts: list[str] = []
    if record.kind == "profile":
        plan = _link(records[record.plan], base) if record.plan else "null"
        parts.append(f"**Активный план питания** {plan}")
    elif record.kind == "plan":
        parts.extend(_plan(record, records, base, meta))
    elif record.kind in ("summary", "event"):
        parts.extend(_diary(record, records, base))
    if record.text and record.kind != "summary":
        parts.extend([f"## {_TEXT[record.kind]}", _escape(record.text)])
    if record.kind == "note" and record.links:
        parts.extend(
            [
                "## Связи",
                "\n".join(f"- {_link(records[key], base)}" for key in record.links),
            ]
        )
    if record.kind != "summary":
        sources: list[str] = []
        for source in dict.fromkeys(record.sources):
            if not _RAW.fullmatch(source):
                raise ValueError("Неверный путь к сообщению")
            link = f"[{PurePosixPath(source).stem}]({posixpath.relpath(source, base)})"
            sources.append(f"- {link} — сведения для записи «{_escape(record.title)}».")
        parts.extend(["---", "## Исходные сообщения", "\n".join(sources) or "[]"])
    # В types-PyYAML тип необязательного width ссылается на отсутствующий _typeshed.FloatInt.
    header = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)  # pyright: ignore[reportUnknownMemberType]
    return f"---\n{header}---\n\n" + "\n\n".join(parts) + "\n"


def _table(
    text: str, columns: tuple[str, ...], optional: tuple[str, ...] = ()
) -> list[dict[str, str | None]]:
    """Читает видимую таблицу, включая исправленные вручную значения."""
    rows: list[dict[str, str | None]] = []
    cells: list[str] = []
    body = False
    for token in _MD.parse(text):
        if token.type == "tbody_open":
            body = True
        elif token.type == "tr_open":
            cells = []
        elif token.type == "inline" and body:
            cells.append(token.content)
        elif token.type == "tr_close" and body:
            row_columns = columns if len(cells) == len(columns) else columns + optional
            rows.append(
                {
                    name: None
                    if value == "null" and name != "name"
                    else html.unescape(value)
                    for name, value in zip(row_columns, cells, strict=True)
                }
            )
    if not rows:
        raise ValueError("Отсутствуют строки таблицы")
    return rows


def _targets(path: str, text: str, pattern: str) -> list[str]:
    base = posixpath.dirname(path)
    targets: list[str] = []
    for token in _MD.parse(text):
        for child in token.children or ():
            if child.type != "link_open":
                continue
            target = posixpath.normpath(
                posixpath.join(base, str(child.attrGet("href")))
            )
            match = re.fullmatch(pattern, target)
            if not match:
                raise ValueError(f"Недопустимая цель ссылки в {path}")
            targets.append(match.group(1))
    return targets


def _fields(path: str, kind: Kind, body: str) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if kind != "summary":
        body, sources = body.rsplit("\n\n---\n\n## Исходные сообщения\n\n", 1)
        fields["sources"] = _targets(path, sources, f"({_RAW.pattern})")
    blocks = re.split(r"^## (.+)\n\n", body, flags=re.MULTILINE)
    intro = blocks[0].strip()
    sections = dict(
        zip(blocks[1::2], (s.removesuffix("\n\n") for s in blocks[2::2]), strict=True)
    )
    if kind != "summary":
        fields["text"] = html.unescape(sections.get(_TEXT[kind], ""))
    if kind == "profile" and intro != "**Активный план питания** null":
        (fields["plan"],) = _targets(path, intro, r"plans/([\w-]+)\.md")
    elif kind == "plan":
        fields["goal"] = html.unescape(sections.get("Цель плана питания", ""))
        fields["schedule"] = _table(sections["Ежедневный график"], ("name", "time"))
        if intro.startswith("**Исходный план** "):
            if targets := _targets(path, intro, r"plans/([\w-]+)\.md"):
                (fields["origin"],) = targets
            else:
                fields["origin_title"] = html.unescape(
                    intro.removeprefix("**Исходный план** ")
                )
    elif kind == "note":
        fields["links"] = _targets(
            path,
            sections.get("Связи", ""),
            r"(?:plans/|profiles/|events/\d{4}-\d{2}-\d{2}/event_)([\w-]+)\.md",
        )
    elif kind in ("event", "summary"):
        (fields["profile"],) = _targets(
            path, intro.split("\n", 1)[0], r"profiles/([\w-]+)\.md"
        )
        if kind == "event":
            fields["items"] = _table(
                sections["Состав приёма пищи"], _ITEM_COLUMNS, _MACRO_COLUMNS
            )
    return fields


def parse(path: str, text: str) -> Record:
    """Восстанавливает запись и проверяет соответствие пути её виду, ID и дате."""
    try:
        start, header, body = re.split(r"^---\n", text, maxsplit=2, flags=re.MULTILINE)
        if start:
            raise ValueError("Отсутствует YAML Front Matter")
        meta: dict[str, Any] = yaml.safe_load(header)
        kind: Kind = meta["tags"][0]
        fields = _fields(path, kind, body.removeprefix("\n").removesuffix("\n"))
        if "origin_title" in meta:
            fields.setdefault("origin_title", meta["origin_title"])
        record = Record(
            kind=kind,
            id=PurePosixPath(path).stem
            if kind in ("profile", "plan")
            else meta[f"{kind}_id"],
            title=meta["title"],
            author=meta["author"],
            user_id=meta["user_id" if kind == "event" else "telegram_user_id"],
            created_at=meta["created_at"],
            updated_at=meta["updated_at"],
            tags=meta["tags"][1:],
            timezone=meta.get("iana_tz", "Europe/Moscow"),
            day=meta.get("meal_date"),
            time=meta.get("meal_time"),
            meal_type=meta.get("meal_type"),
            recorded_at=meta.get("recorded_at"),
            **fields,
        )
        if path_for(record) != path:
            raise ValueError("Путь не соответствует записи")
        return record
    except (KeyError, TypeError, IndexError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Ошибка формата заметки {path}") from exc


def _description(row: Record, records: dict[str, Record]) -> str:
    if row.kind == "profile":
        return row.text or row.timezone
    if row.kind == "plan":
        return (
            row.goal
            or row.text
            or ", ".join(f"{slot.name} в {slot.time}" for slot in row.schedule)
        )
    if row.profile and row.day:
        profile = records[row.profile].title
        content = (
            _meal(row)
            if row.kind == "event"
            else daily_text(records, row.profile, row.day)
        )
        return f"{profile} — {content}"
    return row.text


def index(records: dict[str, Record]) -> str:
    """Перестраивает пять разделов индекса в стабильном порядке."""
    sections: list[str] = []
    for kind, title in _SECTIONS.items():
        rows = sorted(
            (row for row in records.values() if row.kind == kind),
            key=lambda row: (
                row.day or date.min,
                row.time or "24:00",
                row.title,
                row.id,
            ),
        )
        sections.append(f"## {title}")
        for day, group in groupby(rows, key=lambda row: row.day):
            items = list(group)
            if day:
                label = "Приёмов пищи" if kind == "event" else "Сводок по профилям"
                sections.extend([f"### {day}", f"{label} за день — {len(items)}"])
            entries: list[str] = []
            for row in items:
                text = " ".join(_description(row, records).split())
                short = text if len(text) <= 150 else text[:149] + "…"
                entries.append(f"- {_link(row)} — {_escape(short)}")
            sections.append("\n".join(entries))
    return "\n\n".join(sections) + "\n"
