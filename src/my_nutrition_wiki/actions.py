from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from slugify import slugify

from .models import Intent, Kind, Meal, Record

type Records = dict[str, Record]


class ClarifyError(Exception):
    """Для выполнения запроса нужны дополнительные сведения."""


class RejectedError(Exception):
    """Операция недопустима в текущем состоянии хранилища."""


def select(records: Records, kind: Kind, name: str | None) -> Record:
    options = [r for r in records.values() if r.kind == kind]
    if not options:
        if kind == "profile":
            raise RejectedError(
                "У вас пока нет профиля. Напишите «Создай профиль Я», "
                "затем повторите запрос."
            )
        raise RejectedError("Подходящих записей пока нет.")
    if name:
        exact = records.get(name)
        if exact and exact.kind == kind:
            return exact
        matches = [r for r in options if r.title.casefold() == name.casefold()]
        if len(matches) == 1:
            return matches[0]
    elif len(options) == 1:
        return options[0]
    labels = [f"{r.title} ({r.id})" for r in options]
    raise ClarifyError("Уточните запись. Варианты — " + ", ".join(labels))


def local_day(day: str | None, sent: datetime, profile: Record) -> date:
    today = sent.astimezone(ZoneInfo(profile.timezone)).date()
    if day in ("today", "сегодня"):
        return today
    if day in ("yesterday", "вчера"):
        return today - timedelta(days=1)
    if day:
        try:
            return date.fromisoformat(day)
        except ValueError:
            pass
    raise ClarifyError("В какой день это было?")


def describe(record: Record, records: Records) -> str:
    fields = [record.title]
    if record.kind == "profile":
        plan = records[record.plan].title if record.plan else "не назначен"
        fields.extend([record.timezone, f"План — {plan}"])
    if record.kind == "event":
        fields.extend(
            [
                str(record.day),
                record.time or "время неизвестно",
                record.meal_type or "тип не указан",
            ]
        )
        for item in record.items:
            calories = f", {item.calories:g} ккал" if item.calories is not None else ""
            fields.append(
                f"{item.name} — {item.quantity or 'количество неизвестно'}{calories}"
            )
    if record.profile:
        fields.append("Профиль — " + records[record.profile].title)
    fields.extend(f"{s.name} — {s.time}" for s in record.schedule)
    fields.extend([record.goal, record.text])
    if record.links:
        fields.append(
            "Связи — " + ", ".join(records[key].title for key in record.links)
        )
    return "\n".join(filter(None, fields))


def unique_id(records: set[str], title: str, fallback: str) -> str:
    base = slugify(title, max_length=70) or fallback
    candidate = base
    number = 2
    while candidate in records:
        candidate = f"{base}-{number}"
        number += 1
    return candidate


def resolve_links(records: Records, names: list[str]) -> list[str]:
    resolved: list[str] = []
    for name in names:
        choices = [
            r
            for r in records.values()
            if r.kind in ("profile", "plan", "event")
            and (r.id == name or r.title.casefold() == name.casefold())
        ]
        if len(choices) != 1:
            raise ClarifyError(f"Уточните, с какой записью связать заметку («{name}»).")
        if choices[0].id not in resolved:
            resolved.append(choices[0].id)
    return resolved


def apply_meal(
    record: Record,
    meal: Meal,
    intent: Intent,
    records: Records,
    sent: datetime,
    now: datetime,
) -> None:
    profile = select(
        records, "profile", meal.profile or intent.profile or record.profile
    )
    record.profile = profile.id
    record.timezone = profile.timezone
    if meal.day or intent.day or record.day is None:
        record.day = local_day(meal.day or intent.day, sent, profile)
    if record.day > now.astimezone(ZoneInfo(profile.timezone)).date():
        raise RejectedError("Можно записать только состоявшийся приём пищи.")
    if meal.items is not None:
        record.items = meal.items
    if not record.items:
        raise ClarifyError("Что именно было съедено?")
    if meal.time is not None:
        record.time = meal.time
    if meal.meal_type:
        record.meal_type = meal.meal_type
    if "time" in intent.clear:
        record.time = None
    if "meal_type" in intent.clear:
        record.meal_type = None
    check_time(record, now)
    record.recorded_at = record.recorded_at or now
    record.title = (
        intent.title or record.meal_type or ", ".join(i.name for i in record.items)
    )


def check_time(record: Record, now: datetime) -> None:
    if record.time:
        local = now.astimezone(ZoneInfo(record.timezone))
        if record.day == local.date() and record.time > local.strftime("%H:%M"):
            raise RejectedError("Указанное время еды ещё не наступило.")


def update_details(record: Record, intent: Intent, records: Records) -> None:
    if intent.title:
        record.title = intent.title
    if intent.text is not None:
        record.text = intent.text.strip()
    if "text" in intent.clear:
        record.text = ""
    if record.kind == "profile" and intent.timezone:
        try:
            ZoneInfo(intent.timezone)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise ClarifyError(
                "Укажите часовой пояс, например Europe/Moscow."
            ) from error
        record.timezone = intent.timezone
    if record.kind == "plan":
        update_plan(record, intent)
    if record.kind == "note":
        update_note(record, intent, records)


def update_note(record: Record, intent: Intent, records: Records) -> None:
    if not record.text:
        raise ClarifyError("Какой текст сохранить в заметке?")
    if intent.links is not None:
        record.links = resolve_links(records, intent.links)
    if "links" in intent.clear:
        record.links = []


def update_plan(record: Record, intent: Intent) -> None:
    if intent.goal is not None:
        record.goal = intent.goal
    if "goal" in intent.clear:
        record.goal = ""
    if intent.schedule is not None:
        record.schedule = intent.schedule
    if not record.schedule:
        raise ClarifyError(
            "Укажите названия и время приёмов пищи или попросите предложить график."
        )
    if len({s.name.casefold() for s in record.schedule}) != len(record.schedule):
        raise ClarifyError("Укажите разные названия для пунктов графика.")


def create_records(
    records: Records,
    intent: Intent,
    user: int,
    author: str,
    sent: datetime,
    now: datetime,
    seed: str,
    reserved: set[str],
) -> list[Record]:
    kind = intent.kind
    if kind not in ("profile", "event", "note", "plan"):
        raise ClarifyError("Что вы хотите записать?")
    if kind in ("profile", "plan") and not intent.title:
        raise ClarifyError(
            "Как назвать профиль?" if kind == "profile" else "Как назвать план?"
        )
    result: list[Record] = []
    meals = (intent.meals or [Meal()]) if kind == "event" else [Meal()]
    for number, meal in enumerate(meals):
        title = (
            intent.title or (intent.text or "").strip().split("\n")[0][:70] or "Запись"
        )
        key = f"{kind}-{seed}-{number}"
        if kind in ("profile", "plan"):
            key = unique_id(reserved, title, key)
        record = Record(
            id=key,
            kind=kind,
            user_id=user,
            author=author,
            title=title,
            created_at=now.date(),
            updated_at=now.date(),
        )
        if kind == "event":
            apply_meal(record, meal, intent, records, sent, now)
        else:
            update_details(record, intent, records)
        if kind == "profile":
            record.created_at = now.astimezone(ZoneInfo(record.timezone)).date()
            record.updated_at = record.created_at
        if key in records:
            raise RejectedError("Запись с таким идентификатором уже существует.")
        records[key] = record
        result.append(record)
    return result


def users_of(records: Records, plan: str) -> list[Record]:
    return [r for r in records.values() if r.kind == "profile" and r.plan == plan]


def edit_plan(
    records: Records, plan: Record, intent: Intent, now: datetime, reserved: set[str]
) -> Record:
    assigned = users_of(records, plan.id)
    if intent.selected is None:
        return plan
    selected = {select(records, "profile", name).id for name in intent.selected}
    if not selected or not selected.issubset({r.id for r in assigned}):
        raise ClarifyError("Выберите профили, которым назначен этот план.")
    if len(selected) == len(assigned):
        return plan
    title = intent.title or f"{plan.title} (копия)"
    copy = plan.model_copy(deep=True)
    copy.title = title
    copy.id = unique_id(reserved, title, f"copy-{plan.id}")
    copy.origin = plan.id
    copy.origin_title = None
    copy.created_at = now.date()
    copy.sources = []
    records[copy.id] = copy
    for key in selected:
        records[key].plan = copy.id
    return copy


def delete(records: Records, target: Record, with_plan: bool) -> str:
    if target.kind == "plan" and (assigned := users_of(records, target.id)):
        raise RejectedError(
            "Сначала снимите назначение у профилей — "
            + ", ".join(r.title for r in assigned)
        )
    removed = {target.id}
    if target.kind == "profile":
        removed.update(r.id for r in records.values() if r.profile == target.id)
        if with_plan and target.plan and len(users_of(records, target.plan)) == 1:
            removed.add(target.plan)
    labels = [f"{records[key].title} ({key})" for key in sorted(removed)]
    for record in records.values():
        record.links = [key for key in record.links if key not in removed]
        if record.origin and record.origin in removed:
            record.origin_title = records[record.origin].title
            record.origin = None
    for key in removed:
        del records[key]
    return "Удалить следующие записи?\n" + "\n".join(labels)
