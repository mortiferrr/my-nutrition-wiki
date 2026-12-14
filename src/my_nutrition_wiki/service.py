import hashlib
import json
from datetime import datetime
from typing import Protocol
from uuid import uuid4

from pydantic import Field

from .actions import (
    ClarifyError,
    Records,
    RejectedError,
    apply_meal,
    create_records,
    delete,
    describe,
    edit_plan,
    local_day,
    select,
    update_details,
    users_of,
)
from .journal import Snapshot
from .markdown import daily_text
from .models import Intent, Kind, Meal, Model, Record
from .vault import Library, Vault, fill_days

COMMANDS = {
    "start": "Начать работу",
    "today": "Показать дневник за сегодня",
    "schedule": "Показать активный график",
    "notes": "Показать заметки",
    "set_meals_plan": "Назначить план",
    "cancel_meals_plan": "Снять план",
    "pending": "Продолжить диалог",
    "cancel": "Отменить запрос",
    "help": "Показать справку",
}

HELP = "\n".join(
    [
        "Напишите, что и когда вы ели, например «Сегодня завтракал кашей».",
        "Можно создать профиль, заметку или план, изменить или удалить запись.",
        *(f"/{command} — {description}" for command, description in COMMANDS.items()),
        "Для уточнения ответьте на сообщение бота через «Ответить».",
    ]
)

HELP_TOPICS: dict[Kind, str] = {
    "profile": (
        "Чтобы создать профиль, напишите «Создай профиль Я». "
        "Можно выбрать другое имя и указать часовой пояс. "
        "По умолчанию используется Europe/Moscow."
    ),
    "event": (
        "Чтобы записать приём пищи, напишите «Сегодня на завтрак ел овсянку». "
        "Можно добавить количество, калории и БЖУ. "
        "Чтобы открыть дневник за сегодня, используйте /today."
    ),
    "plan": (
        "Чтобы создать план, напишите «Создай план Рабочий день. "
        "Завтрак в 08:00, обед в 13:00, ужин в 19:00». "
        "Чтобы назначить план профилю, используйте /set_meals_plan, "
        "а чтобы снять план — /cancel_meals_plan. Активный график доступен по /schedule."
    ),
    "note": (
        "Чтобы сохранить заметку, напишите «Создай заметку: купить овсянку». "
        "Можно попросить привязать её к профилю, приёму пищи или плану. "
        "Список заметок доступен по /notes."
    ),
    "summary": (
        "Дневные сводки создаются автоматически после местной полуночи. "
        "Чтобы посмотреть итог за конкретный день, напишите «Покажи сводку за вчера»."
    ),
}


class Interpreter(Protocol):
    async def interpret(self, text: str, context: str) -> Intent: ...


class Incoming(Model):
    user: int
    chat: int
    name: str
    message: int
    sent: datetime
    processed_at: datetime | None = None
    text: str = ""
    reply_to: int | None = None
    callback: str | None = None

    @property
    def now(self) -> datetime:
        return self.processed_at or self.sent

    def receipt(self) -> str:
        return f"state/result_{self.chat}_{self.message}.yaml"


class Reply(Model):
    text: str
    token: str = ""
    buttons: list[tuple[str, str]] = Field(default_factory=list[tuple[str, str]])


class Request(Model):
    initial: Incoming
    intent: Intent
    token: str = ""
    stage: str = ""
    prompt: str = ""
    options: list[tuple[str, str]] = Field(default_factory=list[tuple[str, str]])
    version: str = ""
    bound: int | None = None
    history: list[str] = Field(default_factory=list[str])
    sources: list[str] = Field(default_factory=list[str])
    assign: str = ""
    with_plan: bool = False
    seed: str = Field(default_factory=lambda: uuid4().hex[:16])

    def reply(self) -> Reply:
        buttons = [
            (label, f"{self.token}:{i}") for i, (label, _) in enumerate(self.options)
        ]
        return Reply(text=self.prompt, token=self.token, buttons=buttons)

    def prepare(self, stage: str, text: str, options: list[tuple[str, str]]) -> Reply:
        self.token = uuid4().hex[:16]
        self.stage = stage
        self.prompt = text
        self.options = [*options, ("Отмена", "cancel")]
        self.bound = None
        return self.reply()


def state_path(user: int) -> str:
    return f"state/request_{user}.yaml"


def read_answer(intent: Intent, records: Records, sent: datetime) -> str:
    if intent.kind in ("note", "profile") or (intent.kind == "plan" and intent.target):
        choices = [r for r in records.values() if r.kind == intent.kind]
        if intent.target:
            choices = [select(records, intent.kind, intent.target)]
        return "\n\n".join(describe(r, records) for r in choices) or "Записей нет."
    profile = select(records, "profile", intent.profile)
    if intent.kind == "plan":
        return (
            describe(records[profile.plan], records)
            if profile.plan
            else "План не назначен."
        )
    day = local_day(intent.day or "today", sent, profile)
    return f"{profile.title}, {day}\n" + daily_text(records, profile.id, day)


def profile_key(profile: Record) -> str:
    return hashlib.sha256(profile.id.encode()).hexdigest()[:20]


def read_menu(records: Records, msg: Incoming, intent: Intent) -> Reply:
    buttons: list[tuple[str, str]] = []
    for profile in records.values():
        if profile.kind != "profile":
            continue
        day = (
            "plan"
            if intent.kind == "plan"
            else str(local_day(intent.day or "today", msg.sent, profile))
        )
        buttons.append((profile.title, f"read:{day}:{profile_key(profile)}"))
    return Reply(text="Выберите профиль", buttons=buttons)


def read_choice(records: Records, msg: Incoming) -> Reply:
    _, day, token = (msg.callback or "").split(":", 2)
    for profile in records.values():
        if profile.kind == "profile" and profile_key(profile) == token:
            intent = Intent(
                action="read",
                kind="plan" if day == "plan" else "event",
                day=day,
                profile=profile.id,
            )
            return Reply(text=read_answer(intent, records, msg.sent))
    return Reply(text="Профиль больше недоступен.")


def context_for(
    records: Records,
    msg: Incoming,
    request: Request | None,
    detail: Record | None = None,
) -> str:
    """Передаёт каталог и данные выбранной для изменения записи."""
    context: dict[str, object] = {"sent_at": msg.sent.isoformat()}
    for key, kind in (("profiles", "profile"), ("plans", "plan")):
        context[key] = [
            r.model_dump(
                mode="json",
                include={"id", "title", "timezone", "plan", "schedule"},
                exclude_none=True,
            )
            for r in records.values()
            if r.kind == kind
        ]
    query = msg.text.casefold()
    entries = [r for r in records.values() if r.kind in ("note", "event")]

    def relevance(record: Record) -> tuple[bool, str]:
        match = (
            record.title.casefold() in query
            or record.id in query
            or (record.day is not None and record.day.isoformat() in query)
            or any(item.name.casefold() in query for item in record.items)
        )
        return match, str(record.day or record.updated_at)

    entries.sort(key=relevance, reverse=True)
    context["records"] = [
        r.model_dump(
            mode="json",
            exclude_none=True,
            include={"id", "kind", "profile", "title", "day", "time", "meal_type"},
        )
        for r in entries[:40]
    ]
    if detail:
        context["detail"] = detail.model_dump(
            mode="json",
            exclude_none=True,
            exclude={"author", "user_id", "sources", "recorded_at"},
        )
    if request:
        context.update(
            previous=request.intent.model_dump(mode="json"),
            history=request.history[-10:],
            prompt=request.prompt,
            initial_sent_at=request.initial.sent.isoformat(),
        )
    return json.dumps(context, ensure_ascii=False)


def combine(previous: Intent, current: Intent) -> Intent:
    if current.kind != previous.kind or current.action != previous.action:
        return current
    values = previous.model_dump()
    values.update(current.model_dump(exclude_none=True, exclude_unset=True))
    values["question"] = current.question
    values["draft"] = previous.draft or current.draft
    if len(previous.meals) == len(current.meals) == 1:
        meal = previous.meals[0].model_dump()
        meal.update(current.meals[0].model_dump(exclude_none=True))
        values["meals"] = [meal]
    return Intent.model_validate(values)


def change(
    request: Request, records: Records, now: datetime, reserved: set[str]
) -> str:
    intent = request.intent
    if request.assign:
        profile = select(records, "profile", intent.profile)
        before = describe(profile, records)
        profile.plan = (
            select(records, "plan", intent.target).id
            if request.assign == "set"
            else None
        )
        return f"Было\n{before}\n\nСтанет\n{describe(profile, records)}"
    if intent.action == "create":
        msg = request.initial
        created = create_records(
            records, intent, msg.user, msg.name, msg.sent, now, request.seed, reserved
        )
        return "\n\n".join(describe(record, records) for record in created)
    if intent.kind is None or intent.kind == "summary":
        raise RejectedError(
            "Сводки обновляются по событиям. Укажите запись для изменения."
        )
    target = select(records, intent.kind, intent.target)
    intent.target = target.id
    if intent.action == "delete":
        return delete(records, target, request.with_plan)
    return edit_record(target, records, request, now, reserved)


def edit_record(
    target: Record,
    records: Records,
    request: Request,
    now: datetime,
    reserved: set[str],
) -> str:
    intent = request.intent
    original = target.model_copy(deep=True)
    before = describe(target, records)
    if target.kind == "event":
        if len(intent.meals) > 1:
            raise ClarifyError("Уточните один приём пищи для изменения.")
        apply_meal(
            target,
            intent.meals[0] if intent.meals else Meal(),
            intent,
            records,
            request.initial.sent,
            now,
        )
    else:
        if target.kind == "plan":
            target = edit_plan(records, target, intent, now, reserved)
        update_details(target, intent, records)
    if target == original:
        raise ClarifyError("Что именно изменить в записи?")
    affected = ""
    if target.kind == "plan":
        names = ", ".join(r.title for r in users_of(records, target.id))
        affected = f"\nПрофили — {names or 'нет'}"
        if target.id != original.id:
            affected += "\nБудет создан отдельный план."
    return f"Было\n{before}\n\nСтанет\n{describe(target, records)}{affected}"


class Service:
    def __init__(self, vault: Vault, agent: Interpreter) -> None:
        self.vault = vault
        self.agent = agent

    def pending(self, user: int) -> Request | None:
        data = self.vault.read(state_path(user))
        if not data:
            return None
        request = Request.model_validate_json(data)
        if request.stage == "clarify" and request.intent.is_general_clarification:
            return None
        return request

    def bind(self, user: int, token: str, message: int) -> None:
        request = self.pending(user)
        if request and request.token == token:
            request.bound = message
            self.vault.journal.write(state_path(user), request.model_dump_json())

    def recover(self) -> list[tuple[int, Reply]]:
        alerts: list[tuple[int, Reply]] = []
        for retry in self.vault.journal.recover():
            request = Request.model_validate_json(retry)
            msg = request.initial
            request.prepare(
                "confirm",
                "Запись прервалась. Повторить действие?\n" + request.prompt,
                [("Повторить", "with_plan" if request.with_plan else "yes")],
            )
            self.vault.journal.write(state_path(msg.user), request.model_dump_json())
            self.vault.journal.ack(retry)
            alerts.append((msg.chat, request.reply()))
        return alerts

    def summaries(self, now: datetime) -> list[tuple[int, str]]:
        library = self.vault.load()
        records = library.records.copy()
        added = fill_days(records, now)
        if len(records) != len(library.records):
            self.vault.save(library, records, {})
        return [
            (r.user_id, r.title + "\n" + daily_text(records, r.profile, r.day))
            for r in added
            if r.profile and r.day
        ]

    def _wait(self, request: Request, msg: Incoming, reply: Reply) -> Reply:
        path = state_path(msg.user)
        after: Snapshot = {path: request.model_dump_json()}
        if not msg.callback:
            after[msg.receipt()] = reply.model_dump_json()
        self.vault.journal.commit({k: self.vault.read(k) for k in after}, after)
        return reply

    def _cancel(self, msg: Incoming) -> Reply:
        if not msg.callback:
            self.vault.raw(msg.user, msg.chat, msg.message, msg.sent, msg.text)
        return self._close(msg, Reply(text="Запрос отменён."))

    def _close(self, msg: Incoming, reply: Reply) -> Reply:
        state: Snapshot = {state_path(msg.user): None}
        request = self.pending(msg.user)
        if request:
            state[request.initial.receipt()] = reply.model_dump_json()
        if not msg.callback:
            state[msg.receipt()] = reply.model_dump_json()
        self.vault.journal.commit({key: self.vault.read(key) for key in state}, state)
        return reply

    def _save(
        self,
        library: Library,
        records: Records,
        request: Request,
        msg: Incoming,
        description: str,
    ) -> Reply:
        for record in records.values():
            if library.records.get(record.id) != record:
                record.updated_at = max(record.created_at, msg.now.date())
                record.sources = list(
                    dict.fromkeys([*record.sources, *request.sources])
                )
        other = {k: r for k, r in library.records.items() if r.user_id != msg.user}
        if other.keys() & records.keys():
            raise RejectedError("Название уже занято. Выберите другое.")
        merged = other | records
        fill_days(merged, msg.now, backfill=False)
        result = (
            "Удалено."
            if request.intent.action == "delete"
            else "Сохранено.\n" + description
        )
        reply = Reply(text=result)
        state: Snapshot = {
            state_path(msg.user): None,
            request.initial.receipt(): reply.model_dump_json(),
        }
        if not msg.callback:
            state[msg.receipt()] = reply.model_dump_json()
        request.prompt = description
        self.vault.save(library, merged, state, request.model_dump_json())
        return reply

    def _execute(
        self, library: Library, request: Request, msg: Incoming, confirmed: bool = False
    ) -> Reply:
        intent = request.intent
        records = library.owned(msg.user)
        version = library.version(msg.user)
        try:
            if intent.action == "clarify" or intent.question:
                raise ClarifyError(intent.question or "Уточните запрос.")
            description = change(request, records, msg.now, set(library.records))
            stale = confirmed and request.version != version
            request.version = version
            requires = intent.action != "create" or intent.draft or bool(request.assign)
            if stale or (requires and not confirmed):
                return self._confirm(library, request, msg, description, stale)
            return self._save(library, records, request, msg, description)
        except ClarifyError as error:
            reply = request.prepare(
                "clarify", f"{error}\nОтветьте на это сообщение.", []
            )
            return self._wait(request, msg, reply)
        except RejectedError as error:
            return self._close(msg, Reply(text=str(error)))

    def _confirm(
        self,
        library: Library,
        request: Request,
        msg: Incoming,
        description: str,
        stale: bool,
    ) -> Reply:
        options = [("Подтвердить", "yes")]
        intent = request.intent
        if intent.action == "delete" and intent.kind == "profile" and intent.target:
            plan = library.records[intent.target].plan
            if plan and len(users_of(library.records, plan)) == 1:
                description += "\nПлан — " + library.records[plan].title
                options = [("Оставить план", "yes"), ("Удалить и план", "with_plan")]
        title = (
            "Данные изменились. Проверьте заново." if stale else "Подтвердите действие."
        )
        if intent.draft or (intent.kind == "plan" and intent.action == "edit"):
            title += " Для правок ответьте на это сообщение."
        reply = request.prepare("confirm", title + "\n" + description, options)
        return self._wait(request, msg, reply)

    def _choose(
        self, library: Library, request: Request, msg: Incoming, kind: str
    ) -> Reply:
        choices = [
            (r.title, r.id)
            for r in library.owned(msg.user).values()
            if r.kind == kind and (request.assign != "unset" or r.plan)
        ]
        if not choices:
            return Reply(text="Нет доступных вариантов. Проверьте профили и планы.")
        title = "Выберите профиль" if kind == "profile" else "Выберите план"
        return self._wait(request, msg, request.prepare(kind, title, choices))

    def _callback(
        self, library: Library, request: Request | None, msg: Incoming
    ) -> Reply:
        if msg.callback and msg.callback.startswith("read:"):
            try:
                return read_choice(library.owned(msg.user), msg)
            except (ClarifyError, ValueError):
                return Reply(text="Некорректная дата.")
        token, _, number = (msg.callback or "").partition(":")
        if (
            not request
            or token != request.token
            or request.initial.chat != msg.chat
            or not number.isdecimal()
            or int(number) >= len(request.options)
        ):
            return Reply(text="Эта кнопка устарела. Текущий запрос — /pending.")
        choice = request.options[int(number)][1]
        if choice == "cancel":
            return self._cancel(msg)
        if request.stage == "profile":
            request.intent.profile = choice
            if request.assign == "set":
                return self._choose(library, request, msg, "plan")
        elif request.stage == "plan":
            request.intent.target = choice
        elif request.stage == "confirm":
            request.with_plan = choice == "with_plan"
            return self._execute(library, request, msg, confirmed=True)
        return self._execute(library, request, msg)

    async def handle(self, msg: Incoming) -> Reply:
        if msg.chat != msg.user:
            raise PermissionError("Только личные сообщения.")
        request = self.pending(msg.user)
        if msg.callback:
            return self._callback(self.vault.load(), request, msg)
        command = msg.text.split("@", 1)[0].strip().lower()
        if command in ("/help", "/start"):
            return Reply(text=HELP)
        if command == "/pending":
            return request.reply() if request else Reply(text="Нет открытых запросов.")
        if receipt := self.vault.read(msg.receipt()):
            return Reply.model_validate_json(receipt)
        if command == "/cancel":
            return self._cancel(msg)
        library = self.vault.load()
        records = library.owned(msg.user)
        reply = bool(request and msg.reply_to and msg.reply_to == request.bound)
        intent = await self._interpret(
            command, msg, records, request if reply else None
        )
        if intent.action == "help":
            return Reply(
                text=HELP_TOPICS.get(intent.kind, HELP) if intent.kind else HELP
            )
        if msg.reply_to and request and not reply:
            return Reply(text="Ответьте на актуальный запрос через /pending.")
        if intent.action == "read":
            return self._read(records, msg, intent)
        return self._write(library, request, msg, intent, reply, command)

    async def _interpret(
        self, command: str, msg: Incoming, records: Records, request: Request | None
    ) -> Intent:
        commands = {
            "/today": Intent(action="read", kind="event", day="today"),
            "/schedule": Intent(action="read", kind="plan"),
            "/notes": Intent(action="read", kind="note"),
        }
        if command in ("/set_meals_plan", "/cancel_meals_plan"):
            intent = Intent(action="edit", kind="profile")
        elif command in commands:
            intent = commands[command]
        else:
            context = context_for(records, msg, request)
            intent = await self.agent.interpret(msg.text, context)
            if intent.action == "edit" and intent.target and intent.target in records:
                detail = records[intent.target]
                result = await self.agent.interpret(
                    msg.text, context_for(records, msg, request, detail)
                )
                if result.action == "edit" and result.kind == detail.kind:
                    result.target = detail.id
                    return result
                return Intent(
                    action="edit",
                    kind=detail.kind,
                    target=detail.id,
                    question=result.question or "Уточните правку.",
                )
        return intent

    def _write(
        self,
        library: Library,
        request: Request | None,
        msg: Incoming,
        intent: Intent,
        reply: bool,
        command: str,
    ) -> Reply:
        if intent.is_general_clarification:
            return Reply(text=intent.question or HELP)
        if request and not reply:
            return Reply(
                text="Уже есть открытый запрос. Продолжить — /pending. "
                "Отменить его — /cancel, затем повторите новую просьбу."
            )
        if request and request.assign:
            return request.reply()
        if not request:
            request = Request(initial=msg, intent=intent)
        elif request.stage == "confirm" and intent.action != request.intent.action:
            return request.reply()
        else:
            request.intent = combine(request.intent, intent)
        request.history.append(msg.text)
        request.sources.append(
            self.vault.raw(msg.user, msg.chat, msg.message, msg.sent, msg.text)
        )
        if command in ("/set_meals_plan", "/cancel_meals_plan"):
            request.assign = "set" if command == "/set_meals_plan" else "unset"
            return self._choose(library, request, msg, "profile")
        return self._execute(library, request, msg)

    @staticmethod
    def _read(records: Records, msg: Incoming, intent: Intent) -> Reply:
        try:
            many_profiles = sum(r.kind == "profile" for r in records.values()) > 1
            if (
                not intent.profile
                and not intent.target
                and many_profiles
                and intent.kind in ("event", "plan", "summary")
            ):
                return read_menu(records, msg, intent)
            return Reply(text=read_answer(intent, records, msg.sent))
        except (ClarifyError, RejectedError) as error:
            return Reply(text=str(error) + " Повторите запрос с нужным профилем.")
