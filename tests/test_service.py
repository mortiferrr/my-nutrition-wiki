import asyncio
from datetime import datetime, UTC, timedelta
from pathlib import Path
from my_nutrition_wiki.models import Intent, Meal, Item, Slot
from my_nutrition_wiki.service import Service, Incoming
from my_nutrition_wiki.vault import Vault

NOW = datetime(2026, 12, 10, 20, 50, tzinfo=UTC)


class Stub:
    def __init__(self):
        self.intent = None

    async def interpret(self, text, context):
        assert self.intent
        return self.intent

    async def answer_help(self, text, rules, schema, reply_text):
        self.answer_context = rules, schema, reply_text
        return f"Ответ модели. {rules}. {schema}"


def make_service(root):
    return Service(Vault(root), Stub())


def message(number, text="сообщение", minutes=0, **kw):
    return Incoming(
        user=7,
        chat=7,
        name="user",
        message=number,
        text=text,
        sent=NOW + timedelta(minutes=minutes),
        **kw,
    )


def send(service, number, intent=None, **kw):
    service.agent.intent = intent
    return asyncio.run(service.handle(message(number, **kw)))


def records(service, kind):
    return [r for r in service.vault.load().records.values() if r.kind == kind]


def test_resume_midnight_dedupe_and_summary(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Кеша"))
    assert records(service, "profile")[0].timezone == "Europe/Moscow"
    pending = send(
        service, 2, Intent(action="create", kind="event", meals=[Meal(day="today")])
    )
    assert pending.token and not records(service, "event")
    service.bind(7, pending.token, 100)
    service = make_service(tmp_path)
    answer = Intent(
        action="create", kind="event", meals=[Meal(items=[Item(name="зерно")])]
    )
    send(service, 3, answer, reply_to=100, minutes=30)
    send(service, 3, reply_to=100, minutes=30)
    (event,) = records(service, "event")
    assert event.day == NOW.date() and event.time is None and len(event.sources) == 2
    service.summaries(NOW + timedelta(days=2, hours=1))
    assert len(records(service, "summary")) == 3
    assert (
        "нет записей"
        in next(p for p in (tmp_path / "summaries" / "2026-12-11").glob("*.md"))
        .read_text()
        .lower()
    )


def test_confirmation_links_and_delete(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Кеша"))
    (bird,) = records(service, "profile")
    send(service, 2, Intent(action="create", kind="note", text="Корм", links=[bird.id]))
    (note,) = records(service, "note")
    assert note.links == [bird.id]
    proposal = send(service, 3, Intent(action="delete", kind="profile", target=bird.id))
    assert records(service, "profile")
    send(service, 4, callback=proposal.buttons[0][1])
    assert not records(service, "profile") and not records(service, "note")[0].links
    send(service, 5, callback=proposal.buttons[0][1])
    assert records(service, "note")


def click(service, prompt, index=0):
    return send(service, 999, callback=prompt.buttons[index][1])


def test_shared_plan_draft_assignment_edit_and_cascade(tmp_path):
    service = make_service(tmp_path)
    for i, title in enumerate(["Я", "Кеша"], 1):
        send(service, i, Intent(action="create", kind="profile", title=title))
    slot = Slot(name="Ужин", time="19:00")
    proposal = send(
        service,
        3,
        Intent(
            action="create", kind="plan", title="График", schedule=[slot], draft=True
        ),
    )
    assert not records(service, "plan")
    click(service, proposal)
    for i in range(2):
        pick = send(service, i + 4, text="/set_meals_plan")
        confirm = click(service, click(service, pick, i))
        assert not records(service, "profile")[i].plan
        click(service, confirm)
    (plan,) = records(service, "plan")
    first, second = records(service, "profile")
    assert first.plan == second.plan == plan.id
    decline = send(service, 6, Intent(action="delete", kind="plan", target=plan.id))
    assert not decline.token and len(records(service, "plan")) == 1
    edit = send(
        service,
        7,
        Intent(
            action="edit",
            kind="plan",
            target=plan.id,
            selected=[first.id],
            schedule=[Slot(name="Ужин", time="19:30")],
        ),
    )
    assert "19:30" in edit.text
    click(service, edit)
    first, second = records(service, "profile")
    assert first.plan != second.plan and second.plan == plan.id
    copy = service.vault.load().records[first.plan]
    assert copy.origin == plan.id and copy.schedule[0].time == "19:30"
    remove = send(service, 8, Intent(action="delete", kind="profile", target=second.id))
    click(service, remove, 1)
    (remaining,) = records(service, "plan")
    assert remaining.origin is None and remaining.origin_title == plan.title


def test_move_event_relinks_note_recalculates_both_days(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    send(
        service,
        2,
        Intent(
            action="create",
            kind="event",
            meals=[
                Meal(day="yesterday", items=[Item(name="суп")]),
                Meal(day="today", items=[Item(name="чай")]),
            ],
        ),
    )
    service.summaries(NOW + timedelta(days=1))
    first, second = records(service, "event")
    send(
        service,
        3,
        Intent(
            action="create",
            kind="note",
            text="Лёгкий обед",
            links=[first.id, second.id],
        ),
    )
    edit = send(
        service,
        4,
        Intent(action="edit", kind="event", target=first.id, meals=[Meal(day="today")]),
    )
    click(service, edit)
    assert len(records(service, "event")) == 2
    assert "2026-12-09" not in next((tmp_path / "notes").glob("*.md")).read_text()
    texts = [p.read_text() for p in sorted((tmp_path / "summaries").rglob("*.md"))]
    assert "нет записей" in texts[0] and "суп" in texts[1] and "чай" in texts[1]


def test_confirm_after_external_edit_and_cancel(tmp_path):
    service = make_service(tmp_path)
    send(
        service, 1, Intent(action="create", kind="profile", title="Я", text="До правки")
    )
    proposal = send(
        service, 2, Intent(action="edit", kind="profile", title="Новое имя")
    )
    path = next((tmp_path / "profiles").glob("*.md"))
    path.write_text(path.read_text().replace("До правки", "Из Obsidian"))
    stale = click(service, proposal)
    assert "Из Obsidian" in stale.text and stale.token != proposal.token
    click(service, stale, -1)
    assert records(service, "profile")[0].title == "Я"
    assert not service.pending(7)


def test_same_profile_name_different_users(tmp_path):
    service = make_service(tmp_path)
    intent = Intent(action="create", kind="profile", title="Я")
    send(service, 1, intent)
    service.agent.intent = intent
    asyncio.run(service.handle(message(1).model_copy(update={"user": 9, "chat": 9})))
    assert {p.user_id for p in records(service, "profile")} == {7, 9}


def test_recovery_requires_new_confirmation(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest

    service = make_service(tmp_path)
    replace = Path.replace

    def interrupt(self, target):
        if Path(target).name == "INDEX.md":
            raise OSError("interrupted")
        return replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError):
            send(service, 1, Intent(action="create", kind="profile", title="Я"))
    service = make_service(tmp_path)
    ((user, proposal),) = service.recover()
    assert user == 7 and not records(service, "profile")
    click(service, proposal)
    assert len(records(service, "profile")) == 1
    assert service.recover() == []


def test_no_cross_day_flood_from_historical_entry(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    send(
        service,
        2,
        Intent(
            action="create",
            kind="event",
            meals=[Meal(day="2026-12-01", items=[Item(name="чай")])],
        ),
    )
    assert [str(r.day) for r in records(service, "summary")] == ["2026-12-01"]


def test_day_rollover_separate_from_message_time(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    send(
        service,
        2,
        Intent(
            action="create",
            kind="event",
            meals=[Meal(day="today", items=[Item(name="чай")])],
        ),
        minutes=15,
    )
    notifications = service.summaries(NOW + timedelta(minutes=16))
    assert len(notifications) == 1 and "нет записей" in notifications[0][1]
    assert service.summaries(NOW + timedelta(minutes=17)) == []


def test_duplicate_cancel_does_not_close_later_request(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile"))
    send(service, 2, text="/cancel")
    second = send(service, 3, Intent(action="create", kind="plan"))
    send(service, 2, text="/cancel")
    assert service.pending(7).token == second.token


def test_read_only_and_simultaneous_events(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    meal = Intent(
        action="create",
        kind="event",
        meals=[Meal(day="today", items=[Item(name="яблоко")])],
    )
    send(service, 2, meal)
    send(service, 3, meal)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert send(service, 4, text="/today").text.count("яблоко") == 2
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_recovery_keeps_cascade_choice(tmp_path, monkeypatch):
    import pytest

    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    send(
        service,
        2,
        Intent(
            action="create",
            kind="plan",
            title="Меню",
            schedule=[Slot(name="Обед", time="12:30")],
        ),
    )
    click(
        service,
        click(service, click(service, send(service, 3, text="/set_meals_plan"))),
    )
    question = send(service, 4, Intent(action="delete", kind="profile"))
    replace = Path.replace

    def interrupt(self, target):
        if Path(target).name == "INDEX.md":
            raise OSError("interrupted")
        return replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError):
            click(service, question, 1)
    service = make_service(tmp_path)
    ((_, prompt),) = service.recover()
    click(service, prompt)
    assert not records(service, "profile") and not records(service, "plan")


def test_context_omits_unrelated_note_bodies(tmp_path):
    from my_nutrition_wiki.service import context_for

    service = make_service(tmp_path)
    send(
        service,
        1,
        Intent(action="create", kind="note", title="Список", text="Личные сведения"),
    )
    context = context_for(
        service.vault.load().records, message(2, "Создай профиль"), None
    )
    assert "Личные сведения" not in context


def test_profile_buttons_for_read_do_not_write(tmp_path):
    service = make_service(tmp_path)
    for n, name in enumerate(("Я", "Кеша"), 1):
        send(service, n, Intent(action="create", kind="profile", title=name))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    choices = send(service, 3, text="/today")
    assert len(choices.buttons) == 2
    answer = click(service, choices)
    assert choices.buttons[0][0] in answer.text
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_stale_command_button_does_not_change_profile(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Кеша"))
    send(
        service,
        2,
        Intent(
            action="create",
            kind="plan",
            title="Меню",
            schedule=[Slot(name="Обед", time="12:30")],
        ),
    )
    prompt = send(service, 3, text="/set_meals_plan")
    plans = click(service, prompt)
    assert "устарела" in click(service, prompt).text
    confirm = click(service, plans)
    click(service, confirm)
    assert "12:30" in send(service, 4, text="/schedule").text
    cancel = click(service, send(service, 5, text="/cancel_meals_plan"))
    click(service, cancel)
    assert not records(service, "profile")[0].plan


def test_sent_date_and_recording_time_are_independent(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    stored = NOW + timedelta(minutes=30)
    send(
        service,
        2,
        Intent(
            action="create",
            kind="event",
            meals=[Meal(day="today", items=[Item(name="рис")])],
        ),
        processed_at=stored,
    )
    (event,) = records(service, "event")
    assert event.day == NOW.date() and event.recorded_at == stored


def test_repeated_rejected_delete_cannot_be_applied_later(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    send(
        service,
        2,
        Intent(
            action="create",
            kind="plan",
            title="Меню",
            schedule=[Slot(name="Ужин", time="19:00")],
        ),
    )
    click(
        service,
        click(service, click(service, send(service, 3, text="/set_meals_plan"))),
    )
    intent = Intent(action="delete", kind="plan", target="Меню")
    rejection = send(service, 4, intent)
    click(service, click(service, send(service, 5, text="/cancel_meals_plan")))
    assert send(service, 4, intent) == rejection
    assert service.pending(7) is None


def test_general_clarification_does_not_open_a_request(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    reply = send(
        service,
        2,
        Intent(action="clarify", question="Что хотите сделать?"),
        text="Привет!",
    )
    assert reply.text == "Что хотите сделать?"
    assert not reply.buttons
    assert service.pending(7) is None
    send(
        service,
        3,
        Intent(
            action="create",
            kind="event",
            meals=[Meal(day="today", items=[Item(name="Хлопья", quantity="150 г")])],
        ),
    )
    assert len(records(service, "event")) == 1


def test_new_request_works_after_legacy_greeting(tmp_path):
    from my_nutrition_wiki.service import Request, state_path

    service = make_service(tmp_path)
    old = Request(
        initial=message(1, text="Привет!"),
        intent=Intent(action="clarify", question="Что хотите сделать?"),
    )
    old.prepare("clarify", "Что хотите сделать?\nОтветьте на это сообщение.", [])
    service.vault.journal.write(state_path(7), old.model_dump_json())

    reply = send(service, 2, Intent(action="create", kind="profile", title="Я"))
    assert reply.text.startswith("Сохранено.")
    assert service.pending(7) is None


def test_meal_in_empty_vault_explains_how_to_create_a_profile(tmp_path):
    service = make_service(tmp_path)
    reply = send(
        service,
        1,
        Intent(
            action="create",
            kind="event",
            meals=[Meal(day="today", items=[Item(name="Хлопья")])],
        ),
    )
    assert "Создай профиль" in reply.text
    assert service.pending(7) is None
    assert not records(service, "event")


def test_meal_with_partial_macros_is_saved_and_shown_in_diary(tmp_path):
    service = make_service(tmp_path)
    send(service, 1, Intent(action="create", kind="profile", title="Я"))
    intent = Intent.model_validate(
        {
            "action": "create",
            "kind": "event",
            "meals": [
                {
                    "day": "today",
                    "items": [
                        {
                            "name": "Хлопья",
                            "quantity": "150 г",
                            "protein_g": 9.45,
                            "fat_g": 0,
                            "carbs_g": 119.25,
                            "calories": 564,
                        },
                        {"name": "Молоко", "protein_g": 9},
                    ],
                }
            ],
        }
    )
    reply = send(service, 2, intent)
    diary = send(service, 3, text="/today")
    for result in (reply, diary):
        assert "белки 9.45 г" in result.text
        assert "жиры 0 г" in result.text
        assert "углеводы 119.25 г" in result.text
    (meal,) = records(service, "event")
    assert meal.items == intent.meals[0].items
    assert "Углеводы, г" in next((tmp_path / "events").rglob("*.md")).read_text()


def test_help_reads_current_vault_documents_and_uses_replied_text(tmp_path):
    service = make_service(tmp_path)
    general = send(service, 1, text="/help")
    assert "/today" in general.text
    for number, reply_to in [(2, None), (3, 100)]:
        rules = f"Правила для проверки {number}"
        schema = f"Схема для проверки {number}"
        (tmp_path / "RULES.md").write_text(rules)
        (tmp_path / "SCHEMA.md").write_text(schema)
        quote = general.text if reply_to else None
        answer = send(
            service,
            number,
            Intent(action="help", kind="profile"),
            text="Расскажи как создавать профиль",
            reply_to=reply_to,
            reply_text=quote,
        )
        assert answer.text == f"Ответ модели. {rules}. {schema}"
        assert service.agent.answer_context == (rules, schema, quote)
    assert service.pending(7) is None
    assert not records(service, "profile")


def test_help_reply_to_earlier_message_preserves_pending_request(tmp_path):
    service = make_service(tmp_path)
    pending = send(service, 1, Intent(action="create", kind="profile"))
    service.bind(7, pending.token, 100)
    answer = send(
        service,
        2,
        Intent(action="help", kind="profile"),
        text="Как создать профиль?",
        reply_to=99,
    )
    assert answer.text.startswith("Ответ модели.")
    assert service.pending(7).token == pending.token
