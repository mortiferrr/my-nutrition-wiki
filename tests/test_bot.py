import asyncio
from datetime import datetime, UTC
from unittest.mock import AsyncMock
from aiogram.types import Message, User, Chat
from my_nutrition_wiki.bot import Gateway, Settings
from my_nutrition_wiki.service import Reply, Service


def test_settings(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret")
    monkeypatch.setenv("TELEGRAM_USER_IDS", "7,9")
    monkeypatch.setenv("AI_API_KEY", "secret")
    monkeypatch.setenv("AI_MODEL", "openai/gpt-4.1-mini")
    monkeypatch.setenv("AI_BASE_URL", "https://openrouter.ai/api/v1")
    settings = Settings.from_env()
    assert settings.allowed == {7, 9} and not settings.notify
    assert settings.base_url.endswith("/api/v1")


def test_access_and_message_delivery():
    service = AsyncMock(spec=Service)
    service.recover.return_value = []
    service.handle.return_value = Reply(text="Ответ")
    bot = AsyncMock()
    bot.id = 42
    gateway = Gateway(bot, service, {7})

    def incoming(uid, chat_type="private"):
        return Message(
            message_id=3,
            date=datetime.now(UTC),
            chat=Chat(id=uid, type=chat_type),
            from_user=User(id=uid, is_bot=False, first_name="Student"),
            text="Привет",
        )

    asyncio.run(gateway.message(incoming(8)))
    asyncio.run(gateway.message(incoming(7, "group")))
    service.handle.assert_not_awaited()
    quoted = incoming(7).model_copy(
        update={
            "message_id": 2,
            "from_user": User(id=42, is_bot=True, first_name="Bot"),
            "text": "Чтобы создать профиль, укажите имя.",
        }
    )
    asyncio.run(
        gateway.message(incoming(7).model_copy(update={"reply_to_message": quoted}))
    )
    service.handle.assert_awaited_once()
    (received,) = service.handle.await_args.args
    assert received.reply_to == 2 and received.reply_text == quoted.text
    bot.send_message.assert_awaited_once()


def test_bot_registers_native_private_chat_menu_on_startup(tmp_path, monkeypatch):
    from aiogram.types import BotCommandScopeAllPrivateChats, MenuButtonCommands
    from my_nutrition_wiki.bot import run

    commands = AsyncMock()
    menu = AsyncMock()
    polling = AsyncMock()
    monkeypatch.setattr("aiogram.Bot.set_my_commands", commands)
    monkeypatch.setattr("aiogram.Bot.set_chat_menu_button", menu)
    monkeypatch.setattr("aiogram.Dispatcher.start_polling", polling)
    settings = Settings(
        "123456789:test",
        {7},
        "test-key",
        "test-model",
        "https://api.openai.com/v1",
        tmp_path,
        False,
    )
    asyncio.run(run(settings))

    _, options = commands.await_args
    assert isinstance(options["scope"], BotCommandScopeAllPrivateChats)
    assert {entry.command for entry in options["commands"]} == {
        "start",
        "help",
        "today",
        "schedule",
        "notes",
        "set_meals_plan",
        "cancel_meals_plan",
        "pending",
        "cancel",
    }
    assert isinstance(menu.await_args.kwargs["menu_button"], MenuButtonCommands)
    polling.assert_awaited_once()
