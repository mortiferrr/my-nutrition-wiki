import asyncio
import logging
import os
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    BotCommand,
    BotCommandScopeAllPrivateChats,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonCommands,
    Message,
)

from .agent import Agent
from .journal import ConflictError
from .service import COMMANDS, Incoming, Reply, Service
from .vault import Vault

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    token: str
    allowed: set[int]
    key: str
    model: str
    base_url: str
    vault: Path
    notify: bool

    @classmethod
    def from_env(cls) -> "Settings":
        try:
            allowed = {
                int(value) for value in os.environ["TELEGRAM_USER_IDS"].split(",")
            }
            if any(uid <= 0 for uid in allowed):
                raise ValueError
            return cls(
                os.environ["TELEGRAM_BOT_TOKEN"],
                allowed,
                os.environ["AI_API_KEY"],
                os.environ["AI_MODEL"],
                os.getenv("AI_BASE_URL", "https://api.openai.com/v1"),
                Path(os.getenv("VAULT_PATH", "vaults/demo_vault")),
                os.getenv("SEND_SUMMARIES", "false").lower() in {"1", "true", "yes"},
            )
        except KeyError as error:
            raise SystemExit(f"Укажите переменную окружения {error.args[0]}") from error
        except ValueError as error:
            raise SystemExit(
                "TELEGRAM_USER_IDS должен содержать числовые ID через запятую."
            ) from error


class Gateway:
    def __init__(self, bot: Bot, service: Service, allowed: set[int]) -> None:
        self.bot = bot
        self.service = service
        self.allowed = allowed
        self.lock = asyncio.Lock()

    async def message(self, message: Message) -> None:
        user = message.from_user
        if not user or user.id not in self.allowed or message.chat.type != "private":
            return
        if not message.text or message.chat.id != user.id:
            return
        replied = message.reply_to_message
        incoming = Incoming(
            user=user.id,
            chat=message.chat.id,
            name=user.full_name,
            message=message.message_id,
            text=message.text,
            sent=message.date,
            processed_at=datetime.now(UTC),
            reply_to=replied.message_id if replied else None,
            reply_text=replied.text
            if replied and replied.from_user and replied.from_user.id == self.bot.id
            else None,
        )
        await self.dispatch(incoming)

    async def callback(self, query: CallbackQuery) -> None:
        user = query.from_user
        message = query.message
        if (
            user.id not in self.allowed
            or not isinstance(message, Message)
            or message.chat.type != "private"
            or message.chat.id != user.id
            or not query.data
        ):
            return
        await query.answer()
        await self.dispatch(
            Incoming(
                user=user.id,
                chat=message.chat.id,
                name=user.full_name,
                message=message.message_id,
                callback=query.data,
                sent=datetime.now(UTC),
            )
        )

    async def send(self, chat: int, reply: Reply) -> None:
        if chat not in self.allowed:
            return
        keyboard = (
            InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text=title[:64], callback_data=data)]
                    for title, data in reply.buttons
                ]
            )
            if reply.buttons
            else None
        )
        text = reply.text
        while len(text) > 3500:
            await self.bot.send_message(chat, text[:3500])
            text = text[3500:]
        message = await self.bot.send_message(chat, text, reply_markup=keyboard)
        if reply.token:
            self.service.bind(chat, reply.token, message.message_id)

    async def restore(self) -> None:
        for chat, reply in self.service.recover():
            await self.send(chat, reply)

    async def dispatch(self, incoming: Incoming) -> None:
        async with self.lock:
            try:
                await self.restore()
                result = await self.service.handle(incoming)
            except ConflictError:
                result = Reply(
                    text="Конфликт версий в Obsidian. Проверьте изменённые файлы."
                )
            except (OSError, ValueError, RuntimeError) as error:
                logger.error("Ошибка обработки запроса (%s)", type(error).__name__)
                result = Reply(
                    text="Не удалось завершить запрос. Проверьте /pending или повторите сообщение."
                )
            await self.send(incoming.chat, result)

    async def daily(self, notify: bool) -> None:
        while True:
            try:
                async with self.lock:
                    await self.restore()
                    summaries = await asyncio.to_thread(
                        self.service.summaries, datetime.now(UTC)
                    )
                    if notify:
                        for user, text in summaries:
                            with suppress(TelegramAPIError):
                                await self.send(user, Reply(text=text))
            except (OSError, RuntimeError, ValueError, TelegramAPIError) as error:
                logger.error("Ошибка фоновой обработки (%s)", type(error).__name__)
            await asyncio.sleep(30)


async def register_command_menu(bot: Bot) -> None:
    await bot.set_my_commands(
        commands=[
            BotCommand(command=command, description=description)
            for command, description in COMMANDS.items()
        ],
        scope=BotCommandScopeAllPrivateChats(),
    )
    await bot.set_chat_menu_button(menu_button=MenuButtonCommands())


async def run(settings: Settings) -> None:
    service = Service(
        Vault(settings.vault), Agent(settings.base_url, settings.key, settings.model)
    )
    async with Bot(settings.token) as bot:
        await register_command_menu(bot)
        gateway = Gateway(bot, service, settings.allowed)
        dispatcher = Dispatcher()
        dispatcher.message.register(gateway.message)
        dispatcher.callback_query.register(gateway.callback)
        daily = asyncio.create_task(gateway.daily(settings.notify))
        try:
            # В аннотации Aiogram значение UNSET имеет неизвестный тип.
            await dispatcher.start_polling(  # pyright: ignore[reportUnknownMemberType]
                bot, close_bot_session=False, handle_as_tasks=False
            )
        finally:
            daily.cancel()
            with suppress(asyncio.CancelledError):
                await daily
