"""Telegram handlers (aiogram 3)."""
from __future__ import annotations

import asyncio
import logging
import math
import os
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Union

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaDocument,
    InputMediaPhoto,
    Message,
)

from .config import SENSITIVITY_LEVELS, Config
from .imaging import censored_placeholder
from .moderation_queue import ModerationQueue, QueueFull
from .pipeline import Decision, Outcome
from .ratelimit import RateLimiter
from .sensitivity import SensitivityStore
from .stats import Database

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
MAX_ALBUM = 10

START_TEXT = (
    "👋 Hi! I'm an image moderation bot.\n\n"
    "Send me images as photos or as files. I check each one locally on this server:\n"
    "✅ safe images come straight back, untouched\n"
    "🔒 sensitive images are replaced with a transparent PNG safety image\n"
    "🔒 explicit or unverifiable images are replaced with a transparent PNG safety image\n\n"
    "Albums work too. Use /help for details."
)

HELP_TEXT = (
    "How to use me\n\n"
    "• Send one or more images (photo or file). You can send albums of up to 10.\n"
    "• Supported file types: JPEG, PNG, WebP, BMP, GIF, TIFF. Max size 20 MB.\n"
    "• Safe images are returned with no quality loss.\n"
    "• Sensitive images are replaced with a fully transparent PNG safety image.\n"
    "• Explicit or unverifiable images are replaced; originals are never returned.\n"
    "• Images are analysed in memory and temporary copies are deleted right after processing.\n\n"
    "Commands\n"
    "/start - welcome message\n"
    "/help - this message\n"
    "/stats - statistics (owner only)\n"
    "/settings - moderation sensitivity (owner only)"
)

NOTICES = {
    Outcome.BLOCKED: "Image replaced for safety.",
    Outcome.SUSPICIOUS: "🚫 Blocked: this file looked unsafe to process.",
    Outcome.ERROR: "⚠️ I couldn't verify this image safely, so it was blocked. Please try again later.",
    Outcome.UNSUPPORTED: "❌ Unsupported file. Send a JPEG, PNG, WebP, BMP, GIF or TIFF image.",
    Outcome.CORRUPT: "❌ This file looks damaged and could not be read.",
    "too_large": "❌ This file is too large (limit: 20 MB).",
    "busy": "⏳ I'm busy right now. Please send this image again in a moment.",
}


@dataclass
class Services:
    cfg: Config
    queue: ModerationQueue
    sensitivity: SensitivityStore
    db: Database
    limiter: RateLimiter
    tasks: set = field(default_factory=set)


@dataclass
class _Entry:
    index: int
    kind: str | None = None          # "photo" | "document"
    file_id: str | None = None
    problem: Union[Outcome, str, None] = None
    future: "asyncio.Future[Decision] | None" = None


@dataclass
class _Out:
    kind: str
    media: Union[str, BufferedInputFile]
    caption: str | None = None


def _describe(msg: Message, entry: _Entry, max_bytes: int) -> None:
    if msg.photo:
        photo = msg.photo[-1]
        entry.kind, entry.file_id, size = "photo", photo.file_id, photo.file_size
    elif msg.document:
        doc = msg.document
        ext = os.path.splitext(doc.file_name or "")[1].lower()
        mime = (doc.mime_type or "").lower()
        if not (mime.startswith("image/") or ext in IMAGE_EXTS):
            entry.problem = Outcome.UNSUPPORTED
            return
        entry.kind, entry.file_id, size = "document", doc.file_id, doc.file_size
    else:
        entry.problem = Outcome.UNSUPPORTED
        return
    if size and size > max_bytes:
        entry.kind = entry.file_id = None
        entry.problem = "too_large"


async def _with_retry(call):
    try:
        return await call()
    except TelegramRetryAfter as exc:
        await asyncio.sleep(min(float(exc.retry_after), 30.0))
        return await call()


async def _send_outputs(bot: Bot, chat_id: int, outs: list[_Out]) -> None:
    i = 0
    while i < len(outs):
        kind, j = outs[i].kind, i
        while j < len(outs) and outs[j].kind == kind and j - i < MAX_ALBUM:
            j += 1
        chunk = outs[i:j]
        i = j
        if len(chunk) == 1:
            o = chunk[0]
            if kind == "photo":
                await _with_retry(lambda o=o: bot.send_photo(chat_id, o.media, caption=o.caption))
            else:
                await _with_retry(lambda o=o: bot.send_document(chat_id, o.media, caption=o.caption))
        else:
            cls = InputMediaPhoto if kind == "photo" else InputMediaDocument
            media = [cls(media=o.media, caption=o.caption) for o in chunk]
            await _with_retry(lambda media=media: bot.send_media_group(chat_id, media))


def build_router(bot: Bot, svc: Services) -> Router:
    router = Router(name="moderation")
    router.message.filter(F.chat.type == "private")
    cfg = svc.cfg
    albums: dict[tuple[int, str], list[Message]] = {}

    def is_owner(user_id: int | None) -> bool:
        return user_id == cfg.owner_id

    # ---- commands ---------------------------------------------------------------
    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(START_TEXT)

    @router.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        await message.answer(HELP_TEXT)

    @router.message(Command("stats"))
    async def cmd_stats(message: Message) -> None:
        if not message.from_user or not is_owner(message.from_user.id):
            await message.answer("This command is restricted to the bot owner.")
            return
        data = await svc.db.summary()
        blur_at, block_at = SENSITIVITY_LEVELS[svc.sensitivity.level]

        def fmt(counts: dict[str, int]) -> str:
            total = sum(counts.values())
            if not total:
                return "no activity"
            order = ["safe", "blurred", "blocked", "suspicious", "error",
                     "unsupported", "corrupt", "rejected"]
            parts = [f"{k} {counts[k]}" for k in order if counts.get(k)]
            return f"{total} total ({', '.join(parts)})"

        await message.answer(
            "📊 Moderation statistics (anonymous, UTC)\n\n"
            f"Sensitivity: {svc.sensitivity.level} (blur ≥ {blur_at:.2f}, block ≥ {block_at:.2f})\n"
            f"Queue: {svc.queue.qsize}/{svc.queue.maxsize} waiting\n\n"
            f"Today: {fmt(data['today'])}\n"
            f"Last 7 days: {fmt(data['week'])}\n"
            f"All time: {fmt(data['all'])}\n"
            f"Average processing time: {data['all_avg_ms']:.0f} ms"
        )

    def settings_view() -> tuple[str, InlineKeyboardMarkup]:
        current = svc.sensitivity.level
        blur_at, block_at = SENSITIVITY_LEVELS[current]
        text = (
            "⚙️ Moderation sensitivity\n\n"
            f"Current: {current} (blur ≥ {blur_at:.2f}, block ≥ {block_at:.2f})\n\n"
            "Higher sensitivity blurs and blocks more, with more false alarms.\n"
            "Lower sensitivity lets more through."
        )
        buttons = [
            InlineKeyboardButton(
                text=("✅ " if lvl == current else "") + lvl.capitalize(),
                callback_data=f"sens:{lvl}",
            )
            for lvl in SENSITIVITY_LEVELS
        ]
        return text, InlineKeyboardMarkup(inline_keyboard=[buttons])

    @router.message(Command("settings"))
    async def cmd_settings(message: Message) -> None:
        if not message.from_user or not is_owner(message.from_user.id):
            await message.answer("This command is restricted to the bot owner.")
            return
        text, kb = settings_view()
        await message.answer(text, reply_markup=kb)

    @router.callback_query(F.data.startswith("sens:"))
    async def cb_sensitivity(cb: CallbackQuery) -> None:
        if not is_owner(cb.from_user.id):
            await cb.answer("Owner only.", show_alert=True)
            return
        level = (cb.data or "").split(":", 1)[1]
        if level not in SENSITIVITY_LEVELS:
            await cb.answer("Unknown level.", show_alert=True)
            return
        await svc.sensitivity.set(level)
        await cb.answer(f"Sensitivity set to {level}.")
        if cb.message is not None:
            text, kb = settings_view()
            with suppress(TelegramBadRequest):  # "message is not modified"
                await cb.message.edit_text(text, reply_markup=kb)

    # ---- media ------------------------------------------------------------------
    async def run_batch(messages: list[Message]) -> None:
        first = messages[0]
        if first.from_user is None:
            return
        user_id, chat_id = first.from_user.id, first.chat.id
        multi = len(messages) > 1

        entries: list[_Entry] = []
        for n, msg in enumerate(messages, 1):
            entry = _Entry(index=n)
            _describe(msg, entry, cfg.max_image_bytes)
            entries.append(entry)
        accepted = [e for e in entries if e.file_id]

        if accepted:
            allowed, retry = svc.limiter.check(user_id, len(accepted))
            if not allowed:
                if svc.limiter.should_notify(user_id):
                    await bot.send_message(
                        chat_id,
                        f"⏳ Too many images. Please try again in {math.ceil(retry)} s.",
                    )
                return
            with suppress(TelegramAPIError):
                await bot.send_chat_action(chat_id, "upload_photo")

        for e in accepted:
            try:
                e.future = svc.queue.submit(e.file_id)  # type: ignore[arg-type]
            except QueueFull:
                e.problem = "busy"

        waiting = [e for e in accepted if e.future is not None]
        results = await asyncio.gather(*(e.future for e in waiting), return_exceptions=True)
        decisions: dict[int, Decision] = {}
        for e, res in zip(waiting, results):
            decisions[e.index] = res if isinstance(res, Decision) else Decision(Outcome.ERROR)

        outs: list[_Out] = []
        notes: list[str] = []
        for e in entries:
            tag = f"#{e.index} " if multi else ""
            decision = decisions.get(e.index)
            if decision is None:
                problem = e.problem or Outcome.ERROR
                await svc.db.record(
                    Outcome.UNSUPPORTED.value
                    if problem == Outcome.UNSUPPORTED
                    else Outcome.REJECTED.value
                )
                notes.append(tag + NOTICES[problem])
            elif decision.outcome == Outcome.SAFE:
                outs.append(_Out(e.kind or "photo", e.file_id))  # type: ignore[arg-type]
            elif decision.outcome in (Outcome.BLOCKED, Outcome.SUSPICIOUS, Outcome.ERROR):
                outs.append(_Out("document", BufferedInputFile(censored_placeholder(), filename="censored.png")))
            elif decision.outcome == Outcome.BLURRED and decision.blurred:
                outs.append(
                    _Out(
                        "document",
                        BufferedInputFile(decision.blurred, filename="censored.png"),
                        None,
                    )
                )
            else:
                notes.append(tag + NOTICES.get(decision.outcome, NOTICES[Outcome.ERROR]))
            # Per-image processing stats are recorded by the queue's result hook.

        try:
            if outs:
                await _send_outputs(bot, chat_id, outs)
            if notes:
                await bot.send_message(chat_id, "\n".join(notes))
        except TelegramAPIError as exc:
            log.warning("could not deliver results: %s", type(exc).__name__)

    async def flush_album(key: tuple[int, str]) -> None:
        await asyncio.sleep(cfg.album_wait)
        msgs = albums.pop(key, [])
        if msgs:
            msgs.sort(key=lambda m: m.message_id)
            await safe_batch(msgs)

    async def safe_batch(messages: list[Message]) -> None:
        try:
            await run_batch(messages)
        except Exception as exc:  # noqa: BLE001 - nothing unverified is ever sent
            log.error("batch failed: %s", type(exc).__name__)
            with suppress(TelegramAPIError):
                await bot.send_message(
                    messages[0].chat.id,
                    "⚠️ Something went wrong, so nothing was returned. Please try again.",
                )

    @router.message(F.photo | F.document)
    async def on_media(message: Message) -> None:
        gid = message.media_group_id
        if gid is None:
            await safe_batch([message])
            return
        key = (message.chat.id, gid)
        bucket = albums.get(key)
        if bucket is not None:
            if len(bucket) < MAX_ALBUM:
                bucket.append(message)
            return
        albums[key] = [message]
        task = asyncio.create_task(flush_album(key))
        svc.tasks.add(task)
        task.add_done_callback(svc.tasks.discard)

    @router.message()
    async def on_other(message: Message) -> None:
        await message.answer("Please send an image (as a photo or a file). Use /help for details.")

    return router
