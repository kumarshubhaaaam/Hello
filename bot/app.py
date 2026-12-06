"""Application wiring and lifecycle."""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from aiogram import Bot, Dispatcher

from .config import Config, ConfigError
from .detector import DetectorError, NSFWDetector
from .handlers import Services, build_router
from .model_setup import ModelSetupError, ensure_model
from .moderation_queue import ModerationQueue
from .pipeline import Decision, Limits
from .ratelimit import RateLimiter
from .sensitivity import SensitivityStore
from .stats import Database
from .tempfiles import TempStore

log = logging.getLogger("modbot")


async def _janitor(cfg: Config, temp: TempStore, limiter: RateLimiter) -> None:
    """Heartbeat + periodic cleanup of stale temp files and idle rate-limit state."""
    while True:
        try:
            temp.cleanup_stale()
            limiter.purge()
            cfg.heartbeat_path.touch()
        except Exception as exc:  # noqa: BLE001
            log.warning("janitor error: %s", type(exc).__name__)
        await asyncio.sleep(30)


async def run() -> int:
    try:
        cfg = Config.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Model first. Without a working detector the bot refuses to start (fail secure).
    try:
        await asyncio.to_thread(ensure_model, Path(cfg.model_path))
        detector = NSFWDetector(cfg.model_path, threads=cfg.ort_threads)
        detector.self_test()
    except (ModelSetupError, DetectorError) as exc:
        log.critical("AI model unavailable, refusing to start: %s", exc)
        return 3

    temp = TempStore(cfg.temp_dir, cfg.temp_ttl)
    temp.prepare()
    db = Database(cfg.db_path)
    sensitivity = SensitivityStore(db, cfg.default_sensitivity)
    await sensitivity.load()

    bot = Bot(token=cfg.bot_token)

    async def download(file_id: str, dest: Path) -> None:
        info = await bot.get_file(file_id)
        if not info.file_path:
            raise RuntimeError("Telegram returned no file path")
        await bot.download_file(info.file_path, destination=dest)

    async def on_result(decision: Decision, ms: int) -> None:
        await db.record(decision.outcome.value, ms)

    queue = ModerationQueue(
        detector=detector,
        sensitivity=sensitivity,
        temp=temp,
        download=download,
        limits=Limits(cfg.max_pixels, cfg.max_frames),
        workers=cfg.workers,
        maxsize=cfg.queue_size,
        timeout=cfg.job_timeout,
        on_result=on_result,
    )
    limiter = RateLimiter(cfg.rate_items, cfg.rate_window, exempt={cfg.owner_id})
    svc = Services(cfg=cfg, queue=queue, sensitivity=sensitivity, db=db, limiter=limiter)

    dp = Dispatcher()
    dp.include_router(build_router(bot, svc))

    janitor: asyncio.Task | None = None
    try:
        me = await bot.get_me()
        log.info("starting as @%s (sensitivity=%s)", me.username, sensitivity.level)
        queue.start()
        janitor = asyncio.create_task(_janitor(cfg, temp, limiter))
        await bot.delete_webhook(drop_pending_updates=False)
        await dp.start_polling(bot, allowed_updates=["message", "callback_query"])
    finally:
        if janitor:
            janitor.cancel()
        for task in list(svc.tasks):
            task.cancel()
        await queue.stop()
        temp.purge()
        db.close()
        await bot.session.close()
        log.info("stopped")
    return 0


def main() -> None:
    try:
        code = asyncio.run(run())
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)
