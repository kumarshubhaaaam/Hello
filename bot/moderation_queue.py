"""Bounded async queue: download -> moderate (thread pool) -> always delete the original."""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

from .detector import NSFWDetector
from .pipeline import Decision, Limits, Outcome, Thresholds, moderate_file
from .sensitivity import SensitivityStore
from .tempfiles import TempStore, secure_delete

log = logging.getLogger(__name__)

Downloader = Callable[[str, Path], Awaitable[None]]


class QueueFull(Exception):
    """The moderation queue has no free slot."""


@dataclass
class _Job:
    file_id: str
    future: "asyncio.Future[Decision]"


class ModerationQueue:
    def __init__(
        self,
        *,
        detector: NSFWDetector,
        sensitivity: SensitivityStore,
        temp: TempStore,
        download: Downloader,
        limits: Limits,
        workers: int,
        maxsize: int,
        timeout: float,
        on_result: Callable[[Decision, int], Awaitable[None]] | None = None,
    ) -> None:
        self._detector = detector
        self._sens = sensitivity
        self._temp = temp
        self._download = download
        self._limits = limits
        self._workers_n = workers
        self._timeout = timeout
        self._on_result = on_result
        self._queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=maxsize)
        self._executor: ThreadPoolExecutor | None = None
        self._tasks: list[asyncio.Task] = []
        self.maxsize = maxsize

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=self._workers_n, thread_name_prefix="moderation"
        )
        self._tasks = [
            asyncio.create_task(self._worker(), name=f"moderation-worker-{i}")
            for i in range(self._workers_n)
        ]

    def submit(self, file_id: str) -> "asyncio.Future[Decision]":
        future: asyncio.Future[Decision] = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Job(file_id, future))
        except asyncio.QueueFull:
            raise QueueFull from None
        return future

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        while not self._queue.empty():  # fail pending jobs closed
            job = self._queue.get_nowait()
            if not job.future.done():
                job.future.set_result(Decision(Outcome.ERROR))
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    async def _worker(self) -> None:
        while True:
            job = await self._queue.get()
            started = time.monotonic()
            try:
                if job.future.cancelled():
                    continue
                decision = await self._process(job)
            except asyncio.CancelledError:
                if not job.future.done():
                    job.future.set_result(Decision(Outcome.ERROR))
                raise
            except Exception as exc:  # noqa: BLE001 - fail secure
                log.warning("worker error: %s", type(exc).__name__)
                decision = Decision(Outcome.ERROR)
            finally:
                self._queue.task_done()
            elapsed_ms = int((time.monotonic() - started) * 1000)
            log.info("processed outcome=%s ms=%d", decision.outcome.value, elapsed_ms)
            if self._on_result is not None:
                try:
                    await self._on_result(decision, elapsed_ms)
                except Exception as exc:  # noqa: BLE001
                    log.warning("result hook failed: %s", type(exc).__name__)
            if not job.future.done():
                job.future.set_result(decision)

    async def _process(self, job: _Job) -> Decision:
        loop = asyncio.get_running_loop()
        path = self._temp.new_path()
        try:
            await asyncio.wait_for(self._download(job.file_id, path), self._timeout)
            assert self._executor is not None
            return await asyncio.wait_for(
                loop.run_in_executor(
                    self._executor,
                    moderate_file,
                    path,
                    self._detector,
                    Thresholds(0.15, 0.65),
                    self._limits,
                    self._sens.transparency,
                ),
                self._timeout,
            )
        except asyncio.TimeoutError:
            log.warning("job timed out")
            return Decision(Outcome.ERROR)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - download failures etc.
            log.warning("job failed: %s", type(exc).__name__)
            return Decision(Outcome.ERROR)
        finally:
            secure_delete(path)  # the original never outlives its job
