import asyncio
import os
import time

import pytest

from bot.config import Config, ConfigError
from bot.detector import NSFWDetector
from bot.model_setup import ModelSetupError, extract_model_from_wheel
from bot.moderation_queue import ModerationQueue, QueueFull
from bot.pipeline import Decision, Limits, Outcome
from bot.ratelimit import RateLimiter
from bot.sensitivity import SensitivityStore
from bot.stats import Database
from bot.tempfiles import TempStore, secure_delete
from conftest import BLOCK_RGB, BLUR_RGB, SAFE_RGB, make_png

GOOD_ENV = {"BOT_TOKEN": "123456789:AAExampleExampleExampleExample_abc", "OWNER_ID": "42"}


# ---- config ------------------------------------------------------------------
def test_config_defaults_and_validation():
    cfg = Config.from_env(GOOD_ENV)
    assert cfg.owner_id == 42 and cfg.default_sensitivity == "medium" and cfg.workers == 2
    for bad in (
        {**GOOD_ENV, "BOT_TOKEN": ""},
        {**GOOD_ENV, "BOT_TOKEN": "nope"},
        {**GOOD_ENV, "OWNER_ID": ""},
        {**GOOD_ENV, "OWNER_ID": "abc"},
        {**GOOD_ENV, "OWNER_ID": "-5"},
        {**GOOD_ENV, "DEFAULT_SENSITIVITY": "extreme"},
        {**GOOD_ENV, "WORKERS": "0"},
        {**GOOD_ENV, "WORKERS": "x"},
    ):
        with pytest.raises(ConfigError):
            Config.from_env(bad)


def test_config_error_never_echoes_token():
    try:
        Config.from_env({**GOOD_ENV, "BOT_TOKEN": "supersecret-not-a-token"})
    except ConfigError as exc:
        assert "supersecret" not in str(exc)


# ---- rate limiter ------------------------------------------------------------
def test_rate_limiter_window_and_purge():
    now = [0.0]
    rl = RateLimiter(3, 10.0, exempt={99}, clock=lambda: now[0])
    assert rl.check(1, 2) == (True, 0.0)
    ok, _ = rl.check(1, 1)
    assert ok
    ok, retry = rl.check(1, 1)
    assert not ok and 9.0 <= retry <= 10.0
    assert rl.check(2, 1)[0]                      # other users unaffected
    assert not rl.check(1, 4)[0]                  # bigger than the whole allowance
    assert all(rl.check(99, 100)[0] for _ in range(3))  # exempt owner
    now[0] = 10.5
    assert rl.check(1, 3)[0]                      # window slid
    now[0] = 100.0
    rl.purge()
    assert not rl._events


def test_rate_limiter_notice_cooldown():
    now = [0.0]
    rl = RateLimiter(1, 10.0, clock=lambda: now[0], notice_cooldown=5.0)
    assert rl.should_notify(1)
    assert not rl.should_notify(1)
    now[0] = 6.0
    assert rl.should_notify(1)


# ---- temp files --------------------------------------------------------------
def test_secure_delete_and_cleanup(tmp_path):
    store = TempStore(tmp_path / "scratch", ttl=60)
    store.prepare()
    assert oct(os.stat(store.root).st_mode & 0o777) == "0o700"
    f = store.new_path()
    f.write_bytes(b"secret" * 1000)
    secure_delete(f)
    assert not f.exists()
    secure_delete(f)  # idempotent
    old, new = store.new_path(), store.new_path()
    old.write_bytes(b"x")
    new.write_bytes(b"y")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    assert store.cleanup_stale() == 1
    assert not old.exists() and new.exists()
    store.prepare()  # startup purge removes leftovers
    assert not any(store.root.iterdir())


# ---- stats / settings --------------------------------------------------------
def test_stats_are_anonymous_and_settings_persist(tmp_path):
    async def go():
        db = Database(tmp_path / "s.db")
        await db.record("safe", 100)
        await db.record("safe", 300)
        await db.record("blurred", 50)
        s = await db.summary()
        assert s["today"] == {"safe": 2, "blurred": 1}
        assert s["all_avg_ms"] == pytest.approx(150.0)
        sens = SensitivityStore(db, "medium")
        await sens.load()
        assert sens.level == "medium"
        await sens.set("high")
        db.close()
        db2 = Database(tmp_path / "s.db")
        sens2 = SensitivityStore(db2, "medium")
        await sens2.load()
        assert sens2.level == "high"
        with pytest.raises(ValueError):
            await sens2.set("nope")
        cols = [r[1] for r in db2._conn.execute("PRAGMA table_info(daily_stats)")]
        assert cols == ["day", "outcome", "count", "total_ms"]  # no user/file identifiers
        db2.close()

    asyncio.run(go())


# ---- queue -------------------------------------------------------------------
def _queue(tmp_path, detector, files, *, workers=2, maxsize=10, timeout=5.0, delay=0.0, results=None):
    db = Database(tmp_path / "q.db")
    sens = SensitivityStore(db, "medium")
    temp = TempStore(tmp_path / "tmp", ttl=60)
    temp.prepare()

    async def download(file_id, dest):
        if delay:
            await asyncio.sleep(delay)
        if file_id == "FAIL":
            raise RuntimeError("network down")
        dest.write_bytes(files[file_id])

    async def hook(decision, ms):
        if results is not None:
            results.append(decision.outcome)

    q = ModerationQueue(
        detector=detector, sensitivity=sens, temp=temp, download=download,
        limits=Limits(4_000_000, 5), workers=workers, maxsize=maxsize,
        timeout=timeout, on_result=hook,
    )
    return q, temp, db


def test_queue_end_to_end_and_cleanup(tmp_path, detector):
    files = {
        "safe": make_png(SAFE_RGB), "blur": make_png(BLUR_RGB),
        "block": make_png(BLOCK_RGB), "junk": b"junk" * 100,
    }
    seen: list = []

    async def go():
        q, temp, db = _queue(tmp_path, detector, files, results=seen)
        q.start()
        futs = [q.submit(k) for k in ("safe", "blur", "block", "junk", "FAIL")]
        out = await asyncio.gather(*futs)
        assert [d.outcome for d in out] == [
            Outcome.SAFE, Outcome.BLURRED, Outcome.BLOCKED, Outcome.UNSUPPORTED, Outcome.ERROR,
        ]
        assert out[1].blurred and out[0].blurred is None
        assert not any(temp.root.iterdir())  # every original deleted
        await q.stop()
        db.close()

    asyncio.run(go())
    assert len(seen) == 5


def test_queue_timeout_fails_closed_and_cleans_up(tmp_path, detector):
    async def go():
        q, temp, db = _queue(tmp_path, detector, {"safe": make_png(SAFE_RGB)}, timeout=0.2, delay=1.0)
        q.start()
        d = await q.submit("safe")
        assert d.outcome == Outcome.ERROR
        assert not any(temp.root.iterdir())
        await q.stop()
        db.close()

    # constructor enforces nothing about the timeout floor; Config does
    asyncio.run(go())


def test_queue_full_and_stop_fails_pending_closed(tmp_path, detector):
    async def go():
        q, temp, db = _queue(tmp_path, detector, {"safe": make_png(SAFE_RGB)}, workers=1, maxsize=2, delay=0.3)
        q.start()
        a, b = q.submit("safe"), q.submit("safe")
        with pytest.raises(QueueFull):
            q.submit("safe")
        await q.stop()
        for fut in (a, b):
            assert (await fut).outcome == Outcome.ERROR or fut.result().outcome == Outcome.SAFE
        db.close()

    asyncio.run(go())


def test_queue_many_jobs_no_leftovers(tmp_path, detector):
    async def go():
        q, temp, db = _queue(tmp_path, detector, {"s": make_png(SAFE_RGB, (800, 600))}, workers=3, maxsize=200)
        q.start()
        outs = await asyncio.gather(*[q.submit("s") for _ in range(60)])
        assert all(d.outcome == Outcome.SAFE for d in outs)
        assert q.qsize == 0 and not any(temp.root.iterdir())
        await q.stop()
        db.close()

    asyncio.run(go())


# ---- model setup (offline part) ----------------------------------------------
def test_extract_model_from_wheel(tmp_path, model_path):
    import zipfile

    wheel = tmp_path / "pkg-1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("pkg/__init__.py", "")
        zf.writestr("pkg/tiny.onnx", b"x")
        zf.write(model_path, "pkg/models/open_nsfw.onnx")
    dest = tmp_path / "out" / "open_nsfw.onnx"
    extract_model_from_wheel(wheel, dest)
    assert NSFWDetector(dest).self_test() is not None
    assert not (tmp_path / "out" / "open_nsfw.onnx.part").exists()


def test_extract_rejects_bad_packages(tmp_path):
    import zipfile

    empty = tmp_path / "e.whl"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("a.py", "")
    with pytest.raises(ModelSetupError):
        extract_model_from_wheel(empty, tmp_path / "m.onnx")
    bad = tmp_path / "b.whl"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("m.onnx", b"not a model")
    with pytest.raises(ModelSetupError):
        extract_model_from_wheel(bad, tmp_path / "m2.onnx")
    assert not (tmp_path / "m2.onnx").exists()
