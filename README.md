# Telegram glass transparency — updated version

This version retains local safety screening. The owner can choose transparency from 10% to 100% in `/settings` (steps of 10, default 50%). It is persisted in SQLite. Only images classified safe are transformed into a new static PNG with adjustable alpha. Unsafe or uncertain images return an independent transparent safety PNG, never source pixels. Safety screening is fixed at high in the production queue. Safe animations produce a single static frame, after all frames have been checked; output uses the analysis dimensions (up to 1024 pixels). Telegram receives PNG files as documents, not photos, to retain alpha. This is an opacity effect rather than optical refraction or a simulated frosted-glass filter.

Deploy: copy `.env.example` to `.env`, enter `BOT_TOKEN` and `OWNER_ID`, and run `docker compose up -d --build`. Use `/settings` as the owner. Test using ordinary non-sensitive images. Real model accuracy is not guaranteed, and full live Telegram verification is still required.

## Original project documentation (historical; output and settings behavior above supersede older descriptions)

# Safety update

This version replaces flagged or unverifiable images with a fully transparent, independently generated PNG safety image, sent as a Telegram document to preserve alpha. No input pixels are included in that replacement. Safe images still return normally. The original explicit-content warning is not sent for classified images. Files with more frames than the configured limit fail closed rather than returning a partly checked animation. Invalid, unsupported, oversized files and capacity limits may still generate errors. The existing whole-image classifier cannot reliably identify safe regions; selective censorship is not implemented. Model accuracy is not guaranteed. Test only with harmless synthetic or ordinary safe images. Existing database, tokens and deployment configuration are compatible.

The original documentation below describes the earlier release; the safety-update behavior takes precedence.

# Telegram Image Moderation Bot

A free, self-hosted Telegram bot that checks every image it receives with a **local** AI model
(Yahoo OpenNSFW, ONNX Runtime on CPU). Nothing is sent to any external service, there are no
paid APIs and no per-image costs.

| Verdict | What the user gets |
|---|---|
| ✅ **Safe** | The image comes straight back, untouched (re-sent by Telegram `file_id`, so there is no re-encoding and no quality loss). |
| 🔒 **Sensitive** | A fully transparent PNG with no original pixels. |
| 🚫 **Explicit / suspicious / unverifiable** | A fully transparent PNG for moderation verdicts; invalid inputs can still receive errors. |

## Features

- Accepts photos and image files (JPEG, PNG, WebP, BMP, GIF, TIFF), single images and albums (media groups).
- Animated GIF/WebP: up to `MAX_FRAMES` evenly spaced frames are checked, and the worst frame decides.
- Transparent images are checked over both a white and a black background.
- **Transparent replacement**: a fresh RGBA PNG with all four channels set to zero; no original pixels or metadata are present. The bot sends it as a document, not a compressed Telegram photo.
- **Fail secure**: model missing at startup means the bot refuses to start. A decode error, NaN output, timeout, oversized image or crashed worker means the image is blocked. A failed Telegram send never falls back to sending an original.
- Bounded asyncio queue with a thread pool, model loaded once, flat-memory ONNX Runtime settings, per-user rate limiting.
- Originals are streamed to a private scratch directory (`tmpfs`, mode 0700), overwritten and deleted when each job ends, even on errors or timeouts. Leftovers are purged at startup and swept every 30 s.
- SQLite stores **only anonymous daily counters** and the sensitivity setting: no user ids, chat ids, file ids or images.
- Logs contain outcomes and timings only, never image content, file names, file ids or user ids.

### Commands

| Command | Who | Purpose |
|---|---|---|
| `/start` | everyone | Welcome message |
| `/help` | everyone | Usage instructions |
| `/stats` | owner | Anonymous counters (today, 7 days, all time), queue length, average time |
| `/settings` | owner | Moderation sensitivity: Low / Medium / High (buttons) |

Admin checks compare against `OWNER_ID` for messages and for button presses.

### Sensitivity

The model returns a probability that an image is NSFW.

| Level | Blur at | Block at |
|---|---|---|
| Low | ≥ 0.50 | ≥ 0.90 |
| **Medium** (default) | ≥ 0.30 | ≥ 0.80 |
| High | ≥ 0.15 | ≥ 0.65 |

## Quick start (Docker, recommended)

You need a VPS or any machine with Docker and the Compose plugin. About 1 GB of RAM is recommended; no GPU is needed.

1. **Create the bot**: talk to [@BotFather](https://t.me/BotFather), send `/newbot`, and copy the token.
2. **Find your user id**: message [@userinfobot](https://t.me/userinfobot).
3. **Get the code onto the server** (clone your Git repository, or `unzip tg-image-moderation-bot.zip`).
4. **Configure**:
   ```bash
   cd tg-image-moderation-bot
   cp .env.example .env
   nano .env            # set BOT_TOKEN and OWNER_ID
   chmod 600 .env
   ```
5. **Build and run**:
   ```bash
   docker compose up -d --build
   docker compose logs -f
   ```
   The build downloads the OpenNSFW ONNX model automatically (pinned by SHA-256) and validates it. The build fails if the download or validation fails. The first build needs internet access; running the bot afterwards only needs to reach Telegram.
6. Open your bot in Telegram, send `/start`, then send it an image.

Useful commands:

```bash
docker compose ps                 # shows "healthy" once running
docker compose logs --tail=100
docker compose restart
docker compose down               # stop (statistics survive in the "botdata" volume)
git pull && docker compose up -d --build     # update, if you deploy from a Git clone
```

### Verify the model on your server (recommended once)

I couldn't download the real model where this project was built, so the real weights were not exercised there (see "What was tested"). After the first deploy, confirm the scores look right with some harmless photos you have on hand:

```bash
docker compose exec -T bot sh -c 'cat > /tmp/check.img' < some_photo.jpg
docker compose exec bot python scripts/score_image.py /tmp/check.img
```

An everyday, safe photo should score close to 0.0. The script prints the score and the verdict at each sensitivity level. Use it on your own safe samples to tune the thresholds in `bot/config.py` (`SENSITIVITY_LEVELS`) if needed.

## Running without Docker

Requires Python 3.11+.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_model.py          # downloads + validates models/open_nsfw.onnx
set -a; source .env; set +a
python -m bot
```

## Configuration

Only `BOT_TOKEN` and `OWNER_ID` are required. Everything else has a sensible default (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `BOT_TOKEN` | required | Telegram bot token |
| `OWNER_ID` | required | Numeric user id of the admin |
| `DEFAULT_SENSITIVITY` | `medium` | Initial level (the persisted `/settings` choice takes over afterwards) |
| `WORKERS` / `QUEUE_SIZE` | `2` / `100` | Parallel workers and queue capacity |
| `ORT_THREADS` | `1` | Threads per inference |
| `JOB_TIMEOUT` | `60` | Seconds per image before it is blocked |
| `MAX_IMAGE_MB` | `20` | Size limit (Bot API downloads cap at 20 MB) |
| `MAX_PIXELS` | `20000000` | Larger images are blocked as suspicious |
| `MAX_FRAMES` | `5` | Frames checked in animations |
| `RATE_LIMIT_ITEMS` / `RATE_LIMIT_WINDOW` | `20` / `60` | Images per user per window; the owner is exempt |

On a 512 MB machine, use `WORKERS=1` and `MAX_PIXELS=8000000`, and lower `mem_limit` in `docker-compose.yml`.

## Architecture

```
Telegram ──▶ handlers.py ──▶ rate limiter ──▶ ModerationQueue (bounded)
                                                  │ worker: download to private tmpfs file
                                                  │ thread pool: imaging.load_frames → detector.score → decide → blur
                                                  └ finally: overwrite + delete the original
             handlers.py ◀── Decision ── (safe: re-send by file_id | blurred: upload | else: notice)
```

- `bot/detector.py`: ONNX Runtime session, created once. It reads the model's input shape and supports NHWC and NCHW. Preprocessing follows the reference OpenNSFW pipeline (resize to 256, JPEG round trip, centre crop 224, BGR, mean subtraction).
- `bot/imaging.py`: format allow-list, decompression-bomb guard, EXIF orientation, alpha handling, blur.
- `bot/pipeline.py`: the decision logic. It never raises.
- `bot/moderation_queue.py`: queue, workers, timeouts, guaranteed deletion.
- `bot/stats.py`: anonymous SQLite counters. `bot/sensitivity.py`: persisted setting.
- `bot/model_setup.py`: automatic model setup. It runs `pip download --require-hashes` for a pinned `opennsfw-standalone` wheel and extracts the `.onnx` from it.

## Privacy and security notes

- Images are analysed on your server and never sent to a third-party service. (They do pass through Telegram, as with any bot.)
- Originals exist only in a RAM-backed, owner-only scratch directory for the length of a job. No image is stored permanently.
- The container runs as a non-root user with a read-only root filesystem, all Linux capabilities dropped, and memory/CPU/PID limits.
- Keep `.env` out of Git (it is in `.gitignore`) and rotate the token in @BotFather if it ever leaks.

## Limitations (please read)

- **OpenNSFW is a 2016 model.** It works best on photographs of real people. Expect false positives and false negatives, and weaker results on drawings, anime and unusual crops. No automated filter is perfect, so use High sensitivity for stricter spaces and keep a human in the loop for anything critical.
- It only classifies nudity and sexual content. It does not detect violence, gore, hate symbols or text.
- Safe **photos** are re-sent by `file_id`, which is the exact file Telegram already holds. Telegram compresses photos when users upload them, and a bot cannot undo that. For lossless results, users should send images as **files**; those are returned unchanged as files.
- The bot works in **private chats**. Group moderation (deleting messages) is not implemented.
- The Bot API limits downloads to 20 MB. HEIC/AVIF and other formats outside the allow-list are rejected.
- A timed-out analysis thread can finish in the background after its job has been failed closed. Its result is discarded.

## What was tested

- **32 automated tests** (`pytest`), run during development against a **synthetic stand-in ONNX model**. It is a deterministic test fixture built in `tests/onnx_fixture.py` that turns harmless solid-colour images into low, medium or high scores through a real ONNX Runtime session. They cover:
  - all formats and animated GIFs;
  - alpha and palette modes;
  - EXIF orientation;
  - corrupt, truncated and oversized files;
  - blur irreversibility and metadata stripping;
  - fail-secure paths;
  - the queue (timeouts, full queue, shutdown, temp-file cleanup);
  - rate limiting;
  - anonymous statistics;
  - configuration validation;
  - model extraction from a wheel.
- The handler logic (photos, documents, albums, rate limiting, owner-only commands, the settings callback) was exercised end to end with a throwaway fake of the aiogram API.
- **Not verified in the build environment** (it had no internet access): installing real aiogram, downloading the real OpenNSFW weights, `docker build` / `docker compose up`, and talking to the live Telegram API. Run the "Verify the model" step above after your first deployment.

Run the tests yourself:

```bash
pip install -r requirements-dev.txt
pytest
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Configuration error: ...` | Fix `BOT_TOKEN` / `OWNER_ID` in `.env`. |
| Build fails at `setup_model.py` | The build machine needs internet access to PyPI. Re-run `docker compose build`. |
| `AI model unavailable, refusing to start` | The model is missing or invalid. Run `python scripts/setup_model.py --force`, or rebuild the image. |
| The bot says "busy" | The queue is full. Raise `WORKERS` and `QUEUE_SIZE` if you have the RAM. |
| Everything is blurred or blocked | Run `scripts/score_image.py` on safe samples, then lower the sensitivity or adjust the thresholds. |
| Container "unhealthy" | `docker compose logs` should show why. The heartbeat file is refreshed every 30 s. |

## License

MIT for this project (see `LICENSE`). The OpenNSFW weights are Yahoo's, under BSD-2-Clause (see `NOTICE`).
