"""Docker HEALTHCHECK: exit 0 if the bot's heartbeat file is fresh."""
import os
import sys
import tempfile
import time

MAX_AGE = 120.0


def main() -> int:
    default = os.path.join(tempfile.gettempdir(), "modbot-heartbeat")
    path = os.environ.get("HEARTBEAT_PATH") or default
    try:
        age = time.time() - os.stat(path).st_mtime
    except OSError:
        return 1
    return 0 if age < MAX_AGE else 1


if __name__ == "__main__":
    sys.exit(main())
