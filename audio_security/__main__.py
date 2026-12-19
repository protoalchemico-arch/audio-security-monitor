"""Module entrypoint so `python -m audio_security` launches the monitor."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
