"""Allow `python -m jimmy_desktop` invocation."""

from jimmy_desktop.main import main

if __name__ == "__main__":
    raise SystemExit(main())
