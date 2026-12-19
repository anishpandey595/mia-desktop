"""CLI wrapper to generate the Yuki anime portrait icon and install Desktop & Start Menu shortcuts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jimmy_desktop.system.app_installer import (
    build_anime_app_icon,
    install_windows_shortcuts,
    uninstall_windows_shortcuts,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install Jimmy Desktop anime icon & Windows shortcuts")
    parser.add_argument("--uninstall", action="store_true", help="Remove Desktop and Start Menu shortcuts")
    parser.add_argument("--icon-only", action="store_true", help="Only regenerate assets/jimmy_desktop.ico + .png")
    args = parser.parse_args(argv)

    if args.uninstall:
        removed = uninstall_windows_shortcuts()
        print(f"UNINSTALL_OK | desktop={removed['desktop']} | start_menu={removed['start_menu']}")
        return 0

    ico_path, png_path = build_anime_app_icon(project_root=PROJECT_ROOT)
    print(f"ICON_ICO: {ico_path}")
    print(f"ICON_PNG: {png_path}")
    if args.icon_only:
        return 0

    res = install_windows_shortcuts(project_root=PROJECT_ROOT, icon_path=ico_path)
    print(f"DESKTOP_LNK: {res['desktop']}")
    print(f"START_MENU_LNK: {res['start_menu']}")
    print(f"TARGET_EXE: {res['target']}")
    print(f"LAUNCHER: {res['launcher']}")
    print("TIP: Right-click 'Jimmy Desktop' on Desktop or Start Menu -> Pin to taskbar")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
