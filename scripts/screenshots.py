"""Screenshot the live site at the three review widths (Phase 6 check).

Usage:
    .venv\\Scripts\\python.exe scripts\\screenshots.py

Requires the app to be running on http://127.0.0.1:8000.
Writes docs/screenshots/*.png - never touches the project's result PNGs.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"

WIDTHS = [
    ("desktop", 1440, 900),
    ("tablet", 768, 1024),
    ("mobile", 390, 844),
]

PAGES = [
    ("home", "/"),
    ("methodology", "/methodology"),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for label, width, height in WIDTHS:
            context = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=1,
                reduced_motion="reduce",
            )
            page = context.new_page()
            for page_name, path in PAGES:
                page.goto(f"{BASE}{path}", wait_until="networkidle", timeout=45000)
                page.wait_for_timeout(1200)  # let dashboard data settle
                target = OUT / f"{page_name}_{label}.png"
                page.screenshot(path=str(target), full_page=True)
                written.append(target)
                print(f"captured {target.relative_to(ROOT)} ({width}x{height})")
            context.close()
        browser.close()

    print(f"\n{len(written)} screenshots written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
