"""Screenshot each tab of the Streamlit dashboard (for the report and slides).

Usage (dashboard must already be running):
    .venv\\Scripts\\python.exe -m streamlit run app.py --server.headless true
    .venv\\Scripts\\python.exe scripts\\streamlit_screenshots.py [--url http://localhost:8501]

Uses the installed Microsoft Edge through Playwright (no browser download).
Writes docs/screenshots/streamlit_<tab>.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
TABS = ["Overview", "Hazard map", "Forecasts", "Model results", "SHAP / PDP", "Predict", "Methods"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        page.goto(args.url, wait_until="domcontentloaded")
        page.get_by_role("tab", name="Overview").wait_for(timeout=120_000)
        for tab in TABS:
            page.get_by_role("tab", name=tab).click()
            page.wait_for_timeout(4000 if tab == "Hazard map" else 2500)
            name = tab.lower().replace(" / ", "_").replace(" ", "_")
            path = OUT / f"streamlit_{name}.png"
            page.screenshot(path=str(path), full_page=False)
            print(f"saved {path}")
        browser.close()


if __name__ == "__main__":
    main()
