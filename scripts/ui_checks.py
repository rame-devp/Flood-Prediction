"""End-to-end UI checks (Phase 6): predict flow, alerts, focus, counts.

Usage:  python scripts/ui_checks.py
Requires the app on http://127.0.0.1:8000 and playwright installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page_errors: list[str] = []
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        # ---- 1. no duplicated chrome on sub-pages -------------------
        for path in ("/", "/methodology"):
            page.goto(BASE + path, wait_until="networkidle")
            page.wait_for_timeout(800)
            headers = page.locator("nav[aria-label='Main navigation']").count()
            notices = page.locator("[role=note][aria-label='Research prototype notice']").count()
            print(f"{path}: navbar={headers} noticebar={notices}")
            if headers != 1:
                failures.append(f"{path} has {headers} navbars (expected 1)")
            if notices != 1:
                failures.append(f"{path} has {notices} notice bars (expected 1)")

        # ---- 2. predict flow (now lives on the home page) ------------
        page.goto(BASE + "/", wait_until="networkidle")
        page.wait_for_timeout(2000)
        page.get_by_role(
            "button", name="Flooded example (real row)", exact=True
        ).click()
        page.wait_for_timeout(2000)  # auto-predict debounce + scoring

        has_prob = page.locator("text=Flood probability").count()
        has_sev = page.locator("text=Severity class").count()
        print(f"predict result: probability={has_prob} severity={has_sev}")
        if has_prob != 1 or has_sev != 1:
            failures.append("predict result panel did not render")

        value = ""
        if has_prob:
            value = page.locator("text=Flood probability").locator(
                "xpath=.."
            ).inner_text()
        print(f"result block text: {value[:120]!r}")
        page.screenshot(path=str(OUT / "predict_result_desktop.png"), full_page=True)

        # ---- 3. single dropdown: location drives the scenario ---------
        import json
        import time
        import urllib.request

        page.goto(BASE + "/", wait_until="networkidle")
        page.wait_for_timeout(1500)

        def stat_card_text() -> str:
            return page.locator("section[aria-label='Scenario statistics'] article").first.inner_text()

        def panel_readout() -> str:
            return page.locator("section .glass-card dl").first.inner_text()

        SCENARIOS = ("Normal", "Moderate", "Heavy", "Extreme", "Climate Change")
        n_selects = page.locator("select").count()
        print(f"dropdowns on home: {n_selects}")
        if n_selects != 1:
            failures.append(f"expected exactly 1 dropdown (Location), found {n_selects}")

        print(f"risk panel readout: {panel_readout().replace(chr(10), ' | ')}")

        # expected scenario from the same Open-Meteo classification the app uses
        expected = None
        try:
            with urllib.request.urlopen(
                BASE + "/api/current-conditions/Kinniya", timeout=10
            ) as resp:
                expected = json.load(resp).get("current_scenario")
        except Exception as exc:
            print(f"  (current-conditions unavailable: {exc})")

        page.locator("select").first.select_option("Kinniya")

        # poll: the Open-Meteo classification arrives async (~2-5 s)
        deadline = time.time() + 15
        readout2 = ""
        shown = None
        while time.time() < deadline:
            readout2 = panel_readout()
            shown = next((s for s in SCENARIOS if s in readout2), None)
            if shown is not None and (expected is None or shown == expected):
                break
            page.wait_for_timeout(500)

        print(f"after location change: {readout2.replace(chr(10), ' | ')}")
        if "Kinniya" not in readout2:
            failures.append("changing Location did not update the Risk Panel readout")
        if shown is None:
            failures.append(f"no scenario shown in Risk Panel readout: {readout2!r}")
        elif expected and shown != expected:
            failures.append(
                f"scenario did not auto-generate: shown {shown}, expected {expected}"
            )
        else:
            print(f"auto-generated scenario: {shown} | stats: {stat_card_text().replace(chr(10), ' | ')}")

        # ---- 4. keyboard focus is visible ---------------------------
        page.goto(BASE + "/", wait_until="networkidle")
        page.wait_for_timeout(800)
        focused = []
        for _ in range(8):
            page.keyboard.press("Tab")
            focused.append(
                page.evaluate(
                    "() => {const e=document.activeElement; return e ? "
                    "(e.tagName + ':' + (e.innerText||e.type||'').slice(0,24)) : 'none'}"
                )
            )
        print("tab order:", focused)
        if focused[0] == "none":
            failures.append("nothing receives keyboard focus")

        # ---- 5. banned wording anywhere ------------------------------
        for path in ("/", "/methodology"):
            page.goto(BASE + path, wait_until="networkidle")
            page.wait_for_timeout(1000)
            text = page.inner_text("body").lower()
            for banned in ("real-time", "realtime", "live map", "live data"):
                if banned in text:
                    failures.append(f"{path} contains banned wording: {banned}")

        if page_errors:
            failures.append(f"page errors: {page_errors}")

        browser.close()

    print()
    if failures:
        print("FAILURES:")
        for item in failures:
            print("  -", item)
        return 1
    print("ALL UI CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
