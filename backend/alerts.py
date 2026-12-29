"""Tells people when rain starts and where the AI expects flooding.

After every forecast, check() looks for what is new since the last alerts, at most one alert per district:
rain that has just started, with the AI's answer to it, and villages where flooding is now expected.
Alerts go to the site and its browser notifications. They also go to phones once the team has made a Telegram
channel and put TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT in the file .env (steps: README.md, Alerts).

Connect the channel, one step at a time:  .venv\\Scripts\\python.exe -m backend.alerts
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import httpx

from core.data import PROJECT_ROOT
from core.hybrid import LIVE
from core.real_data import spoken_name

FILE = LIVE / "alerts.json"
SETTINGS = PROJECT_ROOT / ".env"
TELEGRAM = "https://api.telegram.org"
KEEP = 50
REPEAT = timedelta(hours=24)  # the same village is not announced twice within a day
NAMES = 6  # villages named in one alert
SAFETY = "Not an official warning. In danger, call 117."


def recent() -> list[dict]:
    """The latest alerts, newest first."""
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else []


def _day_name(day: str) -> str:
    ahead = (date.fromisoformat(day) - date.today()).days
    return {0: "today", 1: "tomorrow"}.get(ahead) or f"{date.fromisoformat(day):%A}"


def _count(n: int) -> str:
    return f"{n} village{'' if n == 1 else 's'}"


def _where(villages: list[dict], days: list[str]) -> str:
    """'tomorrow in Kiran West, Eravur 4 and 3 more; Thursday in Vakarai', the surest villages first."""
    parts = []
    for n, day in enumerate(days):
        here = [v for v in villages if v["first"] == n]
        names = [spoken_name(v["name"], v["ds_division"]) for v in sorted(here, key=lambda v: -v["days"][n]["chance"])]
        if names:
            more = f" and {len(names) - NAMES} more" if len(names) > NAMES else ""
            parts.append(f"{_day_name(day)} in {', '.join(names[:NAMES])}{more}")
    return "; ".join(parts)


def check(forecast: dict, rain_started: list[str]) -> list[dict]:
    """Make, save and send the alerts for whatever is new in this forecast."""
    now, before = datetime.now().astimezone(), recent()
    told = {gn for a in before if now - datetime.fromisoformat(a["time"]) < REPEAT for gn in a["villages"]}
    upcoming = [n for n, day in enumerate(forecast["days"]) if day >= date.today().isoformat()]
    wet, watch = {}, {}  # per district: villages where flooding is expected, with the first day of it, and villages on alert
    for v in forecast["villages"]:
        first = next((n for n in upcoming if v["days"][n]["status"] == "expected"), None)
        if first is not None:
            wet.setdefault(v["district"], []).append({**v, "first": first})
        elif any(v["days"][n]["status"] == "alert" for n in upcoming):
            watch[v["district"]] = watch.get(v["district"], 0) + 1

    new = []
    for district in sorted(set(wet) | set(rain_started)):
        here, rained = wet.get(district, []), district in rain_started
        fresh = [v for v in here if v["gn_id"] not in told]
        if not fresh and not rained:
            continue
        if here:
            title = f"Flooding expected in {_count(len(here))} of {district} district"
            text = f"The AI expects flooding {_where(here, forecast['days'])}."
        else:
            title = f"Rain has started in {district} district"
            text = "The AI has checked again and expects no flooding here in the next 3 days."
            if district in watch:
                text = f"The AI has checked again: {_count(watch[district])} on flood alert, no flooding expected in the others."
        if rained:
            text = f"Rain has started. {text}" if here else text
        new.append({"id": f"{now.isoformat(timespec='seconds')} {district}", "time": now.isoformat(timespec="minutes"),
                    "district": district, "kind": "flood" if here else "rain", "title": title, "text": text,
                    "villages": [v["gn_id"] for v in fresh]})
    if new:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        part = FILE.with_suffix(".part")
        part.write_text(json.dumps((new + before)[:KEEP]), encoding="utf-8")
        part.replace(FILE)
        for alert in new:
            message = f"{alert['title']}\n\n{alert['text']}\n\n{SAFETY}"
            sent = f"({send(message)})" if phones_connected() else ""
            print("Alert:", alert["title"], sent, flush=True)
    return new


def _settings() -> dict[str, str]:
    lines = SETTINGS.read_text(encoding="utf-8-sig").splitlines() if SETTINGS.exists() else []
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.lstrip().startswith("#"))
    return {name.strip(): value.strip().strip("\"'") for name, value in pairs}


def phones_connected() -> bool:
    found = _settings()
    return bool(found.get("TELEGRAM_BOT_TOKEN") and found.get("TELEGRAM_CHAT"))


def _telegram(action: str, **content) -> tuple[str, list | dict]:
    """Ask Telegram for one thing: how it went, in words, and the answer."""
    try:
        reply = httpx.post(f"{TELEGRAM}/bot{_settings()['TELEGRAM_BOT_TOKEN']}/{action}", json=content, timeout=20)
    except httpx.HTTPError as exc:  # the error text can hold the secret token, so only its kind is printed
        return f"Telegram could not be reached ({type(exc).__name__}). Some networks block it: try a phone hotspot", []
    if not reply.is_success:
        return f"Telegram refused it, code {reply.status_code}: check .env", []
    return "sent to Telegram", reply.json()["result"]


def send(text: str) -> str:
    """Post one message to the team's Telegram channel, and say in words how it went."""
    # shortcut: a message that fails is not sent again (the site still shows the alert), add a queue for a public service
    return _telegram("sendMessage", chat_id=_settings()["TELEGRAM_CHAT"], text=text)[0]


def set_up() -> str:
    """One step of connecting the channel, and what to do next."""
    if not SETTINGS.exists():
        SETTINGS.write_text("TELEGRAM_BOT_TOKEN=\nTELEGRAM_CHAT=\n", encoding="utf-8")
    if not _settings().get("TELEGRAM_BOT_TOKEN"):
        return f"Open {SETTINGS}, write the bot's token after TELEGRAM_BOT_TOKEN= and run this again. (Steps: README.md, Alerts)"
    if phones_connected():
        return send(f"FloodGuard is connected. Flood alerts for the East will arrive here.\n\n{SAFETY}")
    went, updates = _telegram("getUpdates")
    chats = [(u.get("channel_post") or u.get("my_chat_member") or {}).get("chat", {}) for u in updates]
    channels = {f"{c['id']}   ({c['title']})" for c in chats if c.get("type") == "channel"}
    if channels:
        return "Write your channel's number in .env after TELEGRAM_CHAT= and run this again:\n" + "\n".join(sorted(channels))
    if not went.startswith("sent"):
        return went
    return "No channel yet. Make the bot an administrator of your channel, post a message there, and run this again."


if __name__ == "__main__":
    print(set_up())
