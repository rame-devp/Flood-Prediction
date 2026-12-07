"""Download CHIRPS-2.0 global monthly rainfall TIFFs (2015 to the latest
published month) into data/chc/chirps-monthly/.

Months CHC has not published yet show as failures and can be ignored.

Download only - no processing. Run in background; progress is written to
data/chc/download.log.
"""
import os
import socket
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/tifs"  # CHC moved it from CHIRPS-2.0/ in late 2026
OUT = Path(__file__).resolve().parents[1] / "data" / "chc" / "chirps-monthly"
START_YEAR = 2015
_TODAY = time.gmtime()
# Every month from START_YEAR up to the previous calendar month.
MONTH_LIST = [
    (y, m)
    for y in range(START_YEAR, _TODAY.tm_year + 1)
    for m in range(1, 13)
    if (y, m) < (_TODAY.tm_year, _TODAY.tm_mon)
]
WORKERS = 4
socket.setdefaulttimeout(60)  # a dead connection otherwise hangs ~2 min per file

OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT.parent / "download.log"


def download_one(year, month):
    name = f"chirps-v2.0.{year}.{month:02d}.tif.gz"
    url = f"{BASE}/{name}"
    dest = OUT / name
    if dest.exists() and dest.stat().st_size > 0:
        return ("skip", name, dest.stat().st_size)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        return ("ok", name, dest.stat().st_size)
    except Exception as exc:  # noqa: BLE001
        try:
            tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        return ("fail", name, str(exc))


def main():
    tasks = list(MONTH_LIST)
    total = len(tasks)
    done = 0
    ok = skip = fail = 0
    failures = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(download_one, y, m): (y, m) for y, m in tasks}
        for fut in as_completed(futures):
            status, name, info = fut.result()
            done += 1
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                failures.append((name, info))
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0
            eta = (total - done) / rate if rate else 0
            line = (
                f"[{done}/{total}] {status:4s} {name} "
                f"({info if status != 'fail' else info}) "
                f"elapsed={elapsed:6.1f}s eta={eta:6.1f}s"
            )
            print(line, flush=True)
            with open(LOG, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if done >= 8 and ok + skip == 0 and not any("404" in str(i) for _, i in failures):
                print("CHC server unreachable from here; stopping early", flush=True)
                pool.shutdown(wait=False, cancel_futures=True)
                break
    summary = (
        f"\nDONE: ok={ok} skip={skip} fail={fail} total={total} "
        f"elapsed={time.time()-started:.1f}s"
    )
    print(summary, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(summary + "\n")
    if failures:
        print("FAILURES:")
        for name, info in failures:
            print(f"  {name}: {info}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
