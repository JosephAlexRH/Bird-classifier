#!/usr/bin/env python3
"""Exposure (AEC lines x gain) and brightness by local hour, per sensor.

Used to pick the firmware's darkness gate (`motion_dark_gain_product` in the
per-sensor `sensors` block of config.json, plan A3). Reads capture sidecars
(capture_*.json) under one or more folders; the exposure comes from the
camera metadata the firmware attaches to each JPEG.

    python3 scripts/exposure_by_hour.py /mnt/bird-backup/birdhub-backup/bird_images/2026/12/01
    python3 scripts/exposure_by_hour.py D:\\Datasets\\ESP32Cam_confirmed --luma --csv exposure.csv

--luma also measures each JPEG's mean brightness (0-255) on an 80x60 grey
copy, the same size the motion detector analyses; it needs Pillow.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def find_product(node, path=()):
    """First exposure_gain_product under an 'observed' branch (both sensor layouts)."""
    if isinstance(node, dict):
        value = node.get("exposure_gain_product")
        if isinstance(value, (int, float)) and value > 0 and "observed" in path:
            return float(value), next((p for p in reversed(path) if p.endswith("_registers")), "")
        for key, child in node.items():
            found = find_product(child, path + (key,))
            if found:
                return found
    return None


def sensor_model(record: dict) -> str:
    for holder in (record.get("camera"), (record.get("camera_metadata") or {}).get("camera")):
        if isinstance(holder, dict) and isinstance(holder.get("sensor"), dict):
            return str(holder["sensor"].get("model") or holder["sensor"].get("pid_hex"))
    return str(record.get("camera_model") or "unknown")


def capture_time(record: dict, path: Path) -> datetime | None:
    for key in ("received_at", "captured_at", "saved_at"):
        value = record.get(key)
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                pass
    stem = path.name.split("_")  # capture_20261202T164426_157896Z_x.json
    try:
        return datetime.strptime(stem[1], "%Y%m%dT%H%M%S").replace(tzinfo=ZoneInfo("UTC"))
    except (IndexError, ValueError):
        return None


def mean_luma(jpeg: Path) -> float | None:
    try:
        from PIL import Image
        with Image.open(jpeg) as image:
            image.draft("L", (80, 60))  # let the JPEG decoder scale down: ~10x faster on a Pi
            grey = image.convert("L").resize((80, 60))
            pixels = grey.tobytes()
            return sum(pixels) / len(pixels)
    except Exception:  # missing Pillow or a broken file: skip the brightness
        return None


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--tz", default="America/New_York", help="local time zone for the hour bins")
    parser.add_argument("--luma", action="store_true", help="also measure JPEG brightness (Pillow)")
    parser.add_argument("--csv", type=Path, help="write one row per capture here")
    parser.add_argument("--every", type=int, default=1, metavar="N",
                        help="read only every Nth capture (default 1 = all); 10 is plenty for hourly medians")
    args = parser.parse_args()
    zone = ZoneInfo(args.tz)

    rows = []
    seen = 0
    for folder in args.folders:
        for path in sorted(folder.rglob("capture_*.json")):
            if path.name.endswith((".inference.json", ".motion.json", ".review.json")):
                continue
            seen += 1
            if seen % 1000 == 0:
                print(f"  ... {seen} captures read", file=sys.stderr, flush=True)
            if (seen - 1) % max(1, args.every):
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            found = find_product(record)
            when = capture_time(record, path)
            if not found or when is None:
                continue
            local = when.astimezone(zone)
            luma = mean_luma(path.with_suffix(".jpg")) if args.luma else None
            rows.append({"file": path.name, "sensor": sensor_model(record), "local_time": local.isoformat(),
                         "hour": local.hour, "product": found[0], "luma": luma,
                         "source": record.get("source")})

    if not rows:
        print("No sidecars with exposure metadata found.", file=sys.stderr)
        return 1
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["sensor"], row["hour"])].append(row)
    for sensor in sorted({row["sensor"] for row in rows}):
        print(f"\n{sensor}   (product = AEC lines x gain; higher = darker scene)")
        print(f"  hour  frames   p10 product  median     p90    median luma")
        for hour in range(24):
            group = groups.get((sensor, hour))
            if not group:
                continue
            products = [row["product"] for row in group]
            lumas = [row["luma"] for row in group if row["luma"] is not None]
            luma_text = f"{statistics.median(lumas):8.1f}" if lumas else "       -"
            print(f"  {hour:02d}:00 {len(group):7d} {quantile(products, 0.1):11.0f} "
                  f"{statistics.median(products):8.0f} {quantile(products, 0.9):8.0f} {luma_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
