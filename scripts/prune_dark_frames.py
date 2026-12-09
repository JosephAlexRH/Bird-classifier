#!/usr/bin/env python3
"""Find, and with --apply delete, polled frames that are too dark to be useful.

The hub now skips dark frames as they arrive (server/dark_frames.py); this clears the
ones saved before that. A frame counts as dark when the mean brightness (0-255) of the
camera's analysis area, measured on an 80x60 grey copy exactly as the hub does, is
below --below. Only frames the Pi polled (source pi_motion_poll) are considered by
default; camera uploads, manual captures and empty-scene samples are left alone, and
so is any frame with a human review (.review.json).

Deleting a frame removes the JPEG and its siblings (.json, .inference.json,
.motion.json) and its exported crops. Without --apply nothing is deleted: the script
only reports what it would remove and how much space that frees.

    python scripts/prune_dark_frames.py H:\\birdhub-backup\\bird_images                 # dry run
    python scripts/prune_dark_frames.py H:\\birdhub-backup\\bird_images --apply
    python3 scripts/prune_dark_frames.py /mnt/bird-backup/birdhub-backup/bird_images --since 2026-12-07 --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from dark_frames import roi_luma  # noqa: E402

SIBLINGS = (".json", ".inference.json", ".motion.json")


def day_folders(root: Path, since: str | None, until: str | None):
    for folder in sorted(root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]")):
        day = "-".join(folder.parts[-3:])
        if (since and day < since) or (until and day >= until):
            continue
        yield day, folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the hub's captures folder (bird_images)")
    parser.add_argument("--below", type=float, default=20, help="dark below this brightness (default 20)")
    parser.add_argument("--since", help="first day to check, YYYY-MM-DD (UTC folder date)")
    parser.add_argument("--until", help="first day not to check, YYYY-MM-DD")
    parser.add_argument("--sources", default="pi_motion_poll",
                        help="comma-separated capture sources to consider (default pi_motion_poll)")
    parser.add_argument("--apply", action="store_true", help="delete the dark frames (default: report only)")
    args = parser.parse_args(argv)
    sources = {s.strip() for s in args.sources.split(",") if s.strip()}

    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # day -> [checked, dark, bytes]
    errors = 0
    for day, folder in day_folders(args.root, args.since, args.until):
        for image in folder.glob("capture_*.jpg"):
            stem = image.stem
            if (folder / f"{stem}.review.json").exists():
                continue
            try:
                sidecar = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # no sidecar: not ours to judge
            if sidecar.get("source") not in sources:
                continue
            roi = (((sidecar.get("camera") or {}).get("requested") or {}).get("motion") or {}).get("roi")
            try:
                luma = roi_luma(image.read_bytes(), roi)
            except Exception:  # noqa: BLE001 - a broken JPEG is left for check_captures.py
                errors += 1
                continue
            totals[day][0] += 1
            if luma >= args.below:
                continue
            files = [image, *(folder / f"{stem}{suffix}" for suffix in SIBLINGS),
                     *(folder / "crops").glob(f"{stem}_bird_*.png")]
            size = sum(f.stat().st_size for f in files if f.exists())
            totals[day][1] += 1
            totals[day][2] += size
            if args.apply:
                for f in files:
                    f.unlink(missing_ok=True)
        if day in totals:
            checked, dark, size = totals[day]
            print(f"{day}: {dark} of {checked} polled frames dark, {size / 1e6:.0f} MB"
                  f"{' deleted' if args.apply else ' would be freed'}", flush=True)
    dark = sum(t[1] for t in totals.values())
    size = sum(t[2] for t in totals.values())
    print(f"Total: {dark} dark frames, {size / 1e9:.2f} GB {'deleted' if args.apply else 'would be freed'}"
          f"{f'; {errors} unreadable JPEGs skipped' if errors else ''}")
    if not args.apply and dark:
        print("Nothing was deleted. Run again with --apply to delete them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
