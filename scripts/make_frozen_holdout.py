#!/usr/bin/env python3
"""Build or extend the frozen test set shared by every training notebook (v5 and later).

Why
---
Each retrain used to draw its own random test split, so adding labels moved images between
train and test and runs could not be compared. The three Nov 19 notebooks also drew three
different test sets, so the chain (ROI detector -> isBird -> species) was never scored on
images that none of its models had trained on.

This script assigns every labelled capture to a *unit* and every unit to a role:

* unit  = labelling session (``split_group`` in bird_annotations.csv) cut into fixed
          wall-clock blocks (default 15 min, UTC). A busy feeder can keep one session going
          for hours (Nov 26: 99 min, 2,750 frames); blocks stop that from being one giant
          split unit. Simultaneous captures from two cameras share a session and a block,
          so the same bird seen by two cameras can never straddle train and test.
* role  = ``test``   frozen test images, never trained on by any v5+ notebook
          ``pool``   available for training / validation / CV
          ``buffer`` pool frames within ``--buffer-seconds`` of a test block in the same
                     session; dropped from training so the frames on either side of a block
                     boundary (often the same bird) don't leak.

Freezing rules (append-only)
----------------------------
* A unit's role is decided once and stored. Re-running after more labelling keeps every
  existing assignment and only decides roles for new units.
* New units are walked in sha256(unit_id) order (no RNG) and moved to test until the new frames
  reach ``--test-percent``; a multi-block session never gives more than
  ``--max-session-test-share`` of its frames to test, so a big new session still trains.
* Top-up: a species seen in >= ``--min-units-for-test`` units gets new units moved to test until
  ``--min-species-test-share`` of its bird frames are there, never more than half of them.
* Block length, buffer and the shares are stored in the .json beside the CSV; changing them
  needs ``--rebuild`` (which discards the frozen set, so earlier runs stop being comparable).

Usage (Windows, from the repository root)::

    python scripts\\make_frozen_holdout.py --annotations D:\\Datasets\\ESP32Cam_confirmed\\bird_annotations.csv --dry-run
    python scripts\\make_frozen_holdout.py --annotations D:\\Datasets\\ESP32Cam_confirmed\\bird_annotations.csv

Default output: Models\\Manifests\\frozen_holdout.csv (+ frozen_holdout.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "Models" / "Manifests" / "frozen_holdout.csv"
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
CAPTURE_TIME = r"capture_(\d{8}T\d{6})_(\d{6})Z"


def portable_path(raw) -> Path:
    """Windows path <-> WSL /mnt/<drive> path, whichever this interpreter needs (as in the notebooks)."""
    raw = str(raw).strip()
    win = PureWindowsPath(raw)
    if win.drive and len(win.drive) == 2:
        if os.name == "nt":
            return Path(raw)
        return Path("/mnt") / win.drive.rstrip(":").lower() / Path(*win.parts[1:])
    m = re.match(r"^/mnt/([A-Za-z])/(.*)$", raw.replace("\\", "/"))
    if m and os.name == "nt":
        return Path(f"{m.group(1).upper()}:/{m.group(2)}")
    return Path(raw)


def capture_times(sample_ids: pd.Series) -> pd.Series:
    parts = sample_ids.str.extract(CAPTURE_TIME)
    if parts.isna().any().any():
        bad = sample_ids[parts.isna().any(axis=1)].head(5).tolist()
        raise SystemExit(f"sample_id values without a capture timestamp, e.g. {bad}")
    return pd.to_datetime(parts[0] + parts[1], format="%Y%m%dT%H%M%S%f", utc=True)


def unit_hash(unit_id: str) -> float:
    """Stable position of a unit in [0, 1): decides test membership without an RNG."""
    return int(hashlib.sha256(unit_id.encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)


def load_frames(annotations: Path, block_minutes: int) -> pd.DataFrame:
    ann = pd.read_csv(annotations, encoding="utf-8-sig", low_memory=False)
    need = {"sample_id", "split_group", "review_state", "species_name"}
    missing = need - set(ann.columns)
    if missing:
        raise SystemExit(f"{annotations} is missing columns {sorted(missing)}")
    ann = ann[ann["review_state"].isin(["boxed", "no_bird"])]
    sessions = ann.groupby("sample_id")["split_group"].nunique()
    if (sessions > 1).any():
        raise SystemExit(f"samples listed under two sessions, e.g. {sessions[sessions > 1].index[:5].tolist()}")
    species = (ann[ann["review_state"].eq("boxed")].dropna(subset=["species_name"])
               .groupby("sample_id")["species_name"].agg(lambda s: ";".join(sorted(set(map(str, s))))))
    boxes = ann[ann["review_state"].eq("boxed")].groupby("sample_id").size()
    frames = ann.drop_duplicates("sample_id")[["sample_id", "split_group"]].rename(columns={"split_group": "session"})
    frames["session"] = frames["session"].fillna("no_session").astype(str)
    frames["time_utc"] = capture_times(frames["sample_id"])
    frames["block_start_utc"] = frames["time_utc"].dt.floor(f"{block_minutes}min")
    frames["unit_id"] = frames["session"] + "@" + frames["block_start_utc"].dt.strftime("%Y%m%dT%H%MZ")
    frames["has_bird"] = frames["sample_id"].map(boxes).fillna(0).gt(0)
    frames["species"] = frames["sample_id"].map(species).fillna("")
    return frames.sort_values("time_utc").reset_index(drop=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", type=portable_path, required=True, help="bird_annotations.csv of the confirmed dataset")
    p.add_argument("--out", type=portable_path, default=DEFAULT_OUT, help=f"default: {DEFAULT_OUT}")
    p.add_argument("--block-minutes", type=int, default=15)
    p.add_argument("--buffer-seconds", type=float, default=60.0)
    p.add_argument("--test-percent", type=float, default=15.0)
    p.add_argument("--min-units-for-test", type=int, default=3)
    p.add_argument("--min-species-test-share", type=float, default=0.10,
                   help="top up species with fewer test bird frames than this share")
    p.add_argument("--max-session-test-share", type=float, default=0.35,
                   help="a multi-block session never puts more than this share of its frames in test")
    p.add_argument("--rebuild", action="store_true", help="discard the existing frozen set and start again")
    p.add_argument("--dry-run", action="store_true", help="print the result, write nothing")
    args = p.parse_args()

    params = {"block_minutes": args.block_minutes, "buffer_seconds": args.buffer_seconds,
              "test_percent": args.test_percent, "min_units_for_test": args.min_units_for_test,
              "min_species_test_share": args.min_species_test_share,
              "max_session_test_share": args.max_session_test_share}
    meta_path = args.out.with_suffix(".json")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    frames = load_frames(args.annotations, args.block_minutes)

    # ---- existing frozen assignments -------------------------------------------------------
    unit_role: dict[str, str] = {}
    unit_assigned: dict[str, str] = {}
    history: list[dict] = []
    if args.out.exists() and not args.rebuild:
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        old_params = meta.get("params")
        if old_params is not None and old_params != params:
            raise SystemExit(f"parameters differ from the frozen set ({old_params}); keep them or pass --rebuild")
        old = pd.read_csv(args.out, dtype=str)
        units = old.drop_duplicates("unit_id")
        for row in units.itertuples(index=False):
            unit_role[row.unit_id] = "test" if row.role == "test" else "pool"
            unit_assigned[row.unit_id] = row.unit_assigned_utc
        history = meta.get("history", [])
        known = old.set_index("sample_id")["unit_id"]
        moved = frames[frames["sample_id"].isin(known.index)]
        moved = moved[moved["unit_id"].ne(moved["sample_id"].map(known))]
        if len(moved):
            raise SystemExit(f"{len(moved)} frozen samples changed unit (session relabelled?), "
                             f"e.g. {moved['sample_id'].head(3).tolist()}; fix the annotations or --rebuild")
        gone = sorted(set(known.index) - set(frames["sample_id"]))
        if gone:
            print(f"note: {len(gone)} frozen samples are no longer in the annotations (deleted or unusable); "
                  "they are dropped from the file", file=sys.stderr)

    # ---- roles for new units -----------------------------------------------------------------
    unit_species = (frames.assign(sp=frames["species"].str.split(";")).explode("sp")
                    .query("sp != '' and sp == sp").groupby(["sp", "unit_id"]).size().rename("frames").reset_index())
    new_units = sorted(set(frames["unit_id"]) - set(unit_role))
    new_set = set(new_units)
    for u in new_units:
        unit_role[u] = "pool"
        unit_assigned[u] = now
    unit_size = frames.groupby("unit_id").size()
    unit_session = frames.drop_duplicates("unit_id").set_index("unit_id")["session"]
    session_size = frames.groupby("session").size()
    session_units = frames.groupby("session")["unit_id"].nunique()

    def test_frames_in(session: str) -> int:
        units = unit_session[unit_session.eq(session)].index
        return int(sum(unit_size[u] for u in units if unit_role[u] == "test"))

    def session_allows(u: str) -> bool:
        """A multi-block session keeps most of its frames for training."""
        sess = unit_session[u]
        if session_units[sess] == 1:
            return True
        return test_frames_in(sess) + unit_size[u] <= args.max_session_test_share * session_size[sess]

    # 1) frame budget: walk new units in hash order until the new frames' test share is reached
    order = sorted(new_units, key=unit_hash)
    target = args.test_percent / 100.0 * sum(unit_size[u] for u in new_units)
    taken = 0
    for u in order:
        if taken >= target:
            break
        if taken + unit_size[u] > 1.25 * target or not session_allows(u):
            continue
        unit_role[u] = "test"
        taken += unit_size[u]

    # 2) species top-up: every species seen in enough units gets a minimum share of its frames in test
    topped_up = []
    for sp, g in unit_species.groupby("sp"):
        if g["unit_id"].nunique() < args.min_units_for_test:
            continue
        total = g["frames"].sum()
        for row in sorted(g.itertuples(index=False), key=lambda r: unit_hash(r.unit_id)):
            held = g[g["unit_id"].map(unit_role).eq("test")]["frames"].sum()
            if held >= args.min_species_test_share * total:
                break
            if row.unit_id not in new_set or unit_role[row.unit_id] == "test":
                continue
            if held + row.frames <= 0.5 * total and session_allows(row.unit_id):
                unit_role[row.unit_id] = "test"
                topped_up.append((sp, row.unit_id, int(row.frames)))

    frames["role"] = frames["unit_id"].map(unit_role)
    frames["unit_assigned_utc"] = frames["unit_id"].map(unit_assigned)

    # ---- buffers: pool frames close to a test frame of the same session ----------------------
    frames["buffer"] = False
    for _, g in frames.groupby("session"):
        seconds = lambda s: (s - EPOCH).dt.total_seconds().to_numpy()  # resolution-independent
        test_t = np.sort(seconds(g.loc[g["role"].eq("test"), "time_utc"]))
        if not len(test_t):
            continue
        pool = g[g["role"].eq("pool")]
        t = seconds(pool["time_utc"])
        idx = test_t.searchsorted(t)
        prev_gap = np.abs(t - test_t[(idx - 1).clip(0)])
        next_gap = np.abs(test_t[idx.clip(max=len(test_t) - 1)] - t)
        near = (prev_gap <= args.buffer_seconds) | (next_gap <= args.buffer_seconds)
        frames.loc[pool.index[near], "buffer"] = True
    frames.loc[frames["buffer"], "role"] = "buffer"

    # ---- report ------------------------------------------------------------------------------
    summary = frames.groupby("role").agg(frames=("sample_id", "size"), bird_frames=("has_bird", "sum"),
                                         units=("unit_id", "nunique"))
    print(summary.to_string(), "\n")
    sp = (frames.assign(sp=frames["species"].str.split(";")).explode("sp").query("sp != ''")
          .pivot_table(index="sp", columns="role", values="sample_id", aggfunc="count", fill_value=0))
    print("bird frames per species:\n" + sp.to_string(), "\n")
    by_session = frames.pivot_table(index="session", columns="role", values="sample_id", aggfunc="count", fill_value=0)
    print("frames per session:\n" + by_session.to_string(), "\n")
    print(f"{len(new_units)} new units this run; species top-ups: {topped_up or 'none'}")

    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out = frames[["sample_id", "unit_id", "session", "block_start_utc", "time_utc", "role", "has_bird",
                  "species", "unit_assigned_utc"]].copy()
    for c in ("block_start_utc", "time_utc"):
        out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    history.append({"run_utc": now, "annotations": str(args.annotations),
                    "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                    "new_units": len(new_units), "topped_up": topped_up,
                    "counts": {k: int(v) for k, v in frames["role"].value_counts().items()}})
    meta_path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "params": params,
                                     "history": history}, indent=2), encoding="utf-8")
    print(f"wrote {args.out} and {meta_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
