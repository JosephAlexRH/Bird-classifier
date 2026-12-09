#!/usr/bin/env python3
"""Shadow-run report (plan Part B): the cameras' own triggers against Pi-confirmed birds.

During a shadow run the cameras log triggers without uploading (``motion_upload:
false``) while the Pi keeps polling them. The hub writes those triggers to
``motion_triggers.jsonl`` (``server/trigger_collector.py``); the Pi's own frames and
their analysis sit in the capture folders. This report answers:

- **Visit recall**: share of Pi bird visits (bird frames from one camera, gaps of at
  most ``--gap`` seconds) that had a camera trigger within ``--window`` seconds of
  the visit. Target >= 95%.
- **Empty triggers per daylight hour**: triggers with no Pi bird frame from that
  camera within ``--empty-window`` seconds, per hour the camera's darkness gate was
  off. Target under about 30. The Pi's own model misses some birds, so this is an
  upper bound.
- **Latency**: first trigger time minus the visit's first Pi bird frame (negative:
  the camera fired first). The Pi polls every couple of seconds, so it is coarse.

Run on the Pi (captures folder from ``--save-dir``):

    python3 ~/birdserver/server/shadow_report.py /mnt/bird-backup/birdhub-backup/bird_images --days 2
    python3 server/shadow_report.py <captures> --since 2026-12-07 --until 2026-12-09 --json report.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

try:
    from .visits import capture_time
except ImportError:  # run as a script
    from visits import capture_time

STATUS_COVER_SECONDS = 90.0  # one status sample stands for at most this long


@dataclass
class Trigger:
    camera: str
    start: float
    end: float
    seq: int | None = None
    matched: bool = False
    source: str | None = None


@dataclass
class Visit:
    camera: str
    start: float
    end: float
    frames: int = 0
    first_trigger: float | None = None


@dataclass
class Report:
    visits: list[Visit] = field(default_factory=list)
    triggers: list[Trigger] = field(default_factory=list)
    empty: list[Trigger] = field(default_factory=list)
    light_seconds: dict[tuple[str, int], float] = field(default_factory=dict)  # (day, hour) -> s
    dark_seconds: dict[tuple[str, int], float] = field(default_factory=dict)


def _ts(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def load_trigger_log(path: Path, since: float, until: float) -> tuple[list[Trigger], list[dict[str, Any]]]:
    triggers: list[Trigger] = []
    status: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    if not path.is_file():
        return triggers, status
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or not isinstance(row.get("time_utc"), str):
            continue
        when = _ts(row["time_utc"])
        if not since <= when < until or not row.get("camera_id"):
            continue
        if row.get("kind") == "trigger":
            key = (row["camera_id"], row.get("boot_id"), row.get("first_seq"))
            if key in seen:
                continue
            seen.add(key)
            end = _ts(row["end_utc"]) if isinstance(row.get("end_utc"), str) else when
            triggers.append(Trigger(row["camera_id"], when, end, row.get("first_seq"),
                                    source=row.get("time_source")))
        elif row.get("kind") == "status":
            status.append({"camera": row["camera_id"], "time": when, "dark": row.get("dark")})
    return triggers, status


def _day_folders(root: Path, since: float, until: float) -> Iterable[Path]:
    day = datetime.fromtimestamp(since, timezone.utc).date() - timedelta(days=1)
    last = datetime.fromtimestamp(until, timezone.utc).date()
    while day <= last:
        folder = root / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
        if folder.is_dir():
            yield folder
        day += timedelta(days=1)


def load_pi_bird_frames(root: Path, since: float, until: float) -> dict[str, list[float]]:
    """Times of Pi-polled frames the hub's models called birds, per hardware camera id."""
    frames: dict[str, list[float]] = defaultdict(list)
    for folder in _day_folders(root, since, until):
        for path in folder.glob("capture_*.inference.json"):
            capture_id = path.name[: -len(".inference.json")]
            try:
                when = capture_time(capture_id).timestamp()
            except ValueError:
                continue
            if not since <= when < until:
                continue
            try:
                inference = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if inference.get("status") != "complete" or inference.get("is_bird") is not True:
                continue
            try:
                sidecar = json.loads(path.with_name(f"{capture_id}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if sidecar.get("source") != "pi_motion_poll":
                continue  # only the Pi's own frames are the reference
            device = sidecar.get("device") if isinstance(sidecar.get("device"), dict) else {}
            camera = (sidecar.get("camera_id") or device.get("camera_id")
                      or (inference.get("camera_provenance") or {}).get("camera_id"))
            if camera:
                frames[camera].append(when)
    return frames


def group_visits(frames: dict[str, list[float]], gap: float) -> list[Visit]:
    visits = []
    for camera, times in frames.items():
        current: Visit | None = None
        for when in sorted(times):
            if current is None or when - current.end > gap:
                current = Visit(camera, when, when)
                visits.append(current)
            current.end = when
            current.frames += 1
    return sorted(visits, key=lambda v: v.start)


def build_report(triggers: list[Trigger], status: list[dict[str, Any]], frames: dict[str, list[float]], *,
                 gap: float, window: float, empty_window: float, zone: ZoneInfo) -> Report:
    report = Report(visits=group_visits(frames, gap), triggers=sorted(triggers, key=lambda t: t.start))
    by_camera: dict[str, list[Trigger]] = defaultdict(list)
    for trigger in report.triggers:
        by_camera[trigger.camera].append(trigger)
    for visit in report.visits:
        for trigger in by_camera.get(visit.camera, []):
            if trigger.end >= visit.start - window and trigger.start <= visit.end + window:
                trigger.matched = True
                if visit.first_trigger is None or trigger.start < visit.first_trigger:
                    visit.first_trigger = trigger.start
    for trigger in report.triggers:
        bird_times = frames.get(trigger.camera, [])
        if not any(trigger.start - empty_window <= t <= trigger.end + empty_window for t in bird_times):
            report.empty.append(trigger)
    # Daylight time from the cameras' darkness gate, one sample per collector poll.
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in status:
        samples[row["camera"]].append(row)
    for rows in samples.values():
        rows.sort(key=lambda r: r["time"])
        for index, row in enumerate(rows):
            following = rows[index + 1]["time"] if index + 1 < len(rows) else row["time"] + STATUS_COVER_SECONDS
            span = min(following - row["time"], STATUS_COVER_SECONDS)
            local = datetime.fromtimestamp(row["time"], zone)
            key = (local.date().isoformat(), local.hour)
            target = report.dark_seconds if row.get("dark") else report.light_seconds
            target[key] = target.get(key, 0.0) + span
    return report


def summarise(report: Report, zone: ZoneInfo) -> dict[str, Any]:
    matched = [v for v in report.visits if v.first_trigger is not None]
    latencies = [v.first_trigger - v.start for v in matched]
    light_hours = sum(report.light_seconds.values()) / 3600
    hours: dict[tuple[str, int], dict[str, Any]] = defaultdict(lambda: {
        "bird_visits": 0, "visits_with_trigger": 0, "triggers": 0, "empty_triggers": 0})

    def key(seconds: float) -> tuple[str, int]:
        local = datetime.fromtimestamp(seconds, zone)
        return local.date().isoformat(), local.hour

    for visit in report.visits:
        hours[key(visit.start)]["bird_visits"] += 1
        hours[key(visit.start)]["visits_with_trigger"] += visit.first_trigger is not None
    for trigger in report.triggers:
        hours[key(trigger.start)]["triggers"] += 1
    for trigger in report.empty:
        hours[key(trigger.start)]["empty_triggers"] += 1
    for hour in set(report.light_seconds) | set(report.dark_seconds):
        hours[hour]
    table = []
    for (day, hour), row in sorted(hours.items()):
        light, dark = report.light_seconds.get((day, hour), 0.0), report.dark_seconds.get((day, hour), 0.0)
        table.append({"date": day, "hour": hour, **row, "light_minutes": round(light / 60, 1),
                      "dark_minutes": round(dark / 60, 1), "dusk_or_dawn": light > 0 and dark > 0})
    cameras = sorted({v.camera for v in report.visits} | {t.camera for t in report.triggers})
    return {
        "bird_visits": len(report.visits),
        "visits_with_trigger": len(matched),
        "visit_recall": round(len(matched) / len(report.visits), 3) if report.visits else None,
        "triggers": len(report.triggers),
        "empty_triggers": len(report.empty),
        "light_hours": round(light_hours, 2),
        "empty_triggers_per_light_hour": round(len(report.empty) / light_hours, 1) if light_hours else None,
        "latency_seconds": ({"median": round(statistics.median(latencies), 1),
                             "p90": round(sorted(latencies)[int(0.9 * (len(latencies) - 1))], 1),
                             "min": round(min(latencies), 1), "max": round(max(latencies), 1)}
                            if latencies else None),
        "trigger_time_sources": {source: sum(1 for t in report.triggers if (t.source or "unknown") == source)
                                 for source in sorted({t.source or "unknown" for t in report.triggers})},
        "per_camera": {camera: {
            "median_visit_minutes": _minutes([v.end - v.start for v in report.visits if v.camera == camera], 0.5),
            "longest_visit_minutes": _minutes([v.end - v.start for v in report.visits if v.camera == camera], 1.0),
            "bird_visits": sum(1 for v in report.visits if v.camera == camera),
            "visits_with_trigger": sum(1 for v in matched if v.camera == camera),
            "triggers": sum(1 for t in report.triggers if t.camera == camera),
            "empty_triggers": sum(1 for t in report.empty if t.camera == camera)} for camera in cameras},
        "missed_visits": [{"camera": v.camera, "start": datetime.fromtimestamp(v.start, zone).isoformat(),
                           "frames": v.frames} for v in report.visits if v.first_trigger is None][:50],
        "hours": table,
    }


def _minutes(durations: list[float], quantile: float) -> float | None:
    if not durations:
        return None
    ordered = sorted(durations)
    return round(ordered[int(quantile * (len(ordered) - 1))] / 60, 1)


def print_summary(summary: dict[str, Any]) -> None:
    def pct(value):
        return "–" if value is None else f"{100 * value:.0f}%"
    print(f"Bird visits (Pi): {summary['bird_visits']}   with a camera trigger: {summary['visits_with_trigger']}"
          f"   recall {pct(summary['visit_recall'])} (target >= 95%)")
    print(f"Camera triggers: {summary['triggers']}   empty: {summary['empty_triggers']}   daylight hours: "
          f"{summary['light_hours']}   empty per daylight hour: {summary['empty_triggers_per_light_hour']}"
          f" (target < ~30)")
    latency = summary["latency_seconds"]
    if latency:
        print(f"Latency (first trigger - first Pi bird frame): median {latency['median']} s, p90 {latency['p90']} s")
    for camera, row in summary["per_camera"].items():
        print(f"  {camera}: visits {row['visits_with_trigger']}/{row['bird_visits']}, "
              f"triggers {row['triggers']} ({row['empty_triggers']} empty), visit length median "
              f"{row['median_visit_minutes']} min, longest {row['longest_visit_minutes']} min")
    if summary["trigger_time_sources"]:
        print("Trigger times from: " + ", ".join(f"{k} {v}" for k, v in summary["trigger_time_sources"].items()))
    if summary["hours"]:
        print("\n  date        hour  visits  hit  triggers  empty  light min  dark min")
        for row in summary["hours"]:
            mark = "  dusk/dawn" if row["dusk_or_dawn"] else ""
            print(f"  {row['date']}  {row['hour']:02d}:00 {row['bird_visits']:6d} {row['visits_with_trigger']:4d}"
                  f" {row['triggers']:9d} {row['empty_triggers']:6d} {row['light_minutes']:10.0f}"
                  f" {row['dark_minutes']:9.0f}{mark}")
    if summary["missed_visits"]:
        print("\nMissed visits (look at these frames first):")
        for visit in summary["missed_visits"][:15]:
            print(f"  {visit['camera']}  {visit['start']}  ({visit['frames']} bird frames)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the hub's captures folder (its --save-dir)")
    parser.add_argument("--since", help="start date (local, YYYY-MM-DD); default: --days ago")
    parser.add_argument("--until", help="end date, exclusive (local, YYYY-MM-DD); default: now")
    parser.add_argument("--days", type=float, default=2.0, help="look back this many days (default 2)")
    parser.add_argument("--tz", default="America/New_York")
    parser.add_argument("--gap", type=float, default=60.0, help="bird frames this close form one visit (s)")
    parser.add_argument("--window", type=float, default=5.0, help="trigger within this of a visit counts (s)")
    parser.add_argument("--empty-window", type=float, default=10.0,
                        help="a trigger with no Pi bird frame within this is empty (s)")
    parser.add_argument("--triggers", type=Path, help="trigger log (default: <root>/motion_triggers.jsonl)")
    parser.add_argument("--json", type=Path, help="also write the full report here")
    args = parser.parse_args(argv)
    zone = ZoneInfo(args.tz)
    now = datetime.now(timezone.utc).timestamp()
    until = (datetime.combine(date.fromisoformat(args.until), datetime.min.time(), zone).timestamp()
             if args.until else now)
    since = (datetime.combine(date.fromisoformat(args.since), datetime.min.time(), zone).timestamp()
             if args.since else until - args.days * 86400)
    triggers, status = load_trigger_log(args.triggers or args.root / "motion_triggers.jsonl", since, until)
    if not triggers and not status:
        print("No camera trigger log in that period: is a camera in a shadow run "
              "(onboard_motion_detection true, motion_upload false) and the hub up to date?", file=sys.stderr)
    frames = load_pi_bird_frames(args.root, since, until)
    summary = summarise(build_report(triggers, status, frames, gap=args.gap, window=args.window,
                                     empty_window=args.empty_window, zone=zone), zone)
    print_summary(summary)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
