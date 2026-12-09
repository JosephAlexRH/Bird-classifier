"""Collect the cameras' own motion triggers on the hub (plan Part B).

Cameras that find motion themselves keep a short log of trigger events
(``GET /motion-triggers?since=<seq>``, 32 events, triggers within 2 s coalesced).
In a shadow run (``motion_upload: false``) those triggers are the only trace of the
camera's decisions, so the hub fetches them every ``interval`` seconds and appends
them to ``motion_triggers.jsonl`` beside the captures:

- ``{"kind": "trigger", ...}`` once per finished event: camera, boot, sequence
  numbers, start and end time (UTC), boxes and peak changed fraction;
- ``{"kind": "status", ...}`` per poll: whether the camera's darkness gate is on and
  its brightness, so the shadow report can count daylight hours.

An event that may still be growing (the newest one, within the coalescing window)
is written on a later poll. Times come from the camera's clock when it is synced,
otherwise from the hub's clock minus the event's age on the camera
(``time_source``). ``scripts/shadow_report.py`` reads the file.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_INTERVAL_SECONDS = 30.0
KEEP_COUNT_SECONDS = 2 * 86400


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def fetch_motion_triggers(camera_url: str, since: int, timeout: float = 5.0) -> dict[str, Any]:
    from urllib.request import Request, urlopen
    with urlopen(Request(f"{camera_url}/motion-triggers?since={int(since)}"), timeout=timeout) as response:
        return json.loads(response.read(256 * 1024))


class TriggerCollector:
    def __init__(
        self,
        log_path: Path,
        cameras: Callable[[], list[dict[str, Any]]],
        *,
        fetch: Callable[[str, int], dict[str, Any]] = fetch_motion_triggers,
        lock_for: Callable[[str], Any] | None = None,
        interval: float = DEFAULT_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.time,
        journal: Callable[..., None] | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.cameras = cameras
        self.fetch = fetch
        self.lock_for = lock_for
        self.interval = float(interval)
        self.clock = clock
        self.journal = journal
        self._state: dict[str, dict[str, Any]] = {}
        self._counts: dict[str, deque] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle -------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="trigger-collector", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.poll_once()

    # -- collection ------------------------------------------------------------------
    def poll_once(self) -> int:
        """Fetch every collected camera once; returns the number of trigger lines written."""
        written = 0
        for camera in self.cameras():
            try:
                written += self._poll_camera(camera)
            except Exception as error:  # noqa: BLE001 - a missing camera must not stop the others
                state = self._state.setdefault(camera["id"], {})
                message = str(error)
                if state.get("last_error") != message and self.journal is not None:
                    self.journal("trigger_collector_error", camera_registry_id=camera["id"], error=message)
                state["last_error"] = message
        return written

    def _poll_camera(self, camera: dict[str, Any]) -> int:
        state = self._state.setdefault(camera["id"], {"boot_id": None, "since": 0, "written": set()})
        lock = self.lock_for(camera["id"]) if self.lock_for is not None else None
        if lock is not None and not lock.acquire(timeout=5):
            return 0  # the camera is busy (a poll or a config push); try next time
        try:
            data = self.fetch(camera["url"], state["since"] if state.get("boot_id") else 0)
            if isinstance(data, dict) and state.get("boot_id") and data.get("boot_id") != state["boot_id"] \
                    and state["since"]:
                data = self.fetch(camera["url"], 0)  # rebooted: sequence numbers restarted at 1
        finally:
            if lock is not None:
                lock.release()
        now = self.clock()
        if not isinstance(data, dict) or not isinstance(data.get("events"), list):
            raise ValueError("camera returned no trigger log")
        boot_id = data.get("boot_id")
        if boot_id != state.get("boot_id"):
            state.update(boot_id=boot_id, since=0, written=set())  # rebooted: sequence numbers restart
        state["last_error"] = None
        now_boot_ms = data.get("now_boot_ms")
        coalesce_ms = int(data.get("coalesce_ms") or 2000)
        events = sorted((e for e in data["events"] if isinstance(e, dict)), key=lambda e: e.get("first_seq", 0))
        lines: list[dict[str, Any]] = []
        for index, event in enumerate(events):
            key = event.get("first_seq")
            if key in state["written"]:
                continue
            newest = index == len(events) - 1
            if (newest and isinstance(now_boot_ms, int) and isinstance(event.get("last_boot_ms"), int)
                    and now_boot_ms - event["last_boot_ms"] <= coalesce_ms):
                continue  # may still grow; written once it has settled
            start, end, source = self._event_times(event, data, now)
            lines.append({
                "kind": "trigger", "camera_id": data.get("camera_id"), "camera_registry_id": camera["id"],
                "camera_name": camera.get("name"), "boot_id": boot_id,
                "first_seq": event.get("first_seq"), "last_seq": event.get("last_seq"),
                "triggers": event.get("triggers"), "time_utc": _iso(start), "end_utc": _iso(end),
                "time_source": source, "peak_changed_fraction": event.get("peak_changed_fraction"),
                "upload_enabled": event.get("upload_enabled"), "regions": event.get("regions") or [],
                "frames_uploaded": event.get("frames_uploaded"),
            })
            state["written"].add(key)
            state["since"] = max(state["since"], int(event.get("last_seq") or 0))
        lines.append({"kind": "status", "time_utc": _iso(now), "camera_id": data.get("camera_id"),
                      "camera_registry_id": camera["id"], "dark": data.get("motion_dark"),
                      "luma": data.get("motion_roi_luma"), "motion_upload": data.get("motion_upload"),
                      "events_dropped": data.get("events_dropped")})
        self._append(lines)
        triggers = [line for line in lines if line["kind"] == "trigger"]
        with self._lock:
            counts = self._counts.setdefault(camera["id"], deque())
            for line in triggers:
                counts.append(datetime.fromisoformat(line["time_utc"].replace("Z", "+00:00")).timestamp())
            while counts and counts[0] < now - KEEP_COUNT_SECONDS:
                counts.popleft()
        return len(triggers)

    @staticmethod
    def _event_times(event: dict[str, Any], data: dict[str, Any], now: float) -> tuple[float, float, str]:
        duration = max(0, int(event.get("last_boot_ms") or 0) - int(event.get("first_boot_ms") or 0)) / 1000
        if isinstance(event.get("first_time_unix_ms"), (int, float)) and event["first_time_unix_ms"] > 0:
            start = event["first_time_unix_ms"] / 1000
            return start, start + duration, "camera_clock"
        age = max(0, int(data.get("now_boot_ms") or 0) - int(event.get("first_boot_ms") or 0)) / 1000
        start = now - age
        return start, start + duration, "hub_estimate"

    def _append(self, lines: list[dict[str, Any]]) -> None:
        if not lines:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.log_path.open("a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(json.dumps(line, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # -- reporting -------------------------------------------------------------------
    def counts_since(self, since: float) -> dict[str, int]:
        with self._lock:
            return {camera: sum(1 for t in times if t >= since) for camera, times in self._counts.items()}

    def describe(self) -> dict[str, Any]:
        return {camera: {"boot_id": state.get("boot_id"), "since": state.get("since"),
                         "last_error": state.get("last_error")}
                for camera, state in self._state.items()}
