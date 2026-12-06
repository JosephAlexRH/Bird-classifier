"""Keep each camera's firmware ignore zones equal to the hub's (plan A2).

The hub stores per-camera ignore zones (hub_settings per_camera.exclusions) and
uses them for Pi-side motion. Cameras that find motion themselves mask the same
zones through their ``motion_exclusions`` setting. Firmware that supports it
reports its current zones in every heartbeat (``camera.motion_exclusions``);
when they differ from the hub's, the hub posts the hub's zones to the camera's
``/config``. The hub is the source of truth: zones set on a camera by hand are
replaced, and an empty hub list clears them.

Heartbeats arrive every 15 s, so a push that fails (camera busy, flaky Wi-Fi)
is retried on a later heartbeat, at most once per ``retry_seconds``. Saving
zones in the dashboard pushes at once without waiting for a heartbeat.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

# Firmware stores the rectangles as float32.
TOLERANCE = 1e-4
ZONE_KEYS = ("x", "y", "width", "height")


def zones_equal(first: Any, second: Any) -> bool:
    if not isinstance(first, list) or not isinstance(second, list) or len(first) != len(second):
        return False
    for a, b in zip(first, second):
        try:
            if any(not math.isclose(float(a[key]), float(b[key]), abs_tol=TOLERANCE) for key in ZONE_KEYS):
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


class ExclusionSync:
    def __init__(
        self,
        desired: Callable[[str], list[dict[str, float]]],
        post: Callable[[dict[str, Any], dict[str, Any]], None],
        *,
        retry_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        background: bool = True,
        log: Callable[..., None] | None = None,
    ) -> None:
        self._desired = desired
        self._post = post
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._background = background
        self._log = log or (lambda *_args, **_kwargs: None)
        self._lock = threading.Lock()
        self._last_attempt: dict[str, float] = {}
        self._in_flight: set[str] = set()

    def observe(self, camera: dict[str, Any], reported: Any) -> str:
        """Called for each heartbeat of a registered camera.

        Returns "unsupported" (firmware does not report zones), "in_sync",
        "in_flight", "waiting" (retry interval not over) or "pushing".
        """
        if not isinstance(reported, list):
            return "unsupported"
        wanted = self._desired(camera["id"])
        if zones_equal(reported, wanted):
            with self._lock:
                self._last_attempt.pop(camera["id"], None)
            return "in_sync"
        with self._lock:
            if camera["id"] in self._in_flight:
                return "in_flight"
            last = self._last_attempt.get(camera["id"])
            if last is not None and self._clock() - last < self._retry_seconds:
                return "waiting"
        return self._start(camera, wanted, "heartbeat")

    def push_now(self, camera: dict[str, Any]) -> str:
        """Push immediately, e.g. after the zones were saved in the dashboard."""
        return self._start(camera, self._desired(camera["id"]), "settings")

    def _start(self, camera: dict[str, Any], wanted: list[dict[str, float]], reason: str) -> str:
        with self._lock:
            if camera["id"] in self._in_flight:
                return "in_flight"
            self._in_flight.add(camera["id"])
            self._last_attempt[camera["id"]] = self._clock()
        if self._background:
            threading.Thread(target=self._push, args=(camera, wanted, reason),
                             name="exclusion-sync", daemon=True).start()
        else:
            self._push(camera, wanted, reason)
        return "pushing"

    def _push(self, camera: dict[str, Any], wanted: list[dict[str, float]], reason: str) -> None:
        try:
            self._post(camera, {"motion_exclusions": wanted})
            self._log("exclusion_sync", camera_registry_id=camera["id"], zones=len(wanted),
                      reason=reason, ok=True)
        except Exception as error:  # noqa: BLE001 - retried on a later heartbeat
            self._log("exclusion_sync", camera_registry_id=camera["id"], zones=len(wanted),
                      reason=reason, ok=False, error=str(error))
        finally:
            with self._lock:
                self._in_flight.discard(camera["id"])
