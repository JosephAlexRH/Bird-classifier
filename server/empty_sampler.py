"""Hub side of a camera that finds motion itself (plan A4).

A camera-owned camera uploads its own motion bursts, so the hub does not poll
it. It still needs negatives and a view of the scene when nothing moves: this
worker takes one frame with GET /capture whenever the camera has gone
``empty_sample_seconds`` without an upload or a sample, and hands it to
``save`` (which stores it like an upload and queues inference).

It stands in for MotionService in the hub's per-camera worker table, so it has
the same start/stop/describe surface and the attributes the hub inspects
(camera_url, expected_camera_id, camera_name, running).
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

CHECK_SECONDS = 5.0


DISARMED_ERROR = ("Camera owns motion but its motion detection is off, so nothing is being captured. "
                  "Arm it (POST /mode {\"mode\": \"motion\"}, or set motion_enabled: true), or switch the "
                  "camera to Pi-owned capture.")


class EmptySceneSampler:
    owner = "camera"

    def __init__(
        self,
        camera_url: str,
        *,
        camera_registry_id: str,
        camera_name: str,
        expected_camera_id: str | None,
        empty_sample_seconds: float,
        fetch: Callable[[str], tuple[bytes, str | None]],
        save: Callable[[bytes, str | None], dict[str, Any]],
        camera_lock: threading.Lock | None = None,
        clock: Callable[[], float] = time.monotonic,
        check_seconds: float = CHECK_SECONDS,
        reported_owner: Callable[[], str | None] = lambda: None,
        reported_armed: Callable[[], bool | None] = lambda: None,
        is_dark: Callable[[], bool] = lambda: False,
    ) -> None:
        self.camera_url = camera_url
        self.camera_registry_id = camera_registry_id
        self.camera_name = camera_name
        self.expected_camera_id = expected_camera_id
        self.empty_sample_seconds = empty_sample_seconds
        self._fetch = fetch
        self._save = save
        self._camera_lock = camera_lock
        self._clock = clock
        self._check_seconds = check_seconds
        self._reported_owner = reported_owner
        self._reported_armed = reported_armed
        self._is_dark = is_dark
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self.running = False
        self.started_at: float | None = None
        self.last_upload_at: float | None = None
        self.last_sample_at: float | None = None
        self.samples_taken = 0
        self.uploads_seen = 0
        self.last_error: str | None = None

    # --------------------------------------------------------------- control
    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.started_at = self._clock()
        self.running = True
        self._thread = threading.Thread(target=self._run, name=f"empty-sampler-{self.camera_registry_id}",
                                        daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 10) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        self.running = False

    def note_upload(self) -> None:
        """The camera uploaded a frame: the scene was not empty just now."""
        with self._state_lock:
            self.last_upload_at = self._clock()
            self.uploads_seen += 1

    # ------------------------------------------------------------- sampling
    def sample_due(self) -> bool:
        if self.empty_sample_seconds <= 0 or self._is_dark():
            return False  # no black night samples: the camera reports its darkness gate on
        with self._state_lock:
            reference = max(t for t in (self.started_at, self.last_upload_at, self.last_sample_at)
                            if t is not None)
        return self._clock() - reference >= self.empty_sample_seconds

    def sample_once(self) -> bool:
        lock = self._camera_lock
        if lock is not None and not lock.acquire(timeout=20):
            self.last_error = "camera busy"
            return False
        try:
            image, metadata_header = self._fetch(self.camera_url)
            self._save(image, metadata_header)
            with self._state_lock:
                self.last_sample_at = self._clock()
                self.samples_taken += 1
            self.last_error = None
            return True
        except Exception as error:  # noqa: BLE001 - try again at the next check
            self.last_error = str(error)
            with self._state_lock:
                # Back off a full interval rather than hammering an unreachable camera.
                self.last_sample_at = self._clock()
            return False
        finally:
            if lock is not None:
                lock.release()

    def _run(self) -> None:
        while not self._stop.wait(self._check_seconds):
            if self.sample_due():
                self.sample_once()
        self.running = False

    def describe(self) -> dict[str, Any]:
        now = self._clock()
        with self._state_lock:
            since_upload = None if self.last_upload_at is None else round(now - self.last_upload_at, 1)
            since_sample = None if self.last_sample_at is None else round(now - self.last_sample_at, 1)
            armed = self._reported_armed()
            # A camera that owns motion but has it switched off captures nothing, and the
            # hub is not polling it either: say so instead of looking healthy.
            error = DISARMED_ERROR if armed is False else self.last_error
            return {
                "running": self.running,
                "camera_id": self.expected_camera_id,
                "capture_owner": "camera",
                "camera_reported_owner": self._reported_owner(),
                "camera_motion_armed": armed,
                "dark": bool(self._is_dark()),
                "polling": False,
                "empty_sample_seconds": self.empty_sample_seconds,
                "uploads_seen": self.uploads_seen,
                "frames_captured": self.uploads_seen + self.samples_taken,
                "seconds_since_upload": since_upload,
                "empty_samples_taken": self.samples_taken,
                "seconds_since_empty_sample": since_sample,
                "last_error": error,
            }
