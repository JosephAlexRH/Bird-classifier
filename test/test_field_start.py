"""Field-start behaviour: waiting for cameras, capture errors in the run log, RTC time."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.capture_storage import CaptureStore
from server.hub_clock import HubClock
from server.pi_motion import (STARTUP_GRACE_SECONDS, CameraFetchError, MotionService,
                              StorageLowError)
from test.test_pi_motion import jpeg, metadata
from test.test_run_log_and_clock import FakeTime


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class WaitingForCameraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = CaptureStore(Path(self.temp.name))
        self.clock = Clock()
        self.journal: list[tuple[str, dict]] = []
        self.fetch_error: Exception | None = OSError("timed out")

        def fetcher(*_a, **_k):
            if self.fetch_error is not None:
                raise self.fetch_error
            return jpeg(np.zeros((120, 160, 3), np.uint8)), metadata()

        self.service = MotionService(
            "http://camera", self.store, object(), collection_mode=True, fetcher=fetcher,
            monotonic=self.clock, camera_registry_id="cam_a", camera_name="Feeder",
            journal=lambda kind, **fields: self.journal.append((kind, fields)))
        # As start() does, without the threads.
        self.service.started_at = self.clock()
        self.service.waiting_for_camera = True

    def tearDown(self):
        self.temp.cleanup()

    def poll(self):
        try:
            self.service._collection_capture_once()
        except Exception as error:  # noqa: BLE001 - mirrors the capture loop
            self.service._capture_failed(error)
        else:
            self.service._capture_succeeded()

    def test_fetch_failure_is_wrapped(self):
        with self.assertRaises(CameraFetchError) as raised:
            self.service._collection_capture_once()
        self.assertEqual(str(raised.exception), "timed out")

    def test_camera_not_up_yet_is_waiting_not_an_error(self):
        for _ in range(6):
            self.poll()
            self.clock.now += 10
        state = self.service.describe()
        self.assertTrue(state["waiting_for_camera"])
        self.assertEqual(state["waiting_failures"], 6)
        self.assertEqual(state["capture_failures"], 0)
        self.assertEqual(state["failures"], 0)
        self.assertIsNone(state["last_capture_error"])
        self.assertEqual(state["last_wait_reason"], "timed out")
        # One run-log line for the whole wait, not one per poll.
        self.assertEqual([kind for kind, _ in self.journal], ["camera_waiting"])
        self.assertEqual(self.journal[0][1]["camera_registry_id"], "cam_a")

        self.fetch_error = None
        self.poll()
        state = self.service.describe()
        self.assertFalse(state["waiting_for_camera"])
        self.assertEqual(state["frames_captured"], 1)
        kind, fields = self.journal[-1]
        self.assertEqual(kind, "capture_recovered")
        self.assertEqual(fields["failures_in_a_row"], 6)
        self.assertTrue(fields["after_waiting"])

    def test_still_failing_after_the_grace_period_is_an_error(self):
        self.poll()
        self.clock.now += STARTUP_GRACE_SECONDS + 1
        self.poll()
        self.poll()
        state = self.service.describe()
        self.assertFalse(state["waiting_for_camera"])
        self.assertEqual(state["capture_failures"], 2)
        self.assertEqual(state["last_capture_error"], "timed out")
        self.assertEqual([kind for kind, _ in self.journal], ["camera_waiting", "capture_error"])

    def test_failure_after_a_frame_is_an_error_at_once(self):
        self.fetch_error = None
        self.poll()
        self.fetch_error = OSError("connection refused")
        self.poll()
        state = self.service.describe()
        self.assertEqual(state["capture_failures"], 1)
        self.assertEqual(state["last_capture_error"], "connection refused")
        self.assertEqual(self.journal[-1][0], "capture_error")
        self.assertEqual(self.journal[-1][1]["error"], "connection refused")

    def test_full_drive_is_never_waiting(self):
        self.service._capture_failed(StorageLowError("Collection paused: less than 256 MiB free storage"))
        state = self.service.describe()
        self.assertFalse(state["waiting_for_camera"])
        self.assertEqual(state["capture_failures"], 1)
        self.assertEqual(self.journal[-1][0], "capture_error")

    def test_new_message_is_logged_again(self):
        self.clock.now += STARTUP_GRACE_SECONDS + 1
        self.poll()
        self.poll()
        self.fetch_error = OSError("HTTP 500")
        self.poll()
        errors = [fields["error"] for kind, fields in self.journal if kind == "capture_error"]
        self.assertEqual(errors, ["timed out", "HTTP 500"])

    def test_journal_failure_never_stops_capture(self):
        def broken(*_a, **_k):
            raise RuntimeError("disk gone")
        self.service.journal = broken
        self.poll()  # must not raise
        self.assertTrue(self.service.describe()["waiting_for_camera"])


class RtcClockTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.file = Path(self.temporary.name) / "hub_clock.json"
        self.time = FakeTime()
        self.journal: list[tuple[str, dict]] = []

    def tearDown(self):
        self.temporary.cleanup()

    def make(self, rtc=True, boot="boot-1"):
        return HubClock(self.file, clock=self.time, ntp_synced=lambda: False,
                        set_system_time=self.time.step, boot_id=lambda: boot,
                        journal=lambda kind, **fields: self.journal.append((kind, fields)),
                        rtc_set_clock=lambda: rtc)

    def test_rtc_set_time_is_trusted_without_a_phone(self):
        clock = self.make()
        self.assertEqual(clock.state()["source"], "rtc")
        self.assertTrue(clock.state()["trusted"])
        self.assertTrue(clock.reply_fields()["server_time_trusted"])

    def test_without_rtc_still_unverified(self):
        self.assertEqual(self.make(rtc=False).state()["source"], "unverified")

    def test_rtc_that_lost_time_is_not_trusted(self):
        self.file.write_text(json.dumps({"last_seen_unix": self.time.now + 3600, "boot_id": "old"}))
        clock = self.make(boot="boot-2")
        self.assertEqual(clock.state()["source"], "unverified")
        self.assertEqual(self.journal[0][0], "clock_restored")

    def test_unset_rtc_reading_2000_is_not_trusted(self):
        self.time.now = 946_684_800  # 2000-01-01, an RTC that was never set
        self.assertEqual(self.make().state()["source"], "unverified")

    def test_phone_still_corrects_a_drifted_rtc(self):
        clock = self.make()
        result = clock.offer_reference((self.time.now + 30) * 1000)
        self.assertTrue(result["applied"] and result["stepped"])
        self.assertEqual(clock.state()["source"], "reference")

    def test_rtc_detector_error_is_ignored(self):
        def broken():
            raise OSError("no sysfs")
        clock = HubClock(self.file, clock=self.time, ntp_synced=lambda: False,
                         boot_id=lambda: "b", rtc_set_clock=broken)
        self.assertEqual(clock.state()["source"], "unverified")


if __name__ == "__main__":
    unittest.main()
