"""Plan Part B: trigger-only cameras beside Pi polling, the hub's trigger log, and the report."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from server.pi_motion import pollable_motion_owner
from server.raspberry_pi_server import create_app
from server.shadow_report import Trigger, build_report, load_pi_bird_frames, load_trigger_log, main, summarise
from server.trigger_collector import TriggerCollector
from test.test_capture_owner import heartbeat
from test.test_hub_settings import Engine, Service

UTC = timezone.utc
NY = ZoneInfo("America/New_York")
T0 = datetime(2026, 12, 7, 15, 0, tzinfo=UTC).timestamp()  # 10:00 in New York


class PollOwnerTests(unittest.TestCase):
    def test_pi_and_trigger_only_cameras_may_be_polled(self) -> None:
        self.assertTrue(pollable_motion_owner({"owner": "pi"}))
        self.assertTrue(pollable_motion_owner({"owner": "firmware", "upload": False}))
        self.assertFalse(pollable_motion_owner({"owner": "firmware", "upload": True}))
        self.assertFalse(pollable_motion_owner({"owner": "firmware"}))  # older firmware: unknown


class HubShadowTests(unittest.TestCase):
    def test_trigger_only_camera_keeps_the_pi_poller_and_its_triggers_are_collected(self) -> None:
        fetched = []

        def fetch(url, since):
            fetched.append((url, since))
            return {"camera_id": "esp32cam-aabbccdd0001", "boot_id": "b1", "now_boot_ms": 60000,
                    "coalesce_ms": 2000, "motion_dark": False, "motion_roi_luma": 90.0, "motion_upload": False,
                    "events": [{"first_seq": 1, "last_seq": 2, "triggers": 2, "first_boot_ms": 10000,
                                "last_boot_ms": 11000, "first_time_unix_ms": None,
                                "peak_changed_fraction": 0.1, "upload_enabled": False, "regions": []}]}

        with tempfile.TemporaryDirectory() as temporary:
            app = create_app(Path(temporary) / "captures", inference_engine=Engine(), collection_mode=True,
                             manage_motion_services=True, motion_service_factory=Service,
                             camera_config_poster=lambda *_: None, trigger_fetcher=fetch,
                             trigger_poll_seconds=3600)
            self.addCleanup(app.config["HUB_STATUS_LOGGER"].stop)
            self.addCleanup(app.config["CLEANUP"])
            client = app.test_client()
            client.post("/api/heartbeat", json=heartbeat(
                {"motion_owner": "firmware", "motion_enabled": True, "motion_upload": False}))
            camera_id = client.get("/api/cameras").get_json()["cameras"][0]["id"]
            self.assertIsInstance(app.config["MOTION_SERVICES"][camera_id], Service)  # the Pi still polls
            owners = client.get("/api/hub/settings").get_json()["capture_owners"][camera_id]
            self.assertEqual((owners["camera_reports"], owners["effective"]), ("shadow", "pi"))
            self.assertEqual(app.config["TRIGGER_COLLECTOR"].poll_once(), 1)
            row = client.get("/api/hub/fleet?since=0").get_json()["cameras"][0]
            self.assertEqual(row["camera_triggers"], 1)
            self.assertEqual(row["capture_owner"], "shadow")
            log = (Path(temporary) / "captures" / "motion_triggers.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line)["kind"] for line in log], ["trigger", "status"])


class FakeCamera:
    def __init__(self) -> None:
        self.boot_id = "boot-a"
        self.now_ms = 100000
        self.events: list[dict] = []
        self.calls: list[int] = []

    def event(self, first, last, start_ms, end_ms, unix_ms=None):
        self.events.append({"first_seq": first, "last_seq": last, "triggers": last - first + 1,
                            "first_boot_ms": start_ms, "last_boot_ms": end_ms, "first_time_unix_ms": unix_ms,
                            "peak_changed_fraction": 0.2, "upload_enabled": False,
                            "regions": [{"x": 0.1, "y": 0.1, "width": 0.1, "height": 0.1, "changed_pixels": 9}]})

    def fetch(self, url, since):
        self.calls.append(since)
        return {"camera_id": "esp32cam-x", "boot_id": self.boot_id, "now_boot_ms": self.now_ms,
                "coalesce_ms": 2000, "motion_dark": False, "motion_roi_luma": 80.0, "motion_upload": False,
                "events": [e for e in self.events if e["last_seq"] > since]}


class TriggerCollectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "motion_triggers.jsonl"
        self.camera = FakeCamera()
        self.now = [T0]
        self.collector = TriggerCollector(self.path, lambda: [{"id": "cam-1", "url": "http://cam", "name": "C"}],
                                          fetch=self.camera.fetch, clock=lambda: self.now[0])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def lines(self, kind="trigger"):
        return [json.loads(line) for line in self.path.read_text().splitlines() if json.loads(line)["kind"] == kind]

    def test_settled_events_are_written_once_with_hub_estimated_times(self) -> None:
        self.camera.event(1, 3, 40000, 41500)
        self.camera.event(4, 4, 99000, 99000)  # newest and within 2 s: may still grow
        self.assertEqual(self.collector.poll_once(), 1)
        first = self.lines()[0]
        self.assertEqual((first["first_seq"], first["time_source"]), (1, "hub_estimate"))
        self.assertEqual(first["time_utc"], datetime.fromtimestamp(T0 - 60, UTC).isoformat().replace("+00:00", "Z"))
        self.assertEqual(first["end_utc"], datetime.fromtimestamp(T0 - 58.5, UTC).isoformat().replace("+00:00", "Z"))
        self.camera.now_ms = 105000
        self.now[0] += 5
        self.assertEqual(self.collector.poll_once(), 1)  # event 4 has settled
        self.assertEqual(self.camera.calls[-1], 3)  # asks only for events after the last written one
        self.assertEqual(self.collector.poll_once(), 0)  # nothing new
        self.assertEqual([line["first_seq"] for line in self.lines()], [1, 4])
        self.assertEqual(len(self.lines("status")), 3)
        self.assertEqual(self.collector.counts_since(0), {"cam-1": 2})

    def test_camera_clock_is_used_when_synced(self) -> None:
        self.camera.event(1, 1, 50000, 50000, unix_ms=int(T0 * 1000) - 7000)
        self.collector.poll_once()
        self.assertEqual(self.lines()[0]["time_source"], "camera_clock")

    def test_a_reboot_restarts_the_sequence(self) -> None:
        self.camera.event(5, 5, 50000, 50000)
        self.collector.poll_once()
        self.camera.boot_id, self.camera.events = "boot-b", []
        self.camera.event(1, 1, 20000, 20000)
        self.assertEqual(self.collector.poll_once(), 1)
        self.assertEqual([(l["boot_id"], l["first_seq"]) for l in self.lines()], [("boot-a", 5), ("boot-b", 1)])

    def test_unreachable_camera_is_journalled_once(self) -> None:
        journal = []

        def broken(url, since):
            raise OSError("no route to host")

        collector = TriggerCollector(self.path, lambda: [{"id": "cam-1", "url": "http://cam"}], fetch=broken,
                                     journal=lambda kind, **fields: journal.append(kind))
        collector.poll_once()
        collector.poll_once()
        self.assertEqual(journal, ["trigger_collector_error"])


class ShadowReportTests(unittest.TestCase):
    def test_recall_empty_triggers_latency_and_daylight(self) -> None:
        frames = {"cam": [T0 + 100, T0 + 102, T0 + 104, T0 + 1000, T0 + 1002]}  # two visits
        triggers = [Trigger("cam", T0 + 98, T0 + 99), Trigger("cam", T0 + 3000, T0 + 3001),
                    Trigger("other", T0 + 100, T0 + 101)]
        status = [{"camera": "cam", "time": T0 + 60 * i, "dark": i >= 50} for i in range(60)]
        report = build_report(triggers, status, frames, gap=60, window=5, empty_window=10, zone=NY)
        summary = summarise(report, NY)
        self.assertEqual((summary["bird_visits"], summary["visits_with_trigger"]), (2, 1))
        self.assertEqual(summary["visit_recall"], 0.5)
        self.assertEqual(summary["empty_triggers"], 2)  # the late one and the other camera's
        self.assertEqual(summary["latency_seconds"]["median"], -2.0)  # camera fired 2 s before the Pi saw it
        self.assertAlmostEqual(summary["light_hours"], 50 / 60, places=2)
        hour = summary["hours"][0]
        self.assertEqual((hour["date"], hour["hour"], hour["dusk_or_dawn"]), ("2026-12-07", 10, True))
        self.assertEqual(summary["missed_visits"][0]["frames"], 2)
        self.assertEqual(summary["per_camera"]["cam"]["longest_visit_minutes"], 0.1)  # 4 s
        self.assertEqual(summary["trigger_time_sources"], {"unknown": 3})

    def test_reads_the_hub_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            day = root / "2026" / "12" / "07"
            day.mkdir(parents=True)

            def capture(seconds, source, is_bird):
                stamp = datetime.fromtimestamp(T0 + seconds, UTC)
                capture_id = f"capture_{stamp:%Y%m%dT%H%M%S}_000000Z_{seconds:08x}"
                (day / f"{capture_id}.json").write_text(json.dumps(
                    {"source": source, "camera_id": "cam", "capture_id": capture_id}))
                (day / f"{capture_id}.inference.json").write_text(json.dumps(
                    {"status": "complete", "is_bird": is_bird}))

            capture(100, "pi_motion_poll", True)
            capture(102, "pi_motion_poll", False)
            capture(104, "motion", True)  # a camera upload is not the reference
            frames = load_pi_bird_frames(root, T0, T0 + 3600)
            self.assertEqual(frames, {"cam": [T0 + 100]})
            log = root / "motion_triggers.jsonl"
            iso = lambda s: datetime.fromtimestamp(T0 + s, UTC).isoformat().replace("+00:00", "Z")
            log.write_text("\n".join(json.dumps(row) for row in [
                {"kind": "trigger", "camera_id": "cam", "boot_id": "b", "first_seq": 1, "time_utc": iso(99),
                 "end_utc": iso(99)},
                {"kind": "trigger", "camera_id": "cam", "boot_id": "b", "first_seq": 1, "time_utc": iso(99),
                 "end_utc": iso(99)},  # a duplicate line
                {"kind": "status", "camera_id": "cam", "time_utc": iso(90), "dark": False}]) + "\n")
            triggers, status = load_trigger_log(log, T0, T0 + 3600)
            self.assertEqual((len(triggers), len(status)), (1, 1))
            out = root / "report.json"
            self.assertEqual(main([str(root), "--since", "2026-12-07", "--until", "2026-12-08",
                                   "--json", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["visit_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
