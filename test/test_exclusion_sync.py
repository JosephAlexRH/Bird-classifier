"""Hub-to-camera ignore-zone sync (plan A2): server/exclusion_sync.py and its wiring."""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from server.exclusion_sync import ExclusionSync, zones_equal
from server.raspberry_pi_server import create_app
from test.test_hub_settings import Engine, Service

ZONE = {"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0}
CAMERA = {"id": "cam-1", "url": "http://cam.local", "enabled": True}


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ExclusionSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.desired: list = [ZONE]
        self.posts: list = []
        self.fail = False
        self.logged: list = []
        self.clock = FakeClock()

        def post(camera, payload):
            if self.fail:
                raise OSError("camera unreachable")
            self.posts.append((camera["id"], payload))

        self.sync = ExclusionSync(lambda _id: list(self.desired), post, retry_seconds=30,
                                  clock=self.clock, background=False,
                                  log=lambda kind, **fields: self.logged.append(fields))

    def test_zones_equal_tolerates_float32_rounding(self) -> None:
        self.assertTrue(zones_equal([ZONE], [{"x": 0, "y": 0, "width": 0.50000006, "height": 0.99999994}]))
        self.assertFalse(zones_equal([ZONE], [{**ZONE, "width": 0.51}]))
        self.assertFalse(zones_equal([ZONE], []))
        self.assertFalse(zones_equal([ZONE], [{"x": 0}]))
        self.assertTrue(zones_equal([], []))

    def test_old_firmware_without_report_is_left_alone(self) -> None:
        self.assertEqual(self.sync.observe(CAMERA, None), "unsupported")
        self.assertEqual(self.posts, [])

    def test_matching_zones_are_not_pushed(self) -> None:
        self.assertEqual(self.sync.observe(CAMERA, [dict(ZONE)]), "in_sync")
        self.assertEqual(self.posts, [])

    def test_different_zones_push_hub_zones(self) -> None:
        self.assertEqual(self.sync.observe(CAMERA, []), "pushing")
        self.assertEqual(self.posts, [("cam-1", {"motion_exclusions": [ZONE]})])
        self.assertTrue(self.logged[-1]["ok"])

    def test_empty_hub_list_clears_camera_zones(self) -> None:
        self.desired = []
        self.sync.observe(CAMERA, [ZONE])
        self.assertEqual(self.posts, [("cam-1", {"motion_exclusions": []})])

    def test_failed_push_is_retried_after_interval_only(self) -> None:
        self.fail = True
        self.assertEqual(self.sync.observe(CAMERA, []), "pushing")
        self.assertFalse(self.logged[-1]["ok"])
        self.fail = False
        self.clock.now += 15
        self.assertEqual(self.sync.observe(CAMERA, []), "waiting")
        self.assertEqual(self.posts, [])
        self.clock.now += 16
        self.assertEqual(self.sync.observe(CAMERA, []), "pushing")
        self.assertEqual(len(self.posts), 1)

    def test_in_sync_heartbeat_resets_retry_window(self) -> None:
        self.sync.observe(CAMERA, [])
        self.sync.observe(CAMERA, [ZONE])  # camera applied it
        self.assertEqual(self.sync.observe(CAMERA, []), "pushing")  # changed by hand again: no wait
        self.assertEqual(len(self.posts), 2)

    def test_push_now_ignores_retry_window(self) -> None:
        self.sync.observe(CAMERA, [])
        self.assertEqual(self.sync.push_now(CAMERA), "pushing")
        self.assertEqual(len(self.posts), 2)


def heartbeat(zones=None):
    payload = {"camera_id": "esp32cam-aabbccdd0001", "boot_id": "boot-a", "camera_model": "OV5640",
               "ip": "192.168.1.50", "uptime_s": 60,
               "boot": {"number_since_power_on": 1, "reset_reason": "power_on"}, "events": []}
    if zones is not None:
        payload["camera"] = {"mode": "motion", "motion_exclusions": zones}
    return payload


class HubWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.posts: list = []
        self.posted = threading.Event()

        def post(camera, payload):
            self.posts.append((camera["url"], payload))
            self.posted.set()

        self.app = create_app(Path(self.temp.name) / "captures", inference_engine=Engine(),
                              collection_mode=True, manage_motion_services=True,
                              motion_service_factory=Service, camera_config_poster=post)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.app.config["CLEANUP"]()
        self.app.config["HUB_STATUS_LOGGER"].stop()
        self.temp.cleanup()

    def camera_id(self) -> str:
        return self.client.get("/api/cameras").get_json()["cameras"][0]["id"]

    def test_heartbeats_in_sync_or_from_old_firmware_post_nothing(self) -> None:
        self.assertEqual(self.client.post("/api/heartbeat", json=heartbeat([])).status_code, 200)
        self.assertEqual(self.client.post("/api/heartbeat", json=heartbeat(None)).status_code, 200)
        self.assertFalse(self.posted.wait(0.3))

    def test_saving_zones_in_dashboard_pushes_them_to_the_camera(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat([]))
        response = self.client.post(f"/api/cameras/{self.camera_id()}/pipeline", json={"exclusions": [ZONE]})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.posted.wait(5))
        self.assertEqual(self.posts, [("http://192.168.1.50", {"motion_exclusions": [ZONE]})])

    def test_heartbeat_reporting_other_zones_gets_the_hub_zones(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat([]))
        self.client.post(f"/api/cameras/{self.camera_id()}/pipeline", json={"exclusions": [ZONE]})
        self.assertTrue(self.posted.wait(5))
        self.posted.clear()
        self.client.post("/api/heartbeat", json=heartbeat([ZONE]))  # applied: nothing to do
        self.assertFalse(self.posted.wait(0.3))
        self.assertEqual(len(self.posts), 1)


if __name__ == "__main__":
    unittest.main()
