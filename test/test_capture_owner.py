"""Plan A4: per-camera capture owner, and the empty-scene sampler for camera-owned cameras."""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from server.empty_sampler import EmptySceneSampler
from server.hub_settings import HubSettings
from server.raspberry_pi_server import create_app
from test.test_hub_settings import Engine, Service

HARDWARE_ID = "esp32cam-aabbccdd0001"


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class EmptySceneSamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.saved: list = []
        self.fail = False

        def fetch(url):
            if self.fail:
                raise OSError("no route to host")
            return b"jpeg", '{"source": "preview"}'

        self.sampler = EmptySceneSampler(
            "http://cam.local", camera_registry_id="cam-1", camera_name="Feeder",
            expected_camera_id=HARDWARE_ID, empty_sample_seconds=300, fetch=fetch,
            save=lambda image, header: self.saved.append((image, header)) or {}, clock=self.clock)
        self.sampler.started_at = self.clock.now

    def test_sample_due_after_quiet_interval(self) -> None:
        self.assertFalse(self.sampler.sample_due())
        self.clock.now += 300
        self.assertTrue(self.sampler.sample_due())
        self.assertTrue(self.sampler.sample_once())
        self.assertEqual(self.saved, [(b"jpeg", '{"source": "preview"}')])
        self.assertFalse(self.sampler.sample_due())  # the interval restarts from the sample

    def test_uploads_postpone_the_sample(self) -> None:
        self.clock.now += 250
        self.sampler.note_upload()
        self.clock.now += 100
        self.assertFalse(self.sampler.sample_due())
        self.clock.now += 200
        self.assertTrue(self.sampler.sample_due())
        self.assertEqual(self.sampler.describe()["uploads_seen"], 1)

    def test_zero_interval_never_samples(self) -> None:
        self.sampler.empty_sample_seconds = 0
        self.clock.now += 10_000
        self.assertFalse(self.sampler.sample_due())

    def test_failed_sample_backs_off_a_full_interval(self) -> None:
        self.fail = True
        self.clock.now += 300
        self.assertFalse(self.sampler.sample_once())
        self.assertIn("no route", self.sampler.describe()["last_error"])
        self.clock.now += 100
        self.assertFalse(self.sampler.sample_due())
        self.clock.now += 200
        self.assertTrue(self.sampler.sample_due())

    def test_describe_marks_no_polling(self) -> None:
        state = self.sampler.describe()
        self.assertEqual(state["capture_owner"], "camera")
        self.assertFalse(state["polling"])
        self.assertEqual(state["camera_id"], HARDWARE_ID)


class CaptureOwnerSettingTests(unittest.TestCase):
    def test_capture_owner_is_validated_and_auto_is_not_stored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "hub_settings.json"
            settings = HubSettings(path, {})
            self.assertEqual(settings.camera_capture_owner("cam-1"), "auto")
            settings.save(settings.propose({"capture_owner": "camera"}, camera_id="cam-1"))
            self.assertEqual(HubSettings(path, {}).camera_capture_owner("cam-1"), "camera")
            settings.save(settings.propose({"capture_owner": "auto"}, camera_id="cam-1"))
            self.assertNotIn("cam-1", settings.snapshot()["per_camera"])
            with self.assertRaises(ValueError):
                settings.propose({"capture_owner": "laptop"}, camera_id="cam-1")


def heartbeat(camera_state=None):
    payload = {"camera_id": HARDWARE_ID, "boot_id": "boot-a", "camera_model": "OV5640",
               "ip": "192.168.4.108", "uptime_s": 60,
               "boot": {"number_since_power_on": 1, "reset_reason": "power_on"}, "events": []}
    if camera_state is not None:
        payload["camera"] = camera_state
    return payload


class HubCaptureOwnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name) / "captures", inference_engine=Engine(),
                              collection_mode=True, manage_motion_services=True,
                              motion_service_factory=Service, camera_config_poster=lambda *_: None)
        self.client = self.app.test_client()

    def drain_classifier(self) -> None:
        # Let the background classifier finish before the temp folder goes away.
        queue = self.app.config["CLASSIFICATION_QUEUE"]
        for _ in range(50):
            if queue.empty():
                break
            time.sleep(0.05)
        time.sleep(0.3)

    def tearDown(self) -> None:
        self.drain_classifier()
        self.app.config["CLEANUP"]()
        self.app.config["HUB_STATUS_LOGGER"].stop()
        self.temp.cleanup()

    def camera_id(self) -> str:
        return self.client.get("/api/cameras").get_json()["cameras"][0]["id"]

    def service(self):
        return self.app.config["MOTION_SERVICES"].get(self.camera_id())

    def owners(self) -> dict:
        return self.client.get("/api/hub/settings").get_json()["capture_owners"][self.camera_id()]

    def test_camera_reporting_firmware_owner_is_not_polled(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware", "motion_enabled": True}))
        self.assertIsInstance(self.service(), EmptySceneSampler)
        self.assertEqual(self.owners(), {"setting": "auto", "camera_reports": "firmware", "effective": "camera"})

    def test_older_firmware_with_motion_enabled_counts_as_camera_owned(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_enabled": True}))
        self.assertIsInstance(self.service(), EmptySceneSampler)

    def test_pi_owned_and_silent_cameras_are_polled(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat())
        self.assertIsInstance(self.service(), Service)
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "pi", "motion_enabled": False}))
        self.assertIsInstance(self.service(), Service)

    def test_owner_change_in_heartbeat_switches_worker(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "pi"}))
        self.assertIsInstance(self.service(), Service)
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware"}))
        self.assertIsInstance(self.service(), EmptySceneSampler)
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "pi"}))
        self.assertIsInstance(self.service(), Service)

    def test_hub_setting_overrides_camera_report(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware"}))
        route = f"/api/cameras/{self.camera_id()}/pipeline"
        self.assertEqual(self.client.post(route, json={"capture_owner": "pi"}).status_code, 200)
        self.assertIsInstance(self.service(), Service)
        self.assertEqual(self.client.post(route, json={"capture_owner": "auto"}).status_code, 200)
        self.assertIsInstance(self.service(), EmptySceneSampler)
        self.assertEqual(self.client.post(route, json={"capture_owner": "laptop"}).status_code, 400)

    def test_uploads_from_camera_owned_camera_postpone_empty_samples(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware"}))
        metadata = {"schema_version": 5, "source": "motion", "device": {"camera_id": HARDWARE_ID}}
        response = self.client.post("/upload", data=b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9",
                                    content_type="image/jpeg",
                                    headers={"X-ESP32-Camera-Metadata": json.dumps(metadata),
                                             "X-ESP32-Classification": "deferred"})
        self.assertIn(response.status_code, (200, 202))
        self.assertEqual(self.service().describe()["uploads_seen"], 1)

    def test_empty_sample_is_saved_as_a_capture_and_queued(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware"}))
        jpeg = b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9"
        metadata = {"schema_version": 5, "source": "preview", "device": {"camera_id": HARDWARE_ID}}

        class Upstream(io.BytesIO):
            status = 200
            headers = Message()

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        Upstream.headers["X-ESP32-Camera-Metadata"] = json.dumps(metadata)
        with patch("server.raspberry_pi_server.urlopen", lambda request, timeout: Upstream(jpeg)):
            self.assertTrue(self.service().sample_once())
        sidecars = list(Path(self.temp.name, "captures").rglob("capture_*.json"))
        records = [json.loads(path.read_text()) for path in sidecars]
        samples = [r for r in records if r.get("source") == "empty_sample"]
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["capture_policy"]["capture_owner"], "camera")
        self.assertEqual(samples[0]["camera_registry_id"], self.camera_id())
        self.drain_classifier()
        self.assertTrue(any(p.name.endswith(".inference.json") for p in
                            Path(self.temp.name, "captures").rglob("capture_*")))  # queued and processed

    def test_empty_sample_from_another_board_is_refused(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware"}))
        metadata = {"schema_version": 5, "source": "preview", "device": {"camera_id": "esp32cam-other"}}

        class Upstream(io.BytesIO):
            status = 200
            headers = Message()

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        Upstream.headers["X-ESP32-Camera-Metadata"] = json.dumps(metadata)
        with patch("server.raspberry_pi_server.urlopen",
                   lambda request, timeout: Upstream(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")):
            self.assertFalse(self.service().sample_once())
        self.assertIn("mismatch", self.service().describe()["last_error"])

    def test_disarmed_camera_owned_camera_is_flagged(self) -> None:
        from server.empty_sampler import DISARMED_ERROR
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware", "motion_enabled": False}))
        state = self.service().describe()
        self.assertEqual(state["last_error"], DISARMED_ERROR)
        self.assertFalse(state["camera_motion_armed"])
        row = self.client.get("/api/hub/fleet").get_json()["cameras"][0]
        self.assertEqual(row["capture"], "error")
        self.assertIn("motion detection is off", row["last_error"])
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware", "motion_enabled": True}))
        self.assertIsNone(self.service().describe()["last_error"])

    def test_pausing_capture_stops_the_sampler(self) -> None:
        self.client.post("/api/heartbeat", json=heartbeat({"motion_owner": "firmware"}))
        self.client.post(f"/api/cameras/{self.camera_id()}/pipeline", json={"capture_enabled": False})
        self.assertIsNone(self.service())


if __name__ == "__main__":
    unittest.main()
