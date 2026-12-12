"""A learned background survives camera reboots and settings writes (11 Dec 2026 fix),
and the hub stops polling a camera at night while both darkness gates agree."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.motion_crop import MotionConfig
from server.pi_motion import MotionService, background_signature
from server.scene_background import SceneBackground
from test.test_servers import CAMERA_METADATA


def metadata(boot="boot-a", config_sha="a" * 64, roi=None, mirror=0, frame="VGA"):
    data = copy.deepcopy(CAMERA_METADATA)
    data["device"]["boot_id"] = boot
    data["device"]["config"] = {"file_sha256": config_sha}
    data["camera"]["requested"]["capture"] = {"frame_size": {"name": frame, "value": 8}, "jpeg_quality": 10}
    data["camera"]["requested"]["motion"] = {"owner": "pi", "roi": roi or {"x": 0, "y": 0, "width": 1, "height": 1}}
    data["camera"]["observed"]["controls"] = {"horizontal_mirror": mirror, "vertical_flip": 0, "brightness": 0,
                                              "semantic": "cached"}
    return data


class SignatureTests(unittest.TestCase):
    def test_reboot_config_writes_and_roi_do_not_change_it(self) -> None:
        base = background_signature("cam", (480, 640), metadata())
        self.assertEqual(base, background_signature("cam", (480, 640), metadata(boot="boot-b")))
        self.assertEqual(base, background_signature("cam", (480, 640), metadata(config_sha="b" * 64)))
        self.assertEqual(base, background_signature(
            "cam", (480, 640), metadata(roi={"x": 0.2, "y": 0.2, "width": 0.5, "height": 0.5})))

    def test_picture_changes_do(self) -> None:
        base = background_signature("cam", (480, 640), metadata())
        self.assertNotEqual(base, background_signature("cam", (480, 640), metadata(mirror=1)))
        self.assertNotEqual(base, background_signature("cam", (600, 800), metadata(frame="SVGA")))
        self.assertNotEqual(base, background_signature("other", (480, 640), metadata()))


class PersistenceTests(unittest.TestCase):
    def test_learned_background_is_restored_after_a_reboot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "reference.npz"
            signature = background_signature("cam", (60, 80), metadata())
            background = SceneBackground(MotionConfig(), camera_id="cam", cache_path=cache)
            background.configure_scene(signature)
            background.begin_learning()
            rng = np.random.default_rng(1)
            scene = rng.integers(60, 120, (60, 80), dtype=np.uint8)
            for index in range(5):
                background.learn(scene, {"x": 0, "y": 0, "width": 1, "height": 1}, f"c{index}", now=index * 2.0)
            self.assertEqual(background.phase, "ready")
            # The camera reboots and its config file is rewritten: same picture, same signature.
            after_reboot = background_signature("cam", (60, 80), metadata(boot="boot-b", config_sha="c" * 64))
            restored = SceneBackground(MotionConfig(), camera_id="cam", cache_path=cache)
            restored.configure_scene(after_reboot)
            self.assertEqual((restored.phase, restored.reason), ("ready", "restored_matching_reference"))
            # Mirroring the image really changes the scene.
            restored.configure_scene(background_signature("cam", (60, 80), metadata(mirror=1)))
            self.assertEqual(restored.phase, "needs_learning")


class NightPauseTests(unittest.TestCase):
    def test_no_polls_while_both_gates_say_dark(self) -> None:
        from server.capture_storage import CaptureStore
        polls = []
        camera_dark = [True]

        def fetch(url, **_):
            polls.append(url)
            raise OSError("should not be polled")

        with tempfile.TemporaryDirectory() as temporary:
            service = MotionService("http://cam", CaptureStore(Path(temporary)), object(), poll_seconds=2,
                                    fetcher=fetch, collection_mode=True, skip_dark_below=20,
                                    camera_dark=lambda: camera_dark[0])
            service._dark_gate.dark = True
            self.assertTrue(service._night_pause())
            camera_dark[0] = False  # the camera says light: poll so the hub can see it too
            self.assertFalse(service._night_pause())
            service._dark_gate.dark = False
            camera_dark[0] = True  # the hub's own gate is still open: keep polling
            self.assertFalse(service._night_pause())
            self.assertEqual(service.describe()["polls_skipped_dark"], 1)


if __name__ == "__main__":
    unittest.main()


class FleetBackgroundTests(unittest.TestCase):
    def test_fleet_row_reports_an_unlearned_background(self) -> None:
        from server.raspberry_pi_server import create_app
        from test.test_capture_owner import heartbeat
        from test.test_hub_settings import Engine, Service

        class Unlearned(Service):
            def describe(self):
                return {**super().describe(), "background_ready": False,
                        "background_calibration": {"phase": "needs_learning",
                                                   "reason": "stored_reference_does_not_match_camera_scene"}}

        with tempfile.TemporaryDirectory() as temporary:
            app = create_app(Path(temporary) / "captures", inference_engine=Engine(), collection_mode=True,
                             manage_motion_services=True, motion_service_factory=Unlearned,
                             camera_config_poster=lambda *_: None, trigger_poll_seconds=3600)
            self.addCleanup(app.config["HUB_STATUS_LOGGER"].stop)
            self.addCleanup(app.config["CLEANUP"])
            client = app.test_client()
            client.post("/api/heartbeat", json=heartbeat())
            row = client.get("/api/hub/fleet").get_json()["cameras"][0]
        self.assertEqual(row["background"], {"ready": False, "phase": "needs_learning",
                                             "reason": "stored_reference_does_not_match_camera_scene"})
