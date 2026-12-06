"""Plan A6: collection mode with the is-bird + localiser stack and species in shadow mode."""
from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from server.capture_storage import METADATA_HEADER, locate_capture_file
from server.collection import export_bird_crops
from server.hub_settings import HubSettings
from server.raspberry_pi_server import create_app
from server.visits import CaptureRef, VisitTracker, mark_species_mode
from test.test_servers import CAMERA_METADATA

LABELS = ["House Sparrow", "Blue Jay"]
AUTOMATION = {"species_min_confidence": 0.8, "group_min_confidence": 0.9, "auto_species": ["House Sparrow"],
              "min_frames_for_auto": 1}


def species_inference(probability=0.95):
    return {"status": "complete", "is_bird": True,
            "species": {"labels": LABELS, "box_threshold": 0.5,
                        "boxes": [{"probabilities": [probability, 1 - probability],
                                   "top_k": [{"label": LABELS[0], "probability": probability}]}]},
            "species_top_k": [{"label": LABELS[0], "probability": probability}]}


def capture_id(seconds: int) -> str:
    stamp = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc) + timedelta(seconds=seconds)
    return f"capture_{stamp:%Y%m%dT%H%M%S}_000000Z_{seconds:08x}"


class ShadowVisitTests(unittest.TestCase):
    def visit(self, shadow: bool) -> dict:
        tracker = VisitTracker(None, gap_seconds=60, automation=AUTOMATION)
        tracker.shadow = shadow
        for second in (0, 5):
            tracker.observe(CaptureRef(capture_id(second), "esp32cam-a"), species_inference())
        return tracker.close_all()[0]

    def test_live_mode_auto_labels(self) -> None:
        visit = self.visit(False)
        self.assertEqual(visit["result"]["decision"], "species")
        self.assertEqual(visit["species_mode"], "live")

    def test_shadow_mode_never_labels_but_keeps_the_would_be_decision(self) -> None:
        visit = self.visit(True)
        result = visit["result"]
        self.assertEqual((result["decision"], result["label"], result["reason"]), ("review", None, "species_shadow"))
        self.assertEqual(result["shadow"], {"decision": "species", "label": "House Sparrow"})
        self.assertEqual(result["species"], "House Sparrow")
        self.assertEqual(visit["species_mode"], "shadow")

    def test_frames_are_marked_only_when_species_ran(self) -> None:
        with_species, without = species_inference(), {"status": "complete", "is_bird": False}
        mark_species_mode(with_species, True)
        mark_species_mode(without, True)
        self.assertEqual(with_species["species_mode"], "shadow")
        self.assertNotIn("species_mode", without)


class LocalizerCropExportTests(unittest.TestCase):
    def test_localiser_boxes_on_a_bird_frame_become_crops(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "capture_x.jpg"
            Image.new("RGB", (640, 480), (90, 120, 60)).save(image, "JPEG")
            inference = {
                "status": "complete", "is_bird": True,
                "localizer": {"role": "bird_frame", "model": {"sha256": "abc", "deployment_threshold": 0.5},
                              "detections": [
                                  {"score": 0.9, "box": {"left": 100, "top": 100, "right": 150, "bottom": 140}},
                                  {"score": 0.8, "static": True,
                                   "box": {"left": 300, "top": 300, "right": 340, "bottom": 330}},
                                  {"score": 0.2, "box": {"left": 10, "top": 10, "right": 30, "bottom": 30}}]},
                "species": {"box_threshold": 0.5}}
            result = export_bird_crops(image, inference)
            self.assertEqual(result["boxes_from"], "localizer")
            self.assertEqual(result["localizer_sha256"], "abc")
            self.assertEqual([c["detection_index"] for c in result["crops"]], [0])
            self.assertEqual(result["crops"][0]["width"], 50)
            self.assertTrue((image.parent / result["crops"][0]["filename"]).is_file())

    def test_empty_reference_boxes_and_non_bird_frames_give_no_crops(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "capture_y.jpg"
            Image.new("RGB", (64, 48)).save(image, "JPEG")
            box = {"score": 0.9, "box": {"left": 1, "top": 1, "right": 20, "bottom": 20}}
            for inference in ({"status": "complete", "is_bird": False,
                               "localizer": {"role": "empty_reference", "detections": [box]}},
                              {"status": "complete", "is_bird": False,
                               "localizer": {"role": "bird_frame", "detections": [box]}}):
                self.assertEqual(export_bird_crops(image, inference)["crops"], [])


class SpeciesShadowSettingTests(unittest.TestCase):
    def test_default_on_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = HubSettings(Path(temporary) / "hub_settings.json", {})
            self.assertTrue(settings.value["species_shadow"])
            settings.save(settings.propose({"species_shadow": False}))
            self.assertFalse(HubSettings(Path(temporary) / "hub_settings.json", {}).value["species_shadow"])
            with self.assertRaises(ValueError):
                settings.propose({"species_shadow": "yes"})


class Contract:
    geometry = "selected_crop_then_letterbox"


class FullStackEngine:
    """Stands in for the is-bird + localiser + species engine."""
    contract = Contract()
    supports_multi_crop = True
    bird_threshold = 0.5
    threshold_source = "contract"

    def __init__(self) -> None:
        self.species = object()

    def set_species_enabled(self, enabled: bool) -> None:
        self.species = object() if enabled else None

    def describe(self):
        return {"ready": True, "is_bird": {}, "localizer": {}, "species_available": True,
                "species": {} if self.species is not None else None}

    def infer(self, image_path, **kwargs):
        result = species_inference()
        result.update({"bird_probability": 0.9, "bird_threshold": 0.5,
                       "classification": {"is_bird": True, "confidence": 0.9},
                       "localizer": {"role": "bird_frame", "model": {"sha256": "loc", "deployment_threshold": 0.5},
                                     "detections": [{"score": 0.9, "box": {"left": 100, "top": 100,
                                                                            "right": 160, "bottom": 150}}]}})
        return result


class CollectionModeHubTests(unittest.TestCase):
    def test_collection_mode_runs_species_in_shadow_and_exports_localiser_crops(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "captures"
            tracker = VisitTracker(None, automation=AUTOMATION)
            app = create_app(root, inference_engine=FullStackEngine(), collection_mode=True, visit_tracker=tracker)
            self.addCleanup(app.config["HUB_STATUS_LOGGER"].stop)
            self.addCleanup(app.config["CLEANUP"])
            client = app.test_client()
            self.assertTrue(tracker.shadow)

            def upload() -> dict:
                metadata = copy.deepcopy(CAMERA_METADATA)
                metadata["source"] = "motion"
                metadata["device"]["camera_id"] = "esp32cam-aabbccddeeff"
                metadata["camera"]["requested"]["motion"] = {"owner": "firmware",
                                                             "roi": {"x": 0, "y": 0, "width": 1, "height": 1}}
                output = io.BytesIO()
                Image.new("RGB", (640, 480), (90, 120, 60)).save(output, "JPEG")
                response = client.post("/upload", data=output.getvalue(), content_type="image/jpeg",
                                       headers={METADATA_HEADER: json.dumps(metadata)})
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                identifier = response.get_json()["capture_id"]
                return json.loads(locate_capture_file(root, f"{identifier}.inference.json").read_text())

            first = upload()
            self.assertEqual(first["species_mode"], "shadow")
            self.assertEqual(first["collection"]["boxes_from"], "localizer")
            self.assertEqual(len(first["collection"]["crops"]), 1)
            response = client.post("/api/hub/settings", json={"species_shadow": False})
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            self.assertFalse(tracker.shadow)
            self.assertEqual(upload()["species_mode"], "live")

    def test_pi_polled_cameras_get_the_shadow_setting(self) -> None:
        from test.test_capture_owner import heartbeat
        from test.test_hub_settings import Service
        with tempfile.TemporaryDirectory() as temporary:
            app = create_app(Path(temporary) / "captures", inference_engine=FullStackEngine(), collection_mode=True,
                             manage_motion_services=True, motion_service_factory=Service,
                             camera_config_poster=lambda *_: None)
            self.addCleanup(app.config["HUB_STATUS_LOGGER"].stop)
            self.addCleanup(app.config["CLEANUP"])
            client = app.test_client()
            client.post("/api/heartbeat", json=heartbeat())
            service = next(iter(app.config["MOTION_SERVICES"].values()))
            self.assertTrue(service.options["species_shadow"])
            client.post("/api/hub/settings", json={"species_shadow": False})
            service = next(iter(app.config["MOTION_SERVICES"].values()))
            self.assertNotIn("species_shadow", service.options)


if __name__ == "__main__":
    unittest.main()
