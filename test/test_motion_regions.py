"""Multi-region motion crops and per-camera ignore zones."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from server.bird_inference import (
    SELECTED_CROP_GEOMETRY,
    BirdInferenceEngine,
    drop_excluded_detections,
    merge_crop_detections,
)
from server.camera_registry import CameraRegistry
from server.capture_storage import CaptureStore
from server.hub_settings import HubSettings
from server.motion_crop import (
    MotionConfig,
    motion_crops,
    select_motion_crop,
    validate_exclusions,
)
from server.pi_motion import MotionService
from server.raspberry_pi_server import create_app
from test.test_bird_inference import DetectorInferenceTests
from test.test_hub_settings import Engine as HubEngine, Service as HubService
from test.test_pi_motion import FakeEngine, jpeg, metadata

FULL = {"x": 0, "y": 0, "width": 1, "height": 1}


def multi(**changes) -> MotionConfig:
    values = dict(minimum_component_pixels=20, minimum_crop_size=40, maximum_regions=4, maximum_region_size=60)
    values.update(changes)
    return MotionConfig(**values)


def detection(left, top, right, bottom, score):
    return {"score": score, "box": {"left": left, "top": top, "right": right, "bottom": bottom}}


class MotionRegionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.background = np.zeros((240, 320), np.uint8)

    def frame(self, *patches):
        current = self.background.copy()
        for top, left, size in patches:
            current[top:top + size, left:left + size] = 255
        return current

    def test_two_distant_birds_get_their_own_crops_largest_first(self) -> None:
        current = self.frame((20, 20, 15), (170, 250, 16))
        legacy = select_motion_crop(current, self.background, FULL, MotionConfig(minimum_component_pixels=20, minimum_crop_size=40))
        self.assertEqual(legacy["selection"]["fallback_reason"], "ambiguous_blob")
        self.assertNotIn("regions", legacy)

        result = select_motion_crop(current, self.background, FULL, multi())
        self.assertEqual(result["selection"]["source"], "dynamic_motion_blob")
        self.assertEqual(result["detection"]["region_count"], 2)
        first, second = result["regions"]
        self.assertGreater(first["changed_pixels"], second["changed_pixels"])
        self.assertEqual(result["selection"]["final_bounds_px"], first["final_bounds_px"])
        for region, (top, left, size) in zip(result["regions"], ((170, 250, 16), (20, 20, 15))):
            crop = region["final_bounds_px"]
            self.assertLessEqual(crop["left"], left)
            self.assertGreaterEqual(crop["right"], left + size)
            self.assertLessEqual(crop["top"], top)
            self.assertGreaterEqual(crop["bottom"], top + size)
        self.assertEqual(len(motion_crops(result)), 2)

    def test_nearby_blobs_share_one_crop(self) -> None:
        result = select_motion_crop(self.frame((50, 50, 12), (50, 80, 12)), self.background, FULL, multi())
        self.assertEqual(result["detection"]["region_count"], 1)
        self.assertEqual(result["regions"][0]["component_count"], 2)

    def test_region_cap_keeps_the_largest_and_counts_the_rest(self) -> None:
        patches = [(10, 10, 20), (10, 200, 18), (150, 10, 16), (150, 200, 14), (100, 110, 12)]
        result = select_motion_crop(self.frame(*patches), self.background, FULL, multi(maximum_regions=3))
        self.assertEqual(result["detection"]["region_count"], 3)
        self.assertEqual(result["regions_policy"]["dropped"], 2)
        areas = [r["score"] for r in result["regions"]]
        self.assertEqual(areas, sorted(areas, reverse=True))
        self.assertLess(result["regions"][0]["blob_bounds_px"]["left"], 20)  # the 20 px patch leads

    def test_ignore_zone_removes_motion_and_is_recorded(self) -> None:
        current = self.frame((20, 20, 15), (170, 250, 20))
        zone = [{"x": .7, "y": .6, "width": .3, "height": .4}]
        result = select_motion_crop(current, self.background, FULL, multi(), exclusions=zone)
        self.assertEqual(result["detection"]["region_count"], 1)
        self.assertLess(result["regions"][0]["final_bounds_px"]["right"], 224)
        self.assertEqual(result["exclusions"]["pixel_bounds"][0]["left"], 224)
        self.assertEqual(result["detection"]["analysed_pixels"], 320 * 240 - 96 * 96)
        everything = select_motion_crop(current, self.background, FULL, multi(), exclusions=[FULL])
        self.assertEqual(everything["selection"]["fallback_reason"], "analysis_area_excluded")
        legacy = select_motion_crop(self.frame((170, 250, 20)), self.background, FULL,
                                    MotionConfig(minimum_component_pixels=20, minimum_crop_size=40), exclusions=zone)
        self.assertEqual(legacy["selection"]["fallback_reason"], "no_changed_blob")

    def test_specks_below_the_minimum_area_are_not_motion(self) -> None:
        result = select_motion_crop(self.frame((20, 20, 6)), self.background, FULL, multi(minimum_component_pixels=100))
        self.assertEqual(result["selection"]["fallback_reason"], "below_minimum_area")
        self.assertEqual(result["regions"], [])

    def test_numpy_fallback_finds_the_same_regions(self) -> None:
        from unittest.mock import patch
        current = self.frame((20, 20, 15), (170, 250, 16))
        with_cv2 = select_motion_crop(current, self.background, FULL, multi())
        with patch("server.motion_crop._cv2", None):
            without = select_motion_crop(current, self.background, FULL, multi())
        self.assertEqual([r["final_bounds_px"] for r in with_cv2["regions"]],
                         [r["final_bounds_px"] for r in without["regions"]])

    def test_exclusion_validation(self) -> None:
        self.assertEqual(validate_exclusions(None), [])
        self.assertEqual(validate_exclusions([{"x": 0, "y": 0, "width": .5, "height": 1}])[0]["width"], .5)
        for bad in ({"x": 0}, [{"x": .8, "y": 0, "width": .5, "height": 1}], [{"x": 0, "y": 0, "width": 0, "height": 1}],
                    [{"x": 0, "y": 0, "width": .1, "height": .1}] * 9, [{"x": 0, "y": 0, "width": .1, "height": .1, "z": 1}]):
            with self.assertRaises(ValueError):
                validate_exclusions(bad)
        with self.assertRaises(ValueError):
            MotionConfig(maximum_regions=0)


class MergeTests(unittest.TestCase):
    def test_cross_crop_duplicates_are_merged_but_separate_birds_kept(self) -> None:
        full = detection(100, 100, 140, 130, .9)
        partial = detection(100, 100, 120, 130, .7)  # cut by the second crop's edge
        other = detection(10, 10, 30, 30, .6)
        merged = merge_crop_detections([[full], [partial, other]], .45, 10)
        self.assertEqual([d["score"] for d in merged], [.9, .6])
        self.assertEqual([d["crop_index"] for d in merged], [0, 1])
        nested = merge_crop_detections([[full, partial]], .45, 10)
        self.assertEqual(len(nested), 2)  # one crop's own NMS result is left alone
        self.assertEqual(len(merge_crop_detections([[full], [other]], .45, 1)), 1)

    def test_detections_centred_in_ignore_zones_are_dropped(self) -> None:
        kept, dropped = drop_excluded_detections(
            [detection(0, 0, 20, 20, .9), detection(100, 100, 120, 120, .8)], [(90, 90, 200, 200)])
        self.assertEqual(dropped, 1)
        self.assertEqual(kept[0]["score"], .9)
        self.assertEqual(drop_excluded_detections(kept, None), (kept, 0))


class EngineMultiCropTests(DetectorInferenceTests):
    def test_engine_runs_detector_once_per_crop_and_records_crops(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            detector, species, contract_path = self.write_bundle(root)
            fake = self.fake_interpreter()
            fake.score_output[0, 7, 7, 0, 0] = 0.0
            Image.fromarray(np.zeros((100, 200, 3), np.uint8)).save(root / "capture.png")
            engine = BirdInferenceEngine(None, species, detector_model=detector,
                                         detector_contract_file=contract_path, interpreter_factory=fake)
            calls = []
            predict = engine.detector.predict
            engine.detector.predict = lambda pixels: calls.append(1) or predict(pixels)
            crop = {"left": 0, "top": 0, "right": 100, "bottom": 100}
            single = engine.infer(root / "capture.png", selected_crop=crop,
                                  crop_source="capture_motion_record.selection.final_bounds_px")
            both = engine.infer(root / "capture.png", selected_crop=crop,
                                crop_source="capture_motion_record.selection.final_bounds_px",
                                extra_crops=[crop, {"left": 100, "top": 0, "right": 200, "bottom": 100}],
                                exclude_regions=[(0, 0, 5, 5)])
        self.assertEqual(len(calls), 3)
        self.assertNotIn("crops", single["detector"])
        self.assertEqual(len(both["detector"]["crops"]), 2)
        self.assertEqual(both["detector"]["excluded_detections"], 0)
        self.assertEqual({d["crop_index"] for d in both["detector"]["detections"]}, {0, 1})
        self.assertGreaterEqual(min(d["box"]["left"] for d in both["detector"]["detections"]
                                    if d["crop_index"] == 1), 100)


class ServiceMultiCropTests(unittest.TestCase):
    def test_service_sends_every_region_and_pixel_ignore_zones(self) -> None:
        quiet = np.zeros((120, 160, 3), np.uint8)
        changed = quiet.copy()
        changed[10:25, 10:25] = 255
        changed[80:100, 120:140] = 255
        changed[90:110, 0:20] = 255  # inside the ignore zone
        frames = iter([quiet, quiet, quiet, changed])
        engine = FakeEngine([{"status": "complete", "is_bird": False, "bird_probability": .1, "bird_threshold": .8}] * 4)
        engine.contract = SimpleNamespace(geometry=SELECTED_CROP_GEOMETRY)
        engine.supports_multi_crop = True
        with tempfile.TemporaryDirectory() as temporary:
            service = MotionService(
                "http://camera", CaptureStore(Path(temporary)), engine,
                config=MotionConfig(minimum_background_frames=3, admission_seconds=0, minimum_component_pixels=20,
                                    maximum_regions=4, maximum_region_size=40, minimum_crop_size=40),
                fetcher=lambda *_a, **_k: (jpeg(next(frames)), metadata()),
                monotonic=iter([0, 1, 2, 3]).__next__,
                exclusions=[{"x": 0, "y": .7, "width": .25, "height": .3}],
            )
            for _ in range(4):
                result = service.process_once()
            motion = result["motion"]
            self.assertEqual(motion["detection"]["region_count"], 2)
            kwargs = engine.calls[-1][1]
            self.assertEqual(len(kwargs["extra_crops"]), 1)
            self.assertEqual(kwargs["exclude_regions"], [(0, 84, 40, 120)])
            self.assertEqual(result["inference"]["hub_pipeline"]["motion_max_regions"], 4)
            self.assertEqual(result["inference"]["hub_pipeline"]["exclusion_zones"], 1)


class HubIgnoreZoneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = CameraRegistry(self.root / "registry.json")
        self.one = self.registry.add("One", "http://one.local")
        self.two = self.registry.add("Two", "http://two.local")
        self.app = create_app(self.root / "captures", inference_engine=HubEngine(), camera_registry=self.registry,
                              collection_mode=True, manage_motion_services=True, motion_service_factory=HubService)
        self.client = self.app.test_client()

    def tearDown(self):
        self.app.config["CLEANUP"]()
        self.app.config["HUB_STATUS_LOGGER"].stop()
        self.temp.cleanup()

    def test_zones_persist_merge_with_pause_and_reach_only_their_camera(self):
        route = f"/api/cameras/{self.one['id']}/pipeline"
        zone = {"x": .5, "y": .5, "width": .5, "height": .5}
        self.assertEqual(self.client.post(route, json={"exclusions": [zone]}).status_code, 200)
        services = self.app.config["MOTION_SERVICES"]
        self.assertEqual(services[self.one["id"]].options["exclusions"], [zone])
        self.assertNotIn("exclusions", services[self.two["id"]].options)
        self.client.post(route, json={"capture_enabled": False})
        self.client.post(route, json={"capture_enabled": True})
        self.assertEqual(services[self.one["id"]].options["exclusions"], [zone])
        saved = HubSettings(self.root / "captures/hub_settings.json", {}).snapshot()
        self.assertEqual(saved["per_camera"][self.one["id"]], {"capture_enabled": True, "exclusions": [zone]})
        self.client.post(route, json={"exclusions": []})
        self.assertNotIn("exclusions", services[self.one["id"]].options)
        for bad in ({"exclusions": [{"x": 2, "y": 0, "width": 1, "height": 1}]}, {"exclusions": "street"}, {"roi": FULL}):
            self.assertEqual(self.client.post(route, json=bad).status_code, 400)

    def test_region_count_setting_reaches_motion_config(self):
        self.assertEqual(HubSettings(self.root / "x.json", {}).value["motion_max_regions"], 4)
        self.assertEqual(self.client.post("/api/hub/settings", json={"motion_max_regions": 2}).status_code, 200)
        for service in self.app.config["MOTION_SERVICES"].values():
            self.assertEqual(service.options["config"].maximum_regions, 2)
        for bad in (0, 9, 2.5):
            self.assertEqual(self.client.post("/api/hub/settings", json={"motion_max_regions": bad}).status_code, 400)

    def test_old_settings_files_still_load(self):
        path = self.root / "old.json"
        path.write_text(json.dumps({"schema_version": 1, "revision": 3, "capture_enabled": True, "per_camera": {"a": {"capture_enabled": False}}}))
        settings = HubSettings(path, {})
        self.assertEqual(settings.camera_exclusions("a"), [])
        self.assertFalse(settings.camera_running("a"))


if __name__ == "__main__":
    unittest.main()
