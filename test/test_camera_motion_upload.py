"""Plan A5: camera-owned uploads take the same path as Pi-polled frames.

- the camera's motion boxes become crops (``camera_motion_record``) with extra crops and ignore zones;
- uploads are grouped into visits;
- the analysis queue skips the oldest frames when it lags, but keeps and counts them.
"""
from __future__ import annotations

import copy
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from PIL import Image

from server.analysis_queue import SKIP_DEPTH, SKIP_LAG, AnalysisQueue
from server.capture_storage import METADATA_HEADER, locate_capture_file
from server.motion_crop import CAMERA_MOTION_SOURCE, camera_motion_record, motion_crops
from server.raspberry_pi_server import create_app
from server.visits import VisitTracker
from test.test_servers import CAMERA_METADATA

ROI = {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}
HARDWARE_ID = "esp32cam-aabbccddeeff"


def region(x, y, width, height, pixels=40, fill=0.6):
    return {"x": x, "y": y, "width": width, "height": height, "changed_pixels": pixels, "fill": fill, "blobs": 1}


def camera_motion(regions, **extra):
    return {"schema_version": 1, "producer": "esp32_pixel_diff_v1", "trigger_id": "boot-7", "trigger_seq": 7,
            "burst_index": 0, "burst_count": 3, "frame_offset_ms": 0,
            "decision": {"changed_blocks": 3, "valid_blocks": 46}, "regions": regions, **extra}


class CameraMotionRecordTests(unittest.TestCase):
    def test_boxes_become_crops_largest_first(self) -> None:
        record = camera_motion_record(
            camera_motion([region(0.5, 0.25, 0.1, 0.1), region(0.0, 0.0, 0.125, 0.125)]), ROI, 640, 480)
        self.assertEqual(record["selection"]["source"], CAMERA_MOTION_SOURCE)
        self.assertEqual(record["regions"][0]["blob_bounds_px"]["left"], 320)
        self.assertEqual(record["regions"][0]["blob_bounds_px"]["top"], 120)
        first = record["selection"]["final_bounds_px"]
        self.assertEqual((first["width"], first["height"]), (160, 160))  # minimum crop size
        self.assertEqual(len(motion_crops(record)), 2)
        self.assertEqual(record["camera_motion"]["trigger_id"], "boot-7")
        self.assertEqual(record["detection"]["camera_decision"]["valid_blocks"], 46)

    def test_no_boxes_falls_back_to_the_static_roi(self) -> None:
        record = camera_motion_record(camera_motion([]), ROI, 640, 480)
        self.assertEqual(record["selection"]["source"], "static_roi_fallback")
        self.assertEqual(record["selection"]["fallback_reason"], "no_camera_regions")
        self.assertEqual(motion_crops(record), [{"left": 0, "top": 0, "right": 640, "bottom": 480}])

    def test_invalid_and_contained_boxes_are_skipped(self) -> None:
        record = camera_motion_record(camera_motion([
            region(0.4, 0.4, 0.2, 0.2), region(0.45, 0.45, 0.02, 0.02),  # second lies inside the first crop
            {"x": 0.9, "y": 0.9, "width": 0.5, "height": 0.5}, {"x": "a"}]), ROI, 640, 480)
        self.assertEqual(len(record["regions"]), 1)
        self.assertEqual(record["detection"]["regions_invalid"], 2)

    def test_exclusions_are_recorded_in_pixels(self) -> None:
        zones = [{"x": 0.5, "y": 0.0, "width": 0.5, "height": 1.0}]
        record = camera_motion_record(camera_motion([region(0.1, 0.1, 0.1, 0.1)]), ROI, 640, 480, exclusions=zones)
        self.assertEqual(record["exclusions"]["pixel_bounds"][0]["left"], 320)


class AnalysisQueueTests(unittest.TestCase):
    def test_oldest_frames_are_marked_when_too_many_wait(self) -> None:
        q = AnalysisQueue(max_depth=2, max_lag_seconds=0)
        for name in "abcd":
            q.put(Path(name))
        got = [q.get() for _ in range(4)]
        self.assertEqual([str(p) for p, _, _ in got], list("abcd"))  # order kept
        self.assertEqual([r for _, r, _ in got], [SKIP_DEPTH, SKIP_DEPTH, None, None])
        self.assertEqual(q.stats()["skipped_backlog"], 2)
        for _ in got:
            q.task_done()
        self.assertEqual(q.unfinished_tasks, 0)

    def test_frames_that_waited_too_long_are_skipped(self) -> None:
        now = [0.0]
        q = AnalysisQueue(max_depth=0, max_lag_seconds=60, clock=lambda: now[0])
        q.put(Path("old"))
        now[0] = 50.0
        q.put(Path("new"))
        now[0] = 100.0
        self.assertEqual(q.stats()["oldest_wait_seconds"], 100.0)
        self.assertEqual(q.get()[1], SKIP_LAG)
        path, reason, waited = q.get()
        self.assertIsNone(reason)
        self.assertEqual(waited, 50.0)
        self.assertEqual(q.stats()["last_analysis_lag_seconds"], 50.0)

    def test_zero_bounds_keep_everything(self) -> None:
        q = AnalysisQueue(max_depth=0, max_lag_seconds=0)
        for index in range(500):
            q.put(Path(str(index)))
        self.assertEqual(q.stats()["waiting_for_analysis"], 500)


def jpeg(size=(640, 480)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, (40, 50, 60)).save(output, "JPEG")
    return output.getvalue()


def upload_metadata(regions=None, source="motion", zones=None):
    metadata = copy.deepcopy(CAMERA_METADATA)
    metadata["source"] = source
    metadata["device"]["camera_id"] = HARDWARE_ID
    metadata["camera"]["requested"]["motion"] = {"owner": "firmware", "roi": dict(ROI)}
    if regions is not None:
        metadata["motion"] = camera_motion(regions, exclusions=zones or [])
    return metadata


class Contract:
    geometry = "selected_crop_then_letterbox"


class RecordingEngine:
    contract = Contract()
    supports_multi_crop = True

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.calls: list[dict] = []
        self.gate = gate

    def infer(self, image_path, **kwargs):
        if self.gate is not None:
            self.gate.wait(10)
        self.calls.append(kwargs)
        return {"schema_version": 3, "status": "complete", "is_bird": True, "bird_probability": 0.9,
                "bird_threshold": 0.5, "classification": {"is_bird": True, "confidence": 0.9}}

    def describe(self):
        return {"ready": True}


class HubUploadPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "captures"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def app(self, engine, **kwargs):
        app = create_app(self.root, inference_engine=engine, visit_tracker=VisitTracker(None), **kwargs)
        self.addCleanup(app.config["HUB_STATUS_LOGGER"].stop)
        self.addCleanup(app.config["CLEANUP"])
        return app

    def upload(self, client, metadata, deferred=False):
        headers = {METADATA_HEADER: json.dumps(metadata)}
        if deferred:
            headers["X-ESP32-Classification"] = "deferred"
        response = client.post("/upload", data=jpeg(), content_type="image/jpeg", headers=headers)
        self.assertIn(response.status_code, (200, 202), response.get_data(as_text=True))
        return response.get_json()["capture_id"]

    def read(self, capture_id, suffix):
        return json.loads(locate_capture_file(self.root, f"{capture_id}{suffix}").read_text(encoding="utf-8"))

    def test_camera_boxes_drive_the_crops_and_the_visit(self) -> None:
        engine = RecordingEngine()
        client = self.app(engine).test_client()
        zones = [{"x": 0.75, "y": 0.0, "width": 0.25, "height": 1.0}]
        capture_id = self.upload(client, upload_metadata(
            [region(0.5, 0.25, 0.1, 0.1), region(0.0, 0.0, 0.125, 0.125)], zones=zones))
        kwargs = engine.calls[0]
        self.assertEqual(kwargs["selected_crop"]["left"], 272)  # 160 px crop centred on the first box
        self.assertEqual(len(kwargs["extra_crops"]), 1)
        self.assertEqual(kwargs["exclude_regions"], [(480, 0, 640, 480)])  # the camera's zone, in pixels
        motion = self.read(capture_id, ".motion.json")
        self.assertEqual(motion["selection"]["source"], CAMERA_MOTION_SOURCE)
        inference = self.read(capture_id, ".inference.json")
        self.assertEqual(inference["visit"]["frame_index"], 0)
        second = self.upload(client, upload_metadata([region(0.5, 0.25, 0.1, 0.1)]))
        self.assertEqual(self.read(second, ".inference.json")["visit"]["visit_id"], inference["visit"]["visit_id"])

    def test_hub_ignore_zones_win_over_the_cameras(self) -> None:
        engine = RecordingEngine()
        app = self.app(engine)
        client = app.test_client()
        client.post("/api/heartbeat", json={"camera_id": HARDWARE_ID, "boot_id": "boot-a", "ip": "192.168.4.108",
                                            "camera_model": "OV5640", "uptime_s": 5, "events": [],
                                            "boot": {"number_since_power_on": 1, "reset_reason": "power_on"}})
        camera_id = client.get("/api/cameras").get_json()["cameras"][0]["id"]
        response = client.post(f"/api/cameras/{camera_id}/pipeline",
                               json={"exclusions": [{"x": 0.0, "y": 0.5, "width": 1.0, "height": 0.5}]})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.upload(client, upload_metadata([region(0.1, 0.1, 0.1, 0.1)],
                                            zones=[{"x": 0.75, "y": 0.0, "width": 0.25, "height": 1.0}]))
        self.assertEqual(engine.calls[-1]["exclude_regions"], [(0, 240, 640, 480)])

    def test_uploads_without_boxes_keep_the_static_fallback_and_samples_get_no_visit(self) -> None:
        engine = RecordingEngine()
        client = self.app(engine).test_client()
        capture_id = self.upload(client, upload_metadata(None, source="manual"))
        self.assertEqual(self.read(capture_id, ".motion.json")["selection"]["source"], "static_roi_fallback")
        self.assertNotIn("extra_crops", engine.calls[0])
        self.assertNotIn("visit", self.read(capture_id, ".inference.json"))

    def test_backlog_skips_the_oldest_frames_but_keeps_them(self) -> None:
        gate = threading.Event()
        engine = RecordingEngine(gate)
        app = self.app(engine, analysis_queue_depth=1)
        client = app.test_client()
        ids = [self.upload(client, upload_metadata([region(0.4, 0.4, 0.1, 0.1)]), deferred=True)]
        time.sleep(0.2)  # the worker picks up the first frame and waits on the gate
        ids += [self.upload(client, upload_metadata([region(0.4, 0.4, 0.1, 0.1)]), deferred=True)
                for _ in range(2)]
        stats = app.config["CLASSIFICATION_QUEUE"].stats()
        self.assertEqual(stats["marked_skip"], 1)
        gate.set()
        app.config["CLASSIFICATION_QUEUE"].join()
        results = [self.read(capture_id, ".inference.json") for capture_id in ids]
        self.assertEqual([r["status"] for r in results], ["complete", "skipped", "complete"])
        self.assertEqual(results[1]["reason"], SKIP_DEPTH)
        self.assertIn("visit", results[1])  # still part of the visit
        self.assertTrue(locate_capture_file(self.root, f"{ids[1]}.jpg").is_file())
        fleet = client.get("/api/hub/fleet").get_json()
        self.assertEqual(fleet["hub"]["analysis"]["skipped_backlog"], 1)


if __name__ == "__main__":
    unittest.main()
