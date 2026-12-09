"""Hub-side dark-frame skipping and the prune script (7 Dec 2026 storage fix)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from server.dark_frames import DarkGate, roi_luma
from server.hub_settings import HubSettings


def jpeg(level: int, size=(640, 480), bright_box=None) -> bytes:
    image = Image.new("L", size, level)
    if bright_box:
        image.paste(250, bright_box)
    output = io.BytesIO()
    image.convert("RGB").save(output, "JPEG", quality=95)
    return output.getvalue()


class RoiLumaTests(unittest.TestCase):
    def test_measures_the_analysis_area_only(self) -> None:
        frame = jpeg(10, bright_box=(320, 0, 640, 480))  # right half bright
        self.assertLess(roi_luma(frame, {"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0}), 20)
        self.assertGreater(roi_luma(frame, {"x": 0.5, "y": 0.0, "width": 0.5, "height": 1.0}), 200)
        self.assertAlmostEqual(roi_luma(frame, None), 130, delta=10)


class DarkGateTests(unittest.TestCase):
    def test_needs_a_full_minute_each_way(self) -> None:
        gate = DarkGate()
        self.assertIsNone(gate.update(5, 20, 0))
        self.assertIsNone(gate.update(5, 20, 59))
        self.assertEqual(gate.update(5, 20, 60), "dark")
        self.assertIsNone(gate.update(25, 20, 100))  # inside the hysteresis band
        self.assertIsNone(gate.update(40, 20, 120))
        self.assertIsNone(gate.update(10, 20, 150))  # dips again: the timer restarts
        self.assertIsNone(gate.update(40, 20, 160))
        self.assertEqual(gate.update(40, 20, 220), "light")
        self.assertEqual(DarkGate().update(5, 0, 0), None)


class SkipDarkServiceTests(unittest.TestCase):
    def test_collection_poller_stops_saving_while_dark(self) -> None:
        from server.capture_storage import CaptureStore
        from server.pi_motion import MotionService
        from test.test_servers import CAMERA_METADATA
        metadata = json.loads(json.dumps(CAMERA_METADATA))
        metadata["source"] = "pi_motion_poll"
        metadata["device"]["camera_id"] = "esp32cam-x"
        metadata["camera"]["requested"]["motion"] = {"owner": "pi", "roi": {"x": 0, "y": 0, "width": 1, "height": 1}}
        frames = [jpeg(5)] * 3 + [jpeg(120)] * 3
        clock = [0.0]

        def fetch(url, **_):
            return frames.pop(0), json.dumps(metadata)

        with tempfile.TemporaryDirectory() as temporary:
            store = CaptureStore(Path(temporary))
            journal = []
            service = MotionService("http://cam", store, object(), poll_seconds=2, fetcher=fetch,
                                    collection_mode=True, skip_dark_below=20, monotonic=lambda: clock[0],
                                    journal=lambda kind, **fields: journal.append(kind))
            for step in range(6):
                clock[0] = step * 40.0
                service._collection_capture_once()
            state = service.describe()
            saved = list(Path(temporary).rglob("capture_*.jpg"))
        # dark at 0, 40 (not yet a minute), 80 (gate closes: skipped); light at 120, 160 (still
        # within the minute: skipped), 200 (gate opens: saved)
        self.assertEqual(journal, ["camera_dark", "camera_light"])
        self.assertEqual(len(saved), 3)
        self.assertEqual(state["frames_dark_skipped"], 3)
        self.assertFalse(state["dark"])

    def test_setting_defaults_to_20(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = HubSettings(Path(temporary) / "hub_settings.json", {})
            self.assertEqual(settings.value["skip_dark_below"], 20)
            self.assertEqual(settings.propose({"skip_dark_below": 0})["skip_dark_below"], 0)
            with self.assertRaises(ValueError):
                settings.propose({"skip_dark_below": 300})


class PruneScriptTests(unittest.TestCase):
    def test_dry_run_then_apply_keeps_uploads_and_reviews(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "prune_dark_frames", Path(__file__).resolve().parents[1] / "scripts" / "prune_dark_frames.py")
        prune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prune)
        with tempfile.TemporaryDirectory() as temporary:
            day = Path(temporary) / "2026" / "12" / "07"
            (day / "crops").mkdir(parents=True)

            def capture(name, level, source, reviewed=False):
                (day / f"{name}.jpg").write_bytes(jpeg(level, size=(64, 48)))
                (day / f"{name}.json").write_text(json.dumps({"source": source}))
                (day / f"{name}.inference.json").write_text("{}")
                if reviewed:
                    (day / f"{name}.review.json").write_text("{}")

            capture("capture_a", 5, "pi_motion_poll")
            (day / "crops" / "capture_a_bird_00.png").write_bytes(b"png")
            capture("capture_b", 120, "pi_motion_poll")
            capture("capture_c", 5, "motion")
            capture("capture_d", 5, "pi_motion_poll", reviewed=True)
            prune.main([temporary])
            self.assertTrue((day / "capture_a.jpg").exists())  # dry run deletes nothing
            prune.main([temporary, "--apply"])
            left = sorted(p.name for p in day.rglob("*") if p.is_file())
        self.assertNotIn("capture_a.jpg", left)
        self.assertNotIn("capture_a.inference.json", left)
        self.assertNotIn("capture_a_bird_00.png", left)
        for kept in ("capture_b.jpg", "capture_c.jpg", "capture_d.jpg"):
            self.assertIn(kept, left)


if __name__ == "__main__":
    unittest.main()
