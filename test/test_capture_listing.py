"""The dashboard's newest-first capture listing must match the full-scan semantics
while reading only the sidecars it needs (it is polled every few seconds)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from server.capture_storage import capture_files, iter_capture_files_newest_first
from server.raspberry_pi_server import create_app

JPEG = b"\xff\xd8" + b"\x00" * 16 + b"\xff\xd9"


def write_capture(root: Path, day: str, n: int, camera: str, *, flat: bool = False) -> str:
    cid = f"capture_{day}T{n:06d}_000000Z_{n:08x}"
    folder = root if flat else root / day[:4] / day[4:6] / day[6:]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{cid}.jpg").write_bytes(JPEG)
    (folder / f"{cid}.json").write_text(json.dumps(
        {"capture_id": cid, "camera_id": f"hw_{camera}", "camera_registry_id": camera}), encoding="utf-8")
    return cid


class CaptureListingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ids = []
        # Legacy flat captures (before date folders) interleaved with dated ones.
        for n in range(6):
            self.ids.append(write_capture(self.root, "20261128", n, "cam_a" if n % 2 else "cam_b", flat=True))
        for day in ("20261130", "20261201", "20261202"):
            for n in range(5):
                self.ids.append(write_capture(self.root, day, n, "cam_a" if n % 3 else "cam_b"))
        # A stray legacy capture newer than some dated ones must still sort by name.
        self.ids.append(write_capture(self.root, "20261201", 999, "cam_a", flat=True))
        self.ids.sort()

    def tearDown(self):
        self.temp.cleanup()

    def test_iterator_matches_full_sort(self):
        expected = sorted(capture_files(self.root), key=lambda p: p.name, reverse=True)
        self.assertEqual([p.name for p in iter_capture_files_newest_first(self.root)],
                         [p.name for p in expected])

    def full_scan(self, camera=None, before="", after=""):
        paths = sorted(capture_files(self.root), key=lambda p: p.name)
        if camera:
            paths = [p for p in paths if json.loads(p.with_suffix(".json").read_text())["camera_registry_id"] == camera]
        if after:
            paths = [p for p in paths if p.stem > after]
        if before:
            paths = [p for p in paths if p.stem < before]
        return [p.stem for p in reversed(paths)]

    def test_desc_pages_match_full_scan(self):
        client = create_app(self.root).test_client()
        for camera in (None, "cam_a", "cam_b", "cam_missing"):
            for limit in (1, 3, 7, 50):
                expected = self.full_scan(camera)
                got, before = [], ""
                while True:
                    q = f"/api/captures?order=desc&limit={limit}" + (f"&camera_registry_id={camera}" if camera else "")
                    page = client.get(q + (f"&before={before}" if before else "")).get_json()
                    got += [c["capture_id"] for c in page["captures"]]
                    self.assertLessEqual(len(page["captures"]), limit)
                    if not page["has_more"]:
                        break
                    before = page["next_before"]
                self.assertEqual(got, expected, (camera, limit))

    def test_desc_with_after(self):
        client = create_app(self.root).test_client()
        after = self.ids[5]
        page = client.get(f"/api/captures?order=desc&limit=200&after={after}").get_json()
        self.assertEqual([c["capture_id"] for c in page["captures"]], self.full_scan(after=after))
        self.assertFalse(page["has_more"])

    def test_latest_page_reads_few_sidecars(self):
        for n in range(200):
            write_capture(self.root, "20261125", n, "cam_a", flat=True)
        client = create_app(self.root).test_client()
        original = Path.read_text
        reads = []

        def counting(self, *args, **kwargs):
            if self.name.startswith("capture_") and self.suffix == ".json" and not self.name.endswith(
                    (".inference.json", ".review.json", ".motion.json")):
                reads.append(self.name)
            return original(self, *args, **kwargs)

        with patch.object(Path, "read_text", counting):
            page = client.get("/api/captures?order=desc&limit=2&camera_registry_id=cam_b").get_json()
        self.assertEqual(len(page["captures"]), 2)
        self.assertTrue(page["has_more"])
        # Two summaries plus the handful of newest sidecars checked, never all 222.
        self.assertLess(len(reads), 20)


if __name__ == "__main__":
    unittest.main()
