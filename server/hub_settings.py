"""Validated, persistent hub controls, independent of firmware motion mode."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

try:
    from .collection import write_review_record
    from .motion_crop import MAXIMUM_REGIONS, validate_exclusions
except ImportError:
    from collection import write_review_record
    from motion_crop import MAXIMUM_REGIONS, validate_exclusions

CAMERA_FIELDS = {"capture_enabled", "exclusions", "capture_owner"}
# Who finds motion for a camera (plan A4). "auto" (the default, not stored)
# follows what the camera reports in its heartbeat; "pi" polls it; "camera"
# takes its own motion uploads and only samples the empty scene.
CAPTURE_OWNERS = ("auto", "pi", "camera")


class HubSettings:
    BOOL_FIELDS = {"capture_enabled", "collection_mode", "detector_enabled", "species_enabled", "species_shadow",
                   "motion_localization_enabled", "motion_triggered"}
    NUMERIC_LIMITS = {'poll_seconds': (.25, 3600), 'detector_threshold': (0, 1),
                      'motion_threshold': (1, 128), 'motion_minimum_area': (1, 1000000),
                      'empty_sample_seconds': (0, 86400), 'motion_max_regions': (1, MAXIMUM_REGIONS),
                      'skip_dark_below': (0, 255)}
    WHOLE_NUMBERS = ('motion_threshold', 'motion_minimum_area', 'motion_max_regions', 'skip_dark_below')

    def __init__(self, path: Path, defaults: dict):
        self.path = path
        self.value = {"schema_version": 1, "revision": 0, "capture_enabled": True,
            "collection_mode": False, "detector_enabled": True, "species_enabled": False,
            "motion_localization_enabled": True, "poll_seconds": 2.0,
            "detector_threshold": .5, "per_camera": {}, **defaults}
        # Species results are recorded but never used for labels until a species model
        # has passed its field checks (plan A6, Part E).
        self.value.setdefault("species_shadow", True)
        # Polled frames darker than this (mean 0-255 in the analysis area) are not saved;
        # 0 saves everything (server/dark_frames.py).
        self.value.setdefault("skip_dark_below", 20)
        self.value.update({'motion_triggered': True, 'motion_threshold': 20,
                           'motion_minimum_area': 100, 'empty_sample_seconds': 300,
                           'motion_max_regions': 4})
        self.value.update(defaults)
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or loaded.get("schema_version") != 1:
                raise ValueError(f"Unsupported hub settings file: {path}")
            patch = {k: v for k, v in loaded.items() if k not in {"schema_version", "revision", "per_camera"}}
            proposed = self.propose(patch, validate_combination=False)
            cameras = loaded.get("per_camera", {})
            if not isinstance(cameras, dict) or any(not isinstance(k, str) or not isinstance(v, dict)
                or not v or set(v) - CAMERA_FIELDS
                or ("capture_enabled" in v and type(v["capture_enabled"]) is not bool)
                or ("capture_owner" in v and v["capture_owner"] not in CAPTURE_OWNERS[1:])
                for k, v in cameras.items()):
                raise ValueError("Invalid per-camera capture settings")
            for entry in cameras.values():
                if "exclusions" in entry:
                    entry["exclusions"] = validate_exclusions(entry["exclusions"])
            revision = loaded.get("revision", 0)
            if type(revision) is not int or revision < 0:
                raise ValueError("Invalid hub settings revision")
            proposed.update(revision=revision, per_camera=cameras)
            self.value = proposed

    def snapshot(self):
        return copy.deepcopy(self.value)

    def propose(self, patch, *, camera_id=None, validate_combination=True):
        if not isinstance(patch, dict) or not patch:
            raise ValueError("Supply settings to change.")
        result = self.snapshot()
        if camera_id is not None:
            if set(patch) - CAMERA_FIELDS:
                raise ValueError("Per-camera settings accept capture_enabled, exclusions and capture_owner.")
            if "capture_enabled" in patch and type(patch["capture_enabled"]) is not bool:
                raise ValueError("Per-camera settings accept capture_enabled: true or false.")
            entry = dict(result["per_camera"].get(camera_id, {}))
            if "capture_enabled" in patch:
                entry["capture_enabled"] = patch["capture_enabled"]
            if "capture_owner" in patch:
                if patch["capture_owner"] not in CAPTURE_OWNERS:
                    raise ValueError("capture_owner must be auto, pi or camera.")
                if patch["capture_owner"] == "auto":
                    entry.pop("capture_owner", None)
                else:
                    entry["capture_owner"] = patch["capture_owner"]
            if "exclusions" in patch:
                zones = validate_exclusions(patch["exclusions"])
                if zones:
                    entry["exclusions"] = zones
                else:
                    entry.pop("exclusions", None)
            if entry:
                result["per_camera"][camera_id] = entry
            else:
                result["per_camera"].pop(camera_id, None)
        else:
            allowed = self.BOOL_FIELDS | set(self.NUMERIC_LIMITS)
            if set(patch) - allowed:
                raise ValueError("Unknown hub settings: " + ", ".join(sorted(set(patch) - allowed)))
            for key, value in patch.items():
                if key in self.BOOL_FIELDS:
                    if type(value) is not bool:
                        raise ValueError(f"{key} must be true or false.")
                else:
                    low, high = self.NUMERIC_LIMITS[key]
                    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                        raise ValueError(f"{key} must be between {low} and {high}.")
                    if key in self.WHOLE_NUMBERS and int(value) != value:
                        raise ValueError(f'{key} must be a whole number.')
                result[key] = value
        if validate_combination:
            if result['motion_triggered'] and not result['collection_mode'] and not result['motion_localization_enabled']:
                raise ValueError('Enable Pi motion localization to require motion, or turn off Require motion before bird detection.')
            if result["species_enabled"] and not result["detector_enabled"]:
                raise ValueError("Enable bird detection before enabling species inference.")
            if not result["collection_mode"] and not result["detector_enabled"]:
                raise ValueError("Choose Save all originals before turning analysis off, so captures can be retained.")
        result["revision"] += 1
        return result

    def save(self, proposed):
        write_review_record(self.path, proposed)
        self.value = copy.deepcopy(proposed)

    def camera_running(self, camera_id):
        return self.value["capture_enabled"] and self.value["per_camera"].get(camera_id, {}).get("capture_enabled", True)

    def camera_capture_owner(self, camera_id):
        return self.value["per_camera"].get(camera_id, {}).get("capture_owner", "auto")

    def camera_exclusions(self, camera_id):
        return copy.deepcopy(self.value["per_camera"].get(camera_id, {}).get("exclusions", []))
