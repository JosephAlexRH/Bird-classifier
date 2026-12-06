"""Pi-side background modelling and full-resolution motion crop selection."""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

try:
    import cv2 as _cv2
except ImportError:  # NumPy fallback is covered by tests and works on minimal Pi installs.
    _cv2 = None


MOTION_SCHEMA_VERSION = 1
FINAL_CROP_SOURCE = "capture_motion_record.selection.final_bounds_px"
MAXIMUM_REGIONS = 8
MAXIMUM_EXCLUSIONS = 8


@dataclass(frozen=True)
class MotionConfig:
    background_frames: int = 9
    minimum_background_frames: int = 3
    minimum_threshold: int = 20
    maximum_threshold: int = 48
    noise_multiplier: float = 4.5
    margin_fraction: float = 0.20
    minimum_crop_size: int = 160
    minimum_component_pixels: int = 100
    minimum_component_fraction: float = 0.0005
    maximum_component_fraction: float = 0.20
    maximum_foreground_fraction: float = 0.30
    minimum_fill_ratio: float = 0.15
    minimum_dominance: float = 0.50
    minimum_largest_ratio: float = 1.5
    minimum_component_dimension: int = 5
    admission_seconds: float = 2.0
    # 1 keeps the original single largest-blob selection. Above 1, every qualifying
    # blob is grouped into up to this many crops so several birds can be boxed at once.
    maximum_regions: int = 1
    # Nearby blobs share one crop while their union stays within this many pixels a side,
    # which keeps each crop close to the detector's native scale (224 px input).
    maximum_region_size: int = 192

    def __post_init__(self) -> None:
        if self.background_frames < 1 or self.background_frames % 2 == 0:
            raise ValueError("background_frames must be a positive odd number")
        if not 1 <= self.minimum_background_frames <= self.background_frames:
            raise ValueError("minimum_background_frames is out of range")
        if self.minimum_crop_size < 1 or not 0 <= self.margin_fraction < 1:
            raise ValueError("crop settings are invalid")
        if not 1 <= self.maximum_regions <= MAXIMUM_REGIONS or self.maximum_region_size < 1:
            raise ValueError("region settings are invalid")

    @property
    def sha256(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


class RunningMedianBackground:
    """One restart-scoped grayscale background window for a single camera."""

    def __init__(self, config: MotionConfig = MotionConfig(), *, camera_id: str = "camera") -> None:
        self.config = config
        self.camera_id = camera_id
        self.epoch = uuid.uuid4().hex
        self._frames: deque[np.ndarray] = deque(maxlen=config.background_frames)
        self._median: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None
        self.last_admitted_at: float | None = None

    @property
    def sample_count(self) -> int:
        return len(self._frames)

    @property
    def ready(self) -> bool:
        return self.sample_count >= self.config.minimum_background_frames

    def reset(self, *, camera_id: str | None = None) -> None:
        if camera_id is not None:
            self.camera_id = camera_id
        self.epoch = uuid.uuid4().hex
        self._frames.clear()
        self._median = None
        self._shape = None
        self.last_admitted_at = None

    def admit(self, gray: np.ndarray, *, now: float | None = None, force: bool = False) -> bool:
        gray = validate_gray(gray)
        now = time.monotonic() if now is None else float(now)
        if not force and self.last_admitted_at is not None:
            if now - self.last_admitted_at < self.config.admission_seconds:
                return False
        if self._shape is not None and gray.shape != self._shape:
            self.reset()
        self._shape = gray.shape
        self._frames.append(np.ascontiguousarray(gray.copy()))
        self._median = None
        self.last_admitted_at = now
        return True

    def median(self) -> np.ndarray | None:
        if not self.ready:
            return None
        if self._median is None:
            frames = tuple(self._frames)
            if len(frames) % 2 == 0:
                frames = frames[1:]  # Use the newest odd count during warm-up.
            stack = np.stack(frames, axis=0)
            middle = stack.shape[0] // 2
            self._median = np.partition(stack, middle, axis=0)[middle].astype(np.uint8)
        return self._median


def validate_gray(gray: np.ndarray) -> np.ndarray:
    gray = np.asarray(gray)
    if gray.dtype != np.uint8 or gray.ndim != 2 or min(gray.shape) < 1:
        raise ValueError("Expected a non-empty HxW uint8 grayscale image")
    return gray


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an HxWx3 uint8 RGB image")
    if _cv2 is not None:
        return _cv2.cvtColor(rgb, _cv2.COLOR_RGB2GRAY)
    values = (
        rgb[..., 0].astype(np.uint16) * 77
        + rgb[..., 1].astype(np.uint16) * 150
        + rgb[..., 2].astype(np.uint16) * 29
        + 128
    ) >> 8
    return values.astype(np.uint8)


def normalized_roi_bounds(roi: Any, width: int, height: int) -> tuple[int, int, int, int]:
    keys = {"x", "y", "width", "height"}
    if not isinstance(roi, dict) or set(roi) != keys:
        raise ValueError("Static ROI must contain exactly x, y, width, and height")
    values = []
    for key in ("x", "y", "width", "height"):
        value = roi[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Static ROI {key} must be finite and numeric")
        values.append(float(value))
    x, y, roi_width, roi_height = values
    if x < 0 or y < 0 or roi_width <= 0 or roi_height <= 0 or x + roi_width > 1.000001 or y + roi_height > 1.000001:
        raise ValueError("Static ROI lies outside the normalized frame")
    return (
        max(0, int(math.floor(x * width))),
        max(0, int(math.floor(y * height))),
        min(width, int(math.ceil((x + roi_width) * width))),
        min(height, int(math.ceil((y + roi_height) * height))),
    )


def final_crop_bounds(
    bounds: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    *,
    margin_fraction: float = 0.20,
    minimum_size: int = 160,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bounds
    if not (0 <= left < right <= frame_width and 0 <= top < bottom <= frame_height):
        raise ValueError("Crop bounds are outside the image")
    width, height = right - left, bottom - top
    target_width = min(frame_width, max(minimum_size, int(math.ceil(width * (1 + margin_fraction)))))
    target_height = min(frame_height, max(minimum_size, int(math.ceil(height * (1 + margin_fraction)))))
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    crop_left = int(math.floor(center_x - target_width / 2))
    crop_top = int(math.floor(center_y - target_height / 2))
    crop_left = min(max(0, crop_left), frame_width - target_width)
    crop_top = min(max(0, crop_top), frame_height - target_height)
    return crop_left, crop_top, crop_left + target_width, crop_top + target_height


def _blur(gray: np.ndarray) -> np.ndarray:
    if _cv2 is not None:
        return _cv2.GaussianBlur(gray, (5, 5), 0)
    padded = np.pad(gray.astype(np.uint16), 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5))
    return np.rint(windows.mean(axis=(-1, -2))).astype(np.uint8)


def _binary_morphology(mask: np.ndarray) -> np.ndarray:
    if _cv2 is not None:
        opened = _cv2.morphologyEx(mask.astype(np.uint8), _cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return _cv2.morphologyEx(opened, _cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)

    def erode(value: np.ndarray, size: int) -> np.ndarray:
        padded = np.pad(value, size // 2, constant_values=False)
        return np.lib.stride_tricks.sliding_window_view(padded, (size, size)).all(axis=(-1, -2))

    def dilate(value: np.ndarray, size: int) -> np.ndarray:
        padded = np.pad(value, size // 2, constant_values=False)
        return np.lib.stride_tricks.sliding_window_view(padded, (size, size)).any(axis=(-1, -2))

    return erode(dilate(dilate(erode(mask, 3), 3), 7), 7)


def _components(mask: np.ndarray) -> list[dict[str, int]]:
    if _cv2 is not None:
        count, _, stats, _ = _cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        return [
            {"left": int(s[0]), "top": int(s[1]), "right": int(s[0] + s[2]),
             "bottom": int(s[1] + s[3]), "area": int(s[4])}
            for s in stats[1:count]
        ]
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[dict[str, int]] = []
    for y, x in zip(*np.nonzero(mask & ~visited)):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = True
        area = 0
        left = right = int(x)
        top = bottom = int(y)
        while stack:
            cy, cx = stack.pop()
            area += 1
            left, right = min(left, cx), max(right, cx)
            top, bottom = min(top, cy), max(bottom, cy)
            for ny in range(max(0, cy - 1), min(mask.shape[0], cy + 2)):
                for nx in range(max(0, cx - 1), min(mask.shape[1], cx + 2)):
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        components.append({"left": left, "top": top, "right": right + 1, "bottom": bottom + 1, "area": area})
    return components


def validate_exclusions(value: Any) -> list[dict[str, float]]:
    """Normalized ``{x, y, width, height}`` rectangles that motion analysis ignores."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Exclusion zones must be a list of rectangles.")
    if len(value) > MAXIMUM_EXCLUSIONS:
        raise ValueError(f"At most {MAXIMUM_EXCLUSIONS} exclusion zones are allowed per camera.")
    zones = []
    for zone in value:
        try:
            normalized_roi_bounds(zone, 1000, 1000)
        except ValueError as error:
            raise ValueError(f"Invalid exclusion zone: {error}") from None
        zones.append({key: float(zone[key]) for key in ("x", "y", "width", "height")})
    return zones


def exclusion_bounds(exclusions: Any, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Pixel rectangles (half-open) covered by the exclusion zones."""
    return [normalized_roi_bounds(zone, width, height) for zone in validate_exclusions(exclusions)]


def _region_cover(boxes: list[list[float]], maximum_size: int) -> list[list[float]]:
    """Greedily merge blob boxes [l, t, r, b, area, count, score] while the union fits maximum_size.

    Regions come back best score first. A blob's score is its area times its fill ratio, so a
    compact patch (a bird) outranks a larger but sparse one (swaying leaves, wires, edges).
    """
    regions = [list(box) for box in boxes]
    merged = True
    while merged and len(regions) > 1:
        merged = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i], regions[j]
                left, top = min(a[0], b[0]), min(a[1], b[1])
                right, bottom = max(a[2], b[2]), max(a[3], b[3])
                if max(right - left, bottom - top) <= maximum_size:
                    regions[i] = [left, top, right, bottom, a[4] + b[4], a[5] + b[5], a[6] + b[6]]
                    del regions[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(regions, key=lambda region: region[6], reverse=True)


def _contained_fraction(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    width = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return width * height / area


def select_motion_crop(
    gray: np.ndarray,
    background: np.ndarray | None,
    static_roi: Any,
    config: MotionConfig = MotionConfig(),
    pixel_thresholds: np.ndarray | None = None,
    exclusions: Any = None,
) -> dict[str, Any]:
    """Return motion crops or a strict static-ROI fallback.

    With ``config.maximum_regions == 1`` this is the original single largest-blob
    selector. Above 1, every qualifying blob is grouped into crops (largest motion
    first) and recorded under ``regions``; ``selection`` is always the first crop.
    ``exclusions`` (normalized rectangles) are removed from the analysed area.
    """
    gray = validate_gray(gray)
    height, width = gray.shape
    roi_bounds = normalized_roi_bounds(static_roi, width, height)
    excluded = exclusion_bounds(exclusions, width, height)
    multi = config.maximum_regions > 1
    fallback_reason = "background_warming" if background is None else None
    detection: dict[str, Any] = {"status": "fallback", "reason": fallback_reason}
    tight_bounds: tuple[int, int, int, int] | None = None
    regions: list[dict[str, Any]] = []
    regions_dropped = 0
    if background is not None:
        background = validate_gray(background)
        if background.shape != gray.shape:
            fallback_reason = "background_shape_mismatch"
        else:
            left, top, right, bottom = roi_bounds
            search = np.zeros(gray.shape, dtype=bool)
            search[top:bottom, left:right] = True
            for zone_left, zone_top, zone_right, zone_bottom in excluded:
                search[zone_top:zone_bottom, zone_left:zone_right] = False
            search_area = int(search.sum()) if excluded else (right - left) * (bottom - top)
            current_blur, background_blur = _blur(gray), _blur(background)
            signed = current_blur.astype(np.int16) - background_blur.astype(np.int16)
            roi_signed = signed[search] if excluded else signed[top:bottom, left:right]
            if search_area == 0:
                fallback_reason = "analysis_area_excluded"
            else:
                global_shift = float(np.median(roi_signed))
                residual = np.abs(signed.astype(np.float32) - global_shift)
                sigma = float(1.4826 * np.median(np.abs(roi_signed.astype(np.float32) - global_shift)))
                raw_threshold = max(config.minimum_threshold, int(math.ceil(config.noise_multiplier * sigma)))
                if raw_threshold > config.maximum_threshold:
                    fallback_reason = "excessive_noise"
                else:
                    thresholds = raw_threshold
                    if pixel_thresholds is not None:
                        if pixel_thresholds.shape != gray.shape or pixel_thresholds.dtype != np.uint8:
                            raise ValueError('Background noise map shape or dtype does not match frame')
                        thresholds = np.maximum(raw_threshold, pixel_thresholds)
                    mask = residual >= thresholds
                    mask = _binary_morphology(mask & search) & search
                    components = sorted(_components(mask), key=lambda item: item["area"], reverse=True)
                    foreground = int(mask.sum())
                    detection.update({
                        "threshold": raw_threshold, "noise_sigma": sigma, "global_shift": global_shift,
                        'calibrated_pixel_thresholds': pixel_thresholds is not None,
                        "changed_pixels": foreground, "component_count": len(components),
                    })
                    if excluded:
                        detection["analysed_pixels"] = search_area
                    minimum_area = max(config.minimum_component_pixels,
                                       int(math.ceil(config.minimum_component_fraction * search_area)))
                    if not components or foreground == 0:
                        fallback_reason = "no_changed_blob"
                    elif foreground > config.maximum_foreground_fraction * search_area:
                        fallback_reason = "broad_scene_change"
                    elif multi:
                        qualifying = [
                            [c["left"], c["top"], c["right"], c["bottom"], c["area"], 1,
                             c["area"] ** 2 / ((c["right"] - c["left"]) * (c["bottom"] - c["top"]))]
                            for c in components
                            if c["area"] >= minimum_area
                            and c["right"] - c["left"] >= config.minimum_component_dimension
                            and c["bottom"] - c["top"] >= config.minimum_component_dimension
                            and c["area"] / ((c["right"] - c["left"]) * (c["bottom"] - c["top"])) >= config.minimum_fill_ratio
                        ]
                        detection["qualifying_components"] = len(qualifying)
                        if not qualifying:
                            fallback_reason = "below_minimum_area"
                        else:
                            for blob in _region_cover(qualifying, config.maximum_region_size):
                                blob_bounds = (blob[0], blob[1], blob[2], blob[3])
                                final = final_crop_bounds(blob_bounds, width, height,
                                                          margin_fraction=config.margin_fraction,
                                                          minimum_size=config.minimum_crop_size)
                                # A small blob already inside a larger crop needs no crop of its own.
                                if any(_contained_fraction(blob_bounds, _crop_tuple(r["final_bounds_px"])) >= 0.999
                                       for r in regions):
                                    continue
                                if len(regions) >= config.maximum_regions:
                                    regions_dropped += 1
                                    continue
                                regions.append({
                                    "final_bounds_px": _bounds_dict(final),
                                    "blob_bounds_px": _bounds_dict(blob_bounds),
                                    "changed_pixels": int(blob[4]),
                                    "component_count": int(blob[5]),
                                    "score": round(float(blob[6]), 1),
                                })
                            tight_bounds = _crop_tuple(regions[0]["blob_bounds_px"])
                            fallback_reason = None
                            detection.update({"status": "clear_blob", "reason": None,
                                              "largest": {**components[0]},
                                              "second_area": components[1]["area"] if len(components) > 1 else 0,
                                              "region_count": len(regions), "regions_dropped": regions_dropped})
                    else:
                        largest = components[0]
                        second_area = components[1]["area"] if len(components) > 1 else 0
                        box_area = (largest["right"] - largest["left"]) * (largest["bottom"] - largest["top"])
                        border_touches = sum((largest["left"] <= left, largest["top"] <= top,
                                              largest["right"] >= right, largest["bottom"] >= bottom))
                        clear = (
                            largest["area"] >= minimum_area
                            and largest["area"] <= config.maximum_component_fraction * search_area
                            and largest["right"] - largest["left"] >= config.minimum_component_dimension
                            and largest["bottom"] - largest["top"] >= config.minimum_component_dimension
                            and largest["area"] / box_area >= config.minimum_fill_ratio
                            and largest["area"] / foreground >= config.minimum_dominance
                            and (second_area == 0 or largest["area"] / second_area >= config.minimum_largest_ratio)
                            and border_touches < 3
                        )
                        if clear:
                            tight_bounds = (largest["left"], largest["top"], largest["right"], largest["bottom"])
                            fallback_reason = None
                            detection.update({"status": "clear_blob", "reason": None, "largest": largest, "second_area": second_area})
                        else:
                            fallback_reason = "ambiguous_blob"
    selected_bounds = tight_bounds or roi_bounds
    if regions:
        final_bounds = _crop_tuple(regions[0]["final_bounds_px"])
    else:
        final_bounds = final_crop_bounds(
            selected_bounds, width, height,
            margin_fraction=config.margin_fraction, minimum_size=config.minimum_crop_size,
        )
    source = "dynamic_motion_blob" if tight_bounds else "static_roi_fallback"
    detection["status"] = "clear_blob" if tight_bounds else "fallback"
    detection["reason"] = fallback_reason
    record = {
        "schema_version": MOTION_SCHEMA_VERSION,
        "producer": {"name": "pi_motion_blob", "version": 1, "config_sha256": config.sha256},
        "static_roi": {"source": "capture_sidecar.camera.requested.motion.roi", "normalized": dict(static_roi)},
        "detection": {**detection, "tight_blob_bounds_px": _bounds_dict(tight_bounds) if tight_bounds else None},
        "selection": {
            "source": source,
            "fallback_reason": fallback_reason,
            "coordinate_space": "original_decoded_frame_pixels",
            "bounds_semantics": "half_open_left_top_right_bottom",
            "final_bounds_px": _bounds_dict(final_bounds),
            "margin_total_fraction": config.margin_fraction,
            "minimum_size_px": config.minimum_crop_size,
        },
    }
    if multi:
        record["producer"]["version"] = 2
        record["regions"] = regions
        record["regions_policy"] = {"maximum_regions": config.maximum_regions,
                                    "maximum_region_size_px": config.maximum_region_size,
                                    "order": "area_times_fill_descending", "dropped": regions_dropped}
    if excluded:
        record["exclusions"] = {"normalized": validate_exclusions(exclusions),
                                "pixel_bounds": [_bounds_dict(zone) for zone in excluded]}
    canonical = json.dumps(record["selection"], sort_keys=True, separators=(",", ":")).encode()
    record["crop_id"] = hashlib.sha256(canonical).hexdigest()
    return record


CAMERA_MOTION_SOURCE = "camera_motion"


def camera_motion_record(
    camera_motion: dict[str, Any],
    static_roi: Any,
    width: int,
    height: int,
    config: MotionConfig = MotionConfig(),
    exclusions: Any = None,
    maximum_regions: int = MAXIMUM_REGIONS,
) -> dict[str, Any]:
    """Motion record (same schema as :func:`select_motion_crop`) from the boxes a camera
    found itself and sent as ``motion.regions`` in its upload metadata (plan A1/A5).

    Each normalized box becomes a detector crop with the usual margin and minimum size,
    largest first as the camera ordered them. Without usable boxes the record falls back
    to the static ROI, like a Pi motion record without a background. The boxes come from
    the trigger's analysis frame; later burst frames reuse them (``camera_motion`` says
    which frame of the burst this is), and the crop margin absorbs a bird's small moves.
    """
    roi_bounds = normalized_roi_bounds(static_roi, width, height)
    excluded = exclusion_bounds(exclusions, width, height)
    regions: list[dict[str, Any]] = []
    dropped = invalid = 0
    for region in camera_motion.get("regions") or []:
        try:
            box = {key: region[key] for key in ("x", "y", "width", "height")}
            blob_bounds = normalized_roi_bounds(box, width, height)
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        final = final_crop_bounds(blob_bounds, width, height, margin_fraction=config.margin_fraction,
                                  minimum_size=config.minimum_crop_size)
        if any(_contained_fraction(blob_bounds, _crop_tuple(r["final_bounds_px"])) >= 0.999 for r in regions):
            continue
        if len(regions) >= maximum_regions:
            dropped += 1
            continue
        changed = region.get("changed_pixels")
        fill = region.get("fill")
        changed = int(changed) if isinstance(changed, (int, float)) and not isinstance(changed, bool) else 0
        fill = float(fill) if isinstance(fill, (int, float)) and not isinstance(fill, bool) else 0.0
        regions.append({
            "final_bounds_px": _bounds_dict(final),
            "blob_bounds_px": _bounds_dict(blob_bounds),
            "changed_pixels": changed,  # in the camera's 80x60 analysis image
            "component_count": int(region.get("blobs") or 1),
            "score": round(changed * fill, 1),
            "normalized": {key: float(box[key]) for key in box},
        })
    reason = None if regions else "no_camera_regions"
    tight = _crop_tuple(regions[0]["blob_bounds_px"]) if regions else None
    final_bounds = (_crop_tuple(regions[0]["final_bounds_px"]) if regions else
                    final_crop_bounds(roi_bounds, width, height, margin_fraction=config.margin_fraction,
                                      minimum_size=config.minimum_crop_size))
    decision = camera_motion.get("decision") if isinstance(camera_motion.get("decision"), dict) else {}
    record: dict[str, Any] = {
        "schema_version": MOTION_SCHEMA_VERSION,
        "producer": {"name": CAMERA_MOTION_SOURCE, "version": 1, "config_sha256": config.sha256,
                     "camera_producer": camera_motion.get("producer")},
        "static_roi": {"source": "capture_sidecar.camera.requested.motion.roi", "normalized": dict(static_roi)},
        "detection": {"status": "clear_blob" if regions else "fallback", "reason": reason,
                      "region_count": len(regions), "regions_dropped": dropped, "regions_invalid": invalid,
                      "camera_decision": decision,
                      "tight_blob_bounds_px": _bounds_dict(tight) if tight else None},
        "selection": {
            "source": CAMERA_MOTION_SOURCE if regions else "static_roi_fallback",
            "fallback_reason": reason,
            "coordinate_space": "original_decoded_frame_pixels",
            "bounds_semantics": "half_open_left_top_right_bottom",
            "final_bounds_px": _bounds_dict(final_bounds),
            "margin_total_fraction": config.margin_fraction,
            "minimum_size_px": config.minimum_crop_size,
        },
        "regions": regions,
        "regions_policy": {"maximum_regions": maximum_regions, "order": "camera_largest_first",
                           "dropped": dropped},
        "camera_motion": {key: camera_motion.get(key) for key in (
            "trigger_id", "trigger_seq", "burst_index", "burst_count", "frame_offset_ms")
            if camera_motion.get(key) is not None},
    }
    if excluded:
        record["exclusions"] = {"normalized": validate_exclusions(exclusions),
                                "pixel_bounds": [_bounds_dict(zone) for zone in excluded]}
    canonical = json.dumps(record["selection"], sort_keys=True, separators=(",", ":")).encode()
    record["crop_id"] = hashlib.sha256(canonical).hexdigest()
    return record


def motion_crops(motion: dict[str, Any]) -> list[dict[str, int]]:
    """Every detector crop a motion record asks for, primary first, as left/top/right/bottom."""
    keys = ("left", "top", "right", "bottom")
    crops = [{key: int(motion["selection"]["final_bounds_px"][key]) for key in keys}]
    for region in motion.get("regions") or []:
        crop = {key: int(region["final_bounds_px"][key]) for key in keys}
        if crop not in crops:
            crops.append(crop)
    return crops


def _crop_tuple(bounds: dict[str, int]) -> tuple[int, int, int, int]:
    return int(bounds["left"]), int(bounds["top"]), int(bounds["right"]), int(bounds["bottom"])


def _bounds_dict(bounds: tuple[int, int, int, int]) -> dict[str, int]:
    left, top, right, bottom = bounds
    return {"left": left, "top": top, "right": right, "bottom": bottom,
            "width": right - left, "height": bottom - top}


def should_admit_background(inference: dict[str, Any], *, threshold: float) -> bool:
    if inference.get("status") != "complete" or inference.get("is_bird") is not False:
        return False
    probability = inference.get("bird_probability")
    return isinstance(probability, (int, float)) and not isinstance(probability, bool) and math.isfinite(probability) and probability <= min(0.25, 0.5 * threshold)
