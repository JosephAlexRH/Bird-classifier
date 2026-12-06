"""TFLite bird-presence and species inference with durable result records."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

try:  # Bundles libjpeg-turbo and exposes the DCT/upsampling flags TensorFlow uses.
    import simplejpeg as _simplejpeg
except ImportError:  # Pillow fallback: accurate DCT, so pixels differ slightly from training.
    _simplejpeg = None


INFERENCE_SCHEMA_VERSION = 4
DEFAULT_IMAGE_SIZE = 224
CONTRACT_FILENAME = "inference_contract.json"
DETECTOR_CONTRACT_FILENAME = "detector_contract.json"
SPECIES_CONTRACT_FILENAME = "species_contract.json"
ROI_LOCALIZER_CONTRACT_FILENAME = "esp32_detector_contract.json"
SPECIES_BOX_GEOMETRY = "detector_box_square_context_crop_then_letterbox"
SPECIES_MAX_BOXES = 5
DEFAULT_LOCALIZER_MIN_SCORE = 0.05
# A frame counts as confidently empty (for an empty-scene localiser reference) at or below
# min(this, half the bird threshold): the same rule that admits frames to the motion background.
EMPTY_REFERENCE_MAX_PROBABILITY = 0.25
LETTERBOX_GEOMETRY = "letterbox"
ROI_CROP_GEOMETRY = "roi_crop_then_letterbox"
SELECTED_CROP_GEOMETRY = "selected_crop_then_letterbox"
ROI_PADDING_FRACTION = 0.20
SELECTED_CROP_SOURCE = "capture_motion_record.selection.final_bounds_px"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _interpreter_class():
    """Return an available TFLite Interpreter without requiring full TensorFlow on Pi."""
    errors: list[str] = []
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter, "ai_edge_litert"
    except ImportError as error:
        errors.append(f"ai-edge-litert: {error}")
    try:
        from tflite_runtime.interpreter import Interpreter

        return Interpreter, "tflite_runtime"
    except ImportError as error:
        errors.append(f"tflite-runtime: {error}")
    try:
        import tensorflow as tf

        return tf.lite.Interpreter, "tensorflow"
    except (ImportError, OSError, AttributeError) as error:
        errors.append(f"tensorflow: {error}")
    raise RuntimeError(
        "No usable TFLite interpreter is installed. Install ai-edge-litert or "
        "tflite-runtime for the Raspberry Pi. Details: " + "; ".join(errors)
    )


def jpeg_decoder_name() -> str:
    """Describe the JPEG decoder used for model inputs (recorded with each inference)."""
    if _simplejpeg is not None:
        return "simplejpeg libjpeg-turbo (fast integer DCT, fancy upsampling; matches tf.io.decode_jpeg)"
    return "Pillow (accurate integer DCT; install simplejpeg to match tf.io.decode_jpeg exactly)"


def decode_rgb(image_path: Path) -> np.ndarray:
    """Decode an image to an HxWx3 uint8 RGB array the way training did.

    Training used ``tf.io.decode_jpeg(..., channels=3)`` with its defaults: libjpeg's
    fast integer IDCT with fancy chroma upsampling, and no EXIF orientation. When
    ``simplejpeg`` is installed JPEGs are decoded with exactly those settings
    (bit-identical to TensorFlow); otherwise Pillow is used, whose accurate IDCT
    shifts pixels by about one level on average. Grayscale input is expanded to RGB.
    """
    image_path = Path(image_path)
    data = image_path.read_bytes()
    rgb: np.ndarray | None = None
    if _simplejpeg is not None and data[:2] == b"\xff\xd8":
        try:
            rgb = _simplejpeg.decode_jpeg(
                data, colorspace="RGB", fastdct=True, fastupsample=False
            )
        except ValueError:
            rgb = None  # e.g. CMYK JPEG; let Pillow handle it.
    if rgb is None:
        with Image.open(image_path) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 1 or rgb.shape[1] < 1:
        raise ValueError("Image has invalid dimensions.")
    return rgb


@lru_cache(maxsize=32)
def _antialiased_bilinear_spans(input_size: int, output_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Spans of TensorFlow's ``scale_and_translate`` triangle (antialiased bilinear) kernel.

    This is what ``tf.image.resize(..., method="bilinear", antialias=True)`` runs
    (scale = output/input, no translation). Arithmetic is float32 and sequential,
    as in the TensorFlow CPU kernel. Returns (starts[out], weights[out, span]),
    where unused trailing weights are zero.
    """
    f32 = np.float32
    scale = f32(output_size) / f32(input_size)
    inv_scale = f32(1.0) / scale
    kernel_scale = max(inv_scale, f32(1.0))
    one_over_kernel_scale = f32(1.0) / kernel_scale
    radius = f32(1.0)
    span_size = min(2 * int(np.ceil(radius * kernel_scale)) + 1, input_size)
    starts = np.zeros(output_size, dtype=np.intp)
    weights = np.zeros((output_size, span_size), dtype=np.float32)
    for x in range(output_size):
        sample = (f32(x) + f32(0.5)) * inv_scale
        span_start = int(np.ceil(sample - radius * kernel_scale - f32(0.5)))
        span_end = int(np.floor(sample + radius * kernel_scale - f32(0.5)))
        span_start = min(max(span_start, 0), input_size - 1)
        span_end = min(max(span_end, 0), input_size - 1) + 1
        row = []
        total = f32(0.0)
        for source in range(span_start, span_end):
            position = (f32(source) + f32(0.5) - sample) * one_over_kernel_scale
            distance = abs(position)
            weight = f32(1.0) - distance if distance < f32(1.0) else f32(0.0)
            total = f32(total + weight)
            row.append(f32(weight))
        if abs(float(total)) >= 1000.0 * np.finfo(np.float32).tiny:
            inverse = f32(1.0) / total
            row = [f32(weight * inverse) for weight in row]
        starts[x] = span_start
        weights[x, : len(row)] = row
    return starts, weights


def _resize_axis0(image: np.ndarray, output_size: int) -> np.ndarray:
    """Resize along axis 0, accumulating ``out += w * in`` in TensorFlow's order."""
    input_size = image.shape[0]
    starts, weights = _antialiased_bilinear_spans(input_size, output_size)
    output = np.zeros((output_size,) + image.shape[1:], dtype=np.float32)
    extra = (1,) * (image.ndim - 1)
    for offset in range(weights.shape[1]):
        index = np.minimum(starts + offset, input_size - 1)
        # Zero weights beyond a span's real end contribute exactly 0.
        output += weights[:, offset].reshape((output_size,) + extra) * image[index]
    return output


def tf_resize_with_pad_geometry(height: int, width: int, size: int) -> tuple[int, int, int, int]:
    """Return (resized_h, resized_w, pad_top, pad_left) as ``tf.image.resize_with_pad``.

    TensorFlow computes these in float32 and floors both the resized size and the
    padding offset; reproducing that exactly keeps the image on the same pixel grid.
    """
    f32 = np.float32
    f_height, f_width, f_target = f32(height), f32(width), f32(size)
    ratio = max(f_width / f_target, f_height / f_target)
    resized_height_f = f_height / ratio
    resized_width_f = f_width / ratio
    resized_height = max(1, int(np.floor(resized_height_f)))
    resized_width = max(1, int(np.floor(resized_width_f)))
    pad_top = max(0, int(np.floor((f_target - resized_height_f) / f32(2.0))))
    pad_left = max(0, int(np.floor((f_target - resized_width_f) / f32(2.0))))
    return resized_height, resized_width, pad_top, pad_left


def letterbox_array(
    rgb: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    padding_value: int | float = 0,
) -> np.ndarray:
    """Letterbox an RGB array exactly as the training notebooks do.

    Equivalent to ``clip(tf.image.resize_with_pad(float32(rgb), size, size,
    antialias=True), 0, 255)``. Returns float32 pixels in [0, 255]; any
    quantization is applied afterwards from the model's own input tensor.
    """
    if image_size < 1:
        raise ValueError("image_size must be positive")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 RGB array, got shape {rgb.shape}.")
    if isinstance(padding_value, bool) or not isinstance(padding_value, numbers.Real):
        raise ValueError("padding_value must be a finite number between 0 and 255.")
    padding_value = float(padding_value)
    if not math.isfinite(padding_value) or not 0.0 <= padding_value <= 255.0:
        raise ValueError("padding_value must be a finite number between 0 and 255.")
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    resized_height, resized_width, pad_top, pad_left = tf_resize_with_pad_geometry(
        height, width, image_size
    )
    image = rgb.astype(np.float32)
    # TensorFlow resizes height first (into an output_h x input_w buffer), then width.
    resized = _resize_axis0(image, resized_height)
    resized = np.swapaxes(_resize_axis0(np.swapaxes(resized, 0, 1), resized_width), 0, 1)
    canvas = np.full((image_size, image_size, 3), padding_value, dtype=np.float32)
    canvas[pad_top:pad_top + resized_height, pad_left:pad_left + resized_width] = resized
    return np.clip(canvas, 0.0, 255.0)


def letterbox_rgb(image_path: Path, image_size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Decode an image and letterbox it on black with TensorFlow-identical geometry."""
    return letterbox_array(decode_rgb(Path(image_path)), image_size)


def validate_normalized_roi(roi: Any) -> dict[str, float]:
    """Return a validated normalized ``{x, y, width, height}`` ROI.

    Deliberately do not coerce strings, booleans, lists, extra keys, or partially
    out-of-frame rectangles.  Capture metadata is an input to the model and a
    malformed value must fail visibly rather than silently change its meaning.
    """
    keys = {"x", "y", "width", "height"}
    if not isinstance(roi, dict) or set(roi) != keys:
        raise ValueError("roi must be an object with exactly x, y, width, and height.")
    result: dict[str, float] = {}
    for key in ("x", "y", "width", "height"):
        value = roi[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"roi.{key} must be a finite number.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"roi.{key} must be a finite number.")
        result[key] = value
    x, y, width, height = (result[key] for key in ("x", "y", "width", "height"))
    if x < 0.0 or y < 0.0 or width <= 0.0 or height <= 0.0:
        raise ValueError("roi must have x/y >= 0 and width/height > 0.")
    if x > 1.0 or y > 1.0 or width > 1.0 or height > 1.0:
        raise ValueError("roi values must be normalized to the range 0..1.")
    # Decimal(str(...)) applies the stated decimal coordinates without binary-float
    # addition accidentally turning a boundary such as 0.1 + 0.7 + 0.2 into > 1.
    if Decimal(str(x)) + Decimal(str(width)) > 1 or Decimal(str(y)) + Decimal(str(height)) > 1:
        raise ValueError("roi must lie wholly inside the normalized image bounds.")
    return result


def roi_crop_geometry(
    roi: Any, image_width: int, image_height: int
) -> tuple[dict[str, float], dict[str, float], tuple[int, int, int, int]]:
    """Validate, pad, clip and outward-round an ROI.

    Padding is 20% of the original ROI dimension in total (10% on each side).
    Pixel bounds are half-open ``(left, top, right, bottom)`` suitable for numpy
    slicing.  Flooring minima and ceiling maxima guarantees the padded region is
    never made smaller by conversion to pixels.
    """
    if image_width < 1 or image_height < 1:
        raise ValueError("Image dimensions must be positive.")
    normalized = validate_normalized_roi(roi)
    # Match the notebook's TensorFlow graph: the decoded ROI tensor is float32
    # before padding and pixel conversion.
    f32 = np.float32
    x, y, width, height = (f32(normalized[key]) for key in ("x", "y", "width", "height"))
    half_padding = f32(ROI_PADDING_FRACTION / 2.0)
    left_n = max(f32(0.0), f32(x - f32(width * half_padding)))
    top_n = max(f32(0.0), f32(y - f32(height * half_padding)))
    right_n = min(f32(1.0), f32(f32(x + width) + f32(width * half_padding)))
    bottom_n = min(f32(1.0), f32(f32(y + height) + f32(height * half_padding)))
    padded = {
        "x": float(left_n),
        "y": float(top_n),
        "width": float(f32(right_n - left_n)),
        "height": float(f32(bottom_n - top_n)),
    }
    left = int(np.floor(f32(left_n * f32(image_width))))
    top = int(np.floor(f32(top_n * f32(image_height))))
    right = int(np.ceil(f32(right_n * f32(image_width))))
    bottom = int(np.ceil(f32(bottom_n * f32(image_height))))
    if right <= left or bottom <= top:  # Defensive; positive normalized ROI should prevent this.
        raise ValueError("roi produces an empty pixel crop.")
    return normalized, padded, (left, top, right, bottom)


def validate_selected_crop(
    crop: Any, image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    """Validate final half-open pixel bounds without adding another margin."""
    keys = {"left", "top", "right", "bottom"}
    if not isinstance(crop, dict) or set(crop) != keys:
        raise ValueError("selected_crop must contain exactly left, top, right, and bottom.")
    values: list[int] = []
    for key in ("left", "top", "right", "bottom"):
        value = crop[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"selected_crop.{key} must be an integer.")
        values.append(int(value))
    left, top, right, bottom = values
    if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
        raise ValueError("selected_crop must be a non-empty half-open box inside the original frame.")
    return left, top, right, bottom


def _quantize(values: np.ndarray, dtype: np.dtype, quantization: tuple[float, int]) -> np.ndarray:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.floating):
        return values.astype(dtype)
    if not np.issubdtype(dtype, np.integer):
        raise ValueError(f"Unsupported TFLite input dtype: {dtype}")
    scale, zero_point = quantization
    if scale <= 0:
        raise ValueError(f"Integer TFLite input requires a positive quantization scale, got {scale}.")
    limits = np.iinfo(dtype)
    quantized = np.rint(values / scale + zero_point)
    return np.clip(quantized, limits.min, limits.max).astype(dtype)


def _dequantize(values: np.ndarray, quantization: tuple[float, int]) -> np.ndarray:
    if np.issubdtype(values.dtype, np.floating):
        return values.astype(np.float32)
    scale, zero_point = quantization
    if scale <= 0:
        raise ValueError(f"Integer TFLite output requires a positive quantization scale, got {scale}.")
    return (values.astype(np.float32) - zero_point) * scale


class TFLiteModel:
    """Validated, thread-safe wrapper around one fixed-shape image classifier."""

    def __init__(
        self,
        model_path: Path,
        *,
        output_size: int,
        image_size: int = DEFAULT_IMAGE_SIZE,
        interpreter_factory: Callable[..., Any] | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.path = Path(model_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"TFLite model not found: {self.path}")
        if interpreter_factory is None:
            interpreter_factory, self.runtime = _interpreter_class()
        else:
            self.runtime = "injected"
        if num_threads is not None:
            self.interpreter = interpreter_factory(model_path=str(self.path), num_threads=num_threads)
        else:
            self.interpreter = interpreter_factory(model_path=str(self.path))
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"{self.path.name} must have exactly one input and one output tensor.")
        self.input = inputs[0]
        self.output = outputs[0]
        expected_input = (1, image_size, image_size, 3)
        actual_input = tuple(int(value) for value in self.input["shape"])
        if actual_input != expected_input:
            raise ValueError(
                f"{self.path.name} input shape is {actual_input}; expected {expected_input}."
            )
        actual_output = int(np.prod(self.output["shape"]))
        if actual_output != output_size:
            raise ValueError(
                f"{self.path.name} has {actual_output} output values; expected {output_size}."
            )
        self.image_size = image_size
        self.output_size = output_size
        self.sha256 = _sha256(self.path)
        self._lock = threading.Lock()

    @property
    def input_quantization(self) -> tuple[float, int]:
        scale, zero_point = self.input.get("quantization", (0.0, 0))
        return float(scale), int(zero_point)

    @property
    def output_quantization(self) -> tuple[float, int]:
        scale, zero_point = self.output.get("quantization", (0.0, 0))
        return float(scale), int(zero_point)

    @property
    def output_is_quantized(self) -> bool:
        return bool(np.issubdtype(np.dtype(self.output["dtype"]), np.integer))

    def predict_pixels(self, pixels: np.ndarray) -> np.ndarray:
        """Return dequantized output values for float [0, 255] RGB pixels."""
        return self.predict(pixels)[1]

    def predict(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw output tensor values, dequantized float32 values)."""
        expected = (self.image_size, self.image_size, 3)
        if pixels.shape != expected:
            raise ValueError(f"Preprocessed image shape is {pixels.shape}; expected {expected}.")
        tensor = _quantize(
            pixels[np.newaxis, ...].astype(np.float32),
            self.input["dtype"],
            tuple(self.input.get("quantization", (0.0, 0))),
        )
        with self._lock:
            self.interpreter.set_tensor(self.input["index"], tensor)
            self.interpreter.invoke()
            raw = np.asarray(self.interpreter.get_tensor(self.output["index"]))
        raw = raw.reshape(-1)
        values = _dequantize(raw, tuple(self.output.get("quantization", (0.0, 0)))).reshape(-1)
        if values.size != self.output_size or not np.all(np.isfinite(values)):
            raise ValueError(f"{self.path.name} returned invalid output values.")
        return raw, values

    def describe(self) -> dict[str, Any]:
        return {
            "filename": self.path.name,
            "path": str(self.path),
            "sha256": self.sha256,
            "runtime": self.runtime,
            "input_dtype": np.dtype(self.input["dtype"]).name,
            "input_quantization": list(self.input_quantization),
            "output_dtype": np.dtype(self.output["dtype"]).name,
            "output_quantization": list(self.output_quantization),
            "image_size": self.image_size,
        }


class DetectorModel:
    """Validated, thread-safe wrapper for a fixed-shape multi-output detector."""

    def __init__(
        self,
        model_path: Path,
        *,
        image_size: int,
        interpreter_factory: Callable[..., Any] | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.path = Path(model_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Detector TFLite model not found: {self.path}")
        if interpreter_factory is None:
            interpreter_factory, self.runtime = _interpreter_class()
        else:
            self.runtime = "injected"
        kwargs = {"model_path": str(self.path)}
        if num_threads is not None:
            kwargs["num_threads"] = num_threads
        self.interpreter = interpreter_factory(**kwargs)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        self.outputs = list(self.interpreter.get_output_details())
        if len(inputs) != 1 or len(self.outputs) != 2:
            raise ValueError(f"{self.path.name} must have exactly one input and two output tensors.")
        self.input = inputs[0]
        expected_input = (1, image_size, image_size, 3)
        actual_input = tuple(int(value) for value in self.input["shape"])
        if actual_input != expected_input:
            raise ValueError(
                f"{self.path.name} input shape is {actual_input}; expected {expected_input}."
            )
        self.image_size = image_size
        self.sha256 = _sha256(self.path)
        self._lock = threading.Lock()

    @property
    def input_quantization(self) -> tuple[float, int]:
        scale, zero_point = self.input.get("quantization", (0.0, 0))
        return float(scale), int(zero_point)

    def predict(self, pixels: np.ndarray) -> list[np.ndarray]:
        expected = (self.image_size, self.image_size, 3)
        if pixels.shape != expected:
            raise ValueError(f"Preprocessed detector image shape is {pixels.shape}; expected {expected}.")
        tensor = _quantize(
            pixels[np.newaxis, ...].astype(np.float32),
            self.input["dtype"],
            tuple(self.input.get("quantization", (0.0, 0))),
        )
        with self._lock:
            self.interpreter.set_tensor(self.input["index"], tensor)
            self.interpreter.invoke()
            raw_outputs = [
                np.asarray(self.interpreter.get_tensor(detail["index"])) for detail in self.outputs
            ]
        values = [
            _dequantize(raw, tuple(detail.get("quantization", (0.0, 0))))
            for raw, detail in zip(raw_outputs, self.outputs)
        ]
        if any(not np.all(np.isfinite(output)) for output in values):
            raise ValueError(f"{self.path.name} returned invalid detector output values.")
        return values

    def describe(self) -> dict[str, Any]:
        return {
            "filename": self.path.name,
            "path": str(self.path),
            "sha256": self.sha256,
            "runtime": self.runtime,
            "input_dtype": np.dtype(self.input["dtype"]).name,
            "input_quantization": list(self.input_quantization),
            "image_size": self.image_size,
            "outputs": [
                {
                    "name": detail.get("name"),
                    "shape": [int(value) for value in detail["shape"]],
                    "dtype": np.dtype(detail["dtype"]).name,
                    "quantization": [
                        float(detail.get("quantization", (0.0, 0))[0]),
                        int(detail.get("quantization", (0.0, 0))[1]),
                    ],
                }
                for detail in self.outputs
            ],
        }


class DetectorContract:
    """Float detector metadata validated against model tensors and decoder anchors."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{self.path} must contain a JSON object.")
        self.data = data
        self.sha256 = _sha256(self.path)
        problems: list[str] = []
        input_data = data.get("input")
        outputs = data.get("outputs")
        postprocess = data.get("postprocess")
        decode = data.get("decode")
        if not isinstance(input_data, dict):
            problems.append("missing input object")
            input_data = {}
        if not isinstance(outputs, dict):
            problems.append("missing outputs object")
            outputs = {}
        if not isinstance(postprocess, dict):
            problems.append("missing postprocess object")
            postprocess = {}
        if not isinstance(decode, dict):
            problems.append("missing decode object")
            decode = {}

        required_input = {
            "dtype": "float32",
            "color_order": "RGB",
            "geometry": SELECTED_CROP_GEOMETRY,
            "geometry_location": "outside the model",
            "crop_source": SELECTED_CROP_SOURCE,
            "crop_coordinate_space": "original_decoded_frame_pixels",
            "crop_bounds_semantics": "half_open_left_top_right_bottom",
            "crop_is_final": True,
            "additional_runtime_margin": 0,
            "letterbox_padding_value": 114,
            "resize_method": "bilinear",
            "resize_antialias": True,
        }
        for key, expected in required_input.items():
            if input_data.get(key) != expected:
                problems.append(f"input.{key}={input_data.get(key)!r} (receiver requires {expected!r})")
        if "inside the model" not in str(input_data.get("numeric_scaling", "")):
            problems.append("input.numeric_scaling must state that scaling is inside the model")
        shape = input_data.get("shape")
        if not (
            isinstance(shape, list)
            and len(shape) == 4
            and shape[0] == 1
            and shape[1] == shape[2]
            and shape[3] == 3
        ):
            problems.append(f"input.shape={shape!r} is not [1, size, size, 3]")
            self.image_size = DEFAULT_IMAGE_SIZE
        else:
            self.image_size = int(shape[1])

        expected_decode = {
            "center_x": "(sigmoid(tx) * 3 - 1 + grid_x) / grid_width",
            "center_y": "(sigmoid(ty) * 3 - 1 + grid_y) / grid_height",
            "width": "anchor_width * exp(clamp(tw, -4, 4))",
            "height": "anchor_height * exp(clamp(th, -4, 4))",
            "score": "sigmoid(bird_score_logit)",
        }
        for key, expected in expected_decode.items():
            if decode.get(key) != expected:
                problems.append(f"decode.{key}={decode.get(key)!r} (receiver requires {expected!r})")

        self.geometry = SELECTED_CROP_GEOMETRY
        self.crop_source = SELECTED_CROP_SOURCE
        self.padding_value = 114
        self.threshold = float(postprocess.get("deployment_score_threshold", -1))
        self.candidate_threshold = float(postprocess.get("candidate_score_threshold", -1))
        self.nms_iou = float(postprocess.get("nms_iou", -1))
        self.max_detections = int(postprocess.get("max_detections", -1))
        if not 0.0 <= self.threshold <= 1.0:
            problems.append("postprocess.deployment_score_threshold must be between 0 and 1")
        if not 0.0 <= self.candidate_threshold <= 1.0:
            problems.append("postprocess.candidate_score_threshold must be between 0 and 1")
        if not 0.0 <= self.nms_iou <= 1.0:
            problems.append("postprocess.nms_iou must be between 0 and 1")
        if self.max_detections != 5:
            problems.append(f"postprocess.max_detections={self.max_detections!r} (receiver requires 5)")

        tensor_details_file = data.get("tensor_details_file")
        if not isinstance(tensor_details_file, str) or Path(tensor_details_file).name != tensor_details_file:
            problems.append("tensor_details_file must be a filename beside the detector metadata")
            self.tensor_details_path = self.path.with_name("tflite_tensor_details.json")
        else:
            self.tensor_details_path = self.path.with_name(tensor_details_file)
        if not self.tensor_details_path.is_file():
            problems.append(f"exported tensor metadata not found: {self.tensor_details_path}")
            float_metadata: Any = {}
        else:
            expected_tensor_hash = data.get("tensor_details_sha256")
            actual_tensor_hash = _sha256(self.tensor_details_path)
            if actual_tensor_hash != expected_tensor_hash:
                problems.append(
                    f"tensor metadata SHA-256 {actual_tensor_hash} != {expected_tensor_hash}"
                )
            tensor_metadata = json.loads(self.tensor_details_path.read_text(encoding="utf-8"))
            float_metadata = tensor_metadata.get("float") if isinstance(tensor_metadata, dict) else None
            if not isinstance(float_metadata, dict):
                problems.append("exported tensor metadata lacks a float object")
                float_metadata = {}
        if Path(str(float_metadata.get("path", ""))).name != data.get("model_file"):
            problems.append("exported float metadata model filename does not match model_file")
        if float_metadata.get("sha256") != data.get("model_sha256"):
            problems.append("exported float metadata model SHA-256 does not match model_sha256")
        metadata_inputs = float_metadata.get("inputs")
        metadata_outputs = float_metadata.get("outputs")
        if not isinstance(metadata_inputs, list) or len(metadata_inputs) != 1:
            problems.append("exported float metadata must declare exactly one input")
        else:
            metadata_input = metadata_inputs[0]
            for key in ("name", "shape", "dtype", "quantization"):
                if metadata_input.get(key) != input_data.get(key):
                    problems.append(
                        f"exported float input {key} {metadata_input.get(key)!r} != {input_data.get(key)!r}"
                    )
        if not isinstance(metadata_outputs, list) or len(metadata_outputs) != 2:
            problems.append("exported float metadata must declare exactly two outputs")
        else:
            for label, spec in (("box", outputs.get("box", {})), ("score", outputs.get("score", {}))):
                position = int(spec.get("output_position", -1)) if isinstance(spec, dict) else -1
                if not 0 <= position < len(metadata_outputs):
                    problems.append(f"{label} output_position {position} is invalid for exported metadata")
                    continue
                metadata_output = metadata_outputs[position]
                for key in ("name", "shape", "dtype", "quantization"):
                    if metadata_output.get(key) != spec.get(key):
                        problems.append(
                            f"exported float {label} {key} {metadata_output.get(key)!r} != {spec.get(key)!r}"
                        )

        anchors_file = data.get("anchors_file")
        if not isinstance(anchors_file, str) or Path(anchors_file).name != anchors_file:
            problems.append("anchors_file must be a filename beside the detector metadata")
            self.anchors_path = self.path.with_name("anchors.json")
        else:
            self.anchors_path = self.path.with_name(anchors_file)
        if not self.anchors_path.is_file():
            problems.append(f"anchors file not found: {self.anchors_path}")
            anchors_data: Any = {}
        else:
            expected_anchor_hash = data.get("anchors_sha256")
            actual_anchor_hash = _sha256(self.anchors_path)
            if actual_anchor_hash != expected_anchor_hash:
                problems.append(f"anchors SHA-256 {actual_anchor_hash} != {expected_anchor_hash}")
            anchors_data = json.loads(self.anchors_path.read_text(encoding="utf-8"))
        metadata_anchors = data.get("anchors_normalized_wh")
        file_anchors = anchors_data.get("anchors") if isinstance(anchors_data, dict) else None
        try:
            self.anchors = np.asarray(metadata_anchors, dtype=np.float32)
        except (TypeError, ValueError):
            self.anchors = np.empty((0, 2), dtype=np.float32)
        if self.anchors.shape != (3, 2) or not np.all(np.isfinite(self.anchors)):
            problems.append(f"anchors_normalized_wh has invalid shape/value: {metadata_anchors!r}")
        if file_anchors is None or not np.allclose(
            self.anchors, np.asarray(file_anchors, dtype=np.float32), rtol=1e-6, atol=1e-7
        ):
            problems.append("anchors_normalized_wh does not match anchors_file")
        if isinstance(anchors_data, dict) and anchors_data.get("input_size") != self.image_size:
            problems.append(
                f"anchors input_size {anchors_data.get('input_size')!r} != detector input {self.image_size}"
            )

        self.box_spec = outputs.get("box") if isinstance(outputs.get("box"), dict) else {}
        self.score_spec = outputs.get("score") if isinstance(outputs.get("score"), dict) else {}
        if not self.box_spec or not self.score_spec:
            problems.append("outputs must contain box and score objects")
        if problems:
            raise ValueError(f"Unsupported detector contract {self.path}: " + "; ".join(problems))

    @classmethod
    def beside(cls, model_path: Path) -> "DetectorContract":
        candidate = Path(model_path).expanduser().resolve().with_name(DETECTOR_CONTRACT_FILENAME)
        if not candidate.is_file():
            raise FileNotFoundError(f"Detector contract not found: {candidate}")
        return cls(candidate)

    def validate_model(self, model: DetectorModel) -> None:
        problems: list[str] = []
        named = self.data.get("model_file")
        if model.path.name != named:
            problems.append(f"model filename {model.path.name!r} != {named!r}")
        expected_hash = self.data.get("model_sha256")
        if model.sha256 != expected_hash:
            problems.append(f"model SHA-256 {model.sha256} != {expected_hash}")
        expected_input = [int(value) for value in self.data["input"]["shape"]]
        actual_input = [int(value) for value in model.input["shape"]]
        if actual_input != expected_input:
            problems.append(f"input shape {actual_input} != {expected_input}")
        actual_input_dtype = np.dtype(model.input["dtype"]).name
        if actual_input_dtype != self.data["input"]["dtype"]:
            problems.append(f"input dtype {actual_input_dtype} != {self.data['input']['dtype']}")
        for label, spec in (("box", self.box_spec), ("score", self.score_spec)):
            position = int(spec.get("output_position", -1))
            if not 0 <= position < len(model.outputs):
                problems.append(f"{label} output_position {position} is invalid")
                continue
            detail = model.outputs[position]
            actual_shape = [int(value) for value in detail["shape"]]
            expected_shape = [int(value) for value in spec.get("shape", [])]
            actual_dtype = np.dtype(detail["dtype"]).name
            if detail.get("name") != spec.get("name"):
                problems.append(f"{label} output name {detail.get('name')!r} != {spec.get('name')!r}")
            if actual_shape != expected_shape:
                problems.append(f"{label} output shape {actual_shape} != {expected_shape}")
            if actual_dtype != spec.get("dtype"):
                problems.append(f"{label} output dtype {actual_dtype} != {spec.get('dtype')}")
        box_shape = self.box_spec.get("shape", [])
        score_shape = self.score_spec.get("shape", [])
        if len(box_shape) != 5 or len(score_shape) != 5 or box_shape[1:4] != score_shape[1:4]:
            problems.append("box and score grid/anchor output dimensions do not match")
        elif int(box_shape[3]) != len(self.anchors):
            problems.append(f"output anchor count {box_shape[3]} != {len(self.anchors)} anchors")
        if problems:
            raise ValueError(
                f"{model.path.name} does not match {self.path.name}: " + "; ".join(problems)
            )

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "model_file": self.data.get("model_file"),
            "model_sha256": self.data.get("model_sha256"),
            "anchors_file": self.anchors_path.name,
            "anchors_sha256": self.data.get("anchors_sha256"),
            "tensor_details_file": self.tensor_details_path.name,
            "tensor_details_sha256": self.data.get("tensor_details_sha256"),
            "geometry": self.geometry,
            "crop_source": self.crop_source,
            "image_size": self.image_size,
            "threshold": self.threshold,
            "candidate_threshold": self.candidate_threshold,
            "nms_iou": self.nms_iou,
            "max_detections": self.max_detections,
        }


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _box_iou_array(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    intersection = np.maximum(
        0.0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    ).prod(axis=1)
    area_a = np.maximum(0.0, box[2:] - box[:2]).prod()
    area_b = np.maximum(0.0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


def decode_detector_outputs(
    box_output: np.ndarray,
    score_output: np.ndarray,
    contract: DetectorContract,
    crop_bounds: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """Decode, unletterbox, NMS, and map detector boxes into full-frame pixels."""
    expected_box = tuple(int(value) for value in contract.box_spec["shape"])
    expected_score = tuple(int(value) for value in contract.score_spec["shape"])
    if tuple(box_output.shape) != expected_box or tuple(score_output.shape) != expected_score:
        raise ValueError(
            f"Detector output shapes changed at runtime: {box_output.shape}, {score_output.shape}; "
            f"expected {expected_box}, {expected_score}."
        )
    raw = box_output[0]
    score_logits = score_output[0, ..., 0]
    grid_height, grid_width = raw.shape[:2]
    grid_y, grid_x = np.meshgrid(
        np.arange(grid_height, dtype=np.float32),
        np.arange(grid_width, dtype=np.float32),
        indexing="ij",
    )
    center_x = (_sigmoid(raw[..., 0]) * 3.0 - 1.0 + grid_x[..., None]) / grid_width
    center_y = (_sigmoid(raw[..., 1]) * 3.0 - 1.0 + grid_y[..., None]) / grid_height
    width = contract.anchors[None, None, :, 0] * np.exp(np.clip(raw[..., 2], -4.0, 4.0))
    height = contract.anchors[None, None, :, 1] * np.exp(np.clip(raw[..., 3], -4.0, 4.0))
    scores = _sigmoid(score_logits)
    selected = scores >= contract.candidate_threshold
    if not selected.any():
        return []
    boxes = np.stack(
        [center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2],
        axis=-1,
    )[selected].astype(np.float32)
    scores = scores[selected].astype(np.float32)

    left, top, right, bottom = crop_bounds
    crop_width, crop_height = right - left, bottom - top
    resized_height, resized_width, pad_top, pad_left = tf_resize_with_pad_geometry(
        crop_height, crop_width, contract.image_size
    )
    boxes[:, [0, 2]] = (
        (boxes[:, [0, 2]] * contract.image_size - pad_left) / resized_width * crop_width
    )
    boxes[:, [1, 3]] = (
        (boxes[:, [1, 3]] * contract.image_size - pad_top) / resized_height * crop_height
    )
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(crop_width))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(crop_height))
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[valid], scores[valid]
    if not len(boxes):
        return []
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while len(order) and len(keep) < contract.max_detections:
        current = int(order[0])
        keep.append(current)
        if len(order) == 1:
            break
        remaining = order[1:]
        order = remaining[_box_iou_array(boxes[current], boxes[remaining]) < contract.nms_iou]
    detections: list[dict[str, Any]] = []
    for index in keep:
        box = boxes[index]
        detections.append(
            {
                "score": float(scores[index]),
                "box": {
                    "left": float(box[0] + left),
                    "top": float(box[1] + top),
                    "right": float(box[2] + left),
                    "bottom": float(box[3] + top),
                },
            }
        )
    return detections



# Two boxes from different crops whose overlap covers this much of the smaller box are one bird
# (a crop edge can cut a bird, leaving a partial box inside the other crop's full box).
CROSS_CROP_CONTAINMENT = 0.8


def merge_crop_detections(
    per_crop: Sequence[list[dict[str, Any]]], nms_iou: float, max_detections: int
) -> list[dict[str, Any]]:
    """Merge full-frame detections from several crops: best score first, de-duplicated.

    Within one crop the decoder already applied NMS. Across crops a box is dropped when its IoU
    with a kept box reaches ``nms_iou`` or most of the smaller box lies inside the kept one.
    Each detection records the index of the crop it came from.
    """
    candidates = [{**detection, "crop_index": index}
                  for index, detections in enumerate(per_crop) for detection in detections]
    candidates.sort(key=lambda detection: -float(detection["score"]))
    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        box = np.asarray(_box_tuple(candidate["box"]), dtype=np.float32)
        duplicate = False
        for other in kept:
            if other["crop_index"] == candidate["crop_index"]:
                continue
            other_box = np.asarray(_box_tuple(other["box"]), dtype=np.float32)
            if float(_box_iou_array(box, other_box[np.newaxis, :])[0]) >= nms_iou:
                duplicate = True
                break
            overlap = np.maximum(0.0, np.minimum(box[2:], other_box[2:]) - np.maximum(box[:2], other_box[:2])).prod()
            smaller = min(np.maximum(0.0, box[2:] - box[:2]).prod(), np.maximum(0.0, other_box[2:] - other_box[:2]).prod())
            if smaller > 0 and overlap / smaller >= CROSS_CROP_CONTAINMENT:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
            if len(kept) >= max_detections:
                break
    return kept


def drop_excluded_detections(
    detections: list[dict[str, Any]], exclude_regions: Sequence[Any] | None
) -> tuple[list[dict[str, Any]], int]:
    """Remove detections whose box centre lies in an excluded pixel rectangle."""
    if not exclude_regions:
        return detections, 0
    zones = []
    for zone in exclude_regions:
        if isinstance(zone, dict):
            zone = (zone["left"], zone["top"], zone["right"], zone["bottom"])
        zones.append(tuple(float(value) for value in zone))
    kept = []
    for detection in detections:
        left, top, right, bottom = _box_tuple(detection["box"])
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        if any(z[0] <= center_x < z[2] and z[1] <= center_y < z[3] for z in zones):
            continue
        kept.append(detection)
    return kept, len(detections) - len(kept)

# ---- Bird-centred species crops ------------------------------------------------------------


def clip_rect(
    left: float, top: float, right: float, bottom: float, frame_width: int, frame_height: int, min_size: int = 8
) -> tuple[int, int, int, int]:
    """Float rectangle -> integer half-open rectangle inside the frame, shifted (not shrunk) when possible.

    Identical to the species training notebook, so served crops match trained crops pixel for pixel.
    """
    width = min(max(right - left, min_size), frame_width)
    height = min(max(bottom - top, min_size), frame_height)
    left = min(max(left, 0), frame_width - width)
    top = min(max(top, 0), frame_height - height)
    return (
        int(math.floor(left)),
        int(math.floor(top)),
        int(math.floor(left)) + int(round(width)),
        int(math.floor(top)) + int(round(height)),
    )


def species_crop_bounds(
    box: Sequence[float], frame_width: int, frame_height: int, *, context: float = 1.5, min_size: int = 48
) -> tuple[int, int, int, int]:
    """Square crop centred on a bird box: side = context x the box's long side, at least min_size px."""
    left, top, right, bottom = (float(value) for value in box)
    if not (right > left and bottom > top):
        raise ValueError("Species box must have positive width and height.")
    side = max(max(right - left, bottom - top) * float(context), float(min_size))
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    return clip_rect(
        center_x - side / 2, center_y - side / 2, center_x + side / 2, center_y + side / 2,
        frame_width, frame_height, min_size,
    )


def square_around(crop: Sequence[int], frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    """Smallest square containing a crop's long side, centred on it and shifted inside the frame."""
    left, top, right, bottom = (int(value) for value in crop)
    side = min(max(right - left, bottom - top), frame_width, frame_height)
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    square_left = int(min(max(0, math.floor(center_x - side / 2)), frame_width - side))
    square_top = int(min(max(0, math.floor(center_y - side / 2)), frame_height - side))
    return square_left, square_top, square_left + side, square_top + side


def _box_tuple(box: dict[str, float]) -> tuple[float, float, float, float]:
    return float(box["left"]), float(box["top"]), float(box["right"]), float(box["bottom"])


def _check_tensor_contract(data: dict[str, Any], model: Any, contract_path: Path) -> None:
    """Shared input/output shape, dtype and quantization checks for classifier contracts."""
    named = data.get("model_file", "the contract's model")
    problems: list[str] = []
    if "input_shape" in data:
        actual = [int(value) for value in model.input["shape"]]
        if actual != [int(value) for value in data["input_shape"]]:
            problems.append(f"input shape {actual} != {data['input_shape']}")
    for side, detail, quantization in (
        ("input", model.input, model.input_quantization),
        ("output", model.output, model.output_quantization),
    ):
        dtype_key, quant_key = f"{side}_dtype", f"{side}_quantization"
        actual_dtype = np.dtype(detail["dtype"]).name
        if dtype_key in data and actual_dtype != data[dtype_key]:
            problems.append(f"{side} dtype {actual_dtype} != {data[dtype_key]}")
        if quant_key in data and np.issubdtype(np.dtype(detail["dtype"]), np.integer):
            scale, zero_point = (float(data[quant_key][0]), int(data[quant_key][1]))
            if not (np.isclose(quantization[0], scale, rtol=1e-6, atol=0) and quantization[1] == zero_point):
                problems.append(f"{side} quantization {list(quantization)} != {[scale, zero_point]}")
    if problems:
        raise ValueError(
            f"{model.path.name} does not match {contract_path.name} (which describes {named}): " + "; ".join(problems)
        )


class SpeciesContract:
    """``species_contract.json`` written beside a bird-crop species model by the v4.1 notebook."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{self.path} must contain a JSON object.")
        self.data = data
        self.sha256 = _sha256(self.path)
        problems: list[str] = []
        required = {
            "geometry": SPECIES_BOX_GEOMETRY,
            "geometry_location": "outside the model",
            "color_order": "RGB",
            "jpeg_decode_channels": 3,
            "letterbox_padding_value": 0,
            "resize_antialias": True,
        }
        for key, expected in required.items():
            if data.get(key) != expected:
                problems.append(f"{key}={data.get(key)!r} (receiver requires {expected!r})")
        if "bilinear" not in str(data.get("resize_method", "")).lower():
            problems.append("resize_method must be TensorFlow bilinear")
        if "inside the model" not in str(data.get("numeric_scaling", "")):
            problems.append("numeric_scaling must be embedded in the model")
        rule = data.get("crop_rule") or {}
        context, min_size = rule.get("context"), rule.get("min_size_px")
        if not (isinstance(context, (int, float)) and not isinstance(context, bool) and math.isfinite(context) and context > 0):
            problems.append("crop_rule.context must be a positive number")
        if not (isinstance(min_size, int) and not isinstance(min_size, bool) and min_size >= 1):
            problems.append("crop_rule.min_size_px must be a positive integer")
        classes = data.get("classes")
        if not (isinstance(classes, list) and classes and all(isinstance(c, str) and c.strip() for c in classes)):
            problems.append("classes must be a non-empty list of names")
        shape = data.get("input_shape")
        if not (isinstance(shape, list) and len(shape) == 4 and shape[1] == shape[2] and shape[3] == 3):
            problems.append("input_shape must be [1, size, size, 3]")
        automation = data.get("automation")
        if automation is not None and not isinstance(automation, dict):
            problems.append("automation must be an object")
        if problems:
            raise ValueError(f"Unsupported species contract {self.path}: " + "; ".join(problems))
        self.classes = [str(c).strip() for c in classes]
        self.image_size = int(shape[1])
        self.context = float(context)
        self.min_size = int(min_size)
        self.automation = automation or {}

    @classmethod
    def beside(cls, model_path: Path) -> "SpeciesContract | None":
        candidate = Path(model_path).expanduser().resolve().with_name(SPECIES_CONTRACT_FILENAME)
        return cls(candidate) if candidate.is_file() else None

    def validate_labels(self, labels: Sequence[str]) -> None:
        if list(labels) != self.classes:
            raise ValueError(f"Species labels do not match {self.path.name} classes (order matters).")

    def validate_model(self, model: "TFLiteModel") -> None:
        _check_tensor_contract(self.data, model, self.path)

    def crop(self, box: Sequence[float], frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        return species_crop_bounds(box, frame_width, frame_height, context=self.context, min_size=self.min_size)

    def describe(self) -> dict[str, Any]:
        return {"path": str(self.path), "sha256": self.sha256, "geometry": SPECIES_BOX_GEOMETRY,
                "context": self.context, "min_size_px": self.min_size, "classes": len(self.classes),
                "automation": self.automation}


class RoiLocalizer:
    """The v3 ESP32 ROI detector, used on the hub only to find where the bird is.

    It runs on a square around the Pi-selected crop (letterboxed on grey 114), exactly
    as the species notebook ran it to build training crops.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        contract_file: Path | None = None,
        interpreter_factory: Callable[..., Any] | None = None,
        num_threads: int | None = None,
        min_score: float = DEFAULT_LOCALIZER_MIN_SCORE,
    ) -> None:
        self.path = Path(model_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Localizer TFLite model not found: {self.path}")
        contract_path = (Path(contract_file) if contract_file is not None
                         else self.path.with_name(ROI_LOCALIZER_CONTRACT_FILENAME)).expanduser().resolve()
        if not contract_path.is_file():
            raise FileNotFoundError(f"Localizer contract not found: {contract_path}")
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        problems: list[str] = []
        if contract.get("schema_version") != 2:
            problems.append("schema_version must be 2")
        if contract.get("model_file") != self.path.name:
            problems.append(f"model_file={contract.get('model_file')!r} but the model is {self.path.name!r}")
        self.sha256 = _sha256(self.path)
        if contract.get("model_sha256") and contract["model_sha256"] != self.sha256:
            problems.append("model SHA-256 does not match the contract")
        anchors = np.asarray(contract.get("anchors_normalized_wh") or [], np.float32)
        if anchors.ndim != 2 or anchors.shape[1] != 2 or not len(anchors):
            problems.append("anchors_normalized_wh must be a list of [w, h] pairs")
        decode = contract.get("decode") or {}
        if problems:
            raise ValueError(f"Unsupported localizer contract {contract_path}: " + "; ".join(problems))
        if interpreter_factory is None:
            interpreter_factory, self.runtime = _interpreter_class()
        else:
            self.runtime = "injected"
        kwargs = {"model_path": str(self.path)}
        if num_threads is not None:
            kwargs["num_threads"] = num_threads
        self.interpreter = interpreter_factory(**kwargs)
        self.interpreter.allocate_tensors()
        inputs, outputs = self.interpreter.get_input_details(), self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 2:
            raise ValueError(f"{self.path.name} must have one input and two outputs.")
        self.input = inputs[0]
        shape = [int(v) for v in self.input["shape"]]
        if len(shape) != 4 or shape[1] != shape[2] or shape[3] != 3:
            raise ValueError(f"{self.path.name} input shape {shape} is not [1, S, S, 3].")
        self.image_size = shape[1]
        count = len(anchors)
        try:
            self._score = next(o for o in outputs if int(o["shape"][-1]) == count)
            self._box = next(o for o in outputs if int(o["shape"][-1]) == 4 * count)
        except StopIteration as error:
            raise ValueError(f"{self.path.name} outputs do not match {count} anchors.") from error
        grid = int(self._box["shape"][1])
        self.padding_value = int((contract.get("pi_crop") or {}).get("pad_value", 114))
        self.min_score = float(min_score)
        # Boxes at or above this score count as birds; below it only the single best box is used.
        self.deployment_threshold = float(decode.get("deployment_score_threshold", 0.5))
        self._spec = SimpleNamespace(
            box_spec={"shape": [1, grid, grid, count, 4]}, score_spec={"shape": [1, grid, grid, count, 1]},
            anchors=anchors, candidate_threshold=float(decode.get("candidate_score_threshold", 0.05)),
            image_size=self.image_size, max_detections=int(decode.get("max_detections", 5)),
            nms_iou=float(decode.get("nms_iou", 0.45)),
        )
        self.contract_path = contract_path
        self.contract_sha256 = _sha256(contract_path)
        self._lock = threading.Lock()

    def localise(self, rgb: np.ndarray, selected_crop: Sequence[int]) -> list[dict[str, Any]]:
        """Detections (score, box in original-frame pixels) at or above ``min_score``, best first."""
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        crop = square_around(selected_crop, width, height)
        left, top, right, bottom = crop
        pixels = letterbox_array(rgb[top:bottom, left:right], self.image_size, padding_value=self.padding_value)
        tensor = _quantize(pixels[np.newaxis, ...].astype(np.float32), self.input["dtype"],
                           tuple(self.input.get("quantization", (0.0, 0))))
        with self._lock:
            self.interpreter.set_tensor(self.input["index"], tensor)
            self.interpreter.invoke()
            raw_box = np.asarray(self.interpreter.get_tensor(self._box["index"]))
            raw_score = np.asarray(self.interpreter.get_tensor(self._score["index"]))
        box = _dequantize(raw_box, tuple(self._box.get("quantization", (0.0, 0)))).reshape(self._spec.box_spec["shape"])
        score = _dequantize(raw_score, tuple(self._score.get("quantization", (0.0, 0)))).reshape(self._spec.score_spec["shape"])
        detections = decode_detector_outputs(box, score, self._spec, crop)  # type: ignore[arg-type]
        return [d for d in detections if d["score"] >= self.min_score]

    def describe(self) -> dict[str, Any]:
        return {"filename": self.path.name, "path": str(self.path), "sha256": self.sha256, "runtime": self.runtime,
                "contract": str(self.contract_path), "contract_sha256": self.contract_sha256,
                "image_size": self.image_size, "min_score": self.min_score,
                "deployment_threshold": self.deployment_threshold,
                "geometry": "square_around_selected_crop_then_letterbox", "padding_value": self.padding_value}


class InferenceContract:
    """The deployment contract a training notebook writes beside an is-bird model.

    ``inference_contract.json`` is the authority for preprocessing and the decision
    rule. Loading validates it against what this receiver implements, and
    :meth:`validate_model` checks it against the loaded TFLite tensors, so a
    mismatched model/contract pair fails at startup instead of mis-scoring birds.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{self.path} must contain a JSON object.")
        self.data = data
        self.sha256 = _sha256(self.path)
        problems: list[str] = []

        def expect(key: str, allowed: Callable[[Any], bool], description: str) -> None:
            if key in data and not allowed(data[key]):
                problems.append(f"{key}={data[key]!r} (receiver supports {description})")

        expect(
            "geometry",
            lambda v: v in (LETTERBOX_GEOMETRY, ROI_CROP_GEOMETRY, SELECTED_CROP_GEOMETRY),
            f"'{LETTERBOX_GEOMETRY}', '{ROI_CROP_GEOMETRY}', or '{SELECTED_CROP_GEOMETRY}'",
        )
        expect("geometry_location", lambda v: v == "outside the model", "'outside the model'")
        expect("color_order", lambda v: v == "RGB", "'RGB'")
        expect("jpeg_decode_channels", lambda v: v == 3, "3")
        expect("letterbox_padding_value", lambda v: v == 0, "0 (black)")
        expect("resize_method", lambda v: "bilinear" in str(v).lower(), "TensorFlow bilinear")
        expect("resize_antialias", lambda v: v is True, "true")
        expect(
            "numeric_scaling",
            lambda v: "inside the model" in str(v),
            "scaling embedded in the model",
        )
        self.geometry = data.get("geometry", LETTERBOX_GEOMETRY)
        if self.geometry == ROI_CROP_GEOMETRY:
            required_crop_fields = {
                "geometry_location": "outside the model",
                "roi_source": "capture_sidecar.camera.requested.motion.roi",
                "roi_coordinate_space": "normalized_original_frame",
                "roi_padding_fraction": ROI_PADDING_FRACTION,
                "roi_padding_semantics": "total_dimension_increase",
                "roi_pixel_rounding": "floor_min_ceil_max",
            }
            for key, expected in required_crop_fields.items():
                if key not in data:
                    problems.append(f"missing required {key}")
                elif data[key] != expected:
                    problems.append(f"{key}={data[key]!r} (receiver requires {expected!r})")
        if self.geometry == SELECTED_CROP_GEOMETRY:
            required_selected_fields = {
                "geometry_location": "outside the model",
                "crop_source": SELECTED_CROP_SOURCE,
                "crop_coordinate_space": "original_decoded_frame_pixels",
                "crop_bounds_semantics": "half_open_left_top_right_bottom",
                "crop_is_final": True,
                "additional_runtime_margin": 0,
            }
            for key, expected in required_selected_fields.items():
                if key not in data:
                    problems.append(f"missing required {key}")
                elif data[key] != expected:
                    problems.append(f"{key}={data[key]!r} (receiver requires {expected!r})")
        labels = data.get("labels")
        if labels is not None and str((labels or {}).get("1", "")).lower() != "bird":
            problems.append(f"labels={labels!r} (output index 1 must be 'bird')")
        if problems:
            raise ValueError(f"Unsupported inference contract {self.path}: " + "; ".join(problems))

        shape = data.get("input_shape")
        self.image_size = int(shape[1]) if isinstance(shape, list) and len(shape) == 4 else DEFAULT_IMAGE_SIZE
        threshold = data.get("bird_probability_threshold")
        self.bird_probability_threshold = None if threshold is None else float(threshold)
        raw = data.get("uint8_output_threshold")
        self.raw_output_threshold = None if raw is None else int(raw)

    @classmethod
    def beside(cls, model_path: Path) -> "InferenceContract | None":
        candidate = Path(model_path).expanduser().resolve().with_name(CONTRACT_FILENAME)
        return cls(candidate) if candidate.is_file() else None

    def validate_model(self, model: TFLiteModel) -> None:
        data = self.data
        named = data.get("model_file", "the contract's model")
        problems: list[str] = []
        if "input_shape" in data:
            actual = [int(value) for value in model.input["shape"]]
            if actual != [int(value) for value in data["input_shape"]]:
                problems.append(f"input shape {actual} != {data['input_shape']}")
        for side, detail, quantization in (
            ("input", model.input, model.input_quantization),
            ("output", model.output, model.output_quantization),
        ):
            dtype_key, quant_key = f"{side}_dtype", f"{side}_quantization"
            actual_dtype = np.dtype(detail["dtype"]).name
            if dtype_key in data and actual_dtype != data[dtype_key]:
                problems.append(f"{side} dtype {actual_dtype} != {data[dtype_key]}")
            if quant_key in data and np.issubdtype(np.dtype(detail["dtype"]), np.integer):
                scale, zero_point = (float(data[quant_key][0]), int(data[quant_key][1]))
                if not (np.isclose(quantization[0], scale, rtol=1e-6, atol=0) and quantization[1] == zero_point):
                    problems.append(f"{side} quantization {list(quantization)} != {[scale, zero_point]}")
        if problems:
            raise ValueError(
                f"{model.path.name} does not match {self.path.name} (which describes {named}): "
                + "; ".join(problems)
            )
        if self.raw_output_threshold is not None and model.output_is_quantized:
            limits = np.iinfo(np.dtype(model.output["dtype"]))
            if not limits.min <= self.raw_output_threshold <= limits.max:
                raise ValueError(f"uint8_output_threshold {self.raw_output_threshold} is out of range.")
            if self.bird_probability_threshold is not None:
                scale, zero_point = model.output_quantization
                implied = (self.raw_output_threshold - zero_point) * scale
                if abs(implied - self.bird_probability_threshold) > scale / 2 + 1e-9:
                    raise ValueError(
                        f"Contract thresholds disagree: uint8 {self.raw_output_threshold} implies "
                        f"{implied:.6f}, not {self.bird_probability_threshold}."
                    )

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "model_file": self.data.get("model_file"),
            "geometry": self.geometry,
            "geometry_location": self.data.get("geometry_location"),
            "roi_source": self.data.get("roi_source"),
            "roi_coordinate_space": self.data.get("roi_coordinate_space"),
            "roi_padding_fraction": self.data.get("roi_padding_fraction"),
            "roi_padding_semantics": self.data.get("roi_padding_semantics"),
            "roi_pixel_rounding": self.data.get("roi_pixel_rounding"),
            "crop_source": self.data.get("crop_source"),
            "crop_coordinate_space": self.data.get("crop_coordinate_space"),
            "crop_bounds_semantics": self.data.get("crop_bounds_semantics"),
            "crop_is_final": self.data.get("crop_is_final"),
            "bird_probability_threshold": self.bird_probability_threshold,
            "uint8_output_threshold": self.raw_output_threshold,
        }


class BirdInferenceEngine:
    """Run bird-presence and species models with contract-selected preprocessing.

    The is-bird decision follows the model's ``inference_contract.json`` when one
    is present: for a quantized output the exact integer rule
    ``raw_output >= uint8_output_threshold`` (the rule the threshold was selected
    with), otherwise ``bird_probability >= bird_probability_threshold``. Older
    runs without a contract fall back to ``threshold.json``. ``bird_threshold``
    overrides both and always uses the probability rule.
    """

    # infer() accepts box_filter / empty_reference_crop (see server/static_boxes.py).
    supports_static_boxes = True
    # Both the detector path and the is-bird (selected-crop) + localiser path accept
    # extra_crops (several motion regions) and exclude_regions.
    supports_multi_crop = True

    def __init__(
        self,
        is_bird_model: Path | None,
        species_model: Path | None,
        *,
        detector_model: Path | None = None,
        detector_contract_file: Path | None = None,
        detector_threshold: float | None = None,
        species_labels: Path | None = None,
        threshold_file: Path | None = None,
        contract_file: Path | None = None,
        bird_threshold: float | None = None,
        top_k: int = 5,
        num_threads: int | None = None,
        interpreter_factory: Callable[..., Any] | None = None,
        species_enabled: bool = True,
        localizer_model: Path | None = None,
        localizer_contract_file: Path | None = None,
        species_contract_file: Path | None = None,
        species_min_localizer_score: float = DEFAULT_LOCALIZER_MIN_SCORE,
    ) -> None:
        is_bird_model = (
            Path(is_bird_model).expanduser().resolve() if is_bird_model is not None else None
        )
        detector_model = (
            Path(detector_model).expanduser().resolve() if detector_model is not None else None
        )
        species_model = Path(species_model).expanduser().resolve() if species_model is not None else None
        species_labels = (
            Path(species_labels).expanduser().resolve()
            if species_labels is not None
            else species_model.with_name("labels.txt") if species_model is not None else None
        )
        if species_model is None and detector_model is None:
            raise ValueError("Detector-only inference requires detector_model.")
        if detector_model is not None and is_bird_model is not None:
            raise ValueError("Configure either detector_model or is_bird_model, not both.")
        if detector_model is None and is_bird_model is None:
            raise ValueError("A detector_model or is_bird_model is required.")
        self.detector_contract: DetectorContract | None = None
        self.detector: DetectorModel | None = None
        self.contract: InferenceContract | None = None
        self.is_bird: TFLiteModel | None = None

        self.species_model_path = species_model
        self.species_labels_path = species_labels
        self._species_factory = interpreter_factory
        self._species_threads = num_threads
        self._requested_top_k = top_k
        load_species = species_model is not None and species_enabled
        if localizer_model is not None and detector_model is not None:
            raise ValueError("The bounding-box detector already localises birds; do not also configure localizer_model.")
        self.species_contract: SpeciesContract | None = None
        if species_model is not None:
            if species_contract_file is not None:
                species_contract_path = Path(species_contract_file).expanduser().resolve()
                if not species_contract_path.is_file():
                    raise FileNotFoundError(f"Species contract not found: {species_contract_path}")
                self.species_contract = SpeciesContract(species_contract_path)
            else:
                self.species_contract = SpeciesContract.beside(species_model)
        self.species_min_localizer_score = float(species_min_localizer_score)
        self.localizer: RoiLocalizer | None = (
            RoiLocalizer(localizer_model, contract_file=localizer_contract_file, interpreter_factory=interpreter_factory,
                         num_threads=num_threads, min_score=self.species_min_localizer_score)
            if localizer_model is not None else None
        )
        self.labels = ([line.strip() for line in species_labels.read_text(encoding="utf-8").splitlines() if line.strip()]
                       if load_species else [])
        if load_species and not self.labels:
            raise ValueError(f"Species label file is empty: {species_labels}")
        if self.species_contract is not None and load_species:
            self.species_contract.validate_labels(self.labels)
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        self.top_k = min(top_k, len(self.labels))

        if detector_model is not None:
            if detector_contract_file is not None:
                detector_contract_path = Path(detector_contract_file).expanduser().resolve()
                if not detector_contract_path.is_file():
                    raise FileNotFoundError(f"Detector contract not found: {detector_contract_path}")
                self.detector_contract = DetectorContract(detector_contract_path)
            else:
                self.detector_contract = DetectorContract.beside(detector_model)
            self.detector = DetectorModel(
                detector_model,
                image_size=self.detector_contract.image_size,
                interpreter_factory=interpreter_factory,
                num_threads=num_threads,
            )
            self.detector_contract.validate_model(self.detector)
            selected_threshold = (
                self.detector_contract.threshold
                if detector_threshold is None
                else float(detector_threshold)
            )
            if not 0.0 <= selected_threshold <= 1.0:
                raise ValueError("detector_threshold must be between 0 and 1.")
            self.bird_threshold = selected_threshold
            self.threshold_source = (
                str(self.detector_contract.path)
                if detector_threshold is None
                else "detector threshold override"
            )
            self.raw_output_threshold = None
            species_image_size = DEFAULT_IMAGE_SIZE
        else:
            assert is_bird_model is not None
            threshold_file = (
                Path(threshold_file).expanduser().resolve()
                if threshold_file is not None
                else is_bird_model.with_name("threshold.json")
            )
            if contract_file is not None:
                contract_path = Path(contract_file).expanduser().resolve()
                if not contract_path.is_file():
                    raise FileNotFoundError(f"Inference contract not found: {contract_path}")
                self.contract = InferenceContract(contract_path)
            else:
                self.contract = InferenceContract.beside(is_bird_model)
            image_size = self.contract.image_size if self.contract is not None else DEFAULT_IMAGE_SIZE
            self.is_bird = TFLiteModel(
                is_bird_model,
                output_size=1,
                image_size=image_size,
                interpreter_factory=interpreter_factory,
                num_threads=num_threads,
            )
            if self.contract is not None:
                self.contract.validate_model(self.is_bird)
            species_image_size = image_size
        if self.species_contract is not None:
            species_image_size = self.species_contract.image_size
        self._species_image_size = species_image_size
        self.species = TFLiteModel(
            species_model,
            output_size=len(self.labels),
            image_size=species_image_size,
            interpreter_factory=interpreter_factory,
            num_threads=num_threads,
        ) if load_species else None
        if self.species is not None and self.species_contract is not None:
            self.species_contract.validate_model(self.species)

        if detector_model is not None:
            self.species_labels_path = species_labels
            self.threshold_path = None
            return

        assert is_bird_model is not None and self.is_bird is not None
        threshold_file = Path(threshold_file)
        threshold_data: dict[str, Any] = {}
        if threshold_file.is_file():
            loaded = json.loads(threshold_file.read_text(encoding="utf-8"))
            threshold_data = loaded if isinstance(loaded, dict) else {}
        self.raw_output_threshold: int | None = None
        if bird_threshold is not None:
            self.threshold_source = "override"
        elif self.contract is not None and self.contract.bird_probability_threshold is not None:
            bird_threshold = self.contract.bird_probability_threshold
            self.raw_output_threshold = self.contract.raw_output_threshold
            self.threshold_source = str(self.contract.path)
            file_threshold = threshold_data.get("bird_probability_threshold")
            if file_threshold is not None and not np.isclose(float(file_threshold), bird_threshold):
                raise ValueError(
                    f"{threshold_file.name} threshold {file_threshold} disagrees with "
                    f"{self.contract.path.name} threshold {bird_threshold}."
                )
        elif "bird_probability_threshold" in threshold_data:
            bird_threshold = float(threshold_data["bird_probability_threshold"])
            if threshold_data.get("uint8_output_threshold") is not None:
                self.raw_output_threshold = int(threshold_data["uint8_output_threshold"])
            self.threshold_source = str(threshold_file)
        else:
            raise FileNotFoundError(
                f"No bird threshold: expected {CONTRACT_FILENAME} or {threshold_file.name} beside "
                f"{is_bird_model.name}, or pass bird_threshold."
            )
        if not 0.0 <= bird_threshold <= 1.0:
            raise ValueError("bird_threshold must be between 0 and 1.")
        if not self.is_bird.output_is_quantized:
            self.raw_output_threshold = None  # Integer rule only applies to quantized outputs.
        self.bird_threshold = float(bird_threshold)
        self.species_labels_path = species_labels
        self.threshold_path = threshold_file

    @property
    def decision_rule(self) -> str:
        if self.detector is not None:
            return f"top detector score >= {self.bird_threshold}"
        if self.raw_output_threshold is not None:
            return f"raw_output >= {self.raw_output_threshold}"
        return f"bird_probability >= {self.bird_threshold}"

    def set_species_enabled(self, enabled: bool) -> None:
        """Caller holds the shared inference lock while changing model state."""
        if not enabled:
            self.species = None
            return
        if self.species is not None:
            return
        if self.species_model_path is None or self.species_labels_path is None:
            raise ValueError("No species model has been configured on this hub.")
        labels = [s.strip() for s in self.species_labels_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not labels:
            raise ValueError("The species label file is empty.")
        model = TFLiteModel(self.species_model_path, output_size=len(labels),
                            image_size=self._species_image_size,
                            interpreter_factory=self._species_factory, num_threads=self._species_threads)
        if self.species_contract is not None:
            self.species_contract.validate_labels(labels)
            self.species_contract.validate_model(model)
        self.labels = labels
        self.top_k = min(self._requested_top_k, len(labels))
        self.species = model

    def _species_on_boxes(
        self,
        rgb: np.ndarray,
        boxes: list[dict[str, Any]],
        fallback_crop: tuple[int, int, int, int],
        box_source: str,
        box_threshold: float,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Run the bird-crop species model once per localised bird (best box first).

        Every box scoring at least ``box_threshold`` is classified (up to SPECIES_MAX_BOXES). If none
        does, the single best box at or above ``species_min_localizer_score`` is used; with no box at
        all, the selected crop is used and the block records ``localised: false``.
        Returns the inference ``species`` block and the top-k list of the best box.
        """
        assert self.species is not None and self.species_contract is not None
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        usable = sorted((b for b in boxes if float(b.get("score", 0.0)) >= self.species_min_localizer_score
                         and not b.get("static")),
                        key=lambda b: -float(b["score"]))
        candidates = [b for b in usable if float(b["score"]) >= box_threshold][:SPECIES_MAX_BOXES] or usable[:1]
        entries: list[dict[str, Any]] = []
        jobs = ([(b, self.species_contract.crop(_box_tuple(b["box"]), width, height)) for b in candidates]
                or [(None, tuple(int(v) for v in fallback_crop))])
        for detection, crop in jobs:
            left, top, right, bottom = crop
            pixels = letterbox_array(rgb[top:bottom, left:right], self.species.image_size, padding_value=0)
            scores = self.species.predict_pixels(pixels)
            order = np.argsort(-scores, kind="stable")[: self.top_k]
            entries.append({
                "box": detection["box"] if detection is not None else None,
                "localizer_score": float(detection["score"]) if detection is not None else None,
                "crop": {"left": left, "top": top, "right": right, "bottom": bottom},
                "probabilities": [float(v) for v in scores],
                "top_k": [{"label": self.labels[int(k)], "probability": float(scores[int(k)])} for k in order],
            })
        block = {
            "geometry": SPECIES_BOX_GEOMETRY,
            "box_source": box_source if candidates else "selected_crop_fallback",
            "localised": bool(candidates),
            "box_threshold": float(box_threshold),
            "static_boxes_skipped": sum(1 for b in boxes if b.get("static")),
            "labels": list(self.labels),
            "boxes": entries,
            "contract": self.species_contract.describe(),
        }
        return block, entries[0]["top_k"]

    def infer(
        self,
        image_path: Path,
        *,
        roi: Any | None = None,
        roi_source: str | None = None,
        selected_crop: Any | None = None,
        crop_source: str | None = None,
        box_filter: Callable[[list[dict[str, Any]]], tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
        empty_reference_crop: Any | None = None,
        extra_crops: Sequence[Any] | None = None,
        exclude_regions: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Infer one capture, optionally using its normalized motion ROI.

        With a localiser and species contract, ``box_filter`` (see ``static_boxes``) may mark
        localiser boxes ``static`` before species runs; static boxes are never classified.
        ``empty_reference_crop``: if the frame is confidently empty, also localise this crop
        and record the boxes under ``localizer`` with role ``empty_reference``, so the caller
        can learn where the localiser fires on scenery.

        ``extra_crops`` are further crops (same pixel format as ``selected_crop``):
        - Detector contracts run the detector on each, one invocation each, and merge the boxes
          with the primary crop's in full-frame pixels. Detections centred inside any
          ``exclude_regions`` pixel rectangle are dropped before the bird decision.
        - Selected-crop is-bird contracts run is-bird on each; the frame is a bird frame if any
          crop is (the best crop's score is reported, all of them under ``is_bird_crops``). The
          localiser then searches every bird crop, merges the boxes, and drops boxes centred in
          ``exclude_regions`` before species runs.

        Crop-aware is-bird contracts require both keyword arguments.  The species
        model intentionally remains a whole-frame letterbox model: its training
        contract is independent of the is-bird model's capture ROI.
        """
        image_path = Path(image_path)
        started = time.perf_counter()
        preprocess_started = time.perf_counter()
        rgb = decode_rgb(image_path)
        if self.detector is not None:
            assert self.detector_contract is not None
            if selected_crop is None:
                raise ValueError("selected_crop is required by detector selected_crop_then_letterbox inference.")
            if crop_source != self.detector_contract.crop_source:
                raise ValueError(
                    f"crop_source={crop_source!r} does not match detector contract "
                    f"crop_source={self.detector_contract.crop_source!r}."
                )
            left, crop_top, right, bottom = validate_selected_crop(
                selected_crop, int(rgb.shape[1]), int(rgb.shape[0])
            )
            crops = [(left, crop_top, right, bottom)]
            for extra in extra_crops or ():
                bounds = validate_selected_crop(extra, int(rgb.shape[1]), int(rgb.shape[0]))
                if bounds not in crops:
                    crops.append(bounds)
            species_pixels = (letterbox_array(rgb, self.species.image_size)
                              if self.species is not None and self.species_contract is None else None)
            preprocess_ms = (time.perf_counter() - preprocess_started) * 1000

            box_position = int(self.detector_contract.box_spec["output_position"])
            score_position = int(self.detector_contract.score_spec["output_position"])
            detector_ms = 0.0
            per_crop: list[list[dict[str, Any]]] = []
            for crop_left, top_edge, crop_right, bottom_edge in crops:
                letterbox_started = time.perf_counter()
                detector_pixels = letterbox_array(
                    rgb[top_edge:bottom_edge, crop_left:crop_right],
                    self.detector.image_size,
                    padding_value=self.detector_contract.padding_value,
                )
                detector_started = time.perf_counter()
                preprocess_ms += (detector_started - letterbox_started) * 1000
                outputs = self.detector.predict(detector_pixels)
                per_crop.append(decode_detector_outputs(
                    outputs[box_position],
                    outputs[score_position],
                    self.detector_contract,
                    (crop_left, top_edge, crop_right, bottom_edge),
                ))
                detector_ms += (time.perf_counter() - detector_started) * 1000
            if len(crops) == 1:
                detections = per_crop[0]
            else:
                detections = merge_crop_detections(
                    per_crop, self.detector_contract.nms_iou,
                    self.detector_contract.max_detections * len(crops))
            detections, excluded_count = drop_excluded_detections(detections, exclude_regions)
            top_detection = detections[0] if detections else None
            bird_probability = float(top_detection["score"]) if top_detection is not None else 0.0
            is_bird = bird_probability >= self.bird_threshold

            species_top = []
            species_ms = 0.0
            species_block = None
            if self.species is not None:
                species_started = time.perf_counter()
                if self.species_contract is not None:
                    if is_bird:  # species on a bird crop only; non-birds keep the detector record
                        species_block, species_top = self._species_on_boxes(
                            rgb, detections, (left, crop_top, right, bottom), "detector", self.bird_threshold)
                else:
                    species_scores = self.species.predict_pixels(species_pixels)
                    order = np.argsort(-species_scores, kind="stable")[: self.top_k]
                    species_top = [
                        {"label": self.labels[int(index)], "probability": float(species_scores[int(index)])}
                        for index in order
                    ]
                species_ms = (time.perf_counter() - species_started) * 1000
            crop_provenance = {
                "crop_source": crop_source,
                "crop_coordinate_space": "original_decoded_frame_pixels",
                "crop_bounds_semantics": "half_open_left_top_right_bottom",
                "crop_is_final": True,
                "additional_runtime_margin": 0,
                "pixel_bounds": {
                    "left": left,
                    "top": crop_top,
                    "right": right,
                    "bottom": bottom,
                    "width": right - left,
                    "height": bottom - crop_top,
                },
                "original_frame": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
            }
            result = {
                "schema_version": INFERENCE_SCHEMA_VERSION,
                "status": "complete",
                "completed_at": _utc_now(),
                "image": {"filename": image_path.name, "sha256": _sha256(image_path)},
                "is_bird": bool(is_bird),
                "bird_probability": bird_probability,
                "bird_threshold": self.bird_threshold,
                "bird_decision": {
                    "rule": self.decision_rule,
                    "threshold_source": self.threshold_source,
                },
                "detector": {
                    "model_sha256": self.detector.sha256,
                    "threshold": self.bird_threshold,
                    "top_score": bird_probability,
                    "box": top_detection["box"] if top_detection is not None else None,
                    "decision": bool(is_bird),
                    "detections": detections,
                    **({"crops": [
                        {"pixel_bounds": {"left": c[0], "top": c[1], "right": c[2], "bottom": c[3]},
                         "top_score": float(found[0]["score"]) if found else 0.0,
                         "candidates": len(found)}
                        for c, found in zip(crops, per_crop)]} if len(crops) > 1 else {}),
                    **({"excluded_detections": excluded_count} if exclude_regions else {}),
                },
                "guess": species_top[0]["label"] if species_top else None,
                "species_probability": species_top[0]["probability"] if species_top else None,
                "species_top_k": species_top,
                "models": {
                    "detector": self.detector.describe(),
                    "is_bird": None,
                    "species": self.species.describe() if self.species is not None else None,
                },
                "contract": None,
                "detector_contract": self.detector_contract.describe(),
                "preprocessing": {
                    "method": SELECTED_CROP_GEOMETRY,
                    "implementation": "TensorFlow resize_with_pad semantics, antialiased bilinear",
                    "size": self.detector.image_size,
                    "color": "RGB",
                    "padding": self.detector_contract.padding_value,
                    "exif_orientation": "ignored (as tf.io.decode_jpeg)",
                    "jpeg_decoder": jpeg_decoder_name(),
                    "input_range": "float 0-255; model performs scaling",
                    "crop": crop_provenance,
                    "detector": {
                        "method": SELECTED_CROP_GEOMETRY,
                        "size": self.detector.image_size,
                        "padding_value": self.detector_contract.padding_value,
                        "crop": crop_provenance,
                    },
                    "species": {
                        "method": SPECIES_BOX_GEOMETRY if species_block is not None else LETTERBOX_GEOMETRY,
                        "size": self.species.image_size if self.species is not None else None,
                        "enabled": self.species is not None,
                        "crop": None,
                        "source": (species_block["box_source"] if species_block is not None
                                   else "whole_original_frame"),
                    },
                },
                "timing_ms": {
                    "preprocess": preprocess_ms,
                    "detector": detector_ms,
                    "species": species_ms,
                    "total": (time.perf_counter() - started) * 1000,
                },
            }
            if species_block is not None:
                result["species"] = species_block
            result["classification"] = {
                "is_bird": result["is_bird"],
                "confidence": bird_probability,
            }
            if result["guess"] is not None:
                result["classification"]["label"] = result["guess"]
            return result

        geometry = self.contract.geometry if self.contract is not None else LETTERBOX_GEOMETRY
        crop_provenance: dict[str, Any] | None = None
        if geometry == ROI_CROP_GEOMETRY:
            if roi is None:
                raise ValueError(
                    f"roi is required by inference contract geometry={ROI_CROP_GEOMETRY!r}."
                )
            validated_roi = validate_normalized_roi(roi)
            expected_source = str(self.contract.data["roi_source"])
            if not isinstance(roi_source, str) or not roi_source.strip():
                raise ValueError("roi_source is required for ROI-cropped inference.")
            if roi_source != expected_source:
                raise ValueError(
                    f"roi_source={roi_source!r} does not match contract roi_source={expected_source!r}."
                )
            normalized, padded, bounds = roi_crop_geometry(
                validated_roi, int(rgb.shape[1]), int(rgb.shape[0])
            )
            left, top, right, bottom = bounds
            is_bird_rgb = rgb[top:bottom, left:right]
            crop_provenance = {
                "roi_source": roi_source,
                "roi_coordinate_space": "normalized_original_frame",
                "requested_roi": normalized,
                "roi_padding_fraction": ROI_PADDING_FRACTION,
                "roi_padding_semantics": "total_dimension_increase",
                "clipped_padded_roi": padded,
                "roi_pixel_rounding": "floor_min_ceil_max",
                "pixel_bounds": {
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "width": right - left,
                    "height": bottom - top,
                },
                "original_frame": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
            }
        elif geometry == SELECTED_CROP_GEOMETRY:
            if selected_crop is None:
                raise ValueError("selected_crop is required by selected_crop_then_letterbox inference.")
            expected_source = str(self.contract.data["crop_source"])
            if crop_source != expected_source:
                raise ValueError(
                    f"crop_source={crop_source!r} does not match contract crop_source={expected_source!r}."
                )
            left, top, right, bottom = validate_selected_crop(
                selected_crop, int(rgb.shape[1]), int(rgb.shape[0])
            )
            is_bird_rgb = rgb[top:bottom, left:right]
            crop_provenance = {
                "crop_source": crop_source,
                "crop_coordinate_space": "original_decoded_frame_pixels",
                "crop_bounds_semantics": "half_open_left_top_right_bottom",
                "crop_is_final": True,
                "additional_runtime_margin": 0,
                "pixel_bounds": {
                    "left": left, "top": top, "right": right, "bottom": bottom,
                    "width": right - left, "height": bottom - top,
                },
                "original_frame": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
            }
        else:
            is_bird_rgb = rgb
            left, top, right, bottom = 0, 0, int(rgb.shape[1]), int(rgb.shape[0])
        selected_bounds = (left, top, right, bottom)
        # Several motion regions (plan A5): is-bird runs on each crop, the frame is a bird
        # frame if any crop is, and the localiser then searches every bird crop.
        crops = [selected_bounds]
        if geometry == SELECTED_CROP_GEOMETRY:
            for extra in extra_crops or ():
                bounds = validate_selected_crop(extra, int(rgb.shape[1]), int(rgb.shape[0]))
                if bounds not in crops:
                    crops.append(bounds)
        bird_pixels = letterbox_array(is_bird_rgb, self.is_bird.image_size)
        # Never pass ROI-cropped pixels to the whole-frame species classifier.
        species_pixels = None
        if self.species is not None and self.species_contract is None:
            species_pixels = (
                bird_pixels
                if geometry == LETTERBOX_GEOMETRY and self.species.image_size == self.is_bird.image_size
                else letterbox_array(rgb, self.species.image_size)
            )
        preprocess_ms = (time.perf_counter() - preprocess_started) * 1000

        bird_ms = 0.0
        crop_results: list[dict[str, Any]] = []
        for index, (crop_left, crop_top, crop_right, crop_bottom) in enumerate(crops):
            if index:
                letterbox_started = time.perf_counter()
                pixels = letterbox_array(rgb[crop_top:crop_bottom, crop_left:crop_right], self.is_bird.image_size)
                preprocess_ms += (time.perf_counter() - letterbox_started) * 1000
            else:
                pixels = bird_pixels
            bird_started = time.perf_counter()
            crop_raw, crop_values = self.is_bird.predict(pixels)
            bird_ms += (time.perf_counter() - bird_started) * 1000
            probability = min(1.0, max(0.0, float(crop_values[0])))
            raw = int(crop_raw[0]) if self.is_bird.output_is_quantized else None
            decision = (raw >= self.raw_output_threshold if self.raw_output_threshold is not None
                        else probability >= self.bird_threshold)
            crop_results.append({"bounds": (crop_left, crop_top, crop_right, crop_bottom),
                                 "probability": probability, "raw": raw, "is_bird": bool(decision)})
        best = max(crop_results, key=lambda r: (r["is_bird"], r["probability"]))
        bird_probability, raw_output, is_bird = best["probability"], best["raw"], best["is_bird"]
        selected_bounds = best["bounds"]
        bird_crops = [r["bounds"] for r in crop_results if r["is_bird"]] or [selected_bounds]
        localizer_excluded = 0

        localizer_ms = 0.0
        localizations: list[dict[str, Any]] = []
        species_block = None
        top: list[dict[str, Any]] = []
        species_started = time.perf_counter()
        static_summary: dict[str, Any] | None = None
        empty_reference: dict[str, Any] | None = None
        if self.species is not None and self.species_contract is not None and is_bird:
            if self.localizer is not None:
                localizer_started = time.perf_counter()
                per_crop = [self.localizer.localise(rgb, crop) for crop in bird_crops]
                localizations = (per_crop[0] if len(per_crop) == 1 else merge_crop_detections(
                    per_crop, self.localizer._spec.nms_iou, self.localizer._spec.max_detections * len(per_crop)))
                localizations, localizer_excluded = drop_excluded_detections(localizations, exclude_regions)
                localizer_ms = (time.perf_counter() - localizer_started) * 1000
                if box_filter is not None and localizations:
                    localizations, static_summary = box_filter(localizations)
            species_block, top = self._species_on_boxes(
                rgb, localizations, selected_bounds, "localizer",
                self.localizer.deployment_threshold if self.localizer is not None else 1.0)
        elif self.species is not None and self.species_contract is None:
            species_scores = self.species.predict_pixels(species_pixels)
            order = np.argsort(-species_scores, kind="stable")[: self.top_k]
            top = [
                {"label": self.labels[int(index)], "probability": float(species_scores[int(index)])}
                for index in order
            ]
        elif (empty_reference_crop is not None and self.localizer is not None and not is_bird
              and bird_probability <= min(EMPTY_REFERENCE_MAX_PROBABILITY, 0.5 * self.bird_threshold)):
            reference = validate_selected_crop(empty_reference_crop, int(rgb.shape[1]), int(rgb.shape[0]))
            localizer_started = time.perf_counter()
            empty_reference = {
                "role": "empty_reference",
                "crop": dict(zip(("left", "top", "right", "bottom"), (int(v) for v in reference))),
                "detections": self.localizer.localise(rgb, reference),
                "model": self.localizer.describe(),
            }
            localizer_ms = (time.perf_counter() - localizer_started) * 1000
        species_ms = (time.perf_counter() - species_started) * 1000 - localizer_ms
        result = {
            "schema_version": INFERENCE_SCHEMA_VERSION,
            "status": "complete",
            "completed_at": _utc_now(),
            "image": {
                "filename": image_path.name,
                "sha256": _sha256(image_path),
            },
            "is_bird": bool(is_bird),
            "bird_probability": bird_probability,
            "bird_threshold": self.bird_threshold,
            "bird_decision": {
                "rule": self.decision_rule,
                "raw_output": raw_output,
                "raw_output_threshold": self.raw_output_threshold,
                "threshold_source": self.threshold_source,
            },
            "guess": top[0]["label"] if top else None,
            "species_probability": top[0]["probability"] if top else None,
            "species_top_k": top,
            "models": {
                "is_bird": self.is_bird.describe(),
                "species": self.species.describe() if self.species is not None else None,
                "localizer": self.localizer.describe() if self.localizer is not None else None,
            },
            "contract": self.contract.describe() if self.contract is not None else None,
            "preprocessing": {
                # Keep legacy summary fields for existing letterbox consumers.
                "method": geometry,
                "implementation": "TensorFlow resize_with_pad semantics, antialiased bilinear",
                "size": self.is_bird.image_size,
                "color": "RGB",
                "padding": "black",
                "exif_orientation": "ignored (as tf.io.decode_jpeg)",
                "jpeg_decoder": jpeg_decoder_name(),
                "input_range": "float 0-255, quantized per model input tensor; model performs scaling",
                "crop": crop_provenance,
                "is_bird": {
                    "method": geometry,
                    "size": self.is_bird.image_size,
                    "crop": crop_provenance,
                },
                "species": {
                    "method": SPECIES_BOX_GEOMETRY if species_block is not None else LETTERBOX_GEOMETRY,
                    "size": self.species.image_size if self.species is not None else None,
                    "enabled": self.species is not None,
                    "crop": None,
                    "source": species_block["box_source"] if species_block is not None else "whole_original_frame",
                },
            },
            "timing_ms": {
                "preprocess": preprocess_ms,
                "is_bird": bird_ms,
                "localizer": localizer_ms,
                "species": species_ms,
                "total": (time.perf_counter() - started) * 1000,
            },
        }
        if species_block is not None:
            result["species"] = species_block
            result["localizer"] = {"role": "bird_frame", "detections": localizations,
                                   "model": self.localizer.describe() if self.localizer is not None else None}
            if exclude_regions:
                result["localizer"]["excluded_detections"] = localizer_excluded
            if static_summary is not None:
                result["localizer"]["static_filter"] = static_summary
        elif empty_reference is not None:
            result["localizer"] = empty_reference
        if len(crop_results) > 1:
            result["is_bird_crops"] = [
                {"pixel_bounds": dict(zip(("left", "top", "right", "bottom"), r["bounds"])),
                 "bird_probability": r["probability"], "raw_output": r["raw"], "is_bird": r["is_bird"]}
                for r in crop_results]
        result["classification"] = {
            "is_bird": result["is_bird"],
            "confidence": bird_probability,
        }
        if result["guess"] is not None:
            result["classification"]["label"] = result["guess"]
        return result

    def describe(self) -> dict[str, Any]:
        return {
            "ready": True,
            "bird_threshold": self.bird_threshold,
            "bird_decision_rule": self.decision_rule,
            "threshold_source": self.threshold_source,
            "top_k": self.top_k,
            "species_count": len(self.labels),
            "species_enabled": self.species is not None,
            "species_available": bool(self.species_model_path is not None and self.species_model_path.is_file()
                                      and self.species_labels_path is not None and self.species_labels_path.is_file()),
            "jpeg_decoder": jpeg_decoder_name(),
            "contract": self.contract.describe() if self.contract is not None else None,
            "detector_contract": (
                self.detector_contract.describe() if self.detector_contract is not None else None
            ),
            "detector": self.detector.describe() if self.detector is not None else None,
            "is_bird": self.is_bird.describe() if self.is_bird is not None else None,
            "species": self.species.describe() if self.species is not None else None,
            "species_contract": self.species_contract.describe() if self.species_contract is not None else None,
            "localizer": self.localizer.describe() if self.localizer is not None else None,
        }

    def detector_record(self, *, top_score: float | None = None, box: Any = None, decision: Any = None) -> dict[str, Any] | None:
        """Return stable detector audit fields for complete or failed inference records."""
        if self.detector is None:
            return None
        return {
            "model_sha256": self.detector.sha256,
            "threshold": self.bird_threshold,
            "top_score": top_score,
            "box": box,
            "decision": decision,
        }


def inference_path(image_path: Path) -> Path:
    return image_path.with_suffix(".inference.json")


def write_inference_record(image_path: Path, record: dict[str, Any]) -> Path:
    """Atomically write derived inference without mutating acquisition metadata."""
    destination = inference_path(image_path)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    encoded = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with temporary.open("wb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def read_inference_record(image_path: Path) -> dict[str, Any] | None:
    path = inference_path(image_path)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None
