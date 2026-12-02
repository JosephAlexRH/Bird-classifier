"""Render docs/media/pipeline_stages.png: one real bird arrival through each stage.

Takes two consecutive captures from the same camera (before / after a bird
arrives), finds what changed, crops it the way the hub does, and runs the
deployed isBird and species models on that crop. Every number in the figure
comes from running the models here; nothing is typed in by hand except the
optional --true-label, which is shown as the human label for comparison.

Example (from the repository root):

    python scripts/make_pipeline_figure.py \
        docs/media/source/capture_20261128T151927_768458Z_f06281cc.jpg \
        docs/media/source/capture_20261128T151929_611526Z_57c3e4bf.jpg \
        --true-label "Tufted Titmouse"

Needs numpy, Pillow, scipy, matplotlib and a TFLite runtime
(ai-edge-litert, tflite-runtime or tensorflow).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ISBIRD = "Models/runs/esp32_classifiers_v5_20261129T152843Z/isbird/model_uint8.tflite"
DEFAULT_SPECIES = "Models/runs/esp32_species_v5_cv_20261129T160038Z/model_uint8.tflite"


def load_interpreter(path: Path):
    for module in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            return __import__(module, fromlist=["Interpreter"]).Interpreter(model_path=str(path))
        except ImportError:
            continue
    import tensorflow as tf  # noqa: PLC0415

    return tf.lite.Interpreter(model_path=str(path))


def run_model(path: Path, pixels: np.ndarray) -> np.ndarray:
    """Run a uint8-in, quantized-out TFLite model and return dequantized outputs."""
    interpreter = load_interpreter(path)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    interpreter.set_tensor(inp["index"], np.clip(np.round(pixels), 0, 255).astype(np.uint8)[None])
    interpreter.invoke()
    raw = interpreter.get_tensor(out["index"])[0]
    scale, zero_point = out["quantization"]
    return (raw.astype(np.float32) - zero_point) * scale if scale else raw.astype(np.float32)


def repo_relative(path: Path) -> str:
    for candidate in (path.absolute(), path.resolve()):
        try:
            return candidate.relative_to(REPO).as_posix()
        except ValueError:
            continue
    return path.as_posix()


def find_arrival(before: np.ndarray, after: np.ndarray, threshold: float) -> tuple[list[int], np.ndarray]:
    """Box around the largest solid region that changed between the two frames."""
    gray = lambda a: ndimage.gaussian_filter(a.astype(np.float32).mean(axis=2), 2)  # noqa: E731
    changed = np.abs(gray(after) - gray(before)) > threshold
    # A 7x7 opening removes thin movers (swaying cable, twigs) but keeps a bird-sized blob.
    solid = ndimage.binary_opening(changed, structure=np.ones((7, 7)))
    labels, count = ndimage.label(solid)
    if count == 0:
        raise SystemExit("No changed region found; try a lower --threshold.")
    sizes = ndimage.sum(solid, labels, range(1, count + 1))
    ys, xs = np.where(labels == int(np.argmax(sizes)) + 1)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], changed


def motion_crop(box: list[int], width: int, height: int, margin: float = 0.2, minimum: int = 160) -> list[int]:
    """Hub-style selected crop: box plus 20% total margin, at least 160 px, kept inside the frame."""
    left, top, right, bottom = box
    crop_w = min(max((right - left) * (1 + margin), minimum), width)
    crop_h = min(max((bottom - top) * (1 + margin), minimum), height)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0 = round(min(max(cx - crop_w / 2, 0), width - crop_w))
    y0 = round(min(max(cy - crop_h / 2, 0), height - crop_h))
    return [int(x0), int(y0), int(x0 + crop_w), int(y0 + crop_h)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before", type=Path, help="capture just before the bird arrives")
    parser.add_argument("after", type=Path, help="capture with the bird in view")
    parser.add_argument("--isbird-model", type=Path, default=REPO / DEFAULT_ISBIRD)
    parser.add_argument("--species-model", type=Path, default=REPO / DEFAULT_SPECIES)
    parser.add_argument("--true-label", default=None, help="hand label of the arriving bird, shown for comparison")
    parser.add_argument("--threshold", type=float, default=20.0, help="grey-level change counted as motion")
    parser.add_argument("--output", type=Path, default=REPO / "docs/media/pipeline_stages.png")
    args = parser.parse_args()

    sys.path.insert(0, str(REPO / "server"))
    import bird_inference as bi  # noqa: PLC0415  (shared crop/letterbox code, identical to the hub)

    before = np.asarray(Image.open(args.before).convert("RGB"))
    after = np.asarray(Image.open(args.after).convert("RGB"))
    height, width = after.shape[:2]

    box, changed = find_arrival(before, after, args.threshold)
    selected = motion_crop(box, width, height)
    isbird_in = bi.letterbox_array(after[selected[1]:selected[3], selected[0]:selected[2]], 224, padding_value=0)
    isbird_contract = json.loads((args.isbird_model.parent / "inference_contract.json").read_text())
    bird_p = float(run_model(args.isbird_model, isbird_in).ravel()[-1])
    bird_t = float(isbird_contract["bird_probability_threshold"])

    species_box = bi.species_crop_bounds(box, width, height, context=1.5, min_size=48)
    species_in = bi.letterbox_array(
        after[species_box[1]:species_box[3], species_box[0]:species_box[2]], 224, padding_value=0
    )
    labels = [line.strip() for line in (args.species_model.parent / "labels.txt").read_text().splitlines() if line.strip()]
    probs = run_model(args.species_model, species_in)
    order = list(np.argsort(probs)[::-1])
    record = {
        "before": args.before.name, "after": args.after.name, "arrival_box": box, "selected_crop": selected,
        "species_crop": [int(v) for v in species_box], "isbird_probability": bird_p, "isbird_threshold": bird_t,
        "species_top5": [[labels[i], float(probs[i])] for i in order[:5]], "true_label": args.true_label,
        "isbird_model": repo_relative(args.isbird_model), "species_model": repo_relative(args.species_model),
    }
    print(json.dumps(record, indent=1))
    draw(before, after, changed, box, selected, isbird_in, species_in, record, labels, probs, order, args)
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def draw(before, after, changed, box, selected, isbird_in, species_in, record, labels, probs, order, args) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.patches as patches  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ink, ink2, faint = "#1f1f1f", "#5c5c5c", "#d9d9d9"
    accent, highlight = "#2370cd", "#eb6834"  # sequential blue; orange marks the human label
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink})

    fig = plt.figure(figsize=(13, 9), dpi=150, facecolor="white")
    # Axes positions in figure fractions: two 4:3 frames on top, four stage panels below.
    top_frames = [(0.03, 0.40, 0.4615, 0.50), (0.5085, 0.40, 0.4615, 0.50)]
    bottom = {"mask": (0.03, 0.07, 0.2308, 0.24), "isbird": (0.30, 0.07, 0.166, 0.24),
              "species": (0.50, 0.07, 0.166, 0.24), "bars": (0.80, 0.07, 0.17, 0.24)}
    fig.text(0.03, 0.965, "One bird arrival, stage by stage", fontsize=16, fontweight="bold")
    fig.text(0.03, 0.935, "Two consecutive OV5640 captures, 2 s apart. Every score below comes from running "
             "the deployed v5 models on these frames.", fontsize=10, color=ink2)

    def frame_axis(position, image, title):
        ax = fig.add_axes(position)
        ax.imshow(image)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(faint)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=6)
        return ax

    def rect(ax, b, color, dashed=False, width=2):
        ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color,
                                       linewidth=width, linestyle=(0, (4, 3)) if dashed else "-"))

    frame_axis(top_frames[0], before, "1 · Before")
    ax = frame_axis(top_frames[1], after, "2 · A bird arrives")
    rect(ax, selected, "white", dashed=True, width=1.5)
    rect(ax, box, accent, width=2.5)
    ax.text(box[2] + 6, box[1] + 4, "changed region", color="white", fontsize=9, va="top",
            bbox={"facecolor": accent, "edgecolor": "none", "pad": 2})

    ax = frame_axis(bottom["mask"], changed, "3 · What changed")
    ax.images[0].set_cmap("gray")
    rect(ax, box, accent, width=2)
    ax.set_xlabel("Thin movers (swaying cable) and feeder\nflicker are dropped; the bird-sized blob is boxed.",
                  fontsize=9, color=ink2)

    passed = record["isbird_probability"] >= record["isbird_threshold"]
    ax = frame_axis(bottom["isbird"], isbird_in.astype(np.uint8), "4 · isBird gate")
    ax.set_xlabel(f"bird probability {record['isbird_probability']:.2f}\n"
                  f"threshold {record['isbird_threshold']:.2f} → {'bird' if passed else 'empty'}",
                  fontsize=9, color=ink2)

    ax = frame_axis(bottom["species"], species_in.astype(np.uint8), "5 · Species crop")
    ax.set_xlabel("square crop, 1.5× the\nbird box, 224 × 224 px", fontsize=9, color=ink2)

    ax = fig.add_axes(bottom["bars"])
    shown = order[:5]
    if args.true_label in labels and labels.index(args.true_label) not in shown:
        shown = order[:4] + [labels.index(args.true_label)]
    names = [labels[i] for i in shown][::-1]
    values = [float(probs[i]) for i in shown][::-1]
    colors = [highlight if n == args.true_label else accent for n in names]
    ax.barh(range(len(names)), values, color=colors, height=0.6, edgecolor="white", linewidth=2)
    for y, (name, value) in enumerate(zip(names, values)):
        rank = [labels[i] for i in order].index(name) + 1
        ax.text(value + 0.01, y, f"{value:.0%}" + (f"  (rank {rank})" if rank > 5 else ""),
                va="center", fontsize=9, color=ink)
    ax.set_yticks(range(len(names)), names, fontsize=9, color=ink)
    ax.set_xlim(0, max(values) * 1.45)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(faint)
    ax.tick_params(length=0)
    ax.set_title("6 · Species prediction", loc="left", fontsize=11, fontweight="bold", pad=6)
    if args.true_label:
        top = labels[order[0]]
        verdict = "correct" if top == args.true_label else f"wrong\nhand label: {args.true_label}"
        ax.set_xlabel(f"Top-1: {top}, {verdict}", fontsize=9,
                      color=highlight if top != args.true_label else ink2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
