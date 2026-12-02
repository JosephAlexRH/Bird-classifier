"""Render docs/media/target_tracking.png: the multi-bird tracking output this project is aiming for.

The boxes and labels come from a hand-written annotation file, not from the
models; the figure says so on its face. Measured results are produced by
scripts/make_pipeline_figure.py and the evaluation runs.

    python scripts/make_target_figure.py docs/media/source/target_annotations.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# Categorical slots 1-3 (blue, orange, aqua): colour follows the track, never its rank.
TRACK_COLOURS = ["#257de0", "#f47230", "#00b894"]
INK, INK2, FAINT = "#1f1f1f", "#5c5c5c", "#d9d9d9"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--output", type=Path, default=REPO / "docs/media/target_tracking.png")
    args = parser.parse_args()
    spec = json.loads(args.annotations.read_text(encoding="utf-8"))
    source = args.annotations.parent

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig = plt.figure(figsize=(13, 7.6), dpi=150, facecolor="white")
    fig.text(0.03, 0.955, "Goal: find every bird, follow it, label it", fontsize=16, fontweight="bold")
    if spec.get("caption"):
        fig.text(0.03, 0.917, spec["caption"], fontsize=10, color=INK2)

    tracks: dict[int, dict] = {}
    for column, frame in enumerate(spec["frames"]):
        ax = fig.add_axes((0.03 + column * 0.4785, 0.30, 0.4615, 0.58))
        image = Image.open(source / frame["image"]).convert("RGB")
        width = image.width
        ax.imshow(image)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(FAINT)
        ax.set_title(f"{frame['time_utc']} UTC", loc="left", fontsize=11, fontweight="bold", pad=6)
        for bird in frame["birds"]:
            track, (left, top, right, bottom) = bird["track"], bird["box"]
            colour = TRACK_COLOURS[(track - 1) % len(TRACK_COLOURS)]
            ax.add_patch(patches.Rectangle((left, top), right - left, bottom - top, fill=False,
                                           edgecolor=colour, linewidth=2.5))
            label = f"#{track} {bird['species']}" + ("  (new)" if bird.get("new") else "")
            # Tag beside the box, on whichever side has room, so neighbouring tags don't collide.
            on_right = left > width * 0.5 or right < width * 0.3
            x, align = (right + 4, "left") if on_right else (left - 4, "right")
            if left <= 2:
                x, align = right + 4, "left"
            ax.text(x, top + 2, label, ha=align, va="top", fontsize=8.5, color=INK,
                    bbox={"facecolor": colour, "edgecolor": "none", "pad": 2, "alpha": 0.95})
            entry = tracks.setdefault(track, {"species": bird["species"], "first": frame["time_utc"], "frames": 0})
            entry["last"], entry["frames"] = frame["time_utc"], entry["frames"] + 1

    ax = fig.add_axes((0.03, 0.03, 0.94, 0.20))
    ax.axis("off")
    ax.text(0, 1.0, "What the hub would record: one row per bird, not per photo", fontsize=11,
            fontweight="bold", va="top")
    columns = [("Track", 0.0), ("Species", 0.07), ("First seen", 0.25), ("Last seen", 0.36), ("Frames", 0.47)]
    for name, x in columns:
        ax.text(x, 0.74, name, fontsize=9.5, color=INK2, va="top")
    ax.plot([0, 0.53], [0.62, 0.62], color=FAINT, linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for row, (track, entry) in enumerate(sorted(tracks.items())):
        y = 0.52 - row * 0.19
        colour = TRACK_COLOURS[(track - 1) % len(TRACK_COLOURS)]
        ax.add_patch(patches.Rectangle((0.0, y - 0.11), 0.012, 0.12, color=colour))
        values = [f"#{track}", entry["species"], entry["first"], entry["last"], str(entry["frames"])]
        for (_, x), value in zip(columns, values):
            ax.text(x + (0.02 if x == 0 else 0), y, value, fontsize=10, va="top")
    ax.text(0.60, 0.74, "Tracks #1 and #2 keep their IDs across frames, so two sparrows count as\n"
            "two birds, not four sightings. #3 is a new arrival and gets its own label.\n"
            "Per-bird rows like these are what turn photos into survey data.",
            fontsize=9.5, color=INK2, va="top")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
