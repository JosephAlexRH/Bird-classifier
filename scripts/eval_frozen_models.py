#!/usr/bin/env python3
"""Score a set of deployed models on labelled captures, through the hub's own inference code.

Use it to get a before/after on the same images:

* step 1 (new camera angle): the Nov 19 models have never seen the Nov 26 session, so score
  the whole session with them::

      python scripts\\eval_frozen_models.py --session visit_20261126T150219Z_da6f5df2 --roles test pool buffer --tag nov19_on_nov26

* every retrain: score the frozen test set (Models\\Manifests\\frozen_holdout.csv) with the old
  and the new models and compare the two summary files::

      python scripts\\eval_frozen_models.py --tag nov19
      python scripts\\eval_frozen_models.py --tag v5 --isbird-model <run>\\isbird\\model_uint8.tflite ...

  Note: older models may have trained on some frozen-test images (the frozen set was drawn
  after they were trained), so their frozen-test scores are optimistic. The new-session score
  above has no such leak.

Every capture goes through ``server.bird_inference.BirdInferenceEngine`` with the static-ROI
crop the hub builds from the capture's motion ROI (``server.motion_crop``), so the numbers are
what the hub would have decided. Three questions are scored separately:

* isBird   on the static-ROI crop; a frame is "bird" if a labelled box is >= 60% inside the crop,
           "empty" if every box is <= 5% inside (the v4 notebook's rule); in between is skipped.
* locate   ROI localiser on the same crop: a labelled box counts as found if a detection at or
           above the contract's deployment threshold overlaps it with IoU >= 0.3.
* species  (a) on each hand box with the deployed crop rule - the species model alone;
           (b) the full chain - the hub's top species for frames it called bird.

Outputs go to Models\\runs\\eval_<tag>_<UTC time>\\: frames.csv, boxes.csv, summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from bird_inference import BirdInferenceEngine, decode_rgb, letterbox_array  # noqa: E402
from motion_crop import final_crop_bounds, normalized_roi_bounds  # noqa: E402

MODELS = ROOT / "Models"
NOV19_ISBIRD = MODELS / "runs" / "esp32_classifiers_v4_20261119T064312Z" / "isbird" / "model_uint8.tflite"
NOV19_SPECIES = MODELS / "runs" / "esp32_species_v4_1_cv_20261119T165807Z" / "model_uint8.tflite"
ROI_V3 = (MODELS / "Multi_Object_Detector" / "runs" / "esp32_roi_detector_v3_128_20261110T052149Z"
          / "selected_model" / "esp32_detector_int8.tflite")
POS_MIN_VISIBLE, NEG_MAX_VISIBLE, MATCH_IOU = 0.6, 0.05, 0.3


def portable_path(raw) -> Path:
    """Windows path <-> WSL /mnt/<drive> path, whichever this interpreter needs (as in the notebooks)."""
    raw = str(raw).strip()
    win = PureWindowsPath(raw)
    if win.drive and len(win.drive) == 2:
        if os.name == "nt":
            return Path(raw)
        return Path("/mnt") / win.drive.rstrip(":").lower() / Path(*win.parts[1:])
    m = re.match(r"^/mnt/([A-Za-z])/(.*)$", raw.replace("\\", "/"))
    if m and os.name == "nt":
        return Path(f"{m.group(1).upper()}:/{m.group(2)}")
    return Path(raw)


def visible_fraction(box, crop) -> float:
    l, t, r, b = box
    cl, ct, cr, cb = crop
    inter = max(0.0, min(r, cr) - max(l, cl)) * max(0.0, min(b, cb) - max(t, ct))
    area = max(1e-9, (r - l) * (b - t))
    return inter / area


def iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def static_crop(sidecar: dict, width: int, height: int):
    roi = (((sidecar.get("camera") or {}).get("requested") or {}).get("motion") or {}).get("roi")
    try:
        return final_crop_bounds(normalized_roi_bounds(roi, width, height), width, height), "static_roi"
    except (ValueError, TypeError):
        return (0, 0, width, height), "full_frame"


def wilson_low(k: int, n: int, z: float = 1.96) -> float | None:
    if n == 0:
        return None
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def summarise(frames: pd.DataFrame, boxes: pd.DataFrame) -> dict:
    out: dict = {"frames": int(len(frames))}
    f = frames[frames["isbird_label"].isin(["bird", "empty"])]
    pos, neg = f[f["isbird_label"].eq("bird")], f[f["isbird_label"].eq("empty")]
    tp, fp = int(pos["pred_bird"].sum()), int(neg["pred_bird"].sum())
    out["isbird"] = {"bird_frames": len(pos), "empty_frames": len(neg),
                     "recall": tp / len(pos) if len(pos) else None,
                     "false_positive_rate": fp / len(neg) if len(neg) else None,
                     "precision": tp / (tp + fp) if tp + fp else None,
                     "skipped_ambiguous": int(frames["isbird_label"].eq("ambiguous").sum())}
    b = boxes[boxes["in_crop"]]
    out["locate"] = {"boxes": int(len(b)), "recall": float(b["found"].mean()) if len(b) else None,
                     "false_boxes_on_empty_frames": int(neg["false_boxes"].sum()),
                     "empty_frames_with_a_false_box": float((neg["false_boxes"] > 0).mean()) if len(neg) else None}
    s = boxes[boxes["in_label_set"]]
    if len(s):
        recall = s.groupby("species")["species_correct"].mean()
        out["species_on_hand_boxes"] = {"boxes": int(len(s)), "top1": float(s["species_correct"].mean()),
                                        "macro_recall": float(recall.mean()),
                                        "per_species_recall": {k: round(float(v), 4) for k, v in recall.items()},
                                        "per_species_boxes": s["species"].value_counts().to_dict()}
    c = pos[pos["pred_bird"] & pos["chain_species"].ne("")]
    k = int(c["chain_correct"].sum())
    out["chain"] = {"bird_frames_called_bird": int(len(c)), "top1": k / len(c) if len(c) else None,
                    "top1_wilson95_low": wilson_low(k, len(c))}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=portable_path, default=portable_path(r"D:\Datasets\ESP32Cam_confirmed"))
    p.add_argument("--holdout", type=portable_path, default=MODELS / "Manifests" / "frozen_holdout.csv")
    p.add_argument("--roles", nargs="+", default=["test"], help="frozen_holdout roles to score (test/pool/buffer)")
    p.add_argument("--session", nargs="*", default=None, help="only these split_group sessions")
    p.add_argument("--isbird-model", type=portable_path, default=NOV19_ISBIRD)
    p.add_argument("--species-model", type=portable_path, default=NOV19_SPECIES)
    p.add_argument("--localizer-model", type=portable_path, default=ROI_V3)
    p.add_argument("--tag", default="eval")
    p.add_argument("--limit", type=int, default=None, help="score at most this many frames (smoke test)")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    ann = pd.read_csv(args.dataset_root / "bird_annotations.csv", encoding="utf-8-sig", low_memory=False)
    ann = ann[ann["review_state"].isin(["boxed", "no_bird"])]
    hold = pd.read_csv(args.holdout, dtype=str)
    keep = hold[hold["role"].isin(args.roles)]
    if args.session:
        keep = keep[keep["session"].isin(args.session)]
    if keep.empty:
        raise SystemExit("no frames match --roles/--session")
    if args.limit:
        keep = keep.iloc[: args.limit]
    ann = ann[ann["sample_id"].isin(set(keep["sample_id"]))]

    engine = BirdInferenceEngine(args.isbird_model, args.species_model, localizer_model=args.localizer_model,
                                 species_contract_file=args.species_model.with_name("species_contract.json"),
                                 num_threads=args.threads)
    crop_source = engine.contract.data["crop_source"]
    labels = set(engine.labels)
    deploy_thr = engine.localizer.deployment_threshold
    print(json.dumps(engine.describe(), indent=1, default=str)[:1500])

    out_dir = MODELS / "runs" / f"eval_{args.tag}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir.mkdir(parents=True)
    frame_rows, box_rows = [], []
    t0 = time.perf_counter()
    groups = list(ann.groupby("sample_id"))
    role_of = keep.set_index("sample_id")["role"]
    session_of = keep.set_index("sample_id")["session"]
    for i, (sid, g) in enumerate(groups, 1):
        first = g.iloc[0]
        image = args.dataset_root / Path(str(first["relative_path"]).replace("\\", "/")).name
        sidecar = json.loads(image.with_suffix(".json").read_text(encoding="utf-8"))
        rgb = decode_rgb(image)
        H, W = rgb.shape[:2]
        crop, crop_kind = static_crop(sidecar, W, H)
        gt = [(float(r.xmin), float(r.ymin), float(r.xmax), float(r.ymax), str(r.species_name))
              for r in g.itertuples() if r.review_state == "boxed" and pd.notna(r.xmin)]
        vis = [visible_fraction(b[:4], crop) for b in gt]
        label = ("bird" if any(v >= POS_MIN_VISIBLE for v in vis)
                 else "empty" if all(v <= NEG_MAX_VISIBLE for v in vis) else "ambiguous")

        crop_dict = dict(zip(("left", "top", "right", "bottom"), (int(v) for v in crop)))
        res = engine.infer(image, selected_crop=crop_dict, crop_source=crop_source)
        dets = [d for d in engine.localizer.localise(rgb, crop) if d["score"] >= deploy_thr]
        det_boxes = [(d["box"]["left"], d["box"]["top"], d["box"]["right"], d["box"]["bottom"]) for d in dets]
        matched = set()
        for (bx, v) in zip(gt, vis):
            best = max(((iou(bx[:4], d), j) for j, d in enumerate(det_boxes)), default=(0.0, -1))
            found = best[0] >= MATCH_IOU
            if found:
                matched.add(best[1])
            sc = engine.species_contract.crop(bx[:4], W, H)
            l, t, r, b = sc
            probs = engine.species.predict_pixels(letterbox_array(rgb[t:b, l:r], engine.species.image_size,
                                                                  padding_value=0))
            pred = engine.labels[int(np.argmax(probs))]
            box_rows.append({"sample_id": sid, "session": session_of[sid], "role": role_of[sid],
                             "species": bx[4], "in_crop": v >= POS_MIN_VISIBLE, "visible": round(v, 3),
                             "found": found, "best_iou": round(best[0], 3),
                             "in_label_set": bx[4] in labels, "species_pred": pred,
                             "species_prob": float(np.max(probs)), "species_correct": pred == bx[4]})
        chain = res.get("guess") or ""
        frame_rows.append({"sample_id": sid, "session": session_of[sid], "role": role_of[sid],
                           "camera_id": sidecar.get("camera_id", ""), "crop_kind": crop_kind,
                           "width": W, "height": H, "isbird_label": label, "gt_species": ";".join(sorted({b[4] for b in gt})),
                           "pred_bird": bool(res["is_bird"]), "bird_probability": res["bird_probability"],
                           "chain_species": chain if res["is_bird"] else "",
                           "chain_correct": bool(res["is_bird"]) and chain in {b[4] for b in gt},
                           "false_boxes": len(det_boxes) - len(matched)})
        if i % 200 == 0:
            print(f"{i}/{len(groups)} frames, {time.perf_counter() - t0:.0f}s", flush=True)

    frames, boxes = pd.DataFrame(frame_rows), pd.DataFrame(box_rows)
    frames.to_csv(out_dir / "frames.csv", index=False)
    boxes.to_csv(out_dir / "boxes.csv", index=False)
    summary = {"tag": args.tag, "created_utc": datetime.now(timezone.utc).isoformat(),
               "models": {"isbird": str(args.isbird_model), "species": str(args.species_model),
                          "localizer": str(args.localizer_model)},
               "holdout": str(args.holdout), "roles": args.roles, "sessions": args.session,
               "overall": summarise(frames, boxes),
               "by_session": {s: summarise(frames[frames["session"].eq(s)], boxes[boxes["session"].eq(s)])
                              for s in sorted(frames["session"].unique())}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    o = summary["overall"]
    print(json.dumps({k: o[k] for k in ("frames", "isbird", "locate", "chain")}, indent=1, default=str))
    if "species_on_hand_boxes" in o:
        sp = o["species_on_hand_boxes"]
        print(f"species on hand boxes: top1 {sp['top1']:.3f}, macro recall {sp['macro_recall']:.3f}")
        print(pd.DataFrame({"recall": sp["per_species_recall"], "boxes": sp["per_species_boxes"]}).to_string())
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
