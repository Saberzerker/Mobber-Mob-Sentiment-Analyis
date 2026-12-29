"""Count faces per GAViD clip with YuNet (CPU).

Run from the repo root:
    .venv/Scripts/python scripts/count_gavid_faces.py
Options: --limit N (first N clips), --out-csv, --out-json, --workers.
"""

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2

MODEL = "models/yunet.onnx"
QUANTILES = (0.1, 0.5, 0.9)
THRESHOLDS = (5, 10, 20)
_det = None


def _init_worker():
    global _det
    cv2.setNumThreads(1)
    _det = cv2.FaceDetectorYN.create(MODEL, "", (320, 320), 0.6)


def _sample_frames(path):
    """Return (frames, error). Seeks first; decodes the whole clip if seeking fails."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return [], "cannot open"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if n > 0:
        for q in QUANTILES:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(n * q), n - 1))
            ok, im = cap.read()
            if ok:
                frames.append(im)
    cap.release()
    if len(frames) < len(QUANTILES):
        cap = cv2.VideoCapture(path)
        allf = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            allf.append(im)
        cap.release()
        if allf:
            frames = [allf[min(int(len(allf) * q), len(allf) - 1)] for q in QUANTILES]
    return frames, ("" if frames else "no frames decoded")


def count_clip(path):
    name = os.path.basename(path)
    row = {
        "clip": name,
        "video_id": os.path.splitext(name)[0],
        "source_video": os.path.splitext(name)[0].rsplit("_", 1)[0],
        "frames_read": 0,
        "face_counts": "",
        "median_faces": "",
        "max_faces": "",
        "median_face_px": "",
        "status": "failed",
        "error": "",
    }
    frames, err = _sample_frames(path)
    if not frames:
        row["error"] = err or "no frames decoded"
        return row
    counts, sizes = [], []
    for im in frames:
        h, w = im.shape[:2]
        _det.setInputSize((w, h))
        _, boxes = _det.detect(im)
        boxes = [] if boxes is None else boxes
        counts.append(len(boxes))
        sizes += [float(min(b[2], b[3])) for b in boxes]
    row.update(
        frames_read=len(frames),
        face_counts=";".join(map(str, counts)),
        median_faces=statistics.median(counts),
        max_faces=max(counts),
        median_face_px=round(statistics.median(sizes), 1) if sizes else "",
        status="ok",
    )
    return row


def _summarise(rows):
    ok = [r for r in rows if r["status"] == "ok"]

    def block(rs):
        out = {"clips_read": len(rs)}
        for t in THRESHOLDS:
            hit = [r for r in rs if r["median_faces"] >= t]
            out[f"clips_median_ge_{t}"] = len(hit)
            out[f"source_videos_median_ge_{t}"] = len({r["source_video"] for r in hit})
        px = [r["median_face_px"] for r in rs if r["median_face_px"] != ""]
        out["median_face_px_of_clips"] = statistics.median(px) if px else None
        return out

    emotions = sorted({r["group_emotion"] for r in ok})
    return {
        "clips_total": len(rows),
        "clips_read": len(ok),
        "clips_failed": len(rows) - len(ok),
        "failed_clips": [r["clip"] for r in rows if r["status"] != "ok"],
        "overall": block(ok),
        "by_group_emotion": {e: block([r for r in ok if r["group_emotion"] == e]) for e in emotions},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/gavid/clips")
    ap.add_argument("--csv", default="data/gavid/GAViD_train.csv")
    ap.add_argument("--out-csv", default="data/gavid/face_counts.csv")
    ap.add_argument("--out-json", default="results/gavid_faces.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        emo = {os.path.splitext(r["video_id"])[0]: r["group_emotion"] for r in csv.DictReader(f)}

    paths = sorted(glob.glob(os.path.join(args.clips, "*.mp4")))
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        sys.exit(f"no clips in {args.clips}")

    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, 4), initializer=_init_worker) as ex:
        for i, row in enumerate(ex.map(count_clip, paths, chunksize=8), 1):
            row["group_emotion"] = emo.get(row["video_id"], "")
            rows.append(row)
            if i % 500 == 0:
                print(f"{i}/{len(paths)}", flush=True)

    missing = [r["clip"] for r in rows if not r["group_emotion"]]
    assert len(rows) == len(paths)

    fields = ["clip", "video_id", "source_video", "group_emotion", "frames_read", "face_counts",
              "median_faces", "max_faces", "median_face_px", "status", "error"]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r[k] for k in fields} for r in rows)

    summary = _summarise(rows)
    summary["clips_without_group_emotion"] = missing
    summary["command"] = " ".join(sys.argv)
    summary["settings"] = {"model": MODEL, "score_threshold": 0.6, "frame_quantiles": QUANTILES,
                           "face_size": "min(box w, box h) in px, frame size as decoded"}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
