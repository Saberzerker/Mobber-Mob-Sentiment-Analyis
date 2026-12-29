"""Contact sheets (middle frame, clip name on each tile) for random GAViD clips.

Run from the repo root:
    .venv/Scripts/python scripts/make_gavid_sheets.py
Writes data/gavid/sample_sheets/under10_NN.jpg (40 clips, median < 10)
and data/gavid/sample_sheets/ge10_NN.jpg (20 clips, median >= 10), seed 0.
"""

import csv
import os
import random

import cv2
import numpy as np

CLIPS = "data/gavid/clips"
CSV = "data/gavid/face_counts.csv"
OUT = "data/gavid/sample_sheets"
COLS, ROWS = 2, 3
TILE = (480, 270)


def _middle_frame(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, im = cap.read()
    cap.release()
    if not ok:
        return np.zeros((TILE[1], TILE[0], 3), np.uint8)
    return cv2.resize(im, TILE)


def _sheets(names, prefix):
    per = COLS * ROWS
    for s in range(0, len(names), per):
        tiles = []
        for name in names[s:s + per]:
            t = _middle_frame(os.path.join(CLIPS, name)).copy()
            for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(t, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thick)
            tiles.append(t)
        while len(tiles) < per:
            tiles.append(np.zeros((TILE[1], TILE[0], 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
        cv2.imwrite(os.path.join(OUT, f"{prefix}_{s // per + 1:02d}.jpg"), grid)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    under = sorted(r["clip"] for r in rows if float(r["median_faces"]) < 10)
    ge10 = sorted(r["clip"] for r in rows if float(r["median_faces"]) >= 10)
    rng = random.Random(0)
    pick_under = sorted(rng.sample(under, 40))
    pick_ge10 = sorted(rng.sample(ge10, 20))
    _sheets(pick_under, "under10")
    _sheets(pick_ge10, "ge10")
    print("under10:", ",".join(pick_under))
    print("ge10:", ",".join(pick_ge10))


if __name__ == "__main__":
    main()
