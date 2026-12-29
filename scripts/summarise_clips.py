"""Summarise what the student says about each crowd clip.

Run: python -m scripts.summarise_clips
Reads data/videos.csv and data/sequences/*.npz, writes results/clips.json.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.emotion_classifier import EMOTION_LABELS

OUTPUT = Path("results/clips.json")


def short_author(text, limit=60):
    """Some Commons author fields carry a whole licence paragraph; keep the credit before it."""
    if len(text) <= limit:
        return text
    return re.split(r" (?:This|Please|I|If) ", text, maxsplit=1)[0].strip()


def summarise(timestamps, group, n_faces):
    """One clip's sequence -> seconds analysed, frames with faces, median faces, mean mix, top emotion."""
    has_face = ~np.isnan(group).any(axis=1)
    mix = group[has_face].mean(axis=0)
    return {
        "seconds_analysed": float(timestamps[-1]),
        "frames_analysed": len(timestamps),
        "frames_with_faces": int(has_face.sum()),
        "median_faces": float(np.median(n_faces[has_face])),
        "mean_emotion_mix": [float(x) for x in mix],
        "top_emotion": EMOTION_LABELS[int(mix.argmax())],
    }


def main():
    clips = []
    with open("data/videos.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq = np.load(Path("data/sequences") / f"{row['id']}.npz")
            clips.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "event": row["event"],
                    "page_url": row["page_url"],
                    "author": short_author(row["author"]),
                    "licence": row["license"],
                    **summarise(seq["timestamps"], seq["group"], seq["n_faces"]),
                }
            )
    tops = Counter(c["top_emotion"] for c in clips)
    result = {
        "model": "models/student.onnx",
        "labels": EMOTION_LABELS,
        "rated_by_people": False,
        "note": "Nobody has rated these clips. The emotions are the model's output, not the truth. Mix is the mean of per-frame area-weighted face probabilities over frames with faces.",
        "n_clips": len(clips),
        "top_emotion_counts": {name: tops.get(name, 0) for name in EMOTION_LABELS},
        "clips": clips,
    }
    OUTPUT.write_text(json.dumps(result, indent=2))
    print(result["top_emotion_counts"])


if __name__ == "__main__":
    main()
