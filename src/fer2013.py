"""FER2013 with its official splits, read from icml_face_data.csv."""
import csv
import urllib.request
from pathlib import Path

import numpy as np

from src.emotion_classifier import EMOTION_LABELS

CSV_PATH = Path("data/icml_face_data.csv")
CSV_URL = "https://huggingface.co/datasets/DerrickUnleashed/FER-2013/resolve/main/icml_face_data.csv"
SPLITS = {"train": "Training", "val": "PublicTest", "test": "PrivateTest"}

FER_LABELS = ["angry", "disgust", "fearful", "happy", "sad", "surprised", "neutral"]
DISGUST = 1
FER7_TO_6 = {0: 0, 2: 1, 3: 2, 6: 3, 4: 4, 5: 5}

# Measured by scripts/check_teacher.py: outputs 0-5 follow EMOTION_LABELS. Output 6 was never
# predicted on validation, so "disgust" there is by elimination.
TEACHER_LABELS = ["angry", "fearful", "happy", "neutral", "sad", "surprised", "disgust"]


def load_split(split, csv_path=CSV_PATH):
    """Return (images uint8 [N, 48, 48], FER 7-class labels [N]) in file order."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading FER2013 to {csv_path} ...")
        partial = csv_path.with_suffix(".part")
        urllib.request.urlretrieve(CSV_URL, partial)
        partial.replace(csv_path)
    images, labels = [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            if row["Usage"] == SPLITS[split]:
                images.append(np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48))
                labels.append(int(row["emotion"]))
    return np.stack(images), np.array(labels)


def drop_disgust(images, labels7):
    """Return (images, labels) with disgust removed and labels in EMOTION_LABELS order."""
    keep = labels7 != DISGUST
    return images[keep], np.array([FER7_TO_6[label] for label in labels7[keep]])


def teacher_to_student(teacher_logits):
    """Teacher logits [N, 7] -> [N, 6] in EMOTION_LABELS order."""
    return teacher_logits[:, [TEACHER_LABELS.index(name) for name in EMOTION_LABELS]]
