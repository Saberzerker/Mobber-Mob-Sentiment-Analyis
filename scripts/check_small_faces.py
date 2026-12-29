"""Check the shipped student (models/student.onnx) on FER2013 validation faces made smaller, blurred or dark.

Run: python -m scripts.check_small_faces
Writes results/small_faces.json. Only the validation split is read, never test.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.metrics import confusion_matrix, f1_score

from src.emotion_classifier import EMOTION_LABELS
from src.faces import preprocess
from src.fer2013 import drop_disgust, load_split

MODEL = Path("models/student.onnx")
OUTPUT = Path("results/small_faces.json")
SIZES = (48, 32, 24, 16, 12)  # 48 is the clean face
HAPPY = EMOTION_LABELS.index("happy")


def shrink(size):
    """Down to size x size with INTER_AREA, back up to 48 x 48 with the default."""
    if size == 48:
        return lambda face: face
    return lambda face: cv2.resize(cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA), (48, 48))


def motion_blur(face):
    return cv2.filter2D(face, -1, np.ones((1, 9), np.float32) / 9)


def dark(face):
    return (face * 0.3).astype(np.uint8)


CONDITIONS = {
    "clean": shrink(48),
    "32 px": shrink(32),
    "24 px": shrink(24),
    "16 px": shrink(16),
    "12 px": shrink(12),
    "motion blur": motion_blur,
    "dark x0.3": dark,
}
SAMPLE_CONDITIONS = {size: ("clean" if size == 48 else f"{size} px") for size in SIZES}


def softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def score(labels, predicted):
    """Accuracy, macro F1, per-emotion recall and the count matrix (rows true, columns predicted)."""
    matrix = confusion_matrix(labels, predicted, labels=range(len(EMOTION_LABELS)))
    recall = matrix.diagonal() / matrix.sum(1)
    return {
        "n": len(labels),
        "accuracy": float((labels == predicted).mean()),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "recall": {name: float(r) for name, r in zip(EMOTION_LABELS, recall)},
        "confusion_matrix": matrix.tolist(),
    }


def pick_samples(labels, predicted):
    """First validation index per emotion that the clean model gets right."""
    return [int(np.flatnonzero((labels == c) & (predicted == c))[0]) for c in range(len(EMOTION_LABELS))]


def run(session, images):
    """uint8 faces [N, 48, 48] -> softmax probabilities [N, 6], batches of 32."""
    out = []
    for start in range(0, len(images), 32):
        batch = np.stack([preprocess(face) for face in images[start : start + 32]])
        out.append(session.run(None, {"input": batch})[0])
    return softmax(np.concatenate(out))


def main():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    images, labels = drop_disgust(*load_split("val"))

    probs = {}
    conditions = {}
    for name, degrade in CONDITIONS.items():
        probs[name] = run(session, np.stack([degrade(face) for face in images]))
        conditions[name] = score(labels, probs[name].argmax(1))
        print(name, conditions[name]["accuracy"], flush=True)

    indices = pick_samples(labels, probs["clean"].argmax(1))
    sample = [
        {
            "dataset_index": i,
            "true_emotion": EMOTION_LABELS[labels[i]],
            "by_size": {
                str(size): {
                    "predicted": EMOTION_LABELS[probs[name][i].argmax()],
                    "probabilities": [float(p) for p in probs[name][i]],
                }
                for size, name in SAMPLE_CONDITIONS.items()
            },
        }
        for i in indices
    ]
    result = {
        "model": "models/student.onnx",
        "split": "FER2013 validation, disgust dropped",
        "labels": EMOTION_LABELS,
        "note": "Faces shrunk with INTER_AREA and enlarged back to 48 px; motion blur is a 1x9 mean filter; dark is brightness x0.3.",
        "majority_class_guess": {"always": "happy", "accuracy": float((labels == HAPPY).mean())},
        "conditions": conditions,
        "sample": sample,
    }
    OUTPUT.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
