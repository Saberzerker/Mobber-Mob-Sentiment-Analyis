"""Export the trained student to models/student.onnx, then check it on FER2013 validation.

Run: python -m scripts.export_student
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.export import export_student_onnx
from src.faces import preprocess
from src.fer2013 import drop_disgust, load_split
from src.student import EmotionStudent

OUTPUT = Path("models/student.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("runs/student/best.pt"))
    args = parser.parse_args()

    student = EmotionStudent().eval()
    student.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    export_student_onnx(student, OUTPUT)

    session = ort.InferenceSession(str(OUTPUT), providers=["CPUExecutionProvider"])
    images, labels = drop_disgust(*load_split("val"))
    logits = []
    for start in range(0, len(images), 32):
        batch = np.stack([preprocess(image) for image in images[start : start + 32]])
        logits.append(session.run(None, {"input": batch})[0])
    logits = np.concatenate(logits)
    with torch.no_grad():
        reference = student(torch.from_numpy(np.stack([preprocess(image) for image in images[:32]])))[0].numpy()

    face = preprocess(images[0])[None]
    for _ in range(20):
        session.run(None, {"input": face})
    started = time.perf_counter()
    for _ in range(200):
        session.run(None, {"input": face})
    result = {
        "weights": str(args.weights),
        "parameters": sum(p.numel() for p in student.parameters()),
        "size_mb": OUTPUT.stat().st_size / 1e6,
        "max_logit_difference_from_pytorch": float(np.abs(logits[:32] - reference).max()),
        "val_accuracy": accuracy_score(labels, logits.argmax(1)),
        "val_macro_f1": f1_score(labels, logits.argmax(1), average="macro"),
        "cpu_ms_per_face": (time.perf_counter() - started) / 200 * 1000,
    }
    Path("results/student_onnx.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
