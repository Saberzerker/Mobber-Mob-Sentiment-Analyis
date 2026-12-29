"""Find the teacher's output class order from a confusion matrix on FER2013 validation.

Run: python -m scripts.check_teacher
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.faces import preprocess
from src.fer2013 import FER_LABELS, load_split
from src.teacher import EmotionViT


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = EmotionViT().to(device).eval()
    teacher.load_state_dict(torch.load("model2.pth", map_location=device, weights_only=True))

    images, labels = load_split("val")
    predictions = []
    for start in range(0, len(images), 64):
        batch = torch.from_numpy(np.stack([preprocess(i) for i in images[start : start + 64]])).to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            predictions.append(teacher(batch)[0].argmax(1).cpu().numpy())
    predictions = np.concatenate(predictions)

    confusion = np.zeros((7, 7), dtype=int)
    np.add.at(confusion, (labels, predictions), 1)
    print("rows: true FER class, columns: teacher output index")
    for name, row in zip(FER_LABELS, confusion):
        print(f"{name:>10}", *(f"{n:5d}" for n in row))

    # One-to-one assignment on row-normalized counts, so common classes do not dominate.
    rates = confusion / confusion.sum(axis=1, keepdims=True)
    rows, columns = linear_sum_assignment(-rates)
    order = [FER_LABELS[rows[list(columns).index(i)]] for i in range(7)]
    accuracy = confusion[rows, columns].sum() / confusion.sum()
    print("best order of teacher outputs:", order)
    print("recall per class:", {FER_LABELS[r]: round(float(rates[r, c]), 3) for r, c in zip(rows, columns)})
    print(f"7-class validation accuracy with that order: {accuracy:.4f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/teacher_check.json").write_text(
        json.dumps({"confusion": confusion.tolist(), "order": order, "val_accuracy_7class": accuracy}, indent=2)
    )


if __name__ == "__main__":
    main()
