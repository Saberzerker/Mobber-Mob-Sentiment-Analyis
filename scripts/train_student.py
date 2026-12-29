"""Train the MobileViT-XXS student on all of FER2013 train; choose the epoch on validation.

Run: python -m scripts.train_student
No distillation: python -m scripts.train_student --alpha 0 --beta 0 --name student_plain
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.distillation import DistillationLoss
from src.emotion_classifier import EMOTION_LABELS
from src.faces import preprocess
from src.fer2013 import drop_disgust, load_split, teacher_to_student
from src.student import EmotionStudent
from src.teacher import EmotionViT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def to_batch(images):
    return torch.from_numpy(np.stack([preprocess(image) for image in images])).to(DEVICE)


def autocast():
    return torch.autocast(DEVICE, enabled=DEVICE == "cuda")


@torch.no_grad()
def teacher_outputs(teacher, images, batch_size=64):
    """Row i of both results belongs to images[i]."""
    logits, features = [], []
    for start in range(0, len(images), batch_size):
        with autocast():
            batch_logits, batch_features = teacher(to_batch(images[start : start + batch_size]))
        logits.append(teacher_to_student(batch_logits).float().cpu())
        features.append(batch_features.half().cpu())
    return torch.cat(logits), torch.cat(features)


@torch.no_grad()
def evaluate(student, images, labels, batch_size=128):
    student.eval()
    predictions = []
    for start in range(0, len(images), batch_size):
        with autocast():
            predictions.append(student(to_batch(images[start : start + batch_size]))[0].argmax(1).cpu().numpy())
    predictions = np.concatenate(predictions)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "f1_per_class": dict(zip(EMOTION_LABELS, f1_score(labels, predictions, average=None).tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="student")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    images, labels = drop_disgust(*load_split("train"))
    val_images, val_labels = drop_disgust(*load_split("val"))
    # Augmentation is a horizontal flip. Each view gets its own teacher outputs, so they always match.
    views = np.stack([images, images[:, :, ::-1]])

    teacher = EmotionViT().to(DEVICE).eval()
    teacher.load_state_dict(torch.load("model2.pth", map_location=DEVICE, weights_only=True))
    val_logits, _ = teacher_outputs(teacher, val_images)
    teacher_predictions = val_logits.argmax(1).numpy()
    teacher_val = {
        "accuracy": accuracy_score(val_labels, teacher_predictions),
        "macro_f1": f1_score(val_labels, teacher_predictions, average="macro"),
    }
    print("teacher on validation:", teacher_val, flush=True)
    cached = [teacher_outputs(teacher, view) for view in views]
    teacher_logits = torch.stack([logits for logits, _ in cached])
    teacher_features = torch.stack([features for _, features in cached])
    del teacher, cached
    torch.cuda.empty_cache()

    student = EmotionStudent(pretrained=True).to(DEVICE)
    criterion = DistillationLoss(student.num_features, alpha=args.alpha, beta=args.beta, temperature=args.temperature)
    criterion.to(DEVICE)
    steps = args.epochs * (len(images) // args.batch_size)
    optimizer = torch.optim.AdamW([*student.parameters(), *criterion.parameters()], lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")

    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        student.train()
        order = rng.permutation(len(images))
        total = 0.0
        for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
            index = order[start : start + args.batch_size]
            view = rng.integers(0, 2, len(index))
            with autocast():
                logits, features = student(to_batch(views[view, index]))
            loss = criterion(
                logits.float(),
                features.float(),
                torch.from_numpy(labels[index]).to(DEVICE),
                teacher_logits[view, index].to(DEVICE),
                teacher_features[view, index].float().to(DEVICE),
            )
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        metrics = evaluate(student, val_images, val_labels)
        history.append({"epoch": epoch, "train_loss": total / (steps // args.epochs), **metrics})
        print(
            f"epoch {epoch}: loss {history[-1]['train_loss']:.3f} val acc {metrics['accuracy']:.4f} "
            f"macro F1 {metrics['macro_f1']:.4f} ({time.time() - started:.0f}s)",
            flush=True,
        )
        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = history[-1]
            torch.save(student.state_dict(), run_dir / "best.pt")

    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.name}.json").write_text(
        json.dumps({"config": vars(args), "teacher_val": teacher_val, "best_val": best, "history": history}, indent=2)
    )
    print("best epoch:", best)


if __name__ == "__main__":
    main()
