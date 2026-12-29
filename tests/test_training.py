import numpy as np
import torch

from scripts import train_student
from src.emotion_classifier import EMOTION_LABELS
from src.fer2013 import (
    FER7_TO_6,
    FER_LABELS,
    drop_disgust,
    load_split,
    teacher_to_student,
)


def test_label_map_matches_by_name():
    assert {FER_LABELS[old]: EMOTION_LABELS[new] for old, new in FER7_TO_6.items()} == {
        name: name for name in EMOTION_LABELS
    }


def test_splits_and_disgust(tmp_path):
    path = tmp_path / "fer.csv"
    rows = [(0, "Training", 10), (1, "Training", 20), (6, "Training", 30), (3, "PublicTest", 40), (4, "PrivateTest", 50)]
    lines = [f"{label},{usage},{' '.join([str(value)] * 2304)}" for label, usage, value in rows]
    path.write_text("emotion, Usage, pixels\n" + "\n".join(lines) + "\n")
    images, labels = drop_disgust(*load_split("train", path))
    assert images[:, 0, 0].tolist() == [10, 30]
    assert [EMOTION_LABELS[label] for label in labels] == ["angry", "neutral"]
    assert load_split("val", path)[0][0, 0, 0] == 40
    assert load_split("test", path)[0][0, 0, 0] == 50


def test_cached_teacher_rows_match_their_image(monkeypatch):
    """Row i must equal the teacher run on image i alone, whatever the batch size."""
    monkeypatch.setattr(train_student, "DEVICE", "cpu")

    def teacher(batch):
        mean = batch.mean(dim=(1, 2, 3))
        return mean[:, None] * torch.arange(1, 8), mean[:, None]

    images = np.random.default_rng(0).integers(0, 256, (7, 48, 48), dtype=np.uint8)
    logits, features = train_student.teacher_outputs(teacher, images, batch_size=3)
    for i in np.random.default_rng(1).permutation(7):
        expected, expected_features = teacher(train_student.to_batch(images[i : i + 1]))
        torch.testing.assert_close(logits[i], teacher_to_student(expected)[0])
        torch.testing.assert_close(features[i], expected_features[0].half())
