import json
from pathlib import Path

import numpy as np

from scripts.check_small_faces import CONDITIONS, SIZES, pick_samples, score
from scripts.summarise_clips import summarise
from src.emotion_classifier import EMOTION_LABELS

RESULTS = Path("results")


def test_every_condition_keeps_a_48px_uint8_face():
    face = np.random.default_rng(0).integers(0, 256, (48, 48), dtype=np.uint8)
    for degrade in CONDITIONS.values():
        out = degrade(face)
        assert out.shape == (48, 48) and out.dtype == np.uint8


def test_score_counts_rows_as_true_columns_as_predicted():
    result = score(np.array([0, 0, 1, 2, 3, 4, 5]), np.array([0, 1, 1, 2, 3, 4, 5]))
    assert result["confusion_matrix"][0] == [1, 1, 0, 0, 0, 0]
    assert result["recall"]["angry"] == 0.5 and result["n"] == 7


def test_pick_samples_takes_first_correct_face_per_class():
    labels = np.array([0, 0, 1, 2, 3, 4, 5, 1])
    predicted = np.array([1, 0, 1, 2, 3, 4, 5, 1])
    assert pick_samples(labels, predicted) == [1, 2, 3, 4, 5, 6]


def test_clip_mix_sums_to_one_and_skips_empty_frames():
    group = np.array([[1, 0, 0, 0, 0, 0], [np.nan] * 6, [0, 0, 0, 0, 1, 0]], dtype=float)
    out = summarise(np.array([0.0, 1.0, 2.0]), group, np.array([3, 0, 5]))
    assert out["frames_with_faces"] == 2 and out["median_faces"] == 4
    assert abs(sum(out["mean_emotion_mix"]) - 1) < 1e-9


def unit(x):
    return isinstance(x, float) and 0 <= x <= 1


def test_small_faces_json_has_every_number_the_page_uses():
    r = json.loads((RESULTS / "small_faces.json").read_text())
    assert unit(r["majority_class_guess"]["accuracy"])
    assert abs(r["conditions"]["clean"]["accuracy"] - json.loads((RESULTS / "student_onnx.json").read_text())["val_accuracy"]) < 1e-9
    assert set(r["conditions"]) == set(CONDITIONS)
    for c in r["conditions"].values():
        assert unit(c["accuracy"]) and unit(c["macro_f1"])
        assert list(c["recall"]) == EMOTION_LABELS and all(unit(v) for v in c["recall"].values())
        assert np.array(c["confusion_matrix"]).shape == (6, 6) and np.array(c["confusion_matrix"]).sum() == c["n"]
    assert [s["true_emotion"] for s in r["sample"]] == EMOTION_LABELS
    for s in r["sample"]:
        for size in SIZES:
            p = s["by_size"][str(size)]
            assert p["predicted"] in EMOTION_LABELS and len(p["probabilities"]) == 6
            assert all(unit(v) for v in p["probabilities"]) and abs(sum(p["probabilities"]) - 1) < 1e-4
        assert s["by_size"]["48"]["predicted"] == s["true_emotion"]


def test_clips_json_has_every_number_the_page_uses():
    r = json.loads((RESULTS / "clips.json").read_text())
    assert r["rated_by_people"] is False and r["n_clips"] == len(r["clips"]) == 22
    assert sum(r["top_emotion_counts"].values()) == 22
    for c in r["clips"]:
        assert all(c[k] for k in ("id", "title", "event", "page_url", "author", "licence"))
        assert abs(sum(c["mean_emotion_mix"]) - 1) < 1e-6 and all(0 <= v <= 1 for v in c["mean_emotion_mix"])
        assert c["top_emotion"] == EMOTION_LABELS[int(np.argmax(c["mean_emotion_mix"]))]
        assert 0 < c["frames_with_faces"] <= c["frames_analysed"] and c["seconds_analysed"] > 0
