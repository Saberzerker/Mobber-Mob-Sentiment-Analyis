"""Each sample.json in web/public must be what the pipeline gives for the sample .webm beside it."""
import json
from pathlib import Path

import pytest

from app.inference import get_pipeline
from src.emotion_classifier import EMOTION_LABELS, aggregate_group_emotions

PUBLIC = Path("web/public")
SAMPLES = ["sample", "sample2"]
MODELS = [Path("models") / n for n in ("student.onnx", "vae.onnx", "trajectory.onnx", "yunet.onnx")]


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < 1e-3
    return a == b


@pytest.mark.skipif(not all(m.exists() for m in MODELS), reason="models are missing")
@pytest.mark.parametrize("name", SAMPLES)
def test_sample_json_matches_a_fresh_run(name):
    saved = json.loads((PUBLIC / f"{name}.json").read_text())
    fresh = json.loads(json.dumps(get_pipeline().process_video(str(PUBLIC / f"{name}.webm"), fps=5)))
    assert close(saved, fresh)


@pytest.mark.parametrize("name", SAMPLES)
def test_saved_group_mix_is_the_area_weighted_mean_of_the_saved_faces(name):
    """The page recomputes the mix from boxes and probs, so they must agree with emotion_probs."""
    saved = json.loads((PUBLIC / f"{name}.json").read_text())
    checked = 0
    for frame in saved["frames"]:
        if not frame["faces"]:
            continue
        group = aggregate_group_emotions(
            [f["probs"] for f in frame["faces"]], [f["box"][2] * f["box"][3] for f in frame["faces"]]
        )
        assert [frame["emotion_probs"][e] for e in EMOTION_LABELS] == pytest.approx(list(group), abs=2e-4)
        checked += 1
    assert checked > 0
