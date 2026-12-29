import json

import cv2
import numpy as np
import onnxruntime as ort
import pytest
import torch

from src import inference
from src.emotion_classifier import EMOTION_LABELS
from src.export import export_lstm_onnx, export_student_onnx, export_vae_onnx
from src.inference import MobberPipeline
from src.student import EmotionStudent
from src.trajectory import TrajectoryLSTM, create_sequences
from src.vae import GroupVAE

FPS = 10


class StubDetector:
    """Two fixed faces on bright frames, none on dark ones."""

    def __init__(self, path):
        pass

    def detect(self, frame):
        return [(8, 8, 32, 24), (40, 10, 20, 20)] if frame.mean() > 100 else []


def write_video(path, levels, size=(64, 48)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    for level in levels:
        out.write(np.full((size[1], size[0], 3), level, np.uint8))
    out.release()
    return path


def build_models(directory):
    torch.manual_seed(0)
    paths = {k: directory / f"{k}.onnx" for k in ("student", "vae", "lstm")}
    models = (EmotionStudent().eval(), GroupVAE().eval(), TrajectoryLSTM().eval())
    export_student_onnx(models[0], paths["student"])
    export_vae_onnx(models[1], paths["vae"])
    export_lstm_onnx(models[2], paths["lstm"])
    return models, paths


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    return build_models(tmp_path_factory.mktemp("models"))


@pytest.fixture
def pipe(exported, monkeypatch):
    monkeypatch.setattr(inference, "FaceDetector", StubDetector)
    p = exported[1]
    return MobberPipeline(p["student"], p["vae"], p["lstm"], "unused.onnx")


def fixed_group(pipe, monkeypatch, group_for_call):
    calls = []

    def fake(frame, boxes):
        g = np.asarray(group_for_call(len(calls)), dtype=float)
        calls.append(1)
        return g, np.tile(g, (len(boxes), 1))

    monkeypatch.setattr(pipe, "_analyse_faces", fake)


def test_sequences_never_cross_segments():
    a = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    b = 100 + np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
    x, y = create_sequences([a, b], window=3)
    assert x.shape == (2 + 3, 3, 4) and y.shape == (5, 4)
    assert all((w < 100).all() or (w >= 100).all() for w in x)
    assert all((t < 100).all() == (w < 100).all() for w, t in zip(x, y))


def test_sequences_empty_shapes():
    x, y = create_sequences([np.zeros((10, 4))], window=10)
    assert x.shape == (0, 10, 4) and y.shape == (0, 4)
    x, y = create_sequences([], window=10)
    assert x.shape == (0, 10, 4) and y.shape == (0, 4)


def test_no_face_frame_nulls_and_restarts_lstm_window(pipe, tmp_path):
    levels = [200] * 12 + [20] + [200] * 12
    result = pipe.process_video(write_video(tmp_path / "v.avi", levels), fps=FPS)
    frames = result["frames"]
    assert len(frames) == 25
    dark = frames[12]
    assert dark["n_faces"] == 0 and dark["faces"] == []
    assert all(v is None for k, v in dark.items() if k not in ("timestamp", "n_faces", "faces"))
    has_pred = [f["predicted_z"] is not None for f in frames]
    assert has_pred == [i in (9, 10, 11) or i >= 22 for i in range(25)]
    assert result["summary"]["frames_with_faces"] == 24
    assert result["summary"]["total_frames_analyzed"] == 25


def test_two_runs_identical_and_plain_json(pipe, tmp_path):
    video = write_video(tmp_path / "v.avi", [200] * 15 + [20] * 3)
    first = pipe.process_video(video, fps=FPS)
    assert first == pipe.process_video(video, fps=FPS)
    json.dumps(first, allow_nan=False)
    face_frame = first["frames"][0]
    assert list(face_frame["emotion_probs"]) == EMOTION_LABELS
    assert len(face_frame["latent_z"]) == 4
    assert all(0 <= v <= 1 for v in face_frame["faces"][0]["box"])
    for face in face_frame["faces"]:
        assert len(face["probs"]) == 6 and abs(sum(face["probs"]) - 1) < 1e-3
        assert all(v == round(v, 4) for v in face["probs"])
        assert EMOTION_LABELS[int(np.argmax(face["probs"]))] == face["emotion"]
    assert first["summary"]["sample_fps"] == pytest.approx(FPS)


def test_no_faces_anywhere_gives_null_summary(pipe, tmp_path):
    result = pipe.process_video(write_video(tmp_path / "v.avi", [20] * 5), fps=FPS)
    s = result["summary"]
    assert s["total_frames_analyzed"] == 5 and s["frames_with_faces"] == 0
    assert all(s[k] is None for k in ("peak_mob_score", "avg_mob_score", "trajectory_direction", "max_drift"))


def test_unreadable_video_raises(pipe, tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        pipe.process_video(bad)
    with pytest.raises(ValueError):
        pipe.process_video(tmp_path / "missing.avi")


def test_drift_zero_for_constant_input(pipe, tmp_path, monkeypatch):
    fixed_group(pipe, monkeypatch, lambda i: [0.5, 0.5, 0, 0, 0, 0])
    frames = pipe.process_video(write_video(tmp_path / "v.avi", [200] * 80), fps=FPS)["frames"]
    drifts = [f["drift"] for f in frames]
    assert drifts[:30] == [None] * 30  # opening window (3 s) not over yet
    assert all(d == pytest.approx(0, abs=1e-9) for d in drifts[30:])


def test_drift_one_for_complete_switch(pipe, tmp_path, monkeypatch):
    fixed_group(pipe, monkeypatch, lambda i: [1, 0, 0, 0, 0, 0] if i < 35 else [0, 0, 0, 1, 0, 0])
    result = pipe.process_video(write_video(tmp_path / "v.avi", [200] * 80), fps=FPS)
    assert result["summary"]["final_drift"] == pytest.approx(1.0)
    assert result["summary"]["max_drift"] <= 1.0


def test_sampling_by_timestamp_with_non_multiple_fps(pipe, tmp_path):
    result = pipe.process_video(write_video(tmp_path / "v.avi", [200] * 30), fps=4)  # source 10 fps
    assert result["summary"]["sample_fps"] == pytest.approx(4, rel=0.15)


def test_onnx_matches_pytorch(exported):
    (student, vae, lstm), p = exported
    rng = np.random.default_rng(0)

    def run(name, x):
        return ort.InferenceSession(str(p[name]), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]

    for n in (1, 3):  # dynamic batch axis
        x = rng.normal(size=(n, 3, 224, 224)).astype(np.float32)
        with torch.no_grad():
            expected = student(torch.from_numpy(x))[0].numpy()
        np.testing.assert_allclose(run("student", x), expected, atol=1e-3)

        v = rng.random((n, 6)).astype(np.float32)
        with torch.no_grad():
            expected = vae.encode(torch.from_numpy(v))[0].numpy()
        np.testing.assert_allclose(run("vae", v), expected, atol=1e-5)

        s = rng.normal(size=(n, 10, 4)).astype(np.float32)
        with torch.no_grad():
            expected = lstm(torch.from_numpy(s)).numpy()
        np.testing.assert_allclose(run("lstm", s), expected, atol=1e-5)


def test_timestamps_ignore_a_wrong_reported_fps(tmp_path, monkeypatch):
    """Some WebM files report 1000 fps; the container timestamps are still right."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(30):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    monkeypatch.setattr(inference, "_source_fps", lambda *_: 1000.0)
    monkeypatch.setattr(inference, "FaceDetector", lambda *_: type("NoFaces", (), {"detect": lambda self, frame: []})())
    pipe = object.__new__(inference.MobberPipeline)
    pipe.detector_path = ""
    times = [t for t, *_ in pipe.analyse_video(path, fps=5)]
    assert len(times) == 15
    assert times[-1] == pytest.approx(2.8, abs=0.01)
