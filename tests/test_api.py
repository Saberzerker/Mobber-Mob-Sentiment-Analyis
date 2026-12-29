import logging
import tempfile

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import app.inference as app_inference
from app.main import app
from src import inference
from src.export import export_lstm_onnx, export_student_onnx, export_vae_onnx
from src.student import EmotionStudent
from src.trajectory import TrajectoryLSTM
from src.vae import GroupVAE


class StubDetector:
    def __init__(self, path):
        pass

    def detect(self, frame):
        return [(8, 8, 32, 24)] if frame.mean() > 100 else []


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("api_models")
    torch.manual_seed(0)
    export_student_onnx(EmotionStudent().eval(), d / "student.onnx")
    export_vae_onnx(GroupVAE().eval(), d / "vae.onnx")
    export_lstm_onnx(TrajectoryLSTM().eval(), d / "trajectory.onnx")
    (d / "yunet.onnx").write_bytes(b"stub")  # StubDetector never reads it
    return d


@pytest.fixture
def client(model_dir, tmp_path, monkeypatch):
    for var, name in (("STUDENT", "student"), ("VAE", "vae"), ("LSTM", "trajectory"), ("DETECTOR", "yunet")):
        monkeypatch.setenv(f"{var}_MODEL_PATH", str(model_dir / f"{name}.onnx"))
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    monkeypatch.setattr(inference, "FaceDetector", StubDetector)
    monkeypatch.setattr(app_inference, "_pipeline", None)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    c = TestClient(app)
    c.tmp = tmp
    return c


def video_bytes(tmp_path):
    path = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(12):
        out.write(np.full((48, 64, 3), 200, np.uint8))
    out.release()
    return path.read_bytes()


def post(client, name, data):
    return client.post("/analyze", files={"file": (name, data, "application/octet-stream")})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_happy_path_and_temp_removed(client, tmp_path):
    r = post(client, "clip.avi", video_bytes(tmp_path))
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["total_frames_analyzed"] == 6  # 12 frames at 10 fps, sampled at 5
    assert body["frames"][0]["n_faces"] == 1
    assert list(client.tmp.iterdir()) == []


def test_bad_extension(client):
    assert post(client, "notes.txt", b"x").status_code == 400
    assert list(client.tmp.iterdir()) == []


def test_corrupt_video(client):
    r = post(client, "clip.mp4", b"definitely not a video")
    assert r.status_code == 400
    assert list(client.tmp.iterdir()) == []


def test_oversize_upload(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    r = post(client, "clip.mp4", b"\0" * (2 * 1024 * 1024))
    assert r.status_code == 413
    assert list(client.tmp.iterdir()) == []


def test_unexpected_error_is_generic(client, tmp_path, monkeypatch, caplog):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(inference.MobberPipeline, "process_video", boom)
    with caplog.at_level(logging.ERROR, logger="mobber"):
        r = post(client, "clip.avi", video_bytes(tmp_path))
    assert r.status_code == 500 and "secret" not in r.text
    assert "secret internal detail" in caplog.text
    assert list(client.tmp.iterdir()) == []


def test_missing_model_fails_at_startup(client, monkeypatch, tmp_path):
    monkeypatch.setenv("DETECTOR_MODEL_PATH", str(tmp_path / "nope.onnx"))
    with pytest.raises(FileNotFoundError, match=r"nope\.onnx.*README"), TestClient(app):
        pass
