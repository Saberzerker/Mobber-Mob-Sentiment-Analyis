import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import MobberPipeline

_pipeline = None


def get_pipeline() -> MobberPipeline:
    global _pipeline
    if _pipeline is None:
        student_path = os.environ.get("STUDENT_MODEL_PATH", "models/student.onnx")
        vae_path = os.environ.get("VAE_MODEL_PATH", "models/vae.onnx")
        lstm_path = os.environ.get("LSTM_MODEL_PATH", "models/trajectory.onnx")
        detector_path = os.environ.get("DETECTOR_MODEL_PATH", "models/yunet.onnx")

        hf_repo = os.environ.get("HF_MODEL_REPO")
        if hf_repo:
            from huggingface_hub import hf_hub_download

            student_path = hf_hub_download(hf_repo, "student.onnx")
            vae_path = hf_hub_download(hf_repo, "vae.onnx")
            lstm_path = hf_hub_download(hf_repo, "trajectory.onnx")

        for path in (student_path, vae_path, lstm_path, detector_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Model file not found: {path}. See README.md.")
        _pipeline = MobberPipeline(student_path, vae_path, lstm_path, detector_path)
    return _pipeline
