import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import MobberPipeline

_pipeline = None


def get_pipeline() -> MobberPipeline:
    global _pipeline
    if _pipeline is None:
        student_path = os.environ.get("STUDENT_MODEL_PATH", "models/student.onnx")
        vae_path = os.environ.get("VAE_MODEL_PATH", "models/vae.onnx")
        lstm_path = os.environ.get("LSTM_MODEL_PATH", "models/trajectory.onnx")

        hf_repo = os.environ.get("HF_MODEL_REPO")
        if hf_repo:
            from huggingface_hub import hf_hub_download

            student_path = hf_hub_download(hf_repo, "student.onnx")
            vae_path = hf_hub_download(hf_repo, "vae.onnx")
            lstm_path = hf_hub_download(hf_repo, "trajectory.onnx")

        _pipeline = MobberPipeline(student_path, vae_path, lstm_path)
    return _pipeline
