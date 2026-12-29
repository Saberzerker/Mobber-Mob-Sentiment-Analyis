import torch
from torch import nn


class _Logits(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, x):
        return self.student(x)[0]  # EmotionStudent returns (logits, features)


class _Mu(nn.Module):
    """VAE encoder mean only: inference is deterministic, no sampling."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        return self.vae.encode(x)[0]


def _export(model, dummy, path, out_name):
    model.eval()
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=[out_name],
        dynamic_axes={"input": {0: "batch"}, out_name: {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def export_student_onnx(student, path):
    _export(_Logits(student), torch.randn(1, 3, 224, 224), path, "logits")


def export_vae_onnx(vae, path):
    _export(_Mu(vae), torch.randn(1, 6), path, "mu")


def export_lstm_onnx(lstm, path, window=10):
    _export(lstm, torch.randn(1, window, lstm.lstm.input_size), path, "predicted_z")
