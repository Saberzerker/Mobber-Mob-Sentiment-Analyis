import torch
import torch.nn as nn


class StudentONNXWrapper(nn.Module):
    """Wraps a student model for clean ONNX export.

    Strips the multi-output forward (logits, features, attention) down to
    single-output (logits only) so ONNX runtime gets a clean 1-in → 1-out graph.
    """

    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, x):
        out = self.student(x, return_features=False)
        if isinstance(out, tuple):
            return out[0]
        return out


def export_student_onnx(student, path, device="cpu"):
    wrapped = StudentONNXWrapper(student).to(device)
    wrapped.eval()
    dummy = torch.randn(1, 3, 224, 224).to(device)
    torch.onnx.export(
        wrapped,
        dummy,
        path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=14,
    )


def export_vae_onnx(vae, path, device="cpu"):
    vae.eval()
    dummy = torch.randn(1, 6).to(device)
    torch.onnx.export(
        vae,
        dummy,
        path,
        input_names=["input"],
        output_names=["recon", "mu", "logvar", "z"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=14,
    )


def export_lstm_onnx(lstm, path, device="cpu", window=10):
    lstm.eval()
    dummy = torch.randn(1, window, 8).to(device)
    torch.onnx.export(
        lstm,
        dummy,
        path,
        input_names=["input"],
        output_names=["predicted_z"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=14,
    )
