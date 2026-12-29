import numpy as np
from torch import nn


class TrajectoryLSTM(nn.Module):
    """2-layer LSTM for predicting next VAE latent state from a window of z vectors.

    For ONNX export compatibility, forward() returns a single tensor (not a tuple).
    Hidden states are managed internally — no external h0/c0 needed for inference.
    """

    def __init__(self, input_dim=4, hidden_dim=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, input_dim)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def create_sequences(segments, window=10, dim=4):
    """Sliding windows over a list of (T, dim) arrays; a window never crosses two segments.

    Returns (N, window, dim) inputs and (N, dim) next-step targets.
    """
    xs, ys = [], []
    for seg in segments:
        seg = np.asarray(seg, dtype=np.float32)
        for i in range(len(seg) - window):
            xs.append(seg[i : i + window])
            ys.append(seg[i + window])
    if not xs:
        return np.empty((0, window, dim), np.float32), np.empty((0, dim), np.float32)
    return np.stack(xs), np.stack(ys)
