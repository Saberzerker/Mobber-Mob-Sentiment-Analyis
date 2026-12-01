import torch.nn as nn


class TrajectoryLSTM(nn.Module):
    """2-layer LSTM for predicting next VAE latent state from a window of z vectors.

    For ONNX export compatibility, forward() returns a single tensor (not a tuple).
    Hidden states are managed internally — no external h0/c0 needed for inference.
    """

    def __init__(self, input_dim=8, hidden_dim=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, input_dim)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def create_sequences(z_data, window=10):
    sequences, targets = [], []
    for i in range(len(z_data) - window):
        sequences.append(z_data[i : i + window])
        targets.append(z_data[i + window])
    return sequences, targets
