import torch.nn.functional as F
from torch import nn


class DistillationLoss(nn.Module):
    """Loss = cross-entropy + alpha * soft targets + beta * feature matching.

    Soft targets: KL divergence at the given temperature (Hinton et al., 2015).
    Feature matching: MSE between projected student features and normalized teacher
    features (FitNets style). The teacher side is not learned, so it cannot collapse.

    alpha = beta = 0 is plain supervised training.
    """

    def __init__(self, student_dim, teacher_dim=768, alpha=0.5, beta=0.3, temperature=4.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.projection = nn.Linear(student_dim, teacher_dim)

    def forward(self, student_logits, student_features, labels, teacher_logits, teacher_features):
        """teacher_logits must already be in student class order (see teacher_to_student)."""
        hard = F.cross_entropy(student_logits, labels)
        soft = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
            reduction="batchmean",
        ) * self.temperature**2
        target = F.layer_norm(teacher_features, teacher_features.shape[-1:])
        features = F.mse_loss(self.projection(student_features), target)
        return hard + self.alpha * soft + self.beta * features
