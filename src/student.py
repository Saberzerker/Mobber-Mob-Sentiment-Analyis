import timm
from torch import nn

from src.emotion_classifier import EMOTION_LABELS


class EmotionStudent(nn.Module):
    """MobileViT-XXS (timm) with one output per entry of EMOTION_LABELS."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=len(EMOTION_LABELS))
        self.num_features = self.backbone.num_features

    def forward(self, x):
        """Return (logits, pooled features)."""
        features = self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)
        return self.backbone.get_classifier()(features), features
