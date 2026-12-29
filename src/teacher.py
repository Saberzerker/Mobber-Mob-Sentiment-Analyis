from torch import nn
from transformers import ViTConfig, ViTModel


class EmotionViT(nn.Module):
    """ViT-base emotion classifier with the 7 FER classes. Weights: model2.pth.

    The class order of the outputs is TEACHER_LABELS in src/fer2013.py.
    """

    def __init__(self, num_emotions=7):
        super().__init__()
        # The checkpoint holds every backbone weight, so no pretrained download is needed.
        self.vit = ViTModel(ViTConfig())
        self.classifier = nn.Linear(768, num_emotions)
        self.num_features = 768

    def forward(self, x):
        """Return (logits, CLS features)."""
        cls_token = self.vit(x).last_hidden_state[:, 0]
        return self.classifier(cls_token), cls_token
