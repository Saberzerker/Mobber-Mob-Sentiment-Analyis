import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationTrainer:
    """Knowledge distillation from ViT-base teacher to MobileViT student.

    Loss = L_cls + alpha * L_soft + beta * L_feat
    - L_cls: cross-entropy with hard labels
    - L_soft: KL divergence on temperature-scaled probabilities
    - L_feat: MSE between projected feature vectors (FitNets-style)

    Teacher outputs 7 classes (FER standard), student outputs 6.
    Teacher logits are sliced to [:6] before soft target computation.
    """

    def __init__(self, teacher, student, device="cuda", alpha=0.5, beta=0.3,
                 temperature=4.0, projection_dim=256):
        self.teacher = teacher
        self.student = student
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature

        teacher_dim = teacher.num_features
        student_feat_dim = getattr(student, "num_features", 320)
        self.proj_teacher = nn.Linear(teacher_dim, projection_dim).to(device)
        self.proj_student = nn.Linear(student_feat_dim, projection_dim).to(device)

        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

    def soft_target_loss(self, teacher_logits, student_logits):
        teacher_probs = F.softmax(teacher_logits[:, :6] / self.temperature, dim=1)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
            self.temperature ** 2
        )

    def feature_matching_loss(self, teacher_feats, student_feats):
        proj_t = self.proj_teacher(teacher_feats.detach())
        proj_s = self.proj_student(student_feats)
        return F.mse_loss(proj_s, proj_t)

    def total_loss(self, teacher_logits, student_logits, labels, teacher_feats, student_feats):
        loss_cls = F.cross_entropy(student_logits, labels)
        loss_soft = self.soft_target_loss(teacher_logits, student_logits)
        loss_feat = self.feature_matching_loss(teacher_feats, student_feats)
        return loss_cls + self.alpha * loss_soft + self.beta * loss_feat, {
            "cls": loss_cls.item(),
            "soft": loss_soft.item(),
            "feat": loss_feat.item(),
        }

    def train_epoch(self, dataloader, optimizer):
        self.student.train()
        self.proj_teacher.train()
        self.proj_student.train()
        total_loss = 0
        metrics = {"cls": 0, "soft": 0, "feat": 0}
        n_batches = 0

        for images, labels in dataloader:
            images, labels = images.to(self.device), labels.to(self.device)
            with torch.no_grad():
                t_logits, t_feats, _ = self.teacher(images, return_features=True)

            s_logits, s_feats, _ = self.student(images, return_features=True)
            loss, batch_metrics = self.total_loss(t_logits, s_logits, labels, t_feats, s_feats)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            for k in metrics:
                metrics[k] += batch_metrics[k]
            n_batches += 1

        avg = {k: v / max(n_batches, 1) for k, v in metrics.items()}
        return total_loss / max(n_batches, 1), avg

    @torch.no_grad()
    def validate(self, dataloader):
        self.student.eval()
        correct_t, correct_s, total = 0, 0, 0
        for images, labels in dataloader:
            images, labels = images.to(self.device), labels.to(self.device)
            t_logits, _, _ = self.teacher(images)
            s_logits, _, _ = self.student(images)
            correct_t += (t_logits[:, :6].argmax(1) == labels).sum().item()
            correct_s += (s_logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        if total == 0:
            return 0.0, 0.0
        return correct_t / total, correct_s / total
