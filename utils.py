# scripts/utils.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)
        dice = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        loss = 1 - dice
        return loss.mean()

class CombinedLossLearnable(nn.Module):
    """
    Dice + CrossEntropy loss with *learnable* positive weights (λ₁, λ₂).
    """
    def __init__(self, init_dice_weight=1.0, init_ce_weight=1.0):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()
        # Use log-parametrization for stability and positivity
        self.log_lambda1 = nn.Parameter(torch.log(torch.tensor([init_dice_weight], dtype=torch.float32)))
        self.log_lambda2 = nn.Parameter(torch.log(torch.tensor([init_ce_weight], dtype=torch.float32)))

    def forward(self, logits, targets):
        d = self.dice_loss(logits, targets)
        ce = self.ce_loss(logits, targets)
        lambda1 = torch.exp(self.log_lambda1)
        lambda2 = torch.exp(self.log_lambda2)
        return lambda1 * d + lambda2 * ce

    def get_weights(self):
        return float(torch.exp(self.log_lambda1).item()), float(torch.exp(self.log_lambda2).item())
