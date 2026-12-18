from typing import Optional

import torch
import torch.nn.functional as F


def combined_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction.flatten(1)
    target = target.flatten(1)
    intersection = (prediction * target).sum(dim=1)
    dice_loss = 1.0 - (
        (2.0 * intersection + 1e-6)
        / (prediction.sum(dim=1) + target.sum(dim=1) + 1e-6)
    )
    bce_loss = F.binary_cross_entropy(prediction, target, reduction="none").mean(dim=1)
    return (0.5 * dice_loss + 0.5 * bce_loss).mean()


def choose_device(name: Optional[str]) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
