"""Training losses, chosen in the method config (`loss`).

A loss is a PyTorch loss module: `loss(prediction, target) -> scalar tensor`, both
`(B, L)`, so torch's own losses (e.g. `torch.nn.MSELoss`) work as they are. The method
decides what the target is; the loss only compares two signals.
"""

import torch
from torch import nn


class NegativePearson(nn.Module):
    """Mean over the batch of 1 - Pearson r between prediction and target (PhysNet).

    Same formula as the original PhysNet Neg_Pearson, vectorized over the batch.
    Z-scoring prediction and target over the whole batch first would not change the
    loss: one affine map for all samples leaves each sample's Pearson r unchanged.
    """

    version = 1

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Computes the loss.

        Args:
            prediction: Predicted signals, shape (B, T).
            target: Target signals, shape (B, T).

        Returns:
            The loss, a scalar tensor in [0, 2].
        """
        n = prediction.shape[1]
        sum_x, sum_y = prediction.sum(dim=1), target.sum(dim=1)
        sum_xy = (prediction * target).sum(dim=1)
        sum_x2, sum_y2 = (prediction**2).sum(dim=1), (target**2).sum(dim=1)
        pearson = (n * sum_xy - sum_x * sum_y) / torch.sqrt(
            (n * sum_x2 - sum_x**2) * (n * sum_y2 - sum_y**2)
        )
        return (1 - pearson).mean()
