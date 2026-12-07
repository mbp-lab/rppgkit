"""Training-chunk augmentations, chosen in the method config (`augmentations`).

An augmentation takes one chunk's frames `(L, H, W, 3)` and label `(L,)` as numpy
arrays and returns new ones; it is applied to training chunks only, never to
validation or test. Inputs may be read-only memory maps, so augmentations never write
in place. Randomness comes from torch, which the DataLoader seeds per worker from the
Trainer's seed (numpy's global RNG would repeat across workers).
"""

import numpy as np
import torch


class HorizontalFlip:
    """Mirrors the frames left-right with probability `p`; the label is unchanged."""

    version = 1

    def __init__(self, p: float) -> None:
        self.p = p

    def __call__(
        self, frames: np.ndarray, label: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the (maybe) flipped frames and the label."""
        if torch.rand(()).item() < self.p:
            frames = np.ascontiguousarray(frames[:, :, ::-1])
        return frames, label
