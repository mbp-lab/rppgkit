"""Seeding of the random number generators that training uses."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seeds Python, numpy and torch.

    Call it before building the method (weight initialization); `SupervisedTrainer.fit`
    calls it again (shuffling). The same seed gives the same run, though not bit-exact
    on GPU.

    Args:
        seed: The seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
