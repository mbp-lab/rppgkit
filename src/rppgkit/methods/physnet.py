# SPDX-License-Identifier: GPL-3.0-only AND MIT
"""PhysNet: a 3D CNN from face video chunks to the pulse signal.

Yu et al., "Remote Photoplethysmograph Signal Measurement from Facial Videos Using
Spatio-Temporal Networks", BMVC 2019.

The network is `rppgkit.models.physnet.PhysNetModel`; the loss is the paper's negative
Pearson (losses.NegativePearson). The architecture is fixed; input, target, loss,
augmentations, optimizer, scheduler, batch size and number of epochs come from
configs/method/physnet.yaml, so they can be changed for experiments. The default input
and target are per-video Standardized, so the output is PPG-shaped and needs no
integration before evaluation.
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import nn

from rppgkit.cached_videos import CachedVideo
from rppgkit.models.physnet import PhysNetModel
from rppgkit.preprocessing.step import PreprocessingStep
from rppgkit.trainers.supervised import SCHEDULER_INTERVALS, SupervisedMethod


class PhysNet(SupervisedMethod):
    """PhysNet with a configurable input, target, loss, augmentations and optimizer.

    Args:
        input: Preprocessing step whose `frames` the network sees, e.g. `Standardize`.
        target: Preprocessing step whose `label` the network learns; its `to_pulse`
            turns predictions into a pulse. Usually the same step as `input`.
        loss: Loss module, `loss(prediction, target) -> scalar`, e.g.
            `losses.NegativePearson` or `torch.nn.MSELoss`; the target is the
            target step's label.
        augmentations: Applied in order to training chunks only; empty for none.
        optimizer: Optimizer partial, called with the parameters.
        scheduler: Learning-rate scheduler partial, or None; see `build_optimizer`.
        scheduler_interval: "step" or "epoch".
        scheduler_length_argument: Scheduler keyword that gets the run length (e.g.
            `total_steps` for OneCycleLR), or None.
        batch_size: Chunks per optimizer step.
        max_epochs: Passes over all training chunks.
        chunk_length: Frames per training and prediction chunk; divisible by 4.
        chunk_stride: Frames between the starts of two training chunks.
        predict_batch_size: Chunks per forward pass in `predict`; only changes memory.

    Raises:
        ValueError: If `chunk_length` is not divisible by 4, or `scheduler_interval`
            is not "step" or "epoch".
    """

    version = 1

    def __init__(
        self,
        input: PreprocessingStep,
        target: PreprocessingStep,
        loss: nn.Module,
        augmentations: Sequence[Callable],
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., torch.optim.lr_scheduler.LRScheduler] | None,
        scheduler_interval: str,
        scheduler_length_argument: str | None,
        batch_size: int,
        max_epochs: int,
        chunk_length: int,
        chunk_stride: int,
        predict_batch_size: int,
    ) -> None:
        super().__init__()
        if chunk_length % 4:
            raise ValueError(f"chunk_length must be divisible by 4, got {chunk_length}")
        if scheduler_interval not in SCHEDULER_INTERVALS:
            raise ValueError(f"scheduler_interval must be one of {SCHEDULER_INTERVALS}")
        self.input = input
        self.target = target
        self.needs = (input.frames, target.label)
        self.loss = loss
        self.augmentations = list(augmentations)  # Hydra passes a ListConfig
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_interval = scheduler_interval
        self.scheduler_length_argument = scheduler_length_argument
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.chunk_length = chunk_length
        self.chunk_stride = chunk_stride
        self.predict_batch_size = predict_batch_size
        self.model = PhysNetModel(frames=chunk_length)

    def transform(
        self, chunk: dict[str, np.ndarray], train: bool
    ) -> dict[str, torch.Tensor]:
        """Augments a training chunk, then converts it to the model's layout.

        Args:
            chunk: The input step's frames (L, H, W, 3), the target step's label (L,).
            train: Applies `augmentations` if True.

        Returns:
            `{"frames": float32 (3, L, H, W), "target": float32 (L,)}`.
        """
        frames = chunk[self.input.frames]
        label = chunk[self.target.label]
        if train:
            for augmentation in self.augmentations:
                frames, label = augmentation(frames, label)
        frames = torch.from_numpy(np.array(frames, np.float32))
        target = torch.from_numpy(np.array(label, np.float32))
        return {"frames": frames.permute(3, 0, 1, 2), "target": target}

    def compute_losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Returns the loss of one batch of chunks.

        Args:
            batch: Batched `transform` outputs: frames (B, 3, L, H, W), target (B, L).

        Returns:
            `{"loss": loss(prediction, target)}`.
        """
        return {"loss": self.loss(self.model(batch["frames"]), batch["target"])}

    def build_optimizer(
        self, steps_per_epoch: int
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, str]:
        """Creates the configured optimizer and scheduler.

        The scheduler is called as `scheduler(optimizer, **{scheduler_length_argument:
        length})`, where length is the run's number of scheduler steps: optimizer
        steps (max_epochs × steps_per_epoch) for interval "step", epochs for "epoch"
        (e.g. `total_steps` for OneCycleLR, `T_max` for CosineAnnealingLR).
        `scheduler_length_argument: null` passes nothing.

        Args:
            steps_per_epoch: Training batches per epoch.

        Returns:
            The optimizer, the scheduler or None, and `scheduler_interval`.
        """
        optimizer = self.optimizer(self.parameters())
        if self.scheduler is None:
            return optimizer, None, self.scheduler_interval
        length = (
            self.max_epochs * steps_per_epoch
            if self.scheduler_interval == "step"
            else self.max_epochs
        )
        length_kwargs = (
            {self.scheduler_length_argument: length}
            if self.scheduler_length_argument
            else {}
        )
        return (
            optimizer,
            self.scheduler(optimizer, **length_kwargs),
            self.scheduler_interval,
        )

    def predict(self, video: CachedVideo) -> dict[str, np.ndarray]:
        """Predicts the rPPG signal of one whole video, chunk by chunk.

        Runs the model on consecutive non-overlapping chunks; the last
        T mod chunk_length frames are dropped.

        Args:
            video: One recording with the input step's frames, without labels.

        Returns:
            `{"rppg": float64 (T',)}` with T' = chunk_length × (T // chunk_length),
            converted to a pulse by the target step (e.g. integrated).

        Raises:
            ValueError: If the video is shorter than one chunk.
        """
        frames = video.arrays[self.input.frames]  # (T, H, W, 3); no labels
        n_chunks = len(frames) // self.chunk_length
        if n_chunks == 0:
            raise ValueError(
                f"{video.key}: {len(frames)} frames, shorter than one chunk "
                f"({self.chunk_length})"
            )
        device = next(self.parameters()).device
        self.eval()
        outputs = []
        with torch.no_grad():
            for first_chunk in range(0, n_chunks, self.predict_batch_size):
                chunks = [
                    frames[
                        chunk_index * self.chunk_length : (chunk_index + 1)
                        * self.chunk_length
                    ]
                    for chunk_index in range(
                        first_chunk,
                        min(first_chunk + self.predict_batch_size, n_chunks),
                    )
                ]
                batch = torch.from_numpy(np.stack(chunks).astype(np.float32))
                batch = batch.permute(0, 4, 1, 2, 3).to(device)  # (B, 3, L, H, W)
                outputs.append(self.model(batch).reshape(-1).cpu().numpy())
        prediction = np.concatenate(outputs).astype(np.float64)
        return {"rppg": self.target.to_pulse(prediction)}
