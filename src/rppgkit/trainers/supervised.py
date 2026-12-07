"""Training of methods that take one optimizer step per batch of chunks.

The loop is plain PyTorch: `SupervisedTrainer.fit` runs the epochs and keeps the
checkpoints, `train_one_epoch` updates the weights batch by batch and `validate`
computes the validation losses. Everything specific to a method (input, target, loss,
augmentations, optimizer, run length) comes from the `SupervisedMethod` it trains.
"""

import csv
import logging
import math
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from rppgkit.cached_videos import CachedVideo
from rppgkit.chunk_dataset import ChunkDataset
from rppgkit.methods.method import Method
from rppgkit.seeding import seed_everything

log = logging.getLogger(__name__)

SCHEDULER_INTERVALS = ("step", "epoch")
TEST_CHECKPOINT_CHOICES = ("best_val", "last")


class SupervisedMethod(nn.Module, Method):
    """Method trained by `SupervisedTrainer` on fixed-length chunks.

    A supervised method is a torch Module and a Method: the trainer fits it on chunks
    of the train and val videos, then `predict` runs on whole test videos like any
    other method. Kept apart from methods/method.py so that classical methods do not
    import torch.

    Attributes:
        chunk_length: Frames per training chunk.
        chunk_stride: Frames between the starts of two training chunks.
        batch_size: Chunks per optimizer step.
        max_epochs: Passes over all training chunks.
    """

    chunk_length: int
    chunk_stride: int
    batch_size: int
    max_epochs: int

    @abstractmethod
    def transform(
        self, chunk: dict[str, np.ndarray], train: bool
    ) -> dict[str, torch.Tensor]:
        """Turns one chunk into the tensors of one batch item.

        Runs in the DataLoader workers; per-chunk normalization and augmentation go
        here.

        Args:
            chunk: The needed arrays, each with `chunk_length` rows.
            train: True for training chunks, False for validation chunks;
                augmentations are applied only when True.

        Returns:
            Tensors by name, as `compute_losses` receives them (batched).
        """

    @abstractmethod
    def compute_losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Computes the losses of one batch.

        Args:
            batch: Batched tensors from `transform`, on the trainer's device.

        Returns:
            `{"loss": ...}` plus any other scalars. The trainer backpropagates "loss"
            on training batches and logs the epoch mean of every key as train/<key>
            and val/<key>; the lowest val/loss picks `best_val.pt`.
        """

    @abstractmethod
    def build_optimizer(
        self, steps_per_epoch: int
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, str]:
        """Creates the optimizer and, optionally, the learning-rate scheduler.

        Args:
            steps_per_epoch: Optimizer steps per epoch (training batches), e.g. for
                the run length of OneCycleLR.

        Returns:
            The optimizer, the scheduler or None, and when the scheduler is stepped:
            "step" (after every batch) or "epoch".
        """


class SupervisedTrainer:
    """Fits a `SupervisedMethod`; `fit` returns the checkpoint the test set should use.

    Args:
        num_workers: DataLoader worker processes.
        device: "auto" (CUDA if available, else CPU), "cpu" or e.g. "cuda:0".
        seed: Seed for shuffling in `fit`.
        test_checkpoint: "best_val" (lowest val/loss) or "last".

    Attributes:
        version: Bumped on any change that changes training results; part of
            `experiment_key`.

    Raises:
        ValueError: If `test_checkpoint` is not "best_val" or "last".
    """

    version = 1

    def __init__(
        self, num_workers: int, device: str, seed: int, test_checkpoint: str
    ) -> None:
        if test_checkpoint not in TEST_CHECKPOINT_CHOICES:
            raise ValueError(
                f"test_checkpoint must be one of {TEST_CHECKPOINT_CHOICES}"
            )
        self.num_workers = num_workers
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        self.seed = seed
        self.test_checkpoint = test_checkpoint

    def fit(
        self,
        method: SupervisedMethod,
        train_videos: list[CachedVideo],
        val_videos: list[CachedVideo],
        run_dir: Path,
        on_epoch_end: Callable[[dict], None] | None = None,
    ) -> Path:
        """Trains a method for its `max_epochs` epochs.

        Each epoch trains on shuffled chunks of the train videos, then validates on
        chunks of the val videos. After every epoch it saves checkpoints/last.pt,
        checkpoints/best_val.pt when val/loss improved, and history.csv.

        Args:
            method: The method to train, built after `seed_everything`.
            train_videos: Training videos with labels.
            val_videos: Validation videos with labels; may be empty if
                `test_checkpoint` is "last".
            run_dir: Folder for checkpoints/ and history.csv.
            on_epoch_end: Called with each epoch's row of history.csv as soon as the
                epoch ends, e.g. `rppgkit.tracking.log_epoch_metrics` for live curves.

        Returns:
            Path of the checkpoint the test set should use.

        Raises:
            ValueError: If `test_checkpoint` is "best_val" and there are no val videos.
            FloatingPointError: If a training or validation loss is not finite.
        """
        if self.test_checkpoint == "best_val" and not val_videos:
            raise ValueError("test_checkpoint=best_val needs val videos; use last")

        seed_everything(self.seed)  # shuffling; weights were seeded before construction
        train_loader = self._make_loader(method, train_videos, train=True)
        if val_videos:
            val_loader = self._make_loader(method, val_videos, train=False)
        else:
            val_loader = None
            log.info("There are no validation videos loaded")

        log.info(
            "device %s; %d train chunks, %d val chunks",
            self.device,
            len(train_loader.dataset),
            len(val_loader.dataset) if val_loader else 0,
        )

        method.to(self.device)
        optimizer, scheduler, scheduler_interval = method.build_optimizer(
            len(train_loader)
        )

        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        history, best_val_loss = [], math.inf
        for epoch in range(method.max_epochs):
            epoch_log = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }

            train_losses = self.train_one_epoch(
                method,
                train_loader,
                optimizer,
                scheduler if scheduler_interval == "step" else None,
                epoch,
            )
            if scheduler and scheduler_interval == "epoch":
                scheduler.step()
            epoch_log |= {
                f"train/{name}": value for name, value in train_losses.items()
            }

            if val_loader:
                val_losses = self.validate(method, val_loader, epoch)
                epoch_log |= {
                    f"val/{name}": value for name, value in val_losses.items()
                }

            torch.save(method.state_dict(), checkpoint_dir / "last.pt")
            if val_loader and epoch_log["val/loss"] < best_val_loss:
                best_val_loss = epoch_log["val/loss"]
                torch.save(method.state_dict(), checkpoint_dir / "best_val.pt")
                epoch_log["best"] = True
            history.append(epoch_log)
            log.info(
                "epoch %d/%d: %s",
                epoch + 1,
                method.max_epochs,
                {
                    name: round(float(value), 4)
                    for name, value in epoch_log.items()
                    if "/" in name
                },
            )
            _write_history(run_dir / "history.csv", history)
            if on_epoch_end:
                on_epoch_end(epoch_log)

        return checkpoint_dir / f"{self.test_checkpoint}.pt"

    def train_one_epoch(
        self,
        method: SupervisedMethod,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        step_scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        epoch: int,
    ) -> dict[str, float]:
        """Updates the weights once per training batch.

        Args:
            method: The method being trained.
            loader: Shuffled training chunks.
            optimizer: The method's optimizer.
            step_scheduler: Scheduler stepped after every batch, or None (no scheduler,
                or one stepped per epoch by `fit`).
            epoch: The epoch, from 0; only for error messages.

        Returns:
            The epoch mean of every value `compute_losses` returned, by name.

        Raises:
            FloatingPointError: If a loss is not finite.
        """
        method.train()
        step_losses = defaultdict(list)
        for batch_index, batch in enumerate(loader):
            # TODO: when a method needs a different step (gradient clipping, mixed
            #  precision, gradient accumulation, several optimizers), move this step
            #  (compute_losses → backward → optimizer.step → zero_grad) into
            #  SupervisedMethod.training_step(batch, optimizer) with this as the default.
            #  The trainer keeps the loop, the device move, the NaN check and logging;
            #  with accumulation the method must also own the scheduler step.
            losses = method.compute_losses(self._move_to_device(batch))
            _check_loss_is_finite(losses["loss"], "train", epoch, batch_index)
            losses["loss"].backward()
            optimizer.step()
            if step_scheduler:
                step_scheduler.step()
            optimizer.zero_grad()
            for name, value in losses.items():
                step_losses[name].append(float(value.detach()))
        return {name: np.mean(values) for name, values in step_losses.items()}

    @torch.no_grad()
    def validate(
        self, method: SupervisedMethod, loader: DataLoader, epoch: int
    ) -> dict[str, float]:
        """Computes the losses of every validation batch, without gradients.

        Args:
            method: The method being trained.
            loader: Validation chunks, not shuffled or augmented.
            epoch: The epoch, from 0; only for error messages.

        Returns:
            The epoch mean of every value `compute_losses` returned, by name.

        Raises:
            FloatingPointError: If a loss is not finite.
        """
        method.eval()
        step_losses = defaultdict(list)
        for batch_index, batch in enumerate(loader):
            losses = method.compute_losses(self._move_to_device(batch))
            _check_loss_is_finite(losses["loss"], "val", epoch, batch_index)
            for name, value in losses.items():
                step_losses[name].append(float(value))
        return {name: np.mean(values) for name, values in step_losses.items()}

    def _make_loader(
        self, method: SupervisedMethod, videos: list[CachedVideo], train: bool
    ) -> DataLoader:
        """Returns a DataLoader over the method's chunks of `videos`.

        train=True shuffles and tells `method.transform` to augment.
        """
        data = ChunkDataset(
            videos,
            method.chunk_length,
            method.chunk_stride,
            partial(method.transform, train=train),
        )
        return DataLoader(
            data,
            batch_size=method.batch_size,
            shuffle=train,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            generator=torch.Generator().manual_seed(self.seed),
            pin_memory=self.device.type == "cuda",
        )

    def _move_to_device(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Returns the batch with every tensor on the trainer's device."""
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}


def _check_loss_is_finite(
    loss: torch.Tensor, part: str, epoch: int, batch: int
) -> None:
    """Raises FloatingPointError instead of training on a NaN or inf loss."""
    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"{part} loss is {loss.item()} (epoch {epoch}, batch {batch})"
        )


def _write_history(path: Path, history: list[dict]) -> None:
    """Writes one row per epoch: epoch, learning_rate, train/*, val/*, best."""
    columns = list(dict.fromkeys(k for row in history for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
