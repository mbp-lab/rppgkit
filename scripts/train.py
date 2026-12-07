"""Train a method on one split fold, then test it like evaluate.py.

Usage: uv run python scripts/train.py [method=physnet] [split.fold=0]
       uv run python scripts/train.py -m split.fold=0,1,2,3,4   # all folds on SLURM

Fits on the fold's train subjects (with labels), picks the checkpoint on its val
subjects, then predicts the test subjects without labels and evaluates against the raw
PPG from the ROI cache (rppgkit.experiment, shared with evaluate.py). Writes
checkpoints/, history.csv, hr_per_video.csv and metrics.json into the Hydra run folder.
"""

import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from rppgkit.cache import StageCache, preprocessing_caches_from_config
from rppgkit.cached_videos import load_cached_videos, select_recordings
from rppgkit.datasets.reader import DatasetReader
from rppgkit.evaluation import EvaluationSettings
from rppgkit.experiment import (
    compute_experiment_key,
    load_fold,
    predict_and_evaluate,
    write_results,
)
from rppgkit.methods.method import Method
from rppgkit.seeding import seed_everything
from rppgkit.tracking import log_epoch_metrics
from rppgkit.trainers.supervised import SupervisedMethod, SupervisedTrainer

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


@hydra.main(config_path="../configs", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    """Trains a method on one split fold, then tests it like evaluate.py.

    Args:
        cfg: The composed Hydra config (configs/train.yaml), with command-line overrides.
    """
    # --- Dataset: the reader and every recording it finds on disk.
    dataset_reader: DatasetReader = instantiate(cfg.dataset)
    recording_keys = dataset_reader.list_recording_keys()
    log.info("dataset %s: %d recordings", dataset_reader.name, len(recording_keys))

    # --- Split: the fold's train, val and test subjects and their recordings.
    split, split_sha256 = load_fold(
        REPO_ROOT / cfg.split.path,
        cfg.split.fold,
        dataset_reader.name,
        HydraConfig.get().runtime.choices["split"],
    )
    if not split.train:
        raise ValueError(
            f"{cfg.split.path} fold {cfg.split.fold} has no train subjects; "
            f"use split=kfold (test_only is for methods without training)"
        )
    log.info(
        "fold %d: %d train, %d val, %d test subjects",
        cfg.split.fold,
        len(split.train),
        len(split.val),
        len(split.test),
    )
    train_recording_keys = select_recordings(split.train, recording_keys)
    val_recording_keys = select_recordings(split.val, recording_keys)
    test_recording_keys = select_recordings(split.test, recording_keys)

    # --- Caches: the ROI cache and every preprocessing cache, checked to hold every
    # recording of the fold before training starts.
    roi_cache = StageCache.from_config_for_roi(cfg)
    preprocessing_caches = preprocessing_caches_from_config(cfg, roi_cache)
    for cache in [roi_cache, *preprocessing_caches.values()]:
        cache.check_has_recordings(
            train_recording_keys + val_recording_keys + test_recording_keys
        )
        log.info("%s cache: %s", cache.stage, cache.dir)

    # --- Method, trainer and evaluation settings.
    seed_everything(cfg.trainer.seed)  # before building the method: weight init
    method: Method = instantiate(cfg.method)
    if not isinstance(method, SupervisedMethod):
        raise TypeError(
            f"{cfg.method._target_} has no training; use scripts/evaluate.py"
        )
    trainer: SupervisedTrainer = instantiate(cfg.trainer)
    evaluation_settings: EvaluationSettings = instantiate(cfg.evaluation)

    # --- Train: on the train recordings with labels, checkpoint picked on val; the
    # test recordings are loaded later without labels. Losses go to MLflow live.

    run_dir = Path(HydraConfig.get().runtime.output_dir)
    checkpoint_path = trainer.fit(
        method,
        load_cached_videos(
            train_recording_keys,
            roi_cache,
            preprocessing_caches,
            method.needs,
            with_labels=True,
        ),
        load_cached_videos(
            val_recording_keys,
            roi_cache,
            preprocessing_caches,
            method.needs,
            with_labels=True,
        ),
        run_dir,
        on_epoch_end=log_epoch_metrics,
    )

    # --- Test: the chosen checkpoint on each test recording without labels, against
    # the raw PPG of the ROI cache (the same code as evaluate.py).
    log.info("testing with %s", checkpoint_path)
    method.load_state_dict(torch.load(checkpoint_path, map_location=trainer.device))
    rows, metrics = predict_and_evaluate(
        method,
        test_recording_keys,
        roi_cache,
        preprocessing_caches,
        evaluation_settings,
    )

    # --- Results: keys and configs that identify the run, written next to the metrics.
    # Same experiment_key for every fold of one experiment (everything but the fold).
    experiment_config = {
        "roi_cache_key": roi_cache.key,
        "preprocessing_cache_keys": {
            name: step_cache.key for name, step_cache in preprocessing_caches.items()
        },
        "split_sha256": split_sha256,
        "method": cfg.method,
        "trainer": cfg.trainer,
        "evaluation": cfg.evaluation,
    }
    provenance = {
        "experiment_key": compute_experiment_key(experiment_config),
        **experiment_config,
        "roi_cache": str(roi_cache.dir),
        "preprocessing_caches": {
            name: str(step_cache.dir)
            for name, step_cache in preprocessing_caches.items()
        },
        "split": {"path": cfg.split.path, "fold": cfg.split.fold},
        "checkpoint": str(checkpoint_path.relative_to(run_dir)),
    }
    log.info("experiment %s, fold %d", provenance["experiment_key"], cfg.split.fold)
    write_results(run_dir, rows, metrics, provenance)


if __name__ == "__main__":
    main()
