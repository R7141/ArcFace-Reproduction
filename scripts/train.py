"""Command-line training entry point for stage 3.2.2.

Run from the project root::

    python scripts/train.py --config configs/train.yaml
    python scripts/train.py --config configs/train.yaml --resume runs/train/checkpoints/last.pt
    python scripts/train.py --config configs/train.yaml --dataset-root <data root> --device cpu

Dataset path priority (highest first):

    --dataset-root  >  ARCFACE_DATASET_ROOT  >  YAML data.dataset_root

Importing this module never starts training; only ``main()`` does.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline import (
    DataPipelineError,
    build_training_dataloader,
    build_training_dataset,
)
from models import FaceRecognitionModel
from training.checkpoint import (
    CheckpointError,
    load_checkpoint,
    validate_checkpoint,
)
from training.config import ConfigError, TrainConfig, load_train_config
from training.logger import EpochCSVLogger
from training.monitor import TrainingMonitor, write_config_snapshot
from training.optim import build_optimizer, build_scheduler
from training.trainer import Trainer, resolve_device, seed_everything

__all__ = ["DATASET_ROOT_ENV", "main", "resolve_dataset_root"]

DATASET_ROOT_ENV = "ARCFACE_DATASET_ROOT"

_LOGGER = logging.getLogger("training")


def _absolute_override(value: str, source: str) -> Path:
    """Resolve an explicit dataset override without changing relative semantics.

    Overrides are intentionally required to be absolute so the effective data
    directory does not depend on the machine's current working directory.
    """

    text = value.strip()
    if not text:
        raise ConfigError(f"{source} must not be empty")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ConfigError(
            f"{source} must be an absolute path, got {value!r}; "
            "YAML-relative paths belong in data.dataset_root"
        )
    return path.resolve()


def resolve_dataset_root(
    cli_value: str | None,
    yaml_root: Path,
    *,
    env_value: str | None = None,
) -> tuple[Path, str]:
    """Return ``(effective_root, source)`` using CLI > env > YAML priority."""

    if cli_value is not None:
        return _absolute_override(cli_value, "--dataset-root"), "cli"

    if env_value is None:
        env_value = os.environ.get(DATASET_ROOT_ENV, "")
    text = env_value.strip()
    if text:
        return _absolute_override(text, DATASET_ROOT_ENV), "env"

    return yaml_root.resolve(), "yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ArcFace training (stage 3.2.2)")
    parser.add_argument(
        "--config",
        required=True,
        help="YAML training config, e.g. configs/train.yaml",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="checkpoint path to resume from (epoch boundary)",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help=(
            "override dataset root (highest priority); must be an absolute "
            "path. Lower priority: ARCFACE_DATASET_ROOT, then YAML"
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="override training.device: auto | cpu | cuda | cuda:<index>",
    )
    return parser



def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging()

    config: TrainConfig = load_train_config(args.config)
    effective_root, root_source = resolve_dataset_root(
        args.dataset_root, config.data.dataset_root
    )
    if effective_root != config.data.dataset_root:
        config = replace(
            config,
            data=replace(config.data, dataset_root=effective_root),
        )
    _LOGGER.info("dataset root: %s (source=%s)", effective_root, root_source)

    if args.device is not None:
        config = replace(
            config,
            training=replace(config.training, device=args.device),
        )

    seed_everything(config.runtime.seed)
    try:
        dataset, dataset_info = build_training_dataset(config)
    except DataPipelineError as exc:
        raise ConfigError(
            f"dataset setup failed: {exc}\n"
            f"dataset root actually used: {config.data.dataset_root}\n"
            "Use --dataset-root or ARCFACE_DATASET_ROOT to point at the "
            "faces_webface_112x112 directory."
        ) from exc
    logger = None
    try:
        device = resolve_device(config.training.device)
        model = FaceRecognitionModel(
            num_classes=dataset_info.num_classes,
            head_type=config.model.head_type,
            embedding_dim=config.model.embedding_dim,
            scale=config.model.scale,
            margin=config.model.margin,
        )
        model.to(device)
        optimizer = build_optimizer(model, config.training)
        scheduler = build_scheduler(optimizer, config.training)

        # Validate the checkpoint before creating any log file or DataLoader.
        checkpoint = None
        if args.resume is not None:
            checkpoint = load_checkpoint(args.resume)
            validate_checkpoint(
                checkpoint,
                model=model,
                dataset_info=dataset_info,
                config=config,
                scheduler=scheduler,
            )

        loader = build_training_dataloader(dataset, config, shuffle=True)
        output_dir = Path(config.training.output_dir)
        checkpoint_dir = output_dir / "checkpoints"
        logger = EpochCSVLogger(output_dir / "train_log.csv")
        monitor = TrainingMonitor(output_dir / "runtime_metrics.json", device=device)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            dataset_info=dataset_info,
            device=device,
            logger=logger,
            monitor=monitor,
            checkpoint_dir=checkpoint_dir,
        )
        if checkpoint is not None:
            trainer.resume(checkpoint)
        try:
            snapshot_path = write_config_snapshot(
                output_dir,
                config,
                dataset_info,
                root_source=root_source,
                resume=checkpoint is not None,
                checkpoint_epoch=(
                    int(checkpoint["epoch"]) if checkpoint is not None else None
                ),
                device=device,
                model=model,
            )
        except OSError as exc:
            raise ConfigError(f"failed to write config snapshot: {exc}") from exc
        _LOGGER.info("effective config snapshot: %s", snapshot_path)
        stats = trainer.train()
        _LOGGER.info(
            "training finished: %d epoch(s), global_step=%d",
            len(stats),
            trainer.global_step,
        )
    finally:
        if logger is not None:
            logger.close()
        close = getattr(dataset, "close", None)
        if callable(close):
            close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CheckpointError, ConfigError, RuntimeError, ValueError) as exc:
        logging.getLogger("training").error("%s", exc)
        raise SystemExit(2)
