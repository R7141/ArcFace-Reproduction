"""Command-line training entry point for stage 3.2.2.

Run from the project root::

    python scripts/train.py --config configs/train.yaml
    python scripts/train.py --config configs/train.yaml --resume runs/train/checkpoints/last.pt

Importing this module never starts training; only ``main()`` does.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline import build_training_dataloader, build_training_dataset
from models import FaceRecognitionModel
from training.checkpoint import (
    CheckpointError,
    load_checkpoint,
    validate_checkpoint,
)
from training.config import ConfigError, TrainConfig, load_train_config
from training.logger import EpochCSVLogger
from training.optim import build_optimizer, build_scheduler
from training.trainer import Trainer, resolve_device, seed_everything

__all__ = ["main"]

_LOGGER = logging.getLogger("training")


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
    if args.device is not None:
        config = replace(
            config,
            training=replace(config.training, device=args.device),
        )

    seed_everything(config.runtime.seed)
    dataset, dataset_info = build_training_dataset(config)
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
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            dataset_info=dataset_info,
            device=device,
            logger=logger,
            checkpoint_dir=checkpoint_dir,
        )
        if checkpoint is not None:
            trainer.resume(checkpoint)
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
