"""Training-side configuration, mapping and core loop (stages 3.2.1-3.2.2).

This package provides:

* :mod:`training.config` -- YAML -> frozen dataclasses + validation;
* :mod:`training.class_mapping` -- SHA-256 envelope for output mappings;
* :mod:`training.optim` -- optimizer / scheduler builders;
* :mod:`training.checkpoint` -- atomic checkpoint save/load + validation;
* :mod:`training.logger` -- append-only CSV epoch logger;
* :mod:`training.monitor` -- runtime metrics and effective-config snapshots;
* :mod:`training.trainer` -- the epoch training loop.

Dataset/DataLoader construction lives in :mod:`data_pipeline.factory`.
"""

from .config import (
    ConfigError,
    DataConfig,
    ImageConfig,
    ModelConfig,
    RuntimeConfig,
    TrainingConfig,
    TrainConfig,
    load_train_config,
    resolve_pin_memory,
)
from .class_mapping import (
    canonical_mapping_bytes,
    load_class_mapping,
    mapping_sha256,
    save_class_mapping,
)
from .monitor import MonitorError, TrainingMonitor, write_config_snapshot

__all__ = [
    "ConfigError",
    "DataConfig",
    "ImageConfig",
    "ModelConfig",
    "RuntimeConfig",
    "TrainingConfig",
    "TrainConfig",
    "load_train_config",
    "resolve_pin_memory",
    "MonitorError",
    "TrainingMonitor",
    "write_config_snapshot",
    "canonical_mapping_bytes",
    "load_class_mapping",
    "mapping_sha256",
    "save_class_mapping",
]
