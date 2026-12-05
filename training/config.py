"""Typed training configuration loaded from YAML (stage 3.2.1).

The file deliberately avoids Hydra/Pydantic: a small frozen dataclass tree plus
explicit validation is enough for a two-machine course project and keeps the
data contract reviewable.

Path rule
---------
Relative paths in the YAML are resolved against **the directory of the YAML
file**, never the process working directory.  Loading a config does *not* check
that the referenced files exist; the dataset factory owns that check so a config
can be reviewed or unit-tested before the data is mounted.

Unknown keys (top level or inside a section) are rejected instead of silently
ignored, so a typo such as ``num_worker`` cannot fall back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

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
]

DATASET_TYPES = ("directory", "recordio")
HEAD_TYPES = ("softmax", "norm_softmax", "arcface")
OPTIMIZERS = ("sgd", "adamw")
SCHEDULERS = ("step", "multistep", "cosine")
FROZEN_IMAGE_SIZE = 112
FROZEN_MEAN = (0.5, 0.5, 0.5)
FROZEN_STD = (0.5, 0.5, 0.5)

_DATA_FIELDS = frozenset(
    {
        "dataset_type",
        "dataset_root",
        "manifest_path",
        "train_list_path",
        "rec_path",
        "idx_path",
        "batch_size",
        "num_workers",
        "pin_memory",
        "persistent_workers",
        "drop_last",
    }
)
_IMAGE_FIELDS = frozenset({"image_size", "mean", "std"})
_MODEL_FIELDS = frozenset(
    {"num_classes", "head_type", "embedding_dim", "scale", "margin"}
)
_RUNTIME_FIELDS = frozenset({"seed"})
_TRAINING_FIELDS = frozenset(
    {
        "epochs",
        "optimizer",
        "learning_rate",
        "momentum",
        "weight_decay",
        "scheduler",
        "step_size",
        "gamma",
        "milestones",
        "t_max",
        "eta_min",
        "warmup",
        "warmup_steps",
        "warmup_start_factor",
        "warmup_epochs",
        "log_interval",
        "checkpoint_interval",
        "output_dir",
        "device",
        "use_amp",
        "gradient_clip_norm",
    }
)
_TOP_FIELDS = frozenset({"data", "image", "model", "runtime", "training"})


class ConfigError(ValueError):
    """The YAML config is missing a field or holds an invalid value."""


@dataclass(frozen=True)
class DataConfig:
    """Dataset + DataLoader settings (``data:`` section)."""

    dataset_type: str
    dataset_root: Path
    manifest_path: Path | None = None
    train_list_path: Path | None = None
    rec_path: Path | None = None
    idx_path: Path | None = None
    batch_size: int = 32
    num_workers: int = 0
    #: ``None`` means "enable when CUDA is available", resolved when the
    #: DataLoader is built (never at import time).
    pin_memory: bool | None = None
    persistent_workers: bool = False
    #: Training default is True; the legacy ``build_dataloader`` keeps False.
    drop_last: bool = True

    def __post_init__(self) -> None:
        # Validate direct dataclass construction too; the YAML loader delegates
        # to the same rule.  Do not silently downgrade an invalid combination.
        if self.persistent_workers and self.num_workers == 0:
            raise ConfigError(
                "data.persistent_workers=true requires data.num_workers > 0"
            )


@dataclass(frozen=True)
class ImageConfig:
    """Frozen preprocessing contract (``image:`` section)."""

    image_size: int = FROZEN_IMAGE_SIZE
    mean: tuple[float, float, float] = FROZEN_MEAN
    std: tuple[float, float, float] = FROZEN_STD

    def __post_init__(self) -> None:
        # ``load_train_config`` validates too, but programmatic construction
        # must not be able to create a config that disagrees with the frozen
        # transform in data_pipeline.preprocessing.build_transform().
        image_size = _as_int(self.image_size, "image.image_size", minimum=1)
        if image_size != FROZEN_IMAGE_SIZE:
            raise ConfigError(
                f"image.image_size: the contract is frozen at {FROZEN_IMAGE_SIZE}, "
                f"got {image_size}"
            )
        mean = _as_triplet(self.mean, "image.mean", FROZEN_MEAN)
        std = _as_triplet(self.std, "image.std", FROZEN_STD)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)


@dataclass(frozen=True)
class ModelConfig:
    """Model construction metadata (``model:`` section).

    ``num_classes=None`` means "take DatasetInfo.num_classes"; a non-null
    value must match the dataset.  The remaining fields are forwarded to
    ``FaceRecognitionModel`` so training never hard-codes a head.
    """

    num_classes: int | None = None
    head_type: str = "arcface"
    embedding_dim: int = 512
    scale: float | None = None
    margin: float | None = None

    def __post_init__(self) -> None:
        if self.num_classes is not None:
            num_classes = _as_int(self.num_classes, "model.num_classes", minimum=1)
            object.__setattr__(self, "num_classes", num_classes)
        embedding_dim = _as_int(
            self.embedding_dim, "model.embedding_dim", minimum=1
        )
        head_type = _as_str(self.head_type, "model.head_type").lower()
        if head_type not in HEAD_TYPES:
            raise ConfigError(
                f"model.head_type: expected one of {list(HEAD_TYPES)}, "
                f"got {head_type!r}"
            )
        scale = _as_optional_float(self.scale, "model.scale", minimum=0.0, strict=True)
        margin = _as_optional_float(
            self.margin, "model.margin", minimum=0.0, strict=True
        )
        if head_type == "softmax" and (scale is not None or margin is not None):
            raise ConfigError(
                "model.scale/margin must be null for head_type='softmax'"
            )
        if head_type == "norm_softmax" and margin is not None:
            raise ConfigError(
                "model.margin must be null for head_type='norm_softmax'"
            )
        object.__setattr__(self, "embedding_dim", embedding_dim)
        object.__setattr__(self, "head_type", head_type)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "margin", margin)


@dataclass(frozen=True)
class RuntimeConfig:
    """Randomness settings (``runtime:`` section)."""

    seed: int = 42


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop, optimizer, scheduler and checkpoint settings."""

    epochs: int = 10
    optimizer: str = "sgd"
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "step"
    step_size: int = 5
    gamma: float = 0.1
    milestones: tuple[int, ...] = (5, 10)
    #: ``None`` -> use ``epochs`` as CosineAnnealingLR's T_max.
    t_max: int | None = None
    eta_min: float = 0.0
    log_interval: int = 10
    checkpoint_interval: int = 1
    output_dir: Path = Path("runs/train")
    device: str = "auto"
    use_amp: bool = False
    gradient_clip_norm: float | None = None
    #: Linear LR warm-up: ``none`` | ``steps`` | ``epochs``.
    warmup: str = "none"
    warmup_steps: int = 500
    warmup_start_factor: float = 0.01
    warmup_epochs: float = 1.0

    def __post_init__(self) -> None:
        epochs = _as_int(self.epochs, "training.epochs", minimum=1)
        optimizer = _as_str(self.optimizer, "training.optimizer").lower()
        if optimizer not in OPTIMIZERS:
            raise ConfigError(
                f"training.optimizer: expected one of {list(OPTIMIZERS)}, "
                f"got {optimizer!r}"
            )
        learning_rate = _as_float(
            self.learning_rate, "training.learning_rate", minimum=0.0, strict=True
        )
        momentum = _as_float(
            self.momentum, "training.momentum", minimum=0.0, maximum=1.0
        )
        weight_decay = _as_float(
            self.weight_decay, "training.weight_decay", minimum=0.0
        )
        scheduler = _as_str(self.scheduler, "training.scheduler").lower()
        if scheduler not in SCHEDULERS:
            raise ConfigError(
                f"training.scheduler: expected one of {list(SCHEDULERS)}, "
                f"got {scheduler!r}"
            )
        step_size = _as_int(self.step_size, "training.step_size", minimum=1)
        gamma = _as_float(self.gamma, "training.gamma", minimum=0.0, strict=True)
        if not isinstance(self.milestones, (list, tuple)) or not self.milestones:
            raise ConfigError("training.milestones must be a non-empty list")
        milestones: list[int] = []
        for index, value in enumerate(self.milestones):
            milestone = _as_int(
                value, f"training.milestones[{index}]", minimum=1
            )
            milestones.append(milestone)
        if milestones != sorted(set(milestones)):
            raise ConfigError(
                "training.milestones must be strictly increasing positive integers"
            )
        t_max = (
            None
            if self.t_max is None
            else _as_int(self.t_max, "training.t_max", minimum=1)
        )
        eta_min = _as_float(self.eta_min, "training.eta_min", minimum=0.0)
        log_interval = _as_int(
            self.log_interval, "training.log_interval", minimum=1
        )
        checkpoint_interval = _as_int(
            self.checkpoint_interval, "training.checkpoint_interval", minimum=1
        )
        if not isinstance(self.output_dir, (str, Path)):
            raise ConfigError(
                f"training.output_dir: expected a path, got {self.output_dir!r}"
            )
        output_dir = Path(self.output_dir)
        device = _as_str(self.device, "training.device").lower()
        if device not in ("auto", "cpu", "cuda") and not (
            device.startswith("cuda:") and device[5:].isdigit()
        ):
            raise ConfigError(
                "training.device: expected 'auto', 'cpu', 'cuda' or 'cuda:<index>', "
                f"got {device!r}"
            )
        use_amp = _as_bool(self.use_amp, "training.use_amp")
        if use_amp and device == "cpu":
            raise ConfigError(
                "training.use_amp=true requires a CUDA device; CPU AMP is not supported"
            )
        gradient_clip_norm = _as_optional_float(
            self.gradient_clip_norm,
            "training.gradient_clip_norm",
            minimum=0.0,
            strict=True,
        )
        warmup = _as_str(self.warmup, "training.warmup").lower()
        if warmup not in ("none", "steps", "epochs"):
            raise ConfigError(
                "training.warmup: expected 'none', 'steps' or 'epochs', "
                f"got {warmup!r}"
            )
        warmup_steps = _as_int(
            self.warmup_steps, "training.warmup_steps", minimum=1
        )
        warmup_start_factor = _as_float(
            self.warmup_start_factor,
            "training.warmup_start_factor",
            minimum=0.0,
            maximum=1.0,
            strict=True,
        )
        warmup_epochs = _as_float(
            self.warmup_epochs,
            "training.warmup_epochs",
            minimum=0.0,
            strict=True,
        )
        object.__setattr__(self, "epochs", epochs)
        object.__setattr__(self, "optimizer", optimizer)
        object.__setattr__(self, "learning_rate", learning_rate)
        object.__setattr__(self, "momentum", momentum)
        object.__setattr__(self, "weight_decay", weight_decay)
        object.__setattr__(self, "scheduler", scheduler)
        object.__setattr__(self, "step_size", step_size)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "milestones", tuple(milestones))
        object.__setattr__(self, "t_max", t_max)
        object.__setattr__(self, "eta_min", eta_min)
        object.__setattr__(self, "log_interval", log_interval)
        object.__setattr__(self, "checkpoint_interval", checkpoint_interval)
        object.__setattr__(self, "output_dir", output_dir)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "use_amp", use_amp)
        object.__setattr__(self, "gradient_clip_norm", gradient_clip_norm)
        object.__setattr__(self, "warmup", warmup)
        object.__setattr__(self, "warmup_steps", warmup_steps)
        object.__setattr__(self, "warmup_start_factor", warmup_start_factor)
        object.__setattr__(self, "warmup_epochs", warmup_epochs)


@dataclass(frozen=True)
class TrainConfig:
    """Root config: ``data`` is required, the other sections have defaults."""

    data: DataConfig
    image: ImageConfig = field(default_factory=ImageConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _reject_unknown(section: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    # YAML allows non-string keys; sorting them together with strings would
    # raise TypeError instead of ConfigError, so normalize for the message.
    unknown = sorted((repr(key) for key in set(section) - allowed))
    if unknown:
        raise ConfigError(
            f"{where}: unknown field(s) {unknown}; allowed: {sorted(allowed)}"
        )


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
    return value


def _as_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: expected a non-empty string, got {value!r}")
    return value.strip()


def _as_int(value: Any, where: str, *, minimum: int | None = None) -> int:
    # ``bool`` is an ``int`` subclass; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where}: must be >= {minimum}, got {value}")
    return value


def _as_float(
    value: Any,
    where: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    number = float(value)
    if minimum is not None:
        if strict and number <= minimum:
            raise ConfigError(f"{where}: must be > {minimum}, got {value!r}")
        if not strict and number < minimum:
            raise ConfigError(f"{where}: must be >= {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{where}: must be <= {maximum}, got {value!r}")
    return number


def _as_optional_float(
    value: Any,
    where: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict: bool = False,
) -> float | None:
    if value is None:
        return None
    return _as_float(
        value,
        where,
        minimum=minimum,
        maximum=maximum,
        strict=strict,
    )


def _as_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where}: expected true/false, got {value!r}")
    return value


def _as_tri_state_bool(value: Any, where: str) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    raise ConfigError(f"{where}: expected true, false or null, got {value!r}")


def _as_path(value: Any, where: str, base: Path) -> Path | None:
    if value is None:
        return None
    text = _as_str(value, where)
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _as_triplet(value: Any, where: str, expected: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{where}: expected a list of 3 numbers, got {value!r}")
    values: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ConfigError(f"{where}[{index}]: expected a number, got {item!r}")
        values.append(float(item))
    triplet = (values[0], values[1], values[2])
    if triplet != expected:
        raise ConfigError(
            f"{where}: the preprocessing contract is frozen at {list(expected)}, "
            f"got {list(triplet)}"
        )
    return triplet


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------
def load_train_config(path: str | Path) -> TrainConfig:
    """Read and validate a YAML training config.

    Relative paths resolve against ``Path(path).resolve().parent``.  No data
    file is opened here.
    """

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{config_path}: invalid YAML ({exc})") from exc
    if raw is None:
        raw = {}
    root = _require_mapping(raw, str(config_path))
    _reject_unknown(root, _TOP_FIELDS, str(config_path))
    base = config_path.resolve().parent

    if "data" not in root:
        raise ConfigError(f"{config_path}: missing required 'data' section")
    data_raw = _require_mapping(root["data"], f"{config_path}:data")
    _reject_unknown(data_raw, _DATA_FIELDS, f"{config_path}:data")

    if "dataset_type" not in data_raw:
        raise ConfigError(f"{config_path}:data: missing 'dataset_type'")
    if "dataset_root" not in data_raw:
        raise ConfigError(f"{config_path}:data: missing 'dataset_root'")

    dataset_type = _as_str(data_raw["dataset_type"], "data.dataset_type")
    if dataset_type not in DATASET_TYPES:
        raise ConfigError(
            f"data.dataset_type: expected one of {list(DATASET_TYPES)}, got {dataset_type!r}"
        )
    dataset_root = _as_path(data_raw["dataset_root"], "data.dataset_root", base)
    if dataset_root is None:
        raise ConfigError("data.dataset_root must be a path")

    manifest_path = _as_path(data_raw.get("manifest_path"), "data.manifest_path", base)
    train_list_path = _as_path(data_raw.get("train_list_path"), "data.train_list_path", base)
    rec_path = _as_path(data_raw.get("rec_path"), "data.rec_path", base)
    idx_path = _as_path(data_raw.get("idx_path"), "data.idx_path", base)

    if dataset_type == "directory" and manifest_path is None:
        raise ConfigError("data.manifest_path is required when dataset_type=directory")

    batch_size = _as_int(data_raw.get("batch_size", 32), "data.batch_size", minimum=1)
    num_workers = _as_int(data_raw.get("num_workers", 0), "data.num_workers", minimum=0)
    pin_memory = _as_tri_state_bool(data_raw.get("pin_memory"), "data.pin_memory")
    persistent_workers = _as_bool(
        data_raw.get("persistent_workers", False), "data.persistent_workers"
    )
    if persistent_workers and num_workers == 0:
        raise ConfigError(
            "data.persistent_workers=true requires data.num_workers > 0"
        )
    drop_last = _as_bool(data_raw.get("drop_last", True), "data.drop_last")

    data = DataConfig(
        dataset_type=dataset_type,
        dataset_root=dataset_root,
        manifest_path=manifest_path,
        train_list_path=train_list_path,
        rec_path=rec_path,
        idx_path=idx_path,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
    )

    image_raw = _require_mapping(root.get("image", {}), f"{config_path}:image")
    _reject_unknown(image_raw, _IMAGE_FIELDS, f"{config_path}:image")
    image_size = _as_int(
        image_raw.get("image_size", FROZEN_IMAGE_SIZE), "image.image_size", minimum=1
    )
    if image_size != FROZEN_IMAGE_SIZE:
        raise ConfigError(
            f"image.image_size: the contract is frozen at {FROZEN_IMAGE_SIZE}, "
            f"got {image_size}"
        )
    mean = _as_triplet(image_raw.get("mean", list(FROZEN_MEAN)), "image.mean", FROZEN_MEAN)
    std = _as_triplet(image_raw.get("std", list(FROZEN_STD)), "image.std", FROZEN_STD)

    model_raw = _require_mapping(root.get("model", {}), f"{config_path}:model")
    _reject_unknown(model_raw, _MODEL_FIELDS, f"{config_path}:model")
    model = ModelConfig(
        num_classes=model_raw.get("num_classes"),
        head_type=model_raw.get("head_type", "arcface"),
        embedding_dim=model_raw.get("embedding_dim", 512),
        scale=model_raw.get("scale"),
        margin=model_raw.get("margin"),
    )

    runtime_raw = _require_mapping(root.get("runtime", {}), f"{config_path}:runtime")
    _reject_unknown(runtime_raw, _RUNTIME_FIELDS, f"{config_path}:runtime")
    seed = _as_int(runtime_raw.get("seed", 42), "runtime.seed", minimum=0)

    training_raw = _require_mapping(
        root.get("training", {}), f"{config_path}:training"
    )
    _reject_unknown(training_raw, _TRAINING_FIELDS, f"{config_path}:training")
    output_dir = _as_path(
        training_raw.get("output_dir", "runs/train"),
        "training.output_dir",
        base,
    )
    if output_dir is None:
        raise ConfigError("training.output_dir must be a path")
    training = TrainingConfig(
        epochs=training_raw.get("epochs", 10),
        optimizer=training_raw.get("optimizer", "sgd"),
        learning_rate=training_raw.get("learning_rate", 0.1),
        momentum=training_raw.get("momentum", 0.9),
        weight_decay=training_raw.get("weight_decay", 5e-4),
        scheduler=training_raw.get("scheduler", "step"),
        step_size=training_raw.get("step_size", 5),
        gamma=training_raw.get("gamma", 0.1),
        milestones=training_raw.get("milestones", [5, 10]),
        t_max=training_raw.get("t_max"),
        eta_min=training_raw.get("eta_min", 0.0),
        log_interval=training_raw.get("log_interval", 10),
        checkpoint_interval=training_raw.get("checkpoint_interval", 1),
        output_dir=output_dir,
        device=training_raw.get("device", "auto"),
        use_amp=training_raw.get("use_amp", False),
        gradient_clip_norm=training_raw.get("gradient_clip_norm"),
        warmup=training_raw.get("warmup", "none"),
        warmup_steps=training_raw.get("warmup_steps", 500),
        warmup_start_factor=training_raw.get("warmup_start_factor", 0.01),
        warmup_epochs=training_raw.get("warmup_epochs", 1.0),
    )

    return TrainConfig(
        data=data,
        image=ImageConfig(image_size=image_size, mean=mean, std=std),
        model=model,
        runtime=RuntimeConfig(seed=seed),
        training=training,
    )


def resolve_pin_memory(config: TrainConfig) -> bool:
    """Resolve ``pin_memory: null`` against the *current* CUDA availability.

    Called when the DataLoader is built, so importing the config/factory module
    never queries CUDA (important on the CPU-only member machine).
    """

    if config.data.pin_memory is not None:
        return config.data.pin_memory
    import torch

    return bool(torch.cuda.is_available())
