"""Reader for the six ``.bin`` face-verification sets of the InsightFace bundle.

Each ``.bin`` file is a ``pickle`` holding ``(images, issame)``:

* ``images`` - one JPEG blob per face.  ``lfw.bin`` stores Python ``bytes``
  (Python 2 pickles), the other five store ``numpy.ndarray`` of ``uint8`` with
  shape ``(N, 1)`` that also contains JPEG bytes.
* ``issame`` - one ``bool`` per pair: ``True`` for a genuine match.

The shipped bundle pairs are::

    lfw.bin       12,000 images /  6,000 pairs
    agedb_30.bin  12,000 images /  6,000 pairs
    cfp_ff.bin    14,000 images /  7,000 pairs
    cfp_fp.bin    14,000 images /  7,000 pairs
    calfw.bin     12,000 images /  6,000 pairs
    cplfw.bin     12,000 images /  6,000 pairs

Verification labels are *not* classification labels and must never be merged
into ``class_to_idx`` (``docs/model-interface-contract.md`` section 6.5).

Security note: ``.bin`` files are Python pickles.  ``pickle`` can execute
arbitrary code while unpickling, so only files from a trusted source (the
official dataset distribution) may be loaded.  Do not point this loader at
untrusted or user-uploaded files.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Sequence, Tuple, Union

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .manifest import DataPipelineError
from .preprocessing import INPUT_SIZE, build_transform

__all__ = [
    "SIX_BINS",
    "VerificationError",
    "VerificationPairDataset",
    "VerificationSet",
    "decode_face",
    "load_verification_set",
]

Transform = Callable[[Image.Image], Tensor]
PathLike = Union[str, Path]

SIX_BINS: Tuple[str, ...] = (
    "lfw.bin",
    "agedb_30.bin",
    "cfp_ff.bin",
    "cfp_fp.bin",
    "calfw.bin",
    "cplfw.bin",
)


class VerificationError(DataPipelineError):
    """A ``.bin`` verification set is missing, malformed or inconsistent."""


def decode_face(raw: object, *, source: str = "") -> Image.Image:
    """Decode one pickled face blob into an RGB :class:`PIL.Image.Image`.

    Accepted payloads are ``bytes`` / ``bytearray`` / ``memoryview`` and
    ``numpy.ndarray`` of ``uint8`` **whose bytes form a JPEG**.  Raw RGB pixel
    arrays are not supported; they fail with :class:`VerificationError`.
    """

    if isinstance(raw, Image.Image):
        return raw.convert("RGB")

    if isinstance(raw, (bytes, bytearray, memoryview)):
        blob = bytes(raw)
    else:
        try:
            import numpy as np

            if isinstance(raw, np.ndarray):
                blob = raw.tobytes()
            else:
                blob = bytes(raw)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001 - report the offending record
            raise VerificationError(
                f"{source}: unsupported image payload {type(raw).__name__}: {exc}"
            ) from exc

    if blob.startswith(b"\xff\xd8"):
        try:
            with Image.open(BytesIO(blob)) as image:
                return image.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - needs the source name
            raise VerificationError(f"{source}: JPEG failed to decode: {exc}") from exc

    raise VerificationError(
        f"{source}: payload is not a JPEG byte stream "
        f"(first bytes {blob[:8].hex()})"
    )


@dataclass(frozen=True)
class VerificationSet:
    """One loaded verification benchmark."""

    name: str
    path: Path
    images: Tuple[object, ...]
    issame: Tuple[bool, ...]

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def num_pairs(self) -> int:
        return len(self.issame)

    def face(self, index: int) -> Image.Image:
        return decode_face(self.images[index], source=f"{self.name}#{index}")

    def pairs(self) -> Sequence[Tuple[int, int, bool]]:
        """``(left_index, right_index, same)`` for every pair, in file order.

        ``image[2 * i]`` and ``image[2 * i + 1]`` form pair ``i``.
        """

        if self.num_images != self.num_pairs * 2:
            raise VerificationError(
                f"{self.name}: {self.num_images} images for {self.num_pairs} "
                "pairs, expected exactly twice as many images"
            )
        return [
            (2 * i, 2 * i + 1, bool(self.issame[i])) for i in range(self.num_pairs)
        ]


def load_verification_set(path: PathLike, *, name: str | None = None) -> VerificationSet:
    """Load one ``.bin`` bundle and validate its structure.

    The file is a pickle; only load it from a trusted dataset source.
    """

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"verification set not found: {path}")

    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle, encoding="bytes")
    except Exception as exc:  # noqa: BLE001 - pickle errors are many and varied
        raise VerificationError(f"{path}: cannot unpickle ({exc})") from exc

    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise VerificationError(
            f"{path}: expected a (images, issame) pair, got "
            f"{type(payload).__name__}"
        )
    images, issame = payload
    if not isinstance(images, (list, tuple)) or not images:
        raise VerificationError(f"{path}: images must be a non-empty sequence")
    if not isinstance(issame, (list, tuple)) or not issame:
        raise VerificationError(f"{path}: issame must be a non-empty sequence")
    if len(images) != len(issame) * 2:
        raise VerificationError(
            f"{path}: {len(images)} images for {len(issame)} pairs"
        )
    if any(not isinstance(flag, (bool, int)) for flag in issame):
        raise VerificationError(f"{path}: issame must be booleans")

    return VerificationSet(
        name=name or path.name,
        path=path,
        images=tuple(images),
        issame=tuple(bool(flag) for flag in issame),
    )


class VerificationPairDataset(Dataset):
    """Yields ``(left_tensor, right_tensor, same:int)`` for a verification set.

    The tensors use the frozen preprocessing contract, so a model trained with
    :class:`data_pipeline.webface.WebFaceRecordDataset` can be evaluated with
    the very same transform.
    """

    def __init__(
        self,
        source: Union[PathLike, VerificationSet],
        *,
        transform: Transform | None = None,
        name: str | None = None,
    ) -> None:
        self.set = (
            load_verification_set(source, name=name)
            if not isinstance(source, VerificationSet)
            else source
        )
        self.transform = transform or build_transform()
        self.pairs = self.set.pairs()

    @property
    def num_classes(self) -> int:
        """Verification has no classification head; present for interface parity."""

        return 2

    @property
    def labels(self) -> Tuple[int, ...]:
        """``same`` flag per pair, for confusion-matrix style reporting."""

        return tuple(1 if same else 0 for _, _, same in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def _pair_images(self, index: int) -> Tuple[Image.Image, Image.Image]:
        left, right, _ = self.pairs[index]
        return self.set.face(left), self.set.face(right)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor, int]:
        left, right = self._pair_images(index)
        left_tensor = self.transform(left)
        right_tensor = self.transform(right)
        for position, tensor in enumerate((left_tensor, right_tensor)):
            if tensor.shape != (3, *INPUT_SIZE):  # pragma: no cover - guard
                raise VerificationError(
                    f"{self.set.name} pair {index}: tensor {position} has shape "
                    f"{tuple(tensor.shape)}, expected {(3, *INPUT_SIZE)}"
                )
        return left_tensor, right_tensor, int(self.pairs[index][2])
