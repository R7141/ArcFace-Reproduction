"""PyTorch Dataset over the InsightFace RecordIO training bundle.

``data_pipeline.CasiaWebFaceDataset`` reads ``<root>/<identity>/<image>``.  This
module covers the other distribution format of the same corpus: the InsightFace
``faces_webface_112x112`` bundle, where every JPEG is packed into ``train.rec``.

Both Datasets are interchangeable:

====================  ==========================================
                      ``WebFaceRecordDataset``
input                 ``train.rec`` + ``train.idx`` + ``train.lst``
``__getitem__``       ``(tensor[3,112,112], label:int)``
with ``return_identity``  ``(tensor, label, identity:str)``
preprocessing         :func:`data_pipeline.preprocessing.build_transform`
``num_classes``       ``len(class_to_idx)`` = 10,572 for the shipped bundle
DataLoader            :func:`data_pipeline.dataset.build_dataloader`
====================  ==========================================

No ``models/`` code, no Stage 2 module and no training loop is touched here.
"""

from __future__ import annotations

from array import array
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple, Union

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .manifest import DataPipelineError, file_sha256
from .preprocessing import INPUT_SIZE, build_transform
from .recordio import RecordIOReader
from .train_list import (
    LstEntry,
    annotated_entries,
    build_class_mapping,
    check_label_consistency,
    read_train_lst,
)

__all__ = [
    "ImageShapeError",
    "WebFaceAlignmentError",
    "WebFaceRecordDataset",
]

Transform = Callable[[Image.Image], Tensor]
PathLike = Union[str, Path]


class WebFaceAlignmentError(DataPipelineError):
    """``train.rec`` and ``train.lst`` cannot be aligned."""


class ImageShapeError(DataPipelineError):
    """A decoded image does not match the frozen 112x112 contract."""


class WebFaceRecordDataset(Dataset):
    """Dataset over ``train.rec`` aligned with the ``train.lst`` listing.

    Parameters
    ----------
    root:
        Directory holding ``train.rec``, ``train.idx`` and ``train.lst``.
    transform:
        Image -> tensor.  Defaults to the frozen contract transform
        (RGB, resize 112x112, /255, mean=std=0.5).
    return_identity:
        Also return the identity folder name.
    strict_alignment:
        Verify up front that the listing's annotated rows and the rec's image
        records describe the same number of images, that the last image record
        is still an image, that the next record is not, and that every annotated
        row's ``label`` equals the frozen mapping.  Raise
        :class:`WebFaceAlignmentError` otherwise.
    allow_resize:
        Permit a non-112x112 JPEG (resized by the transform).  Off by default so
        a mis-wired bundle fails loudly instead of silently rescaling.
    rec_path / idx_path / lst_path:
        Optional explicit paths.  Default to ``<root>/train.rec``,
        ``<root>/train.idx`` and ``<root>/train.lst``; the factory uses these
        overrides when the YAML config points at a differently named bundle.
    """

    def __init__(
        self,
        root: PathLike,
        *,
        transform: Transform | None = None,
        return_identity: bool = False,
        strict_alignment: bool = True,
        allow_resize: bool = False,
        rec_path: PathLike | None = None,
        idx_path: PathLike | None = None,
        lst_path: PathLike | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise WebFaceAlignmentError(f"dataset root not found: {self.root}")

        self.rec_path = Path(rec_path) if rec_path is not None else self.root / "train.rec"
        self.idx_path = Path(idx_path) if idx_path is not None else self.root / "train.idx"
        self.lst_path = Path(lst_path) if lst_path is not None else self.root / "train.lst"
        for path in (self.rec_path, self.idx_path, self.lst_path):
            if not path.is_file():
                raise FileNotFoundError(f"dataset file not found: {path}")

        # Fingerprint the listing while it is being loaded.  It is retained
        # through pickling so a worker that lazily rebuilds entries can prove
        # it is reading the same file the labels were built from.
        self._lst_sha256: str = file_sha256(self.lst_path)
        entries = read_train_lst(self.lst_path)
        image_entries = annotated_entries(entries)
        if not image_entries:
            raise WebFaceAlignmentError(
                f"{self.lst_path}: no annotated rows, nothing to train on"
            )

        class_to_idx: Dict[str, int] = build_class_mapping(entries)
        self.class_to_idx: Dict[str, int] = class_to_idx
        # ``build_class_mapping`` sorts identities and assigns 0..C-1, so the
        # identity of label ``i`` is exactly the i-th inserted mapping key.
        identities = [""] * len(class_to_idx)
        for identity, label in class_to_idx.items():
            identities[label] = identity
        self._identities: Tuple[str, ...] = tuple(identities)
        # Per-sample labels are the only large column needed by ``__getitem__``.
        self._labels = array("i", (class_to_idx[entry.identity] for entry in image_entries))
        # ``entries`` / ``image_entries`` stay available as properties but are
        # dropped from the pickle and rebuilt from ``train.lst`` on demand.
        self._entries: List[LstEntry] | None = entries
        self._image_entries: List[LstEntry] | None = image_entries

        self.transform: Transform = transform or build_transform()
        self.return_identity = return_identity
        self.allow_resize = allow_resize

        self.reader = RecordIOReader(self.rec_path, self.idx_path)

        if strict_alignment:
            self._verify_alignment()
            mismatches = check_label_consistency(entries, class_to_idx)
            if mismatches:
                first = mismatches[0]
                raise WebFaceAlignmentError(
                    f"{self.lst_path}: {len(mismatches)} row(s) disagree with the "
                    f"frozen class mapping, first at line {first[0]} "
                    f"(label={first[1]}, expected={first[2]})"
                )

    # -- lazily rebuilt listing views --------------------------------------
    def _load_listing(self) -> None:
        """Rebuild ``entries`` / ``image_entries`` after pickling.

        The worker only calls this from debug/metadata APIs.  It refuses to
        return metadata if ``train.lst`` changed, so a stale listing can never
        silently disagree with the frozen ``_labels`` used by ``__getitem__``.
        Both caches are assigned only after every check succeeds.
        """

        try:
            current = file_sha256(self.lst_path)
        except OSError as exc:
            raise WebFaceAlignmentError(
                f"{self.lst_path}: cannot verify listing after unpickling: {exc}"
            ) from exc
        if current != self._lst_sha256:
            raise WebFaceAlignmentError(
                f"{self.lst_path}: train.lst changed since the dataset was "
                f"created (sha256 {current[:12]}... != "
                f"{self._lst_sha256[:12]}...); refusing to return stale metadata"
            )

        entries = read_train_lst(self.lst_path)
        image_entries = annotated_entries(entries)
        if len(image_entries) != len(self._labels):
            raise WebFaceAlignmentError(
                f"{self.lst_path}: rebuilt {len(image_entries)} annotated rows "
                f"but the dataset holds {len(self._labels)} labels"
            )
        self._entries = entries
        self._image_entries = image_entries

    @property
    def entries(self) -> List[LstEntry]:
        """Every parsed ``train.lst`` row (rebuilt after unpickling)."""

        if self._entries is None:
            self._load_listing()
        return self._entries

    @property
    def image_entries(self) -> List[LstEntry]:
        """Annotated rows, in dataset order (rebuilt after unpickling)."""

        if self._image_entries is None:
            self._load_listing()
        return self._image_entries

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # 494k LstEntry objects are ~120 MiB; workers only need the compact
        # label column plus the paths.  ``sample_record``/``entries`` reparse
        # ``train.lst`` lazily in the worker when actually requested.
        state["_entries"] = None
        state["_image_entries"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    # -- alignment ---------------------------------------------------------
    def _verify_alignment(self) -> None:
        expected = len(self.image_entries)
        actual = len(self.reader)

        if actual < expected:
            raise WebFaceAlignmentError(
                f"{self.rec_path} holds only {actual} records but "
                f"{self.lst_path} lists {expected} annotated rows"
            )

        # The shipped bundle stores every image first, then one 8-byte
        # placeholder record per identity.  Two probes pin that boundary.
        last_image = self.reader.is_image(expected - 1)
        if not last_image:
            raise WebFaceAlignmentError(
                f"{self.rec_path}: record {expected - 1} is not an image while "
                f"{self.lst_path} lists {expected} annotated rows"
            )
        if actual > expected:
            if self.reader.is_image(expected):
                raise WebFaceAlignmentError(
                    f"{self.rec_path}: record {expected} is an image but "
                    f"{self.lst_path} only has {expected} annotated rows "
                    f"({actual} records in total)"
                )
            # Everything after the image block is a placeholder record; the
            # exact count is a property of the bundle, not of this contract, so
            # only the "no image after the boundary" rule is enforced here.
            return
        if actual != expected:
            raise WebFaceAlignmentError(
                f"{self.rec_path} holds {actual} records but {self.lst_path} "
                f"lists {expected} annotated rows"
            )

    # -- dataset -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self._labels)

    @property
    def num_classes(self) -> int:
        """Number of identities in the frozen mapping."""

        return len(self.class_to_idx)

    @property
    def labels(self) -> Tuple[int, ...]:
        """Labels of every indexable record, in dataset order."""

        return tuple(int(value) for value in self._labels)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "WebFaceRecordDataset":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _normalise_index(self, index: int) -> int:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"index must be int, got {type(index).__name__}")
        if index < 0:
            index += len(self._labels)
        if not 0 <= index < len(self._labels):
            raise IndexError(
                f"index out of range for {len(self._labels)} records: {index}"
            )
        return index

    def sample_record(self, index: int) -> Dict[str, object]:
        """Debug metadata for ``index`` without decoding the image.

        After unpickling, this reparses ``train.lst`` once to rebuild the
        ``LstEntry`` view; ``__getitem__`` never needs that parse.
        """

        index = self._normalise_index(index)
        entry = self.image_entries[index]
        return {
            "index": index,
            "record_sequence": self.reader.header(index).sequence,
            "source_path": entry.source_path,
            "identity": entry.identity,
            "label": int(self._labels[index]),
            "lst_line": entry.line_no,
        }

    def _decode(self, index: int) -> Image.Image:
        index = self._normalise_index(index)
        jpeg = self.reader.read_image(index)
        try:
            with Image.open(BytesIO(jpeg)) as image:
                rgb = image.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - needs the record index
            raise ImageShapeError(
                f"record {index}: JPEG in {self.rec_path} failed to decode: {exc}"
            ) from exc

        if rgb.size != INPUT_SIZE and not self.allow_resize:
            raise ImageShapeError(
                f"record {index}: decoded size {rgb.size}, expected {INPUT_SIZE}. "
                "Pass allow_resize=True only if you deliberately want to rescale."
            )
        return rgb

    def __getitem__(self, index: int) -> Tuple[Tensor, ...]:
        index = self._normalise_index(index)
        rgb = self._decode(index)
        tensor = self.transform(rgb)
        if tensor.shape != (3, *INPUT_SIZE):  # pragma: no cover - contract guard
            raise ImageShapeError(
                f"record {index}: transform produced {tuple(tensor.shape)}, "
                f"expected {(3, *INPUT_SIZE)}"
            )
        label = int(self._labels[index])
        if self.return_identity:
            return tensor, label, self._identities[label]
        return tensor, label
