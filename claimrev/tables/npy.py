"""Row-level editing of NumPy .npy arrays: records are entries along the first axis."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from claimrev.schema import Patch, RemoveRows
from claimrev.tables.base import apply_all

if TYPE_CHECKING:
    from claimrev.tasks import PatchFile


@dataclass(frozen=True, eq=False)
class NpyTable:
    array: np.ndarray
    columns: tuple[str, ...]

    @classmethod
    def load(cls, path: Path, spec: PatchFile) -> NpyTable:
        array = np.load(path, allow_pickle=False)
        if array.ndim not in (1, 2):
            raise ValueError(f"{path.name}: only 1-D and 2-D arrays are patchable (ndim={array.ndim})")
        columns = ("value",) if array.ndim == 1 else tuple(f"c{i}" for i in range(array.shape[1]))
        return cls(array, tuple(spec.columns or columns))

    def __len__(self) -> int:
        return len(self.array)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.array.reshape(len(self.array), -1), columns=list(self.columns))

    def apply(self, patch: Patch) -> NpyTable:
        if isinstance(patch, RemoveRows):
            return replace(self, array=np.delete(self.array, patch.rows, axis=0))
        array = self.array.copy()
        values = np.asarray(patch.values).astype(array.dtype)
        if array.ndim == 1:
            array[patch.rows] = values
        else:
            array[patch.rows, self.columns.index(patch.column)] = values
        return replace(self, array=array)

    def apply_all(self, patches: list[Patch]) -> NpyTable:
        return apply_all(self, patches)

    def write(self, path: Path) -> None:
        with path.open("wb") as fh:  # np.save(path) would append .npy to other names
            np.save(fh, self.array, allow_pickle=False)
