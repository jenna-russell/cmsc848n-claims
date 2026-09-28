"""What every input-table backend provides: records addressable by row id, a parsed view, patches, writing."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, TypeVar

import pandas as pd

from claimrev.schema import Patch, RemoveRows, SetValues

T = TypeVar("T", bound="Table")


class Table(Protocol):
    columns: tuple[str, ...]

    def __len__(self) -> int:
        """Number of records."""
        ...

    def frame(self) -> pd.DataFrame:
        """Parsed view; the index is the row id that patches refer to."""
        ...

    def apply(self: T, patch: Patch) -> T:
        """Row ids refer to this table; removals renumber the remaining records."""
        ...

    def apply_all(self: T, patches: list[Patch]) -> T:
        ...

    def write(self, path: Path) -> None:
        ...


def apply_all(table: T, patches: list[Patch]) -> T:
    """Apply patches whose row ids all refer to ``table`` (the original): edits first, then removals."""
    for p in patches:
        if isinstance(p, SetValues):
            table = table.apply(p)
    removed = sorted({r for p in patches if isinstance(p, RemoveRows) for r in p.rows})
    return table.apply(RemoveRows(rows=removed)) if removed else table
