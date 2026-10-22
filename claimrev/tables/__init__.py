"""Input tables that corrections edit: delimited text, Excel worksheets, NumPy arrays."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from claimrev.tables.base import Table, apply_all
from claimrev.tables.excel import ExcelTable
from claimrev.tables.npy import NpyTable
from claimrev.tables.text import TextTable

if TYPE_CHECKING:
    from claimrev.tasks import PatchFile

__all__ = ["ExcelTable", "NpyTable", "Table", "TextTable", "apply_all", "load_table"]


def load_table(path: Path, spec: PatchFile) -> Table:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return ExcelTable.load(path, spec)
    if suffix == ".npy":
        return NpyTable.load(path, spec)
    return TextTable.load(path, spec)
