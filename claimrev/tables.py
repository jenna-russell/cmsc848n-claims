"""Line-level editing of delimited text tables.

Interventions must change only the records they target, so the corrected file
is byte-identical to the original except for removed or edited lines.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from claimrev.schema import Patch, RemoveRows, SetValues

if TYPE_CHECKING:
    from claimrev.tasks import PatchFile


@dataclass(frozen=True)
class TextTable:
    preamble: tuple[str, ...]
    header: str | None
    rows: tuple[str, ...]
    trailer: tuple[str, ...]
    columns: tuple[str, ...]
    eol: str = "\n"
    final_eol: bool = True

    @classmethod
    def read(cls, path: Path, header: bool, columns: list[str] | None = None, preamble: int = 0) -> TextTable:
        with path.open(newline="") as fh:  # keep the file's own line terminators
            text = fh.read()
        eol = "\r\n" if "\r\n" in text else "\n"
        final_eol = text.endswith(eol)
        all_lines = (text[: -len(eol)] if final_eol else text).split(eol)
        pre, lines = tuple(all_lines[:preamble]), all_lines[preamble:]
        head = lines[0] if header else None
        body = lines[1:] if header else lines
        n = len(body)
        while n and not body[n - 1].strip():
            n -= 1
        names = columns or [n.lstrip("\ufeff") for n in next(csv.reader([head or ""], skipinitialspace=True))]
        return cls(pre, head, tuple(body[:n]), tuple(body[n:]), tuple(names), eol, final_eol)

    @classmethod
    def load(cls, path: Path, spec: PatchFile) -> TextTable:
        return cls.read(path, spec.header, spec.columns, spec.preamble)

    def frame(self) -> pd.DataFrame:
        """Parsed view; the index is the row id that patches refer to."""
        return pd.read_csv(io.StringIO("\n".join(self.rows)), header=None, names=list(self.columns),
                           skipinitialspace=True, na_values=["?"])

    def apply(self, patch: Patch) -> TextTable:
        if isinstance(patch, RemoveRows):
            drop = set(patch.rows)
            return replace(self, rows=tuple(r for i, r in enumerate(self.rows) if i not in drop))
        return replace(self, rows=self._set_values(patch))

    def apply_all(self, patches: list[Patch]) -> TextTable:
        """Apply several patches whose row ids all refer to this (original) table: edits first, then removals."""
        table = self
        for p in patches:
            if isinstance(p, SetValues):
                table = table.apply(p)
        removed = sorted({r for p in patches if isinstance(p, RemoveRows) for r in p.rows})
        return table.apply(RemoveRows(rows=removed)) if removed else table

    def _set_values(self, patch: SetValues) -> tuple[str, ...]:
        col = self.columns.index(patch.column)
        rows = list(self.rows)
        for i, value in zip(patch.rows, patch.values, strict=True):
            fields = next(csv.reader([rows[i]]))
            lead = fields[col][: len(fields[col]) - len(fields[col].lstrip())]
            fields[col] = lead + ("" if value is None else str(value))
            buf = io.StringIO()
            csv.writer(buf, lineterminator="").writerow(fields)
            rows[i] = buf.getvalue()
        return tuple(rows)

    def write(self, path: Path) -> None:
        lines = [*self.preamble, *([self.header] if self.header is not None else []), *self.rows, *self.trailer]
        with path.open("w", newline="") as fh:
            fh.write(self.eol.join(lines) + (self.eol if self.final_eol else ""))
