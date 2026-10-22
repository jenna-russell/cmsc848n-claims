"""Cell-level editing of one worksheet in an Excel workbook.

The patched sheet's records are rewritten from the edited values; header rows, other sheets and (for .xlsx)
workbook structure and styles are kept. Formulas are written as their cached values. .xlsx files are edited with
openpyxl, legacy .xls files are rewritten cell by cell with xlwt (values, types and date formats only). Whether a
rewrite is transparent to an analysis is checked per task before any correction is labelled
(claimrev.stages.intervene.check_writer).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import openpyxl
import pandas as pd
import xlrd
import xlwt

from claimrev.schema import Patch, RemoveRows, Scalar
from claimrev.tables.base import apply_all

if TYPE_CHECKING:
    from claimrev.tasks import PatchFile

Cell = float | int | str | bool | dt.datetime | None
Record = tuple[Cell, ...]


def _xls_value(cell: xlrd.sheet.Cell, datemode: int) -> Cell:
    if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR):
        return None
    if cell.ctype == xlrd.XL_CELL_DATE:
        return xlrd.xldate_as_datetime(cell.value, datemode)
    if cell.ctype == xlrd.XL_CELL_BOOLEAN:
        return bool(cell.value)
    return cell.value


def _read_grid(path: Path, sheet: str | None) -> tuple[str, list[Record]]:
    if path.suffix.lower() == ".xls":
        book = xlrd.open_workbook(path)
        sh = book.sheet_by_name(sheet) if sheet else book.sheet_by_index(0)
        return sh.name, [tuple(_xls_value(c, book.datemode) for c in sh.row(r)) for r in range(sh.nrows)]
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    ws.reset_dimensions()  # stored dimensions can be wrong; read every row that exists
    grid = [tuple(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    return ws.title, grid


def _coerce(value: Scalar, like: Cell) -> Cell:
    """A patch value (generators format numbers as text) in the type of the cell it replaces."""
    if value is None or value in ("", "?"):
        return None
    if isinstance(like, bool) or isinstance(value, bool):
        return value if isinstance(value, bool) else str(value).lower() in ("true", "1")
    if isinstance(like, dt.datetime):
        try:
            return pd.Timestamp(str(value)).to_pydatetime()
        except ValueError:
            return str(value)
    if isinstance(like, (int, float)) or like is None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        return int(number) if isinstance(like, int) and number.is_integer() else number
    return str(value)


@dataclass(frozen=True, eq=False)
class ExcelTable:
    source: Path
    sheet: str
    first_row: int
    """0-based sheet row of the first record."""
    columns: tuple[str, ...]
    records: tuple[Record, ...]

    @classmethod
    def load(cls, path: Path, spec: PatchFile) -> ExcelTable:
        """``spec.preamble`` rows precede the header row (or the records, without a header)."""
        sheet, grid = _read_grid(path, spec.sheet)
        if spec.header:
            columns = tuple(str(c).strip() if c is not None else f"Unnamed: {i}" for i, c in enumerate(grid[spec.preamble]))
            first = spec.preamble + 1
        else:
            columns, first = tuple(spec.columns or ()), spec.preamble
        width = len(columns)
        body = [tuple((list(r) + [None] * width)[:width]) for r in grid[first:]]
        while body and all(v is None for v in body[-1]):
            body.pop()
        return cls(path, sheet, first, columns, tuple(body))

    def __len__(self) -> int:
        return len(self.records)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([list(r) for r in self.records], columns=list(self.columns)).infer_objects()

    def apply(self, patch: Patch) -> ExcelTable:
        if isinstance(patch, RemoveRows):
            drop = set(patch.rows)
            return replace(self, records=tuple(r for i, r in enumerate(self.records) if i not in drop))
        col = self.columns.index(patch.column)
        records = list(self.records)
        for i, value in zip(patch.rows, patch.values, strict=True):
            row = list(records[i])
            row[col] = _coerce(value, row[col])
            records[i] = tuple(row)
        return replace(self, records=tuple(records))

    def apply_all(self, patches: list[Patch]) -> ExcelTable:
        return apply_all(self, patches)

    def write(self, path: Path) -> None:
        (self._write_xls if self.source.suffix.lower() == ".xls" else self._write_xlsx)(path)

    def _write_xlsx(self, path: Path) -> None:
        wb = openpyxl.load_workbook(self.source, data_only=True)
        ws = wb[self.sheet]
        top = self.first_row + 1  # openpyxl rows are 1-based
        formats = [ws.cell(row=top, column=c + 1).number_format for c in range(len(self.columns))]
        old_rows = ws.max_row - self.first_row
        for k, record in enumerate(self.records):
            for c, v in enumerate(record):
                cell = ws.cell(row=top + k, column=c + 1)
                if cell.value != v:
                    cell.value = v
                    cell.number_format = formats[c]
        if old_rows > len(self.records):
            ws.delete_rows(top + len(self.records), amount=old_rows - len(self.records))
        wb.save(path)

    def _write_xls(self, path: Path) -> None:
        book = xlrd.open_workbook(self.source)
        out = xlwt.Workbook()
        date_style = xlwt.easyxf(num_format_str="yyyy-mm-dd hh:mm:ss")
        for sh in book.sheets():
            grid = [tuple(_xls_value(c, book.datemode) for c in sh.row(r)) for r in range(sh.nrows)]
            if sh.name == self.sheet:
                grid = grid[: self.first_row] + list(self.records)
            ws = out.add_sheet(sh.name, cell_overwrite_ok=True)
            for r, row in enumerate(grid):
                for c, v in enumerate(row):
                    if isinstance(v, dt.datetime):
                        ws.write(r, c, v, date_style)
                    elif v is not None:
                        ws.write(r, c, v)
        out.save(str(path))
