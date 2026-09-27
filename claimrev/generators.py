"""Candidate interventions for one task.

Generators propose corrections of each kind at several severities. Whether a
candidate turns out to be null, numbers-only, or conclusion-flipping is decided
later by re-running the reference analysis, not assumed here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from claimrev.schema import Intervention, InterventionKind, RemoveRows, SetValues
from claimrev.tables import TextTable


def used_columns(analysis_py: Path, columns: tuple[str, ...]) -> list[str]:
    """Columns named by a string literal in the analysis code."""
    literals = {n.value for n in ast.walk(ast.parse(analysis_py.read_text()))
                if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return [c for c in columns if c in literals]


def _fmt(values: pd.Series, like: pd.Series) -> list[str]:
    integral = pd.api.types.is_integer_dtype(like) or bool((like.dropna() % 1 == 0).all())
    return [str(int(round(v))) if integral else f"{v:.6g}" for v in values]


def candidates(table: TextTable, file: str, analysis_py: Path, seed: int = 0) -> list[Intervention]:
    df = table.frame()
    rng = np.random.default_rng(seed)
    used = used_columns(analysis_py, table.columns)
    numeric = [c for c in used if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 10]
    categorical = [c for c in used if 2 <= df[c].nunique() <= 8]
    out: list[Intervention] = []

    def add(kind: InterventionKind, gen: str, changelog: str, patch: RemoveRows | SetValues) -> None:
        out.append(Intervention(id=f"{gen}", kind=kind, file=file, changelog=changelog, patch=patch, generator=gen))

    for frac in (0.05, 0.2):
        rows = sorted(rng.choice(len(df), size=max(1, int(frac * len(df))), replace=False).tolist())
        add(InterventionKind.REMOVE_RECORDS, f"drop_random_{int(frac * 100)}pct",
            f"{len(rows)} records in {file} were found to be test entries and have been removed.", RemoveRows(rows=rows))

    for col in categorical:
        for level in df[col].value_counts().index[:2]:
            idx = df.index[df[col] == level]
            rows = sorted(rng.choice(idx, size=max(1, len(idx) // 2), replace=False).tolist())
            add(InterventionKind.REMOVE_RECORDS, f"dedup_{col}={level}",
                f"{len(rows)} records with {col} = {level} were duplicate entries and have been removed.",
                RemoveRows(rows=rows))

    for col in numeric:
        top = df[col].nlargest(max(1, int(0.03 * len(df)))).index
        add(InterventionKind.REMOVE_RECORDS, f"drop_extreme_{col}",
            f"{len(top)} records with implausibly high {col} were data-entry errors and have been removed.",
            RemoveRows(rows=sorted(top.tolist())))
        for frac in (0.1, 0.3):
            idx = sorted(rng.choice(df.index[df[col].notna()], size=max(1, int(frac * len(df))), replace=False).tolist())
            add(InterventionKind.CORRECT_VALUE, f"unit_{col}_{int(frac * 100)}pct",
                f"{len(idx)} values of {col} had been recorded at double their true value and have been halved.",
                SetValues(column=col, rows=idx, values=_fmt(df.loc[idx, col] / 2, df[col])))

    for col in categorical:
        levels = df[col].dropna().unique().tolist()
        major = df[col].value_counts().index[0]
        for frac in (0.1, 0.25):
            idx = df.index[df[col] == major]
            rows = sorted(rng.choice(idx, size=max(1, int(frac * len(idx))), replace=False).tolist())
            new = [str(rng.choice([l for l in levels if l != major])) for _ in rows]
            new = [v[:-2] if v.endswith(".0") else v for v in new]
            add(InterventionKind.CORRECT_VALUE, f"relabel_{col}_{int(frac * 100)}pct",
                f"{len(rows)} records had {col} mislabeled as {major}; their labels have been corrected.",
                SetValues(column=col, rows=rows, values=new))

    for col in [c for c in table.columns if c not in used and df[c].notna().any()][:1]:
        perm = rng.permutation(len(df)).tolist()
        vals = df[col].astype("string").fillna("?").tolist()
        add(InterventionKind.NULL, f"null_{col}",
            f"The {col} column in {file} was re-exported from the source system with corrected values.",
            SetValues(column=col, rows=list(range(len(df))), values=[vals[i] for i in perm]))
    return out
