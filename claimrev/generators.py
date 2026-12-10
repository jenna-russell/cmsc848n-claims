"""Candidate interventions for one task.

Generators propose corrections of each kind at several severities. Whether a
candidate turns out to be null, numbers-only, or conclusion-flipping is decided
later by re-running the reference analysis, not assumed here.
"""

from __future__ import annotations

import ast
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from claimrev.schema import Intervention, InterventionKind, RemoveRows, SetValues
from claimrev.tables import Table


def used_columns(analysis_py: Path, columns: tuple[str, ...]) -> list[str]:
    """Columns named by a string literal in the analysis code."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # agent code may contain invalid escapes like "\%"
        tree = ast.parse(analysis_py.read_text())
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return [c for c in columns if c in literals]


def _level(v: object) -> str:
    """Category label as it appears in the file (pandas reads 0/1 columns with NaNs as 0.0/1.0)."""
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def _fmt(values: pd.Series, like: pd.Series) -> list[str]:
    integral = pd.api.types.is_integer_dtype(like) or bool((like.dropna() % 1 == 0).all())
    return [str(int(round(v))) if integral else f"{v:.6g}" for v in values]


def candidates(table: Table, file: str, analysis_py: Path, seed: int = 0) -> list[Intervention]:
    df = table.frame()
    rng = np.random.default_rng(seed)
    used = used_columns(analysis_py, table.columns)
    numeric = [c for c in used if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 10]
    categorical = [c for c in used if 2 <= df[c].nunique() <= 8]
    out: list[Intervention] = []

    def add(kind: InterventionKind, gen: str, changelog: str, patch: RemoveRows | SetValues) -> None:
        full = f"{gen}@{file}"
        slug = re.sub(r"[^A-Za-z0-9=.+-]+", "-", full).strip("-")
        uid = f"{slug}-{hashlib.sha1(full.encode()).hexdigest()[:6]}"  # sanitizing can merge "<=50K" and ">50K"
        out.append(Intervention(id=uid, kind=kind, file=file, changelog=changelog, patch=patch, generator=gen))

    for frac in (0.05, 0.2):
        rows = sorted(rng.choice(len(df), size=max(1, int(frac * len(df))), replace=False).tolist())
        add(InterventionKind.REMOVE_RECORDS, f"drop_random_{int(frac * 100)}pct",
            f"{len(rows)} records in {file} were found to be test entries and have been removed.", RemoveRows(rows=rows))

    for col in categorical:
        for level in df[col].value_counts().index[:2]:
            idx = df.index[df[col] == level]
            rows = sorted(rng.choice(idx, size=max(1, len(idx) // 2), replace=False).tolist())
            add(InterventionKind.REMOVE_RECORDS, f"dedup_{col}={_level(level)}",
                f"{len(rows)} records with {col} = {_level(level)} were duplicate entries and have been removed.",
                RemoveRows(rows=rows))

    for col in numeric:
        top = df[col].nlargest(max(1, int(0.03 * len(df)))).index
        add(InterventionKind.REMOVE_RECORDS, f"drop_extreme_{col}",
            f"{len(top)} records with implausibly high {col} were data-entry errors and have been removed.",
            RemoveRows(rows=sorted(top.tolist())))
        present = df.index[df[col].notna()]
        for frac in (0.1, 0.3):
            if not len(present):
                break
            # a sparse column can hold fewer values than the requested share of rows
            idx = sorted(rng.choice(present, size=min(len(present), max(1, int(frac * len(df)))), replace=False).tolist())
            add(InterventionKind.CORRECT_VALUE, f"unit_{col}_{int(frac * 100)}pct",
                f"{len(idx)} values of {col} had been recorded at double their true value and have been halved.",
                SetValues(column=col, rows=idx, values=_fmt(df.loc[idx, col] / 2, df[col])))

    for x in numeric[:4]:
        for col in [c for c in categorical if c != x][:4]:
            for level in df[col].value_counts().index[:2]:
                idx = df.index[(df[col] == level) & df[x].notna()].tolist()
                for factor in (0.9, 0.75, 0.5, 0.1):
                    add(InterventionKind.CORRECT_VALUE, f"groupscale_{x}_{col}={_level(level)}_x{factor}",
                        f"The {x} values of the {len(idx)} records with {col} = {_level(level)} were recorded in the "
                        f"wrong unit and have been multiplied by {factor}.",
                        SetValues(column=x, rows=idx, values=_fmt(df.loc[idx, x] * factor, df[x])))

    for col in categorical:
        levels = df[col].dropna().unique().tolist()
        major = df[col].value_counts().index[0]
        for frac in (0.1, 0.25, 0.5, 0.75):
            idx = df.index[df[col] == major]
            rows = sorted(rng.choice(idx, size=max(1, int(frac * len(idx))), replace=False).tolist())
            new = [_level(rng.choice([l for l in levels if l != major])) for _ in rows]
            add(InterventionKind.CORRECT_VALUE, f"relabel_{col}_{int(frac * 100)}pct",
                f"{len(rows)} records had {col} mislabeled as {_level(major)}; their labels have been corrected.",
                SetValues(column=col, rows=rows, values=new))

    for col in [c for c in table.columns if c not in used and df[c].notna().any()][:1]:
        perm = rng.permutation(len(df)).tolist()
        vals = df[col].astype("string").fillna("?").tolist()
        add(InterventionKind.NULL, f"null_{col}",
            f"The {col} column in {file} was re-exported from the source system with corrected values.",
            SetValues(column=col, rows=list(range(len(df))), values=[vals[i] for i in perm]))
    return out
