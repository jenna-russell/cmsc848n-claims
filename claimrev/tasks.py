"""Pilot task registry: DataSciBench prompts plus the data files they need."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from claimrev import data_sources
from claimrev.paths import DATASCIBENCH_DIR, DATA_DIR, REPO_ROOT


Inputs = dict[str, Path]
"""A task's input files by path relative to its input folder (e.g. "heart+disease/processed.va.data")."""


class PatchFile(BaseModel):
    """An input file that interventions may edit: delimited text (one record per line), one Excel worksheet, or a
    .npy array (see claimrev.tables)."""

    name: str
    """Path relative to the task's input folder."""
    header: bool = True
    columns: list[str] | None = None
    """Column names for header-less files."""
    preamble: int = 0
    """Leading non-data lines (rows, in a worksheet) kept verbatim (e.g. adult.test's first line)."""
    delimiter: str = ","
    sheet: str | None = None
    """Excel worksheet to edit (default: the first)."""


class TaskSpec(BaseModel):
    id: str
    datascibench_id: str = ""
    data_source: str
    patch_files: list[PatchFile]
    prompt_text: str | None = None
    """The task prompt itself, for tasks that do not come from DataSciBench (the held-out BLADE and QRData tasks)."""

    def patch_file(self, name: str) -> PatchFile:
        return next(f for f in self.patch_files if f.name == name)

    @property
    def prompt(self) -> str:
        if self.prompt_text is not None:
            return self.prompt_text
        path = DATASCIBENCH_DIR / "data" / self.datascibench_id / "prompt.json"
        return json.loads(path.read_text())["prompt"]

    def inputs(self) -> Inputs:
        return data_sources.build(self.data_source, DATA_DIR / self.data_source)


def load_tasks(paths: list[Path] | None = None) -> list[TaskSpec]:
    """All tasks from configs/*_tasks.json (pilot tasks first)."""
    paths = paths or sorted((REPO_ROOT / "configs").glob("*_tasks.json"), key=lambda p: p.name != "pilot_tasks.json")
    return [TaskSpec.model_validate(t) for path in paths for t in json.loads(path.read_text())]


def get_task(task_id: str) -> TaskSpec:
    return next(t for t in load_tasks() if t.id == task_id)
