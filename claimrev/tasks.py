"""Pilot task registry: DataSciBench prompts plus the data files they need."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from claimrev import data_sources
from claimrev.paths import DATASCIBENCH_DIR, DATA_DIR, REPO_ROOT


class PatchFile(BaseModel):
    """An input file that interventions may edit (delimited text, one record per line)."""

    name: str
    header: bool = True
    columns: list[str] | None = None
    """Column names for header-less files."""
    preamble: int = 0
    """Leading non-data lines kept verbatim (e.g. adult.test's first line)."""


class TaskSpec(BaseModel):
    id: str
    datascibench_id: str
    data_source: str
    patch_files: list[PatchFile]

    def patch_file(self, name: str) -> PatchFile:
        return next(f for f in self.patch_files if f.name == name)

    @property
    def prompt(self) -> str:
        path = DATASCIBENCH_DIR / "data" / self.datascibench_id / "prompt.json"
        return json.loads(path.read_text())["prompt"]

    def data_files(self) -> list[Path]:
        return data_sources.build(self.data_source, DATA_DIR / self.data_source)


def load_tasks(paths: list[Path] | None = None) -> list[TaskSpec]:
    """All tasks from configs/*_tasks.json (pilot tasks first)."""
    paths = paths or sorted((REPO_ROOT / "configs").glob("*_tasks.json"), key=lambda p: p.name != "pilot_tasks.json")
    return [TaskSpec.model_validate(t) for path in paths for t in json.loads(path.read_text())]


def get_task(task_id: str) -> TaskSpec:
    return next(t for t in load_tasks() if t.id == task_id)
