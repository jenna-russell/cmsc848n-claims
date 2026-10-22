"""Filesystem layout. Override locations with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASCIBENCH_DIR = Path(os.environ.get("CLAIMREV_DATASCIBENCH", REPO_ROOT / "external" / "DataSciBench"))
DATA_DIR = Path(os.environ.get("CLAIMREV_DATA", REPO_ROOT / "data"))
RUNS_DIR = Path(os.environ.get("CLAIMREV_RUNS", REPO_ROOT / "runs"))
PROMPTS_DIR = REPO_ROOT / "claimrev" / "prompts"
