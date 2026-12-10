"""Write configs/heldout_tasks.json: held-out tasks from BLADE and QRData, which no method saw during development.

BLADE (github.com/behavioral-data/BLADE): every dataset except ``toy``, with its first research question.
QRData (github.com/xxxiaol/QRData): data files chosen by a fixed rule, before any analysis is run:
single-file questions only, at least 3 questions on the file, a plain comma-separated file with a header,
200 to 20,000 rows and at least 5 columns; one file per family (names that differ only in a trailing number,
such as ihdp_0 ... ihdp_9, count as one family); the first N_QRDATA such files in alphabetical order.
The prompt is the file's description plus the benchmark's own questions about it.

Usage: uv run python scripts/make_heldout_tasks.py   (needs external/BLADE and external/QRData/benchmark/data)
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import pandas as pd

from claimrev.data_sources import BLADE_DATA, QRDATA_DATA
from claimrev.paths import REPO_ROOT

N_QRDATA = 12
MAX_QUESTIONS = 6  # of the benchmark's questions about a file, in its own order
REPORT = ("Analyse the data to answer this, report the statistics and tests your conclusions rest on, "
          "and say how strong the evidence is.")


def blade_tasks() -> list[dict]:
    tasks = []
    for folder in sorted(p for p in BLADE_DATA.iterdir() if (p / "data.csv").is_file() and p.name != "toy"):
        info = json.loads((folder / "info.json").read_text())
        desc = info["data_desc"]
        fields = "\n".join(f"- {f['column']}: {f['properties'].get('description', '')}".rstrip(": ")
                           for f in desc.get("fields", []))
        prompt = (f"Research question: {info['research_questions'][0].strip()}\n{REPORT}\n\n"
                  f"The data is in data.csv.\n{desc.get('dataset_description', '').strip()}\n\nColumns:\n{fields}")
        tasks.append({"id": f"blade_{folder.name}", "data_source": f"blade:{folder.name}",
                      "patch_files": [{"name": "data.csv"}], "prompt_text": prompt})
    return tasks


def qrdata_tasks() -> list[dict]:
    questions = json.loads((QRDATA_DATA.parent / "QRData.json").read_text())
    by_file: dict[str, list[dict]] = collections.defaultdict(list)
    for q in questions:
        if len(q["data_files"]) == 1:
            by_file[q["data_files"][0]].append(q)
    tasks, families = [], set()
    for name in sorted(by_file):
        qs = by_file[name]
        family = re.sub(r"[_-]?\d+$", "", Path(name).stem)
        if len(qs) < 3 or not name.endswith(".csv") or family in families:
            continue
        try:
            df = pd.read_csv(QRDATA_DATA / name)
        except Exception:  # noqa: BLE001  (not a plain comma-separated file)
            continue
        if not (200 <= len(df) <= 20000 and df.shape[1] >= 5):
            continue
        families.add(family)
        asked = "\n".join(f"- {q['question'].strip()}" for q in qs[:MAX_QUESTIONS])
        prompt = (f"{qs[0]['data_description'].strip()}\n\nWrite a short analysis report on {name} that covers these "
                  f"questions:\n{asked}\n\n{REPORT}")
        stem = Path(name).stem.lower().replace("-", "_").replace(".", "_")
        tasks.append({"id": f"qrdata_{stem}", "data_source": f"qrdata:{name}",
                      "patch_files": [{"name": name}], "prompt_text": prompt})
        if len(tasks) == N_QRDATA:
            break
    return tasks


if __name__ == "__main__":
    tasks = blade_tasks() + qrdata_tasks()
    out = REPO_ROOT / "configs" / "heldout_tasks.json"
    out.write_text(json.dumps(tasks, indent=2) + "\n")
    print(f"wrote {len(tasks)} tasks to {out}: " + ", ".join(t["id"] for t in tasks))
