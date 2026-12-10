"""Public copies of the datasets that pilot DataSciBench tasks expect.

DataSciBench's own data bundle on Hugging Face is gated. The pilot tasks use
public datasets, so we rebuild the input files each prompt names from their
original public sources. Every builder is deterministic given the download.
"""

from __future__ import annotations

import io
import os
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pandas as pd

UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"
PENGUINS = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata"
PIMA = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
              "exang", "oldpeak", "slope", "ca", "thal", "num"]
ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
              "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
              "hours-per-week", "native-country", "income"]
PIMA_COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
             "DiabetesPedigreeFunction", "Age", "Outcome"]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def heart_disease(dest: Path) -> None:
    """DataSciBench human_9: UCI Heart Disease (Cleveland), with a header row."""
    df = pd.read_csv(io.BytesIO(_get(f"{UCI}/heart-disease/processed.cleveland.data")),
                     header=None, names=HEART_COLS, na_values="?")
    df.to_csv(dest / "heart_disease.csv", index=False)


def penguins(dest: Path) -> None:
    """DataSciBench human_11: Kaggle's penguins_lter.csv / penguins_size.csv layout."""
    (dest / "penguins_lter.csv").write_bytes(_get(f"{PENGUINS}/penguins_raw.csv"))
    size = pd.read_csv(io.BytesIO(_get(f"{PENGUINS}/penguins.csv")))
    size = size.rename(columns={"bill_length_mm": "culmen_length_mm", "bill_depth_mm": "culmen_depth_mm"})
    size["sex"] = size["sex"].str.upper()
    size.drop(columns=["year"]).to_csv(dest / "penguins_size.csv", index=False)


def adult(dest: Path) -> None:
    """DataSciBench human_12: UCI Adult, raw files as named in the prompt."""
    (dest / "adult.data").write_bytes(_get(f"{UCI}/adult/adult.data"))
    (dest / "adult.test").write_bytes(_get(f"{UCI}/adult/adult.test"))


def pima(dest: Path) -> None:
    """DataSciBench csv_excel_32: Pima Indians Diabetes with the prompt's column names."""
    df = pd.read_csv(io.BytesIO(_get(PIMA)), header=None, names=PIMA_COLS)
    df.to_csv(dest / "PimaIndiansdiabetes.csv", index=False)


def credit_default(dest: Path) -> None:
    """DataSciBench human_141: UCI Default of Credit Card Clients (xls)."""
    (dest / "default of credit card clients.xls").write_bytes(
        _get(f"{UCI}/00350/default%20of%20credit%20card%20clients.xls"))


BUILDERS: dict[str, Callable[[Path], None]] = {
    "heart_disease": heart_disease,
    "penguins": penguins,
    "adult": adult,
    "pima": pima,
    "credit_default": credit_default,
}


DSB_DATA = Path(os.environ.get("CLAIMREV_DSB_DATA", "/scratch/jenna/cmsc848n/datascibench/DataSciBench-data"))
"""Local copy of the gated DataSciBench data bundle (huggingface.co/datasets/zd21/DataSciBench)."""


SKIP = {"prompt.json", ".DS_Store"}


def datascibench(task_id: str, dest: Path) -> None:
    """Copy a DataSciBench task's input folder (everything but prompt.json and OS metadata), subfolders included."""
    src = DSB_DATA / task_id
    if not src.is_dir():
        raise FileNotFoundError(f"{src} missing: download zd21/DataSciBench (gated) and set CLAIMREV_DSB_DATA")
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=lambda d, names: [n for n in names if n in SKIP])


BLADE_DATA = Path(os.environ.get("CLAIMREV_BLADE", Path(__file__).resolve().parents[1] / "external" / "BLADE"
                                 / "blade_bench" / "datasets"))
"""Datasets of a BLADE checkout (github.com/behavioral-data/BLADE): ``<name>/data.csv``."""
QRDATA_DATA = Path(os.environ.get("CLAIMREV_QRDATA", Path(__file__).resolve().parents[1] / "external" / "QRData"
                                  / "benchmark" / "data"))
"""The unzipped ``benchmark/data.zip`` of a QRData checkout (github.com/xxxiaol/QRData)."""


def held_out(source: str, dest: Path) -> None:
    """Copy one held-out input file: ``blade:<dataset>`` (its data.csv) or ``qrdata:<file name>``."""
    kind, _, name = source.partition(":")
    src = BLADE_DATA / name / "data.csv" if kind == "blade" else QRDATA_DATA / name
    if not src.is_file():
        raise FileNotFoundError(f"{src} missing: clone the benchmark and set CLAIMREV_BLADE / CLAIMREV_QRDATA")
    shutil.copyfile(src, dest / src.name)


def inputs_in(folder: Path) -> dict[str, Path]:
    """Every file under ``folder`` by its relative path."""
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*")) if p.is_file()}


def build(source: str, dest: Path) -> dict[str, Path]:
    """Input files by relative path. ``source`` is a builder name, ``dsb:<task_id>`` for a DataSciBench task, or ``blade:<dataset>`` /
    ``qrdata:<file>`` for a held-out task."""
    dest.mkdir(parents=True, exist_ok=True)
    if not any(dest.iterdir()):
        if source.startswith("dsb:"):
            datascibench(source.removeprefix("dsb:"), dest)
        elif source.startswith(("blade:", "qrdata:")):
            held_out(source, dest)
        else:
            BUILDERS[source](dest)
    return inputs_in(dest)
