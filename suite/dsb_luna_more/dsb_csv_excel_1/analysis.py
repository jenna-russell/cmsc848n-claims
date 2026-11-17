from pathlib import Path
import json
import shutil
import stat
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "source.xlsx"
TARGET = BASE / "target.xlsx"
RESULTS = BASE / "results.json"


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def main():
    source_wb = load_workbook(SOURCE, data_only=True)
    source_ws = source_wb["sheet1"]
    if source_ws.max_row < 2:
        raise ValueError("sheet1 must contain a second row for the column G threshold")

    baseline_g = source_ws.cell(row=2, column=7).value
    if not is_number(baseline_g):
        raise ValueError("The value in sheet1!G2 must be numeric")

    records = []
    for excel_row in range(2, source_ws.max_row + 1):
        records.append({
            "row": excel_row,
            "d": source_ws.cell(excel_row, 4).value,
            "f": source_ws.cell(excel_row, 6).value,
            "g": source_ws.cell(excel_row, 7).value,
        })

    d_rows = [x for x in records if is_number(x["d"]) and 8 <= x["d"] < 8.0010]
    f_rows = [x for x in records if x["f"] == 18]
    df_rows = [x for x in d_rows if x["f"] == 18]
    filtered = [x for x in df_rows if is_number(x["g"]) and x["g"] > baseline_g]

    # Keep the rest of the workbook intact, and write selected source G values
    # into the same sheet1 row/column positions in target.xlsx.
    if TARGET.exists():
        TARGET.chmod(TARGET.stat().st_mode | stat.S_IWUSR)
    shutil.copy2(SOURCE, TARGET)
    TARGET.chmod(TARGET.stat().st_mode | stat.S_IWUSR)
    target_wb = load_workbook(TARGET)
    target_ws = target_wb["sheet1"]
    for record in filtered:
        target_ws.cell(record["row"], 7).value = source_ws.cell(record["row"], 7).value
    target_wb.save(TARGET)

    top_df = max(df_rows, key=lambda x: (x["g"], -x["row"])) if df_rows else None
    results = {
        "n_source_data_rows": int(len(records)),
        "g_second_row": float(baseline_g),
        "n_d_range_rows": int(len(d_rows)),
        "n_f18_rows": int(len(f_rows)),
        "n_d_and_f_rows": int(len(df_rows)),
        "n_filtered_rows": int(len(filtered)),
        "n_values_copied": int(len(filtered)),
        "mean_g_d_range": float(sum(x["g"] for x in d_rows if is_number(x["g"])) / sum(1 for x in d_rows if is_number(x["g"]))),
        "mean_g_f18": float(sum(x["g"] for x in f_rows if is_number(x["g"])) / sum(1 for x in f_rows if is_number(x["g"]))),
        "max_g_d_and_f": float(top_df["g"]),
        "max_g_d_and_f_row": f"row {top_df['row']}",
    }
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
