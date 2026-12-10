import csv
import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path


BASE = Path(__file__).resolve().parent
INPUT = BASE / "beijing_tianqi_2018.csv"


def temp_value(value):
    cleaned = str(value).strip().replace("℃", "").replace("°C", "").replace("°", "")
    return int(float(cleaned))


def write_csv(name, header, rows):
    with (BASE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    data = list(reader)

required = {"ymd", "bWendu", "yWendu", "tianqi", "fengxiang", "aqi", "aqiInfo"}
if not fields or not required.issubset(fields):
    raise ValueError(f"Input is missing required columns: {sorted(required - set(fields or []))}")

for row in data:
    row["_date"] = date.fromisoformat(row["ymd"])
    row["_high"] = temp_value(row["bWendu"])
    row["_low"] = temp_value(row["yWendu"])
    row["_aqi"] = float(row["aqi"])

# 1. Date-indexed table: ymd remains the first CSV column as the index label.
write_csv("output_indexed.csv", fields, [[r[c] for c in fields] for r in data])

# 2. The single date's complete record.
march = [r for r in data if r["ymd"] == "2018-03-01"]
write_csv("output_march_01_2018.csv", fields, [[r[c] for c in fields] for r in march])

# 3. Numeric temperatures without their unit suffix.
cleaned_rows = []
for r in data:
    cleaned_rows.append([temp_value(r[c]) if c in ("bWendu", "yWendu") else r[c] for c in fields])
write_csv("output_temperature_cleaned.csv", fields, cleaned_rows)

# 4. Seven calendar days beginning August 1, including date and both temperatures.
aug_start = date(2018, 8, 1)
aug_end = date(2018, 8, 7)
august = [r for r in data if aug_start <= r["_date"] <= aug_end]
write_csv("output_august_temperatures.csv", ["ymd", "bWendu", "yWendu"],
          [[r["ymd"], r["_high"], r["_low"]] for r in august])

# 5. All source columns for records whose minimum temperature is below -10 C.
below = [r for r in data if r["_low"] < -10]
write_csv("output_below_negative_10.csv", fields, [[r[c] for c in fields] for r in below])

# 6. Sunny (晴, including partly-sunny descriptions) and excellent air (优).
perfect = [r for r in data if r["_high"] < 30 and r["_low"] > 15
           and ("晴" in r["tianqi"] or "sunny" in r["tianqi"].lower())
           and (r["aqiInfo"].strip() == "优" or r["aqiInfo"].strip().lower() == "excellent")]
write_csv("output_perfect_weather.csv", fields, [[r[c] for c in fields] for r in perfect])

# 7. Temperature range (maximum minus minimum).
wencha_fields = fields + ["wencha"]
write_csv("output_wencha_added.csv", wencha_fields,
          [[r[c] for c in fields] + [r["_high"] - r["_low"]] for r in data])

# 8. Mutually exclusive temperature labels; high takes precedence if both extremes occur.
type_fields = fields + ["wenduType"]
def temp_type(r):
    if r["_high"] > 30:
        return "高温"
    if r["_low"] < -10:
        return "低温"
    return "正常温度"

write_csv("output_wenduType_added.csv", type_fields,
          [[r[c] for c in fields] + [temp_type(r)] for r in data])

# 9. Wind direction frequency table, ordered by descending count then name.
wind_counts = Counter(r["fengxiang"] for r in data)
wind_items = sorted(wind_counts.items(), key=lambda item: (-item[1], item[0]))
write_csv("output_fengxiang_counts.csv", ["fengxiang", "days"], wind_items)


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    den = math.sqrt(sum(x*x for x in dx) * sum(y*y for y in dy))
    return sum(x*y for x, y in zip(dx, dy)) / den if den else float("nan")


highs = [r["_high"] for r in data]
lows = [r["_low"] for r in data]
aqis = [r["_aqi"] for r in data]
wenchas = [hi - lo for hi, lo in zip(highs, lows)]
corr_aqi_high = pearson(aqis, highs)
corr_aqi_wencha = pearson(aqis, wenchas)
write_csv("output_corr_aqi_max_temp.csv", ["correlation"], [[corr_aqi_high]])
write_csv("output_corr_aqi_wencha.csv", ["correlation"], [[corr_aqi_wencha]])


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def average_high(predicate):
    return mean([r["_high"] for r in data if predicate(r)])


def average_aqi(predicate):
    return mean([r["_aqi"] for r in data if predicate(r)])


winter_months = {12, 1, 2}
summer_months = {6, 7, 8}
summer_mean_high = average_high(lambda r: r["_date"].month in summer_months)
winter_mean_high = average_high(lambda r: r["_date"].month in winter_months)
sunny_mean_high = average_high(lambda r: "晴" in r["tianqi"] or "sunny" in r["tianqi"].lower())
other_mean_high = average_high(lambda r: not ("晴" in r["tianqi"] or "sunny" in r["tianqi"].lower()))
excellent_mean_aqi = average_aqi(lambda r: r["aqiInfo"].strip() in ("优", "excellent"))
nonexcellent_mean_aqi = average_aqi(lambda r: r["aqiInfo"].strip() not in ("优", "excellent"))

results = {
    "n_days": int(len(data)),
    "n_fengxiang_types": int(len(wind_counts)),
    "top_fengxiang": str(wind_items[0][0]) if wind_items else "",
    "top_fengxiang_days": int(wind_items[0][1]) if wind_items else 0,
    "march_01_high_c": int(next((r["_high"] for r in march), 0)),
    "march_01_low_c": int(next((r["_low"] for r in march), 0)),
    "august_7day_count": int(len(august)),
    "august_7day_mean_high_c": float(mean([r["_high"] for r in august])),
    "below_negative_10_days": int(len(below)),
    "perfect_weather_days": int(len(perfect)),
    "mean_wencha_c": float(mean(wenchas)),
    "high_temperature_days": int(sum(temp_type(r) == "高温" for r in data)),
    "low_temperature_days": int(sum(temp_type(r) == "低温" for r in data)),
    "normal_temperature_days": int(sum(temp_type(r) == "正常温度" for r in data)),
    "aqi_corr_max_temp": float(corr_aqi_high),
    "aqi_corr_wencha": float(corr_aqi_wencha),
    "summer_mean_high_c": float(summer_mean_high),
    "winter_mean_high_c": float(winter_mean_high),
    "sunny_mean_high_c": float(sunny_mean_high),
    "other_weather_mean_high_c": float(other_mean_high),
    "excellent_mean_aqi": float(excellent_mean_aqi),
    "nonexcellent_mean_aqi": float(nonexcellent_mean_aqi),
}
with (BASE / "results.json").open("w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, allow_nan=False)
