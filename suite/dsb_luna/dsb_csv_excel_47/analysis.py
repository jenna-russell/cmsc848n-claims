import csv
import json
import math
import random
from collections import Counter
from pathlib import Path


BASE = Path(__file__).resolve().parent
INPUT = BASE / "Fish.csv"
SEED = 0
SPECIES = ["Bream", "Roach", "Parkki", "Perch"]
FEATURES = ["Weight", "Length", "Diagonal", "Height", "Width"]
K_VALUES = [1, 5, 15, 100]


def read_rows():
    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    result = []
    for row_num, row in enumerate(rows, start=2):
        if row["Species"] in SPECIES:
            result.append({
                "source_row": row_num,
                "species": row["Species"],
                "features": [float(row[name]) for name in FEATURES],
            })
    return result


def scale_features(train, other):
    n_features = len(FEATURES)
    means = [sum(row["features"][j] for row in train) / len(train)
             for j in range(n_features)]
    scales = []
    for j in range(n_features):
        variance = sum((row["features"][j] - means[j]) ** 2 for row in train) / len(train)
        scales.append(math.sqrt(variance) or 1.0)

    def transform(rows):
        return [[(row["features"][j] - means[j]) / scales[j]
                 for j in range(n_features)] for row in rows]

    return transform(train), transform(other)


def classify(train, train_x, point, k):
    distances = []
    for index, row in enumerate(train):
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(train_x[index], point)))
        distances.append((distance, index, row["species"]))
    nearest = sorted(distances)[:k]
    votes = Counter(label for _, _, label in nearest)
    # Resolve a vote tie by whichever tied label appears first among the neighbors.
    first_position = {}
    for position, (_, _, label) in enumerate(nearest):
        first_position.setdefault(label, position)
    return min(votes, key=lambda label: (-votes[label], first_position[label], label))


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = read_rows()
    rng = random.Random(SEED)
    train, test = [], []
    for species in SPECIES:
        group = [row for row in rows if row["species"] == species]
        rng.shuffle(group)
        test.extend(group[:2])
        train.extend(group[2:])

    train_x, test_x = scale_features(train, test)
    predictions = {k: [] for k in K_VALUES}
    result_rows = []
    for test_index, row in enumerate(test):
        result = {
            "test_id": test_index + 1,
            "source_row": row["source_row"],
            "actual_species": row["species"],
        }
        for k in K_VALUES:
            predicted = classify(train, train_x, test_x[test_index], k)
            predictions[k].append(predicted)
            result[f"predicted_species_k{k}"] = predicted
        result_rows.append(result)

    write_csv(BASE / "classification_results.csv", list(result_rows[0]), result_rows)

    count_rows = [
        {"split": split, "species": species,
         "sample_count": sum(row["species"] == species for row in part)}
        for split, part in (("training", train), ("test", test))
        for species in SPECIES
    ]
    count_rows.extend([
        {"split": "training", "species": "ALL", "sample_count": len(train)},
        {"split": "test", "species": "ALL", "sample_count": len(test)},
    ])
    write_csv(BASE / "sample_counts.csv", ["split", "species", "sample_count"], count_rows)

    all_counts = Counter(row["species"] for row in rows)
    train_counts = Counter(row["species"] for row in train)
    test_counts = Counter(row["species"] for row in test)
    accuracy = {k: sum(pred == row["species"] for pred, row in zip(predictions[k], test)) / len(test)
                for k in K_VALUES}
    best_k = max(K_VALUES, key=lambda k: (accuracy[k], -k))

    results = {
        "n_selected_samples": int(len(rows)),
        "n_training_samples": int(len(train)),
        "n_test_samples": int(len(test)),
        "n_bream": int(all_counts["Bream"]),
        "n_roach": int(all_counts["Roach"]),
        "n_parkki": int(all_counts["Parkki"]),
        "n_perch": int(all_counts["Perch"]),
        "species_bream": str(next(row["species"] for row in rows if row["species"] == "Bream")),
        "species_roach": str(next(row["species"] for row in rows if row["species"] == "Roach")),
        "species_parkki": str(next(row["species"] for row in rows if row["species"] == "Parkki")),
        "species_perch": str(next(row["species"] for row in rows if row["species"] == "Perch")),
        "test_bream": int(test_counts["Bream"]),
        "test_roach": int(test_counts["Roach"]),
        "test_parkki": int(test_counts["Parkki"]),
        "test_perch": int(test_counts["Perch"]),
        "accuracy_k1": float(accuracy[1]),
        "accuracy_k5": float(accuracy[5]),
        "accuracy_k15": float(accuracy[15]),
        "accuracy_k100": float(accuracy[100]),
        "best_k": str(best_k),
        "best_accuracy": float(accuracy[best_k]),
        "top_species": str(max(SPECIES, key=lambda name: (all_counts[name], name))),
    }
    with (BASE / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
