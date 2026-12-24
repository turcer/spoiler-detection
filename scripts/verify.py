"""Recompute the CPU baseline scores from sentence-level predictions, without dependencies."""
import csv
from itertools import groupby
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def auc(rows):
    # Count positive-negative pairs, assigning tied pairs half a point.
    negatives = wins = 0
    key = lambda row: float(row["score"])
    for _, values in groupby(sorted(rows, key=key), key=key):
        labels = [int(row["label"]) for row in values]
        pos = sum(labels)
        neg = len(labels) - pos
        wins += pos * (negatives + neg / 2)
        negatives += neg
    return wins / (negatives * (len(rows) - negatives))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/reference_predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    if len(table) != 1315 or len({r["sentence_id"] for r in table}) != 1315:
        raise ValueError("Expected 1,315 distinct sentence IDs.")
    for part, size, positives in [("dev", 218, 11), ("test", 652, 31), ("targeted", 445, 49)]:
        rows = [r for r in table if r["split"] == part]
        if len(rows) != size or sum(int(r["label"]) for r in rows) != positives:
            raise ValueError(f"Unexpected split counts for {part}")
        if part == "dev":
            continue
        tp = sum(int(r["prediction"]) * int(r["label"]) for r in rows)
        fp = sum(int(r["prediction"]) for r in rows) - tp
        f1 = 2 * tp / (tp + fp + positives)
        print(f"{part}: n={size} TP={tp} FP={fp} FN={positives-tp} F1={f1:.4f} AUC={auc(rows):.4f}")


if __name__ == "__main__":
    main()
