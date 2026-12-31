"""Read-only comparison of two pinned Notebook 14 development summaries."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/notebook-14-results.csv"
LABELS = {
    "H21": "5 years, no inventory", "E13": "Notebook 13 reference",
    "C22": "5 years, diameter only", "PIPE": "5 years, full inventory",
    "H120": "10 years, no inventory", "LONG": "10 years, diameter only",
    "BOTH": "10 years, full inventory",
}
POSITIVES = (921, 930, 965)


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected evidence digest for {path.name}")
    return raw.decode("utf-8")


def hits(percent, total):
    # Only one integer count may agree with a six-decimal published percentage.
    matches = [n for n in range(total + 1)
               if abs(Decimal(100 * n) / total - Decimal(str(percent))) <= Decimal("0.0000005")]
    if len(matches) != 1:
        raise ValueError("Ambiguous or inconsistent fold percentage")
    return matches[0]


def partition(row, slots):
    # Disjoint groups only. Sparse and ten-year zero would double count.
    counts = []
    for cohort in ("zero", "one", "recurrent"):
        captured = int(row[cohort + "_hits"])
        counts.extend([captured, int(row[cohort + slots]) - captured])
    if min(counts) < 0 or sum(counts) != 36 * 252:
        raise ValueError("Inconsistent monthly budget")
    return counts


def audit(path):
    archive = pinned(ARCHIVE, "78e2dd6f989beac49cd0757d4a122e59cf0d696ac273fa86f43267f56b2b8fd9")
    data = json.loads(pinned(path, "7640fc6c74c79a9973b01762313d1dda64b3cd347268d574294d99b73d183723"))
    old = {r["candidate"]: r for r in csv.DictReader(archive.splitlines())}
    records = [r for r in data["records"] if r["model"] == "Random Forest"]
    new = {r["features"]: r for r in records}
    if len(records) != len(LABELS) or set(new) != set(LABELS.values()):
        raise ValueError("Unexpected RF configurations")
    params = records[0]["configuration"]["estimator_parameters"]
    if params["random_state"] != "42" or any(
        r["configuration"]["estimator_parameters"] != params for r in records
    ):
        raise ValueError("RF settings differ across panels")
    for key in ("configuration", "metrics"):
        if new[LABELS["H21"]][key] != new[LABELS["E13"]][key]:
            raise ValueError("RF reference differs from five-year panel")
    print("RF panel | fold hit changes | net hits | minimum replacements if labels and cohorts agree")
    for code, label in LABELS.items():
        a, b = old["RF " + code], new[label]["metrics"]
        before = [hits(a[f"fold_{i}"], n) for i, n in enumerate(POSITIVES, 1)]
        after = [hits(b[f"fold_{i}_recall_pct"], n) for i, n in enumerate(POSITIVES, 1)]
        left, right = partition(a, "_slots"), partition(b, "_selected")
        if sum(before) != sum(left[::2]) or sum(after) != sum(right[::2]):
            raise ValueError("Fold and cohort hit totals disagree")
        delta = [y - x for x, y in zip(before, after)]
        # One replacement can change one hit in its fold and move one slot
        # between groups. The two bounds overlap, so never add them.
        moved = sum(max(0, y - x) for x, y in zip(left, right))
        print(code, delta, sum(delta), max(moved, sum(map(abs, delta))))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
