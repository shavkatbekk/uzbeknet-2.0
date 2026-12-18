"""Inter-annotator agreement on the 210-image human audit.

Reads the two annotators' independent CSVs (1 = pass, 0 = fail) and reports, per criterion:
percent agreement, number of disagreements, Cohen's kappa, and each annotator's pass count.
Kappa is undefined when both annotators give a single identical label to every item
(expected agreement = 1); in that case the script reports it as "perfect agreement".

Usage:  python scripts/08_audit_agreement.py audit/human_audit_results.csv audit/human_audit_results2.csv
"""
import csv, sys
from pathlib import Path

CRITERIA = {
    "caption_accurate_0_1": "Caption factual accuracy",
    "ingredients_accurate_0_1": "Ingredient accuracy",
    "no_name_leakage_0_1": "No dish-name leakage",
}

def load(path):
    with open(path, encoding="utf-8") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}

def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in (0, 1))
    return None if pe == 1 else (po - pe) / (1 - pe)

def main(p1, p2):
    r1, r2 = load(p1), load(p2)
    ids = sorted(r1)
    assert ids == sorted(r2), "the two files must contain the same item ids"
    assert all(r1[i]["label"] == r2[i]["label"] for i in ids), "labels differ between files"
    print(f"N = {len(ids)} items")
    for col, name in CRITERIA.items():
        a = [int(r1[i][col]) for i in ids]
        b = [int(r2[i][col]) for i in ids]
        dis = sum(x != y for x, y in zip(a, b))
        k = kappa(a, b)
        ktxt = "undefined (perfect agreement)" if k is None else f"{k:.2f}"
        print(f"{name:28s} agreement {100 * (1 - dis / len(ids)):6.2f}%  disagreements {dis:3d}  "
              f"kappa {ktxt}  | annotator 1 pass {sum(a)}/{len(a)}, annotator 2 pass {sum(b)}/{len(b)}")

if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:3]))
