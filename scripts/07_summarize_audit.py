import os
import csv
from pathlib import Path

CSV_PATH = Path(os.environ.get("UZBEKNET_DIR", "./UzbekNet")) / "human_audit_results.csv"

total = 0
cap_pass = 0
ing_pass = 0
no_leak_pass = 0

with open(CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        total += 1
        cap_pass += int(row["caption_accurate_0_1"])
        ing_pass += int(row["ingredients_accurate_0_1"])
        no_leak_pass += int(row["no_name_leakage_0_1"])

leak_count = total - no_leak_pass

print("\n--- UZBEKNET 2.0 HUMAN QUALITY AUDIT SUMMARY (N = 210) ---")
print(f"Total Stratified Samples Audited:  {total} (10 per class across 21 classes)")
print(f"Caption Factual Accuracy:          {cap_pass}/{total} ({cap_pass/total*100:.2f}%)")
print(f"OWLv2 Ingredient Precision:        {ing_pass}/{total} ({ing_pass/total*100:.2f}%)")
print(f"Dish-Name Leakage Rate:            {leak_count}/{total} ({leak_count/total*100:.2f}%)")
