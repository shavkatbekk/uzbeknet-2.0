import os
import json
from pathlib import Path
from PIL import Image
import imagehash

DATASET_DIR = Path(os.environ.get("UZBEKNET_DIR", "./UzbekNet"))
INPUT_JSONL = DATASET_DIR / "uzbeknet_captions.jsonl"
OUTPUT_JSONL = DATASET_DIR / "uzbeknet_step1_clean.jsonl"

MIN_DIMENSION = 128       # Drop thumbnails smaller than 128x128
PHASH_THRESHOLD = 4       # Hamming distance <= 4 catches near-duplicates & crops

# 1. Load unique records from raw JSONL
unique_records = {}
with open(INPUT_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            row = json.loads(line)
            unique_records[row["relative_path"]] = row

print(f"Starting unique images: {len(unique_records)}")

# 2. Check resolution and compute perceptual hashes (pHash)
# Process test and validation FIRST so if a duplicate exists across splits,
# we keep the test/val sample and drop the leaking train copy!
split_priority = {"test": 0, "val": 1, "validation": 1, "train": 2}
sorted_items = sorted(
    unique_records.items(),
    key=lambda x: split_priority.get(x[1]["split"].lower(), 3)
)

kept_records = []
seen_hashes = []  # List of (phash, split, relative_path)

removed_low_res = 0
removed_cross_split_dups = 0
removed_within_split_dups = 0

for rel_path, row in sorted_items:
    img_path = DATASET_DIR / rel_path
    if not img_path.exists():
        continue

    with Image.open(img_path) as img:
        img = img.convert("RGB")
        w, h = img.size

        # Filter 1: Low-resolution outliers
        if w < MIN_DIMENSION or h < MIN_DIMENSION:
            removed_low_res += 1
            continue

        # Filter 2: Perceptual hash near-duplicate check
        current_hash = imagehash.phash(img)
        is_dup = False
        dup_split = None

        for prev_hash, prev_split, _ in seen_hashes:
            if (current_hash - prev_hash) <= PHASH_THRESHOLD:
                is_dup = True
                dup_split = prev_split
                break

        if is_dup:
            if dup_split != row["split"].lower():
                removed_cross_split_dups += 1
            else:
                removed_within_split_dups += 1
            continue

        # Save image dimensions in metadata for transparency
        row["width"] = w
        row["height"] = h
        seen_hashes.append((current_hash, row["split"].lower(), rel_path))
        kept_records.append(row)

# 3. Save Step 1 cleaned dataset
with open(OUTPUT_JSONL, "w", encoding="utf-8") as out_f:
    for row in kept_records:
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("\n--- STEP 1 DATA HYGIENE REPORT (Save these numbers for your paper!) ---")
print(f"Initial unique images:           {len(unique_records)}")
print(f"Removed low-res (<{MIN_DIMENSION}px):       {removed_low_res}")
print(f"Removed cross-split duplicates:  {removed_cross_split_dups}")
print(f"Removed within-split duplicates: {removed_within_split_dups}")
print(f"Final clean images remaining:    {len(kept_records)}")
