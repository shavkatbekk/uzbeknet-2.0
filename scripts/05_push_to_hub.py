import os
# Optional (needed on the author's network): disable proxies
# os.environ["HTTP_PROXY"] = ""; os.environ["HTTPS_PROXY"] = ""; os.environ["NO_PROXY"] = "*"

import json
from pathlib import Path
from datasets import Dataset, DatasetDict, Features, ClassLabel, Value, Image as HFImage
from huggingface_hub import login

HF_TOKEN = os.environ["HF_TOKEN"]   # export HF_TOKEN in your shell; never hard-code it
REPO_ID = "shavkatbekk/UzbekNet-2.0"

DATASET_DIR = Path(os.environ.get("UZBEKNET_DIR", "./UzbekNet"))
JSONL_FILE = DATASET_DIR / "uzbeknet_step2_clean.jsonl"

login(token=HF_TOKEN)

records_by_split = {"train": [], "validation": [], "test": []}
all_labels = set()

with open(JSONL_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        row = json.loads(line)
        raw_split = row["split"].lower()
        split = "validation" if raw_split in ("val", "validation") else raw_split
        full_img_path = str(DATASET_DIR / row["relative_path"])

        records_by_split[split].append({
            "image": full_img_path,
            "label": row["label"],
            "width": row["width"],
            "height": row["height"],
            "short_caption": row["short_caption"],
            "visual_only_description": row["visual_only_description"],
            "detailed_caption": row["detailed_caption"],
            "visible_ingredients": row["visible_ingredients"],
        })
        all_labels.add(row["label"])

sorted_labels = sorted(list(all_labels))

features = Features({
    "image": HFImage(),
    "label": ClassLabel(names=sorted_labels),
    "width": Value("int32"),
    "height": Value("int32"),
    "short_caption": Value("string"),
    "visual_only_description": Value("string"),
    "detailed_caption": Value("string"),
    "visible_ingredients": [Value("string")],
})

dataset_dict = DatasetDict({
    split: Dataset.from_list(rows, features=features)
    for split, rows in records_by_split.items()
    if len(rows) > 0
})

print(dataset_dict)
dataset_dict.push_to_hub(REPO_ID, private=False)
print("Clean 3,895-image dataset uploaded successfully!")
dataset_dict.push_to_hub(
    REPO_ID,
    private=False,
    commit_message="Clean dataset: pHash deduplication (3,895 images), >=128px filter, and normalized ingredient vocabulary"
)

