import os
import json
import re
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(os.environ.get("UZBEKNET_DIR", "./UzbekNet"))
INPUT_JSONL = DATASET_DIR / "uzbeknet_step1_clean.jsonl"
OUTPUT_JSONL = DATASET_DIR / "uzbeknet_step2_clean.jsonl"

# 1. Canonical Ingredient Normalization Map
SYNONYM_MAP = {
    "tomatoes": "tomato",
    "cherry tomatoes": "cherry tomato",
    "red tomatoes": "tomato",
    "ripe tomatoes": "tomato",
    "cucumbers": "cucumber",
    "onions": "onion",
    "white onions": "white onion",
    "red onions": "red onion",
    "purple onion": "red onion",
    "purple onions": "red onion",
    "yellow onion": "onion",
    "yellow onions": "onion",
    "green onions": "green onion",
    "spring onion": "green onion",
    "spring onions": "green onion",
    "scallions": "green onion",
    "carrots": "carrot",
    "yellow carrots": "yellow carrot",
    "orange carrots": "carrot",
    "potatoes": "potato",
    "peppers": "pepper",
    "bell peppers": "bell pepper",
    "red bell peppers": "bell pepper",
    "green bell peppers": "bell pepper",
    "chili peppers": "chili pepper",
    "green chili peppers": "green chili pepper",
    "red chili peppers": "red chili pepper",
    "chili": "chili pepper",
    "fresh herbs": "herbs",
    "chopped herbs": "herbs",
    "mixed herbs": "herbs",
    "greens": "herbs",
    "fresh greens": "herbs",
    "cilantro": "coriander",
    "fresh cilantro": "coriander",
    "fresh dill": "dill",
    "parsley": "parsley",
    "fresh parsley": "parsley",
    "chickpeas": "chickpea",
    "raisins": "raisin",
    "barberries": "barberry",
    "quail eggs": "quail egg",
    "boiled eggs": "egg",
    "eggs": "egg",
    "garlic cloves": "garlic",
    "whole garlic": "garlic",
    "roasted garlic": "garlic",
    "meat chunks": "meat",
    "beef chunks": "beef",
    "lamb chunks": "lamb",
    "noodles": "noodle",
    "hand-pulled noodles": "noodle",
    "dumplings": "dumpling",
    "sesame seeds": "sesame seed",
    "black sesame seeds": "sesame seed",
    "white sesame seeds": "sesame seed",
    "spices": "spice",
    "cumin seeds": "cumin",
    "black pepper": "pepper",
    "mung beans": "mung bean",
    "kidney beans": "kidney bean",
    "beans": "bean",
    "turnips": "turnip",
    "radishes": "radish",
    "cabbage": "cabbage",
    "eggplants": "eggplant",
    "zucchinis": "zucchini",
    "mushrooms": "mushroom",
}

def normalize_ingredient(raw: str) -> str:
    cleaned = raw.strip().lower()
    cleaned = re.sub(r"^(fresh|sliced|chopped|diced|minced|cooked|fried|boiled|steamed|grilled|roasted|whole|dried|shredded|julienned)\s+", "", cleaned)
    cleaned = SYNONYM_MAP.get(cleaned, cleaned)
    # Basic singularization fallback for remaining regular plurals
    if cleaned.endswith("ies") and len(cleaned) > 4:
        cleaned = cleaned[:-3] + "y"
    elif cleaned.endswith("es") and not cleaned.endswith(("ses", "ces", "nes", "tes", "les", "res", "rice", "spice", "sauce", "cheese")):
        cleaned = cleaned[:-2]
    elif cleaned.endswith("s") and not cleaned.endswith(("ss", "us", "is", "herbs", "greens", "spices")):
        cleaned = cleaned[:-1]
    return SYNONYM_MAP.get(cleaned, cleaned)

# 2. De-Slopping Patterns (removes repetitive robotic LLM openers)
BOILERPLATE_OPENERS = [
    r"^This image showcases\s+",
    r"^This image displays\s+",
    r"^This image features\s+",
    r"^This image presents\s+",
    r"^This photo showcases\s+",
    r"^This photo displays\s+",
    r"^This photo features\s+",
    r"^The image shows\s+",
    r"^This image shows\s+",
]

def clean_caption_text(text: str) -> str:
    t = text.strip()
    for pattern in BOILERPLATE_OPENERS:
        new_t = re.sub(pattern, "", t, flags=re.IGNORECASE)
        if new_t != t:
            # Capitalize the new first letter cleanly
            t = new_t[0].upper() + new_t[1:] if new_t else t
            break
    # Remove overused LLM filler adverbs
    t = re.sub(r"\bmeticulously\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\bartfully\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t

def compute_distinct_n(texts: list[str], n: int = 2) -> float:
    ngrams = []
    for txt in texts:
        tokens = re.findall(r"\w+", txt.lower())
        ngrams.extend(zip(*[tokens[i:] for i in range(n)]))
    return len(set(ngrams)) / max(len(ngrams), 1)

# 3. Load Step 1 data and process
records = []
with open(INPUT_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

raw_ingredients = set()
raw_detailed_texts = [r["detailed_caption"] for r in records]

all_norm_counts = Counter()
for r in records:
    for ing in r["visible_ingredients"]:
        raw_ingredients.add(ing.strip())
    norm_list = []
    seen = set()
    for ing in r["visible_ingredients"]:
        norm = normalize_ingredient(ing)
        if norm and len(norm) > 1 and norm not in seen:
            seen.add(norm)
            norm_list.append(norm)
            all_norm_counts[norm] += 1
    r["visible_ingredients_raw"] = r["visible_ingredients"]
    r["visible_ingredients"] = norm_list

# Keep canonical ingredients appearing at least 5 times across dataset (removes one-off noise)
valid_vocab = {ing for ing, cnt in all_norm_counts.items() if cnt >= 5}

for r in records:
    r["visible_ingredients"] = [ing for ing in r["visible_ingredients"] if ing in valid_vocab]
    r["short_caption"] = clean_caption_text(r["short_caption"])
    r["visual_only_description"] = clean_caption_text(r["visual_only_description"])
    r["detailed_caption"] = clean_caption_text(r["detailed_caption"])

clean_detailed_texts = [r["detailed_caption"] for r in records]

with open(OUTPUT_JSONL, "w", encoding="utf-8") as out_f:
    for r in records:
        out_f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("\n--- STEP 2 TEXT & VOCABULARY HYGIENE REPORT ---")
print(f"Raw unique ingredient strings:       {len(raw_ingredients)}")
print(f"Canonical ingredient classes (>=5):  {len(valid_vocab)}")
print(f"Top 15 canonical ingredients:        {all_norm_counts.most_common(15)}")
print(f"Detailed Caption Distinct-2 (Before): {compute_distinct_n(raw_detailed_texts, 2):.4f}")
print(f"Detailed Caption Distinct-2 (After):  {compute_distinct_n(clean_detailed_texts, 2):.4f}")
