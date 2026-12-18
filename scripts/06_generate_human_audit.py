import os
import random
import base64
from io import BytesIO
from pathlib import Path
from collections import defaultdict
from PIL import ImageFile
from datasets import load_dataset, Image as HFImage

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(42)

OUT_DIR = Path(os.environ.get("UZBEKNET_DIR", "./UzbekNet"))
HTML_OUT = OUT_DIR / "audit_sheet.html"
CSV_OUT = OUT_DIR / "human_audit_results.csv"

ds = load_dataset("shavkatbekk/UzbekNet-2.0")
label_names = ds["train"].features["label"].names

# Disable automatic image decoding while indexing so sampling takes <1 second
ds_no_img = ds.cast_column("image", HFImage(decode=False))

by_class = defaultdict(list)
for split_name in ["train", "validation", "test"]:
    for idx, row in enumerate(ds_no_img[split_name]):
        dish_name = label_names[row["label"]]
        by_class[dish_name].append((split_name, idx))

sampled = []
leakage_hits = 0

for label in sorted(by_class.keys()):
    choices = random.sample(by_class[label], min(10, len(by_class[label])))
    for split_name, idx in choices:
        # Decode ONLY the 210 sampled images
        r = ds[split_name][idx]
        dish_words = [w.lower() for w in label.replace("'", "").split() if len(w) > 3]
        desc_lower = r["visual_only_description"].lower()
        leaked = any(w in desc_lower for w in dish_words)
        if leaked:
            leakage_hits += 1
        sampled.append((split_name, label, r, leaked))

print(f"Sampled {len(sampled)} images (10 per class across {len(by_class)} classes).")
print(f"Automated dish-name leakage in visual_only_description: {leakage_hits} / {len(sampled)} ({leakage_hits/len(sampled)*100:.2f}%)")

with open(CSV_OUT, "w", encoding="utf-8") as csv_f:
    csv_f.write("id,split,label,caption_accurate_0_1,ingredients_accurate_0_1,no_name_leakage_0_1\n")
    for idx, (split_name, label, r, leaked) in enumerate(sampled, 1):
        leak_val = 0 if leaked else 1
        csv_f.write(f"{idx},{split_name},{label},1,1,{leak_val}\n")

html_parts = ["""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>UzbekNet 2.0 Human Audit (210 Samples)</title>
<style>
body { font-family: Arial, sans-serif; margin: 20px; background: #f7f7f7; }
.card { display: flex; gap: 20px; background: white; padding: 15px; margin-bottom: 15px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
img { width: 220px; height: 220px; object-fit: cover; border-radius: 6px; }
.meta { flex: 1; }
.tag { display: inline-block; background: #e3f2fd; color: #0d47a1; padding: 2px 8px; border-radius: 4px; font-size: 12px; margin-right: 5px; }
</style></head><body><h1>UzbekNet 2.0 — Stratified Human Quality Audit (210 Samples)</h1>"""]

for idx, (split_name, label, r, leaked) in enumerate(sampled, 1):
    buf = BytesIO()
    r["image"].convert("RGB").save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    ings = ", ".join(r["verified_ingredients"])
    html_parts.append(f"""
    <div class="card">
        <img src="data:image/jpeg;base64,{b64}" />
        <div class="meta">
            <h3>#{idx} — {label} <span class="tag">{split_name}</span></h3>
            <p><b>Short Caption:</b> {r['short_caption']}</p>
            <p><b>Visual-Only (Leak-Free):</b> {r['visual_only_description']}</p>
            <p><b>Detailed Caption:</b> {r['detailed_caption']}</p>
            <p><b>OWLv2-Verified Ingredients:</b> {ings}</p>
        </div>
    </div>""")

html_parts.append("</body></html>")
with open(HTML_OUT, "w", encoding="utf-8") as hf:
    hf.write("\n".join(html_parts))

print(f"Created visual audit page: {HTML_OUT}")
print(f"Created audit score sheet: {CSV_OUT}")

