import os
# Optional (was needed on the author's network): disable proxies
# os.environ["HTTP_PROXY"] = ""; os.environ["HTTPS_PROXY"] = ""; os.environ["NO_PROXY"] = "*"

import json
import time
from pathlib import Path
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from tqdm import tqdm

# 1. Configuration
API_KEY = os.environ["GEMINI_API_KEY"]   # never hard-code the key; export it in your shell
DATASET_DIR = Path(os.environ.get("UZBEKNET_DIR", "./UzbekNet"))   # folder with train/val/test/<class>/<image>
OUTPUT_FILE = DATASET_DIR / "uzbeknet_captions.jsonl"
MODEL_ID = "gemini-3.5-flash-lite"
SLEEP_SECONDS = 4.2

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=60000)
)

# 2. Scientifically rigorous 4-field benchmark schema
class DishAnnotation(BaseModel):
    short_caption: str = Field(
        description="A concise 1-sentence visual caption (under 25 words) naming the dish and its primary visible ingredients for standard CLIP training."
    )
    visual_only_description: str = Field(
        description="A 2-3 sentence fine-grained visual description of the food's appearance, layering, texture, garnishes, and tableware WITHOUT mentioning the dish name, allowing leak-free retrieval benchmarking."
    )
    detailed_caption: str = Field(
        description="A comprehensive 3-4 sentence culinary and visual description naming the traditional Uzbek dish and explaining its observable preparation style, ingredients, garnishes, and plating."
    )
    visible_ingredients: list[str] = Field(
        description="List of specific ingredients clearly visible in the image."
    )

# 3. Load already succeeded images
processed_paths = set()
if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                processed_paths.add(record["relative_path"])

print(f"Already captioned: {len(processed_paths)} images.")

# 4. Collect all images across train, val, and test
image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
all_images = [
    p for p in DATASET_DIR.rglob("*")
    if p.suffix.lower() in image_extensions
]
print(f"Total images found: {len(all_images)}")

# 5. Process images with automatic retry on unstable Wi-Fi
with open(OUTPUT_FILE, "a", encoding="utf-8") as out_f:
    for img_path in tqdm(all_images, desc="Captioning UzbekNet"):
        rel_path = img_path.relative_to(DATASET_DIR).as_posix()

        if rel_path in processed_paths:
            continue

        parts = img_path.relative_to(DATASET_DIR).parts
        if len(parts) != 3:
            continue

        split_name, dish_label, _ = parts
        split_name = split_name.lower()

        img = Image.open(img_path).convert("RGB")
        img.thumbnail((512, 512))

        prompt = (
            f"You are an expert culinary annotator specializing in Uzbek cuisine. "
            f"This image shows the traditional Uzbek dish '{dish_label}'. "
            f"Describe only what is visually observable in the photo (cooking style, layering, visible ingredients, "
            f"garnishes, plate or bowl type, and presentation) without inventing unseen details."
        )

        # Retry up to 5 times if Wi-Fi drops temporarily
        for attempt in range(1, 6):
            try:
                response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=[img, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DishAnnotation,
                        temperature=0.3,
                    ),
                )

                annotation = json.loads(response.text)
                record = {
                    "relative_path": rel_path,
                    "split": split_name,
                    "label": dish_label,
                    **annotation,
                }

                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                processed_paths.add(rel_path)

                time.sleep(SLEEP_SECONDS)
                break  # Success! Move to the next image

            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    print(f"\nRate limit hit on {rel_path}. Pausing 60s...")
                    time.sleep(60)
                else:
                    print(f"\nNetwork blip on {rel_path} (attempt {attempt}/5). Retrying in 10s...")
                    time.sleep(10)

print(f"Finished session! Total captioned so far: {len(processed_paths)} / {len(all_images)}")
