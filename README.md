# UzbekNet 2.0 — code

Code for **UzbekNet 2.0**, a multimodal dataset for fine-grained recognition of Uzbek cuisine (21 dishes, including five visually similar *palov* variants and three *somsa* variants), and the experiments run on it.

- Dataset: <https://huggingface.co/datasets/shavkatbekk/UzbekNet-2.0> (CC-BY-NC-4.0)
- Model fine-tuned for the demo app: <https://huggingface.co/shavkatbekk/uzbeknet-vit-b16>

**Status.** The paper is in preparation and has not been published or peer reviewed. Headline numbers are in the dataset and model cards on Hugging Face. The notebooks here are the code that produced them.

## Notebooks

Run them in Google Colab (a free T4 GPU is enough). Run **A first**, because B, C and D read the `config.json` it writes.

| Notebook | What it does |
|---|---|
| `A_runner_zero_shot_probes.ipynb` | Zero-shot CLIP and SigLIP (Uzbek names vs English glosses), linear probes (SigLIP, CLIP, DINOv2, ConvNeXt), Palov analysis, caption retrieval, text-only check, near-duplicate check. Pins the exact dataset revision and writes `config.json`. |
| `B_finetune_food101_control.ipynb` | Fine-tunes ViT-B/16 and ConvNeXt-B (3 seeds), plus a Food-101 control with the same zero-shot protocol, to test whether the weak results are specific to Uzbek food. |
| `C_vlm_evaluation.ipynb` | Qwen2.5-VL-7B and LLaVA-OneVision-7B (4-bit): dish-name classification with four prompt variants (including per-image shuffled orders to test position bias), and ingredient prediction. |
| `D_train_publish_model.ipynb` | Fine-tunes ViT-B/16 from two starting points (ImageNet, Food-101), two seeds each. Chooses on validation only, evaluates test once, calibrates temperature and a "not sure" threshold, and pushes the model to the Hub. |
| `E_onnx_export.ipynb` | Exports the published model to int8 ONNX for in-browser inference and checks that accuracy is preserved on the test split. |
| `F_caption_fixes_and_leakage_stats.ipynb` | Post-publication caption fixes (colon artifacts, doubled word tails), the Distinct-2 and leakage statistics over all 3,895 images, and Parquet re-sharding. It edits the Hub dataset in place, so only the dataset owner can run it. |
| `G_owlv2_grounding.ipynb` | OWLv2 ingredient grounding (confidence >= 0.12): `ingredient_bboxes`, `verified_ingredients`, `ungrounded_ingredients`. Last saved version of the original notebook with two compatibility fixes; it **compares its output with the published columns** and uploads nothing unless `PUSH_TO_HUB = True`. See the note below. |

## Dataset-building scripts (`scripts/`, run in this order)

Set `UZBEKNET_DIR` to the dataset folder (`train/`, `val/`, `test/`, one subfolder per dish). Secrets come from environment variables, never from code: `GEMINI_API_KEY` for captioning and `HF_TOKEN` for uploading.

| Script | Step |
|---|---|
| `01_split_dataset.py` | Stratified train/val/test split of the 21 dish folders |
| `02_caption_uzbeknet.py` | Four text annotations per image with Gemini (short caption, visual-only description, detailed caption, visible ingredients) |
| `03_clean_visual_quality.py` | Drops images under 128 px and removes near-duplicates by perceptual hash (Hamming distance <= 4): 4,587 -> 3,895 images |
| `04_clean_text_hygiene.py` | Ingredient normalization (synonym map, singularization; terms seen fewer than 5 times are dropped: 992 -> 206), removal of stock caption openers, Distinct-2 report |
| `05_push_to_hub.py` | Builds the Hugging Face dataset from the cleaned file and pushes it |
| `06_generate_human_audit.py` | Draws the stratified audit sample (seed 42) and writes the annotation sheet |
| `07_summarize_audit.py` | Counts passes per audit criterion |
| `08_audit_agreement.py` | Percent agreement and Cohen's kappa between the two annotators, from the CSVs in `audit/`. Run: `python scripts/08_audit_agreement.py audit/human_audit_results.csv audit/human_audit_results2.csv` |

`audit/` holds the two annotators' independent judgments on the 210-image audit sample (1 = pass).

**Provenance notes.** The published dataset is the authoritative artifact.

- **OWLv2 grounding (`G_owlv2_grounding.ipynb`).** This is the last saved version of the notebook, and its saved run failed under a newer `transformers` release, so two compatibility fixes were applied. Its output format and threshold match the dataset card, but it is **not verified** to be identical to the run that produced the published columns, and it names `google/owlv2-base-patch16-ensemble` where the card says `owlv2-base-patch16`. Running it with `SPLITS = ["test"]` prints how many images get identical `verified_ingredients` and `ungrounded_ingredients` sets compared with the published ones.
- **Not included (code not recovered):** (1) the rule-based **opener diversification** that is part of Stage 6 (opener stripping is in `04_clean_text_hygiene.py` and the colon fix is in notebook F); (2) the **final upload** that added the grounding columns to the Hub dataset.

Everything evaluated in the notebooks reads the published dataset at a pinned revision (see `results/runner_A_config.json`), so the reported results do not depend on re-running these steps. This repository therefore reproduces the experiments, the cleaning stages, the post-publication fixes and the audit statistics, but not the complete dataset build.

`results/runner_A_config.json`), so the reported results do not depend on re-running these three steps. This repository therefore reproduces the experiments, the first cleaning stages, the post-publication fixes and the audit statistics, but not the complete dataset build.

`results/runner_A_config.json` is the configuration Runner A wrote for the reported run: the pinned dataset revision, class names, prompt templates, English glosses, seeds and library versions.

## Protocol

- Model and hyperparameter choices are made on the **validation** split. The **test** split is used once per reported model.
- The dataset is never modified by the notebooks. The exact revision is pinned.
- Prompts and glosses were fixed before test results were seen.
- Tokens are read from Colab Secrets (`HF_TOKEN`) and are never stored in code.

## Notes and limits

- The notebooks are saved **without outputs**. Rerunning them can give slightly different numbers (library versions, GPU, 4-bit quantisation, random seeds).
- The images, model weights and the demo app are **not** in this repository. Images are on Hugging Face under the dataset's license. Third-party images remain the property of their owners.
- Text annotations are model-generated and only a 210-image sample was human-audited. Read the dataset card's limitations before drawing conclusions.

## License

Code: MIT (see `LICENSE`). The dataset and the model are **CC-BY-NC-4.0**: non-commercial use only.

## Citation

```bibtex
@misc{keldiyev2026uzbeknet2,
  title        = {UzbekNet 2.0: A Multimodal Dataset for Fine-Grained Uzbek Cuisine Recognition},
  author       = {Keldiyev, Shavkatjon},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/shavkatbekk/UzbekNet-2.0}}
}
```
