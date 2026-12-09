# Automated Fabric Defect Inspection for Garment Quality Control

Unsupervised fabric and texture anomaly detection fitted **only on defect-free images**, with pixel-level localisation, Feret defect-length measurement, ASTM D5430 4-point penalty grading, and per-image pass/fail decisions.

## Datasets & Licences

| Dataset | URL | Version | Download / Setup Date | Licence |
|---|---|---|---|---|
| AITEX Fabric Image Database (AFID) | https://www.aitex.es/afid/ | AFID (2019, 245 images, 4096 × 256 px) | 2026-12-09 | Public research dataset (Silvestre-Blanes et al., Autex Research Journal 2019; non-commercial research/education; not redistributed in repo) |
| MVTec AD (texture classes: carpet, grid, leather, tile, wood) | https://www.mvtec.com/company/research/datasets/mvtec-ad | MVTec AD v1.0 (CVPR 2019) | 2026-12-09 | CC BY-NC-SA 4.0 (non-commercial) |

## Setup & Data Preparation

1. Download AITEX AFID and extract into `data/aitex/` (`Defect_images/`, `Mask_images/`, `NODefect_images/`).
2. Download MVTec AD and extract `carpet`, `grid`, `leather`, `tile`, `wood` into `data/mvtec/`.
3. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Generate fixed seeded splits and SHA-256 checksums (already committed under `splits/`):
   ```bash
   python scripts/make_splits.py
   ```

## Reproducing Results (One Command Each)

- **Train (fit memory banks on defect-free images only):**
  ```bash
  python train.py --config configs/aitex.yaml --all
  python train.py --config configs/mvtec.yaml --all
  ```
- **Calibrate validation thresholds (AITEX validation split only):**
  ```bash
  python calibrate.py
  ```
- **Evaluate (AUROC, full grading pipeline, latency & acceptance scoreboard):**
  ```bash
  python evaluate.py --method patchcore --dataset aitex --save-maps 3
  python evaluate.py --method patchcore --dataset mvtec --save-maps 3
  python evaluate.py --method gabor --dataset aitex
  python evaluate.py --method gabor --dataset mvtec
  python evaluate_pipeline.py --split test
  python -m scripts.scoreboard
  ```
- **Additional reports (preprocessing figure, parameter justification, ablations, failure cases):**
  ```bash
  python -m scripts.show_preprocess --image data/aitex/Defect_images/Defect_images/0001_002_00.png
  python -m scripts.justify_params
  python -m scripts.summarize_ablation
  python -m scripts.pick_failures
  ```

## Demo & Viva Live Re-fit

- **CLI single-image inspection (outputs overlay PNG + JSON):**
  ```bash
  python demo.py --image data/aitex/Defect_images/Defect_images/0001_002_00.png
  ```
- **Gradio web UI:**
  ```bash
  python demo.py --gradio
  ```
- **Live viva re-fit on N good images of one fabric:**
  ```bash
  python -m scripts.viva_refit --fabric-code 00 --num-good 5 --image data/aitex/Defect_images/Defect_images/0001_002_00.png
  ```

## Configuration

All paths, seeds, preprocessing, model parameters, and 4-point grading rules live in `configs/` (`data.yaml`, `preprocess.yaml`, `aitex.yaml`, `mvtec.yaml`, `baseline.yaml`, `grading.yaml`) with no hard-coded thresholds in source code.
