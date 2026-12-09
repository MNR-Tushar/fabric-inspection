# Viva cheat sheet

All numbers below come from our measured runs on the fixed splits (SHA-256 verified).

## The pipeline in one minute
1. Data: AITEX (4096x256 images) and MVTec AD textures. Split fixed once, SHA-256 checked on every run.
2. Preprocessing: 3x3 median filter + background division (Gaussian sigma 32), only on the fabric area (`use_clahe: false` in final main config based on validation/ablation). Blank white sides (`>= 250`) are trimmed and a 64 px edge margin is ignored.
3. Tiling: 256x256 tiles, stride 192 (64 px overlap), 21 tiles per AITEX image. Scores stitched by averaging.
4. Model: PatchCore. AITEX uses ResNet18 (`layer2 + layer3`, 3x3 local averaging, 2% greedy coreset); MVTec AD uses WideResNet50-2 (`layer2 + layer3`, `feature_dim: 384`, 2% greedy coreset). One memory bank per fabric/category (5.5–8.8 MB). Score = Euclidean distance to the nearest stored patch.
5. Decision: image score = max of the anomaly map inside `valid`. Image threshold and pixel threshold come from `calibrate.py` (3-fold CV on fit good images + validation split, FPR <= 15%).
6. Mask: threshold the map (`max(t_pix, peak_fraction * peak, median + 3 * MAD)`), close gaps (`5x5` ellipse), drop regions under `min_area_px: 25`. Length = maximum Feret diameter inside a region (`0.25 mm/px`). Points from the 4-point table, reject when `total_points >= 1` (`configs/grading.yaml`).

## Numbers to have ready
| What | Value | File |
|---|---|---|
| Gabor baseline AITEX test image / pixel AUROC | 0.742 / 0.886 | outputs/gabor_aitex.json |
| PatchCore AITEX test image / pixel AUROC | 0.883 / 0.961 | outputs/patchcore_aitex.json |
| PatchCore MVTec test image / pixel AUROC | 0.976 / 0.941 | outputs/patchcore_mvtec.json |
| Decision precision / recall / FRR on AITEX test | 0.921 / 0.784 (58/74) / 0.119 (5/42) | outputs/pipeline_test.json |
| Latency per image on laptop CPU (116 runs, 10 threads) | mean 1441 ms, median 1482 ms, p95 1776 ms | outputs/pipeline_test.json |
| Memory bank size | 5.5–7.9 MB (AITEX), 7.2–8.8 MB (MVTec) | outputs/banks/ |
| Ablation | Gabor 0.742/0.886 vs Main (no CLAHE, 2%) 0.883/0.961 vs no CLAHE 5% 0.878/0.964 vs WRN50+CLAHE 5% 0.876/0.956 | outputs/ablation_table.md |

## Live changes (one command each)
- Re-fit one fabric on 5 good images, then inspect:
  `python -m scripts.viva_refit --fabric-code 00 --num-good 5 --image "data/aitex/Defect_images/Defect_images/0001_002_00.png"`
- Only train: `python train.py --config configs/aitex.yaml --fabric-code 00 --num-good 5 --out-dir outputs/viva`
- Demo page: `python demo.py --gradio`   Command line: `python demo.py --image "data/aitex/Defect_images/Defect_images/0001_002_00.png"`
- Run the re-fit once before the viva and note how long it takes on this laptop.

## Questions to prepare
- Why one bank per fabric? Normal texture of one fabric can hide a defect of another.
- Why is training so short? No backpropagation, only feature extraction and coreset selection.
- Why threshold on validation + fit CV, not test? Test must stay unseen. Validation alone only has 2 defect-free images per fabric, so adding 3-fold CV on the 12 fit images keeps false rejects <= 15% (11.9% on test).
- Why is pixel AUROC higher than image AUROC? Most pixels are easy normal pixels, while image AUROC depends on the single max score per image (including small 1–4 mm defects or roller borders).
- What does the ignored edge margin cost? A defect inside the 64 px margin next to a blank side cannot be found.
- Failure cases: see [failure_cases.md](file:///C:/Users/Md%20Naimur%20Rahman/OneDrive/Desktop/fabric-step1/fabric-inspection/report/failure_cases.md) (dominant cause: non-fabric grey roller regions on the left of several AITEX images).
