# Viva cheat sheet

Write the numbers from your own runs (marked <...>). Do not quote numbers you have not run.

## The pipeline in one minute
1. Data: AITEX (4096x256 images) and MVTec AD textures. Split fixed once, SHA-256 checked on every run.
2. Preprocessing: median filter, background division, CLAHE, only on the fabric area. Blank sides are trimmed,
   a 64 px margin next to a trimmed side is ignored.
3. Tiling: 256x256 tiles, stride 192 (64 px overlap), 21 tiles per AITEX image. Scores stitched by averaging.
4. Model: PatchCore. ResNet18 (layer2 + layer3), 3x3 local averaging, greedy coreset <ratio in configs/aitex.yaml>
   of the normal patches. One memory bank per fabric. Score = distance to the nearest stored patch.
5. Decision: image score = max of the anomaly map. Image threshold and pixel threshold come from the
   validation split (`calibrate.py`).
6. Mask: threshold the map, close gaps, drop regions under min_area_px. Length = longest distance inside a region.
   Points from the length table, accept / reject from total points (`configs/grading.yaml`).

## Numbers to have ready
| What | Value | File |
|---|---|---|
| Gabor baseline AITEX test image / pixel AUROC | <...> | outputs/gabor_aitex.json |
| PatchCore AITEX test image / pixel AUROC | <...> | outputs/patchcore_aitex.json |
| PatchCore MVTec image / pixel AUROC | <...> | outputs/patchcore_mvtec.json |
| Decision precision / recall on test | <...> | outputs/pipeline_test.json |
| Latency per image on laptop CPU | <...> ms | outputs/pipeline_test.json |
| Memory bank size | <...> MB | train.py output |
| Ablation | <...> | outputs/ablation_table.md |

## Live changes (one command each)
- Re-fit one fabric on 5 good images, then inspect:
  `python -m scripts.viva_refit --fabric-code 00 --num-good 5 --image "<path>"`
- Only train: `python train.py --config configs/aitex.yaml --fabric-code 00 --num-good 5 --out-dir outputs/viva`
- Demo page: `python demo.py --gradio`   Command line: `python demo.py --image "<path>"`
- Run the re-fit once before the viva and note how long it takes on this laptop.

## Questions to prepare
- Why one bank per fabric? Normal texture of one fabric can hide a defect of another.
- Why is training so short? No backpropagation, only feature extraction and coreset selection.
- Why threshold on validation, not test? Test must stay unseen. Limit: 2 defect-free validation images per fabric.
- Why is pixel AUROC higher than image AUROC? Most pixels are easy normal pixels. <check with your numbers>
- What does the ignored edge margin cost? A defect inside the margin cannot be found.
- Failure cases: <see report/failure_cases.md>.
