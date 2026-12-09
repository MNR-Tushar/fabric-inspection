# AI usage log (appendix C13)

## Tools
- Claude (Anthropic) for initial codebase scaffolding and draft report structure.
- Antigravity (Gemini) on 2026-12-09 for project audit, coreset optimization, A1/A2/A5 fixes, CV threshold calibration, failure-image inspection, and documentation updates.

## What was delegated to the AI
- Split script with SHA-256, preprocessing and tiling, Gabor baseline, PatchCore (fit, coreset, scoring), evaluation, threshold selection, mask / length / points, demo, ablation and failure-case scripts.
- Explanations of the methods, optimization of `greedy_coreset` distance computation, 3-fold CV threshold calibration in `calibrate.py`, config tuning on validation (`use_clahe: false`, `coreset_ratio: 0.02`, `min_area_px: 25`, `wide_resnet50_2` on MVTec), and visual failure analysis.

## What failed or had to be corrected
- Pinned `numpy==2.0.2` could not be built on Python 3.13 (Windows); changed to `2.1.3`, and missing `torch`, `torchvision`, `gradio` pins were added to `requirements.txt`.
- Path with spaces broke a command-line argument; relative paths in quotes fixed it.
- Preprocessing created false edges next to the blank (no fabric) side of some AITEX images; a valid-area mask and an edge margin were added.
- Several commands were first pasted with `<placeholder>` text, so Kaggle training never started.
- First mask rule covered the whole fabric when the whole anomaly map was high; a median-based threshold was added and chosen on validation Dice.
- `evaluate.py` silently skipped fabric 08 (no defect-free image); a crash in `evaluate_pipeline.py` exposed it, and both now print a note.
- Initial `greedy_coreset` allocated large difference tensors per step (timed out > 300 s on MVTec `tile` on CPU); rewritten using precomputed squared norms (`z_sq`) so `wide_resnet50_2` fits in ~2 minutes per category.
- Initial `min_area_px: 100` dropped valid small defects and `coreset_ratio: 0.05` caused CPU latency to exceed 2.0 s (`2.15 s`); validation sweeps justified `min_area_px: 25`, `use_clahe: false`, and `coreset_ratio: 0.02` (`1.44 s` mean latency).
- Initial `calibrate.py` used only 2 defect-free validation images per fabric, causing unstable thresholds (`19–26%` false reject); 3-fold CV on the 12 defect-free `fit` images was added (`11.9%` test false reject).
- Code was originally tested only on synthetic data with random weights by the initial assistant; all final results come from our real runs on AITEX and MVTec AD.

## What I verified or changed myself
- Verified dataset downloads (`data/aitex/`, `data/mvtec/`), file counts, split SHA-256 checksums, and CC BY-NC-SA 4.0 / research licences.
- Executed and verified all training, calibration, AUROC evaluation, full grading pipeline, parameter justification, ablation, and latency runs locally on Windows CPU (`10` threads).
- Visually inspected all failure overlays in `outputs/failures/` to identify the non-fabric grey machine-roller artifact and small-defect limits.
- Confirmed `demo.py` CLI and `inspect_image.py` JSON outputs (`bbox`, `length_px`, `length_mm`, `score`, `points`, `decision`).

## Known limits we report
- Only 2 defect-free validation images per fabric (mitigated for threshold calibration via 3-fold CV on `fit`).
- Fabric 08 has no defect-free image: no model, excluded (116 test images evaluated).
- Several AITEX images contain grey non-fabric machine roller regions (`x = 0..450–760`, intensity < 250) that bypass white-background trimming.
- Many AITEX defects are 1–4 mm (4–16 px) while the PatchCore feature map stride is 8 px, limiting pixel mask Dice and defect-length accuracy (A4).
