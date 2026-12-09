# AI usage log (appendix C13)

Fill every [ ] yourself before submission. Keep it specific and honest.

## Tool
- Claude (Anthropic), chat interface. [ ] number of sessions / dates

## What was delegated to the AI
- Split script with SHA-256, preprocessing and tiling, Gabor baseline, PatchCore (fit, coreset, scoring),
  evaluation, threshold selection, mask / length / points, demo, ablation and failure-case scripts.
- Explanations of the methods and the work plan.

## What failed or had to be corrected (facts from our sessions)
- Pinned `numpy==2.0.2` could not be built on Python 3.13 (Windows); changed to 2.1.3.
- Path with spaces broke a command-line argument; relative paths in quotes fixed it.
- Preprocessing created false edges next to the blank (no fabric) side of some AITEX images;
  a valid-area mask and an edge margin were added.
- Several commands were first pasted with `<placeholder>` text, so Kaggle training never started.
- First mask rule covered the whole fabric when the whole anomaly map was high; a median-based
  threshold was added and chosen on validation Dice.
- `evaluate.py` silently skipped fabric 08 (no defect-free image); a crash in `evaluate_pipeline.py`
  exposed it, and both now print a note.
- Code was tested only on synthetic data with random weights by the AI; real results come from our runs.
- [ ] Add anything else you found.

## What we verified or changed ourselves
- [ ] Dataset download, file counts, licences.
- [ ] All training / evaluation runs (Kaggle, laptop) and the numbers in the report.
- [ ] Reading every script and being able to explain each line in the viva.
- [ ] Our own changes to the AI code (list them).

## Known limits we report
- 2 defect-free validation images per fabric, so thresholds are rough.
- Fabric 08 has no defect-free image: no model, excluded.
- Many AITEX defects are 1-4 mm (4-16 px); the anomaly map resolution is about 8 px.
