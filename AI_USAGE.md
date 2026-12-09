# AI usage

Fill every [ ] part yourself before submission. Keep this file honest and specific.

## Tool
- Claude (Anthropic), used in a chat interface. [ ] dates / number of sessions

## What the AI produced
- Code: split script with SHA-256, preprocessing and tiling, Gabor baseline, PatchCore, evaluation,
  thresholds, mask / length / points, demo, ablation and failure-case scripts.
- Explanations of the methods and suggestions for the work plan.

## What we did ourselves
- [ ] Downloaded and checked the datasets (file counts, licence).
- [ ] Ran all training and evaluation (Kaggle / laptop) and report the numbers from our own runs.
- [ ] Read and understood every script we submit and can explain it in the viva.
- [ ] Changes we made to the AI code (list them).

## How we checked the AI output
- [ ] Which results we re-ran or compared, which problems we found and fixed
      (for example a mask that covered the whole fabric, a missing fabric 08 bank).

## Known limits we report
- Few validation images per fabric (2 defect-free), so thresholds are rough.
- Fabric 08 has no defect-free image, so it has no model and is excluded.
- [ ] Add what you find in the failure cases.
