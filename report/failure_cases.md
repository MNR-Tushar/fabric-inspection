# Failure cases

Red outline = predicted defect, green outline = ground truth. Grouped by root cause (C7), with one proposed fix per group.

| # | Image | Fabric | Type | Score / threshold | Dice | Length pred / GT (mm) | Picture | Cause |
|---|---|---|---|---|---|---|---|---|
| 1 | 0065_022_00.png | 00 | missed defect | 1.09 / 1.53 (map median 0.81) | 0.00 | 0.0 / 37.8 | outputs/failures/01_missed_0065_022_00.png | Faint horizontal thread defect right next to the trimmed left edge margin; heatmap peaks slightly (~1.09) below the CV threshold (1.53) |
| 2 | 0063_022_00.png | 00 | missed defect | 1.16 / 1.53 (map median 0.80) | 0.00 | 0.0 / 24.6 | outputs/failures/02_missed_0063_022_00.png | Same faint defect type (`022`) near the left fabric edge; localised hotspot visible in heatmap (1.16) but below threshold (1.53) |
| 3 | 0055_019_06.png | 06 | missed defect | 1.46 / 1.67 (map median 0.91) | 0.00 | 0.0 / 1.7 | outputs/failures/03_missed_0055_019_06.png | Tiny 1.7 mm point defect at top border; heatmap spots it (red dot), but high threshold (1.67, inflated by left roller noise in fabric 06) misses it |
| 4 | 0039_019_02.png | 02 | missed defect | 1.33 / 1.50 (map median 0.80) | 0.00 | 0.0 / 2.3 | outputs/failures/04_missed_0039_019_02.png | Very small 2.3 mm defect near the stride-8 (2 mm) feature resolution limit; score (1.33) stays below threshold (1.50) |
| 5 | 0015_000_06.png | 06 | false alarm | 2.00 / 1.67 (map median 0.89) | - | - | outputs/failures/05_false_0015_000_06.png | Non-fabric grey machine roller / bed on the left side (`x = 0..760`, intensity < 250 so not trimmed); horizontal roller streak triggers false alarm |
| 6 | 0020_000_06.png | 06 | false alarm | 1.97 / 1.67 (map median 0.89) | - | - | outputs/failures/06_false_0020_000_06.png | Same non-fabric grey machine roller on the left (`x = 0..760`) not removed by white-only background trimming (`background_level: 250`) |
| 7 | 0003_000_04.png | 04 | false alarm | 2.05 / 1.76 (map median 1.00) | - | - | outputs/failures/07_false_0003_000_04.png | Same non-fabric grey roller/selvedge region on the left (`x = 0..550`) with bright horizontal lines not trimmed by `fabric_columns` |
| 8 | 0080_036_01.png | 01 | mask misses the defect | 3.49 / 1.43 (map median 1.73) | 0.00 | 7.1 / 902.6 | outputs/failures/08_mask_0080_036_01.png | Long 902.6 mm dark stripe shifts `map_median` up to 1.73; `med + 3 * spread` threshold keeps only a 7.1 mm peak on an adjacent bright thread |
| 9 | 0087_030_02.png | 02 | mask misses the defect | 3.26 / 1.50 (map median 1.23) | 0.00 | 127.8 / 2.6 | outputs/failures/09_mask_0087_030_02.png | Left grey machine bed (`x = 0..450`) dominates as a 127.8 mm predicted region while the true 2.6 mm defect is on the right side of the fabric |
| 10 | 0022_019_02.png | 02 | mask misses the defect | 2.75 / 1.50 (map median 1.28) | 0.00 | 123.8 / 2.0 | outputs/failures/10_mask_0022_019_02.png | Entire left non-fabric roller/seam (`x = 0..450`) flagged as a 123.8 mm defect, masking out the tiny 2.0 mm defect on the fabric |

## Failure Groups and Proposed Fixes

1. **Non-fabric grey machine roller/bed not trimmed (Cases 5, 6, 7, 9, 10):** `fabric_columns` only trims pixels `>= 250` (pure white), so grey machine rollers (`x = 0..450–760`) remain inside `valid` and cause both false rejects and huge wrong masks. **Proposed fix:** Detect vertical texture periodicity / white seam boundary (or gradient/variance change) to trim non-woven machine margins in `fabric_columns`.
2. **Subtle or tiny defects near resolution/threshold boundary (Cases 1, 2, 3, 4):** Defects of 1.7–2.3 mm (`~7–9 px`) or faint defects near the left edge fall just under the per-fabric threshold (`1.09–1.46` vs `1.50–1.67`). **Proposed fix:** Use multi-scale features (`layer1 + layer2 + layer3`) or a local high-resolution refinement head, and calibrate thresholds once roller regions are excluded.
3. **Whole-image map shift suppressing long defects (Case 8):** When a defect spans most of the image (`902.6 mm`), `map_median` rises (`1.73`) and `med + 3 * spread` thresholds away the main defect body. **Proposed fix:** Use a lower-quantile background baseline (e.g., 25th percentile or fit-split normal map median) instead of the test image's own median when thresholding the mask.
