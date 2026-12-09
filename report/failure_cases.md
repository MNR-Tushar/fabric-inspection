# Failure cases

Red outline = predicted defect, green outline = ground truth. Fill the last column after looking at each picture. Things to check: fabric edge or blank-side border, lighting change (`map_median` far from the other images), very thin or very small defect, ground-truth mask that looks wrong, a pattern the fit images never showed.

| # | Image | Fabric | Type | Score / threshold | Dice | Length pred / GT (mm) | Picture | Cause (write after looking) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0082_030_04.png | 04 | missed defect | 1.45 / 1.79 (map median 0.95) | 0.00 | 0.0 / 3.7 | outputs/failures/01_missed_0082_030_04.png | |
| 2 | 0055_019_06.png | 06 | missed defect | 1.55 / 1.69 (map median 0.95) | 0.00 | 0.0 / 1.7 | outputs/failures/02_missed_0055_019_06.png | |
| 3 | 0058_019_06.png | 06 | missed defect | 1.55 / 1.69 (map median 0.94) | 0.00 | 0.0 / 1.9 | outputs/failures/03_missed_0058_019_06.png | |
| 4 | 0043_019_04.png | 04 | missed defect | 1.68 / 1.79 (map median 0.94) | 0.00 | 0.0 / 2.7 | outputs/failures/04_missed_0043_019_04.png | |
| 5 | 0003_000_04.png | 04 | false alarm | 2.20 / 1.79 (map median 1.03) | - | - | outputs/failures/05_false_0003_000_04.png | |
| 6 | 0008_000_06.png | 06 | false alarm | 2.03 / 1.69 (map median 0.93) | - | - | outputs/failures/06_false_0008_000_06.png | |
| 7 | 0015_000_06.png | 06 | false alarm | 2.02 / 1.69 (map median 0.93) | - | - | outputs/failures/07_false_0015_000_06.png | |
| 8 | 0080_036_01.png | 01 | mask misses the defect | 3.37 / 1.78 (map median 1.81) | 0.00 | 6.2 / 902.6 | outputs/failures/08_mask_0080_036_01.png | |
| 9 | 0087_030_02.png | 02 | mask misses the defect | 3.21 / 1.51 (map median 1.30) | 0.00 | 128.2 / 2.6 | outputs/failures/09_mask_0087_030_02.png | |
| 10 | 0028_019_02.png | 02 | mask misses the defect | 2.88 / 1.51 (map median 1.60) | 0.00 | 62.8 / 1.5 | outputs/failures/10_mask_0028_019_02.png | |
