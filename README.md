# Fabric Defect Inspection

## Step 1: data and splits
1. Download AITEX (https://www.aitex.es/afid/) and extract into `data/aitex/`.
2. Download MVTec AD (https://www.mvtec.com/company/research/datasets/mvtec-ad) and
   extract carpet, grid, leather, tile, wood into `data/mvtec/`.
3. `pip install -r requirements.txt`
4. `python scripts/make_splits.py`
5. Commit `splits/` before any tuning.

| Dataset | Version | Download date | Licence |
|---|---|---|---|
| AITEX AFID | fill in | fill in | check the official page |
| MVTec AD | fill in | fill in | CC BY-NC-SA 4.0 |
