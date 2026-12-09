"""Fit a PatchCore memory bank per fabric (AITEX) or category (MVTec AD)."""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from evaluate import group_of, load_gray, read_split
from src.data import Resolver
from src.patchcore import PatchCore
from src.preprocess import preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)                 # configs/aitex.yaml or mvtec.yaml
    parser.add_argument("--fabric-code", help="AITEX fabric code, e.g. 00")
    parser.add_argument("--category", help="MVTec category, e.g. carpet")
    parser.add_argument("--all", action="store_true", help="every fabric / category")
    parser.add_argument("--num-good", type=int, help="use only this many fit images (viva)")
    parser.add_argument("--data-root", help="dataset folder (overrides configs/data.yaml)")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--pre-config", default="configs/preprocess.yaml")
    parser.add_argument("--backbone-from", help="bank.pt whose saved ResNet weights are reused "
                                                "(no internet needed, same backbone only)")
    parser.add_argument("--out-dir", default="outputs/banks")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    pre_cfg = {**yaml.safe_load(Path(args.pre_config).read_text()), **cfg.get("preprocess", {})}
    dataset = cfg["dataset"]
    if dataset == "mvtec":
        pre_cfg["background_level"] = 256              # no blank sides to trim
    resolver = Resolver(args.data_root or data_cfg[f"{dataset}_root"], dataset)

    groups = defaultdict(list)
    for rel in read_split(data_cfg["split_dir"], dataset, "fit"):
        groups[group_of(dataset, rel)].append(rel)
    wanted = args.fabric_code or args.category
    if args.all:
        keys = sorted(groups)
    elif wanted in groups:
        keys = [wanted]
    else:
        raise SystemExit(f"Give --all, or one of: {', '.join(sorted(groups))}")

    for key in keys:
        files = sorted(groups[key])[:args.num_good] if args.num_good else sorted(groups[key])
        print(f"[{dataset} {key}] fitting on {len(files)} good images")
        start = time.time()
        if args.backbone_from:
            model = PatchCore(cfg, pretrained=False)
            model.net.load_state_dict(torch.load(args.backbone_from, map_location="cpu",
                                                 weights_only=True)["backbone"])
        else:
            model = PatchCore(cfg)
        images = (preprocess(load_gray(resolver.path(rel)), pre_cfg) for rel in files)
        model.fit(images)
        out = Path(args.out_dir) / dataset / key
        out.mkdir(parents=True, exist_ok=True)
        mb = model.save(out / "bank.pt")
        print(f"  bank {tuple(model.bank.shape)} = {mb:.1f} MB, {time.time() - start:.0f} s")
        if mb > 200:
            print("  WARNING: memory bank is over 200 MB. Lower coreset_ratio.")
    if resolver.fallback:
        print(f"note: {resolver.fallback} files were found by file name (folder layout differs)")


if __name__ == "__main__":
    main()
