"""Collect the AUROC results of all variants into one table (printed and saved as markdown)."""
import argparse
import json
from pathlib import Path

RUNS = [("Gabor baseline", "outputs/gabor_aitex.json"),
        ("PatchCore ResNet18, no CLAHE, coreset 2% (main)", "outputs/patchcore_aitex.json"),
        ("PatchCore ResNet18, no CLAHE, coreset 5%", "outputs/ablation/noclahe_aitex.json"),
        ("PatchCore WideResNet50 + CLAHE, coreset 5%", "outputs/ablation/wrn50_aitex.json"),
        ("PatchCore ResNet18, coreset 2%", "outputs/ablation/coreset02_aitex.json"),
        ("PatchCore ResNet18, coreset 1%", "outputs/ablation/coreset01_aitex.json")]


def fmt(x):
    return "n/a" if x is None or x != x else f"{x:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/ablation_table.md")
    args = parser.parse_args()
    data = {}
    for name, path in RUNS:
        if Path(path).exists():
            data[name] = json.loads(Path(path).read_text())
        else:
            print(f"missing: {path} ({name})")

    lines = ["## Average AUROC on AITEX (fabrics with both good and defective images)", "",
             "| Variant | Val image | Val pixel | Test image | Test pixel |", "|---|---|---|---|---|"]
    for name, d in data.items():
        s = d["summary"]
        lines.append(f"| {name} | {fmt(s['val']['image_auroc'])} | {fmt(s['val']['pixel_auroc'])} | "
                     f"{fmt(s['test']['image_auroc'])} | {fmt(s['test']['pixel_auroc'])} |")
    fabrics = sorted({k for d in data.values() for k in d["results"]})
    lines += ["", "## Test image AUROC per fabric", "",
              "| Fabric | good / defective | " + " | ".join(data) + " |",
              "|---|---|" + "---|" * len(data)]
    for k in fabrics:
        first = next(d for d in data.values() if k in d["results"])["results"][k]["test"]
        cells = [fmt(d["results"][k]["test"]["image_auroc"]) if k in d["results"] else "n/a"
                 for d in data.values()]
        lines.append(f"| {k} | {first['n_good']} / {first['n_defective']} | " + " | ".join(cells) + " |")
    lines += ["", "Validation has only 2 defect-free images per fabric, so compare variants on the test split."]
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
