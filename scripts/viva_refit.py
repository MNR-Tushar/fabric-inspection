"""Viva: re-fit one fabric on N good images, re-calibrate, and inspect an image. Prints timings."""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def run(label, cmd):
    start = time.time()
    print(f"\n=== {label} ===")
    subprocess.run(cmd, check=True)
    took = time.time() - start
    print(f"--- {label}: {took:.0f} s")
    return took


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fabric-code", required=True)
    parser.add_argument("--num-good", type=int, default=5)
    parser.add_argument("--image", help="image to inspect after the re-fit")
    parser.add_argument("--config", default="configs/aitex.yaml")
    parser.add_argument("--weights-from", help="bank.pt to take ResNet weights from "
                        "(default: outputs/banks/aitex/<code>/bank.pt, so no internet is needed)")
    parser.add_argument("--out-dir", default="outputs/viva")
    args = parser.parse_args()

    py, code = sys.executable, args.fabric_code
    weights = Path(args.weights_from or f"outputs/banks/aitex/{code}/bank.pt")
    cmd = [py, "train.py", "--config", args.config, "--fabric-code", code,
           "--num-good", str(args.num_good), "--out-dir", args.out_dir]
    if weights.exists():
        cmd += ["--backbone-from", str(weights)]
    else:
        print(f"note: {weights} not found, ResNet weights come from the torch cache (needs internet once)")
    thresholds = f"{args.out_dir}/thresholds_aitex.json"
    times = {"re-fit": run(f"re-fit fabric {code} on {args.num_good} good images", cmd)}
    times["calibrate"] = run("calibrate thresholds on the validation images of this fabric",
                             [py, "calibrate.py", "--banks-dir", args.out_dir, "--out", thresholds])
    if args.image:
        times["inspect"] = run("inspect", [py, "inspect_image.py", "--image", args.image,
                                           "--fabric-code", code, "--banks-dir", args.out_dir,
                                           "--thresholds", thresholds,
                                           "--out-dir", f"{args.out_dir}/inspect"])
    print("\nTimings: " + ", ".join(f"{k} {v:.0f} s" for k, v in times.items()) +
          f", total {sum(times.values()):.0f} s")


if __name__ == "__main__":
    main()
