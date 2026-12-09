"""Demo: inspect one image on the command line, or start the Gradio page (--gradio)."""
import argparse
import json
from pathlib import Path

import cv2

from evaluate import load_gray
from src.service import InspectionService, fabric_code_from_name, summary_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="image to inspect (command-line mode)")
    parser.add_argument("--fabric-code", help="default: read from the AITEX file name")
    parser.add_argument("--gradio", action="store_true", help="start the web page")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--thresholds", default="outputs/thresholds_aitex.json")
    parser.add_argument("--out-dir", default="outputs/demo")
    args = parser.parse_args()
    svc = InspectionService(banks_dir=args.banks_dir, thresholds=args.thresholds)

    if args.gradio:
        import gradio as gr

        def run(path, choice):
            if path is None:
                raise gr.Error("Upload an image first.")
            code = fabric_code_from_name(path) if choice == "auto" else choice
            if code is None:
                raise gr.Error("File name has no AITEX fabric code. Choose the fabric code.")
            try:
                result, _, overlay = svc.inspect(load_gray(path), code)
            except ValueError as err:
                raise gr.Error(str(err))
            return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), summary_text(result), result

        page = gr.Interface(
            run,
            [gr.Image(type="filepath", label="Fabric image"),
             gr.Dropdown(["auto"] + svc.codes(), value="auto", label="Fabric code")],
            [gr.Image(label="Result (red: defect, yellow: box)"),
             gr.Textbox(label="Summary", lines=6), gr.JSON(label="JSON")],
            title="Fabric defect inspection", flagging_mode="never")
        page.launch(server_name="127.0.0.1", server_port=args.port)
        return

    if not args.image:
        raise SystemExit("Give --image, or use --gradio.")
    code = args.fabric_code or fabric_code_from_name(args.image)
    if code is None:
        raise SystemExit("Cannot read the fabric code from the file name. Use --fabric-code.")
    img = load_gray(args.image)
    result, _, overlay = svc.inspect(img, code)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    (out / f"{stem}.json").write_text(json.dumps({"image": Path(args.image).name,
                                                  "fabric_code": code, **result}, indent=2))
    cv2.imwrite(str(out / f"{stem}.png"), overlay)
    print(summary_text(result))
    print(f"saved {out / (stem + '.json')} and {out / (stem + '.png')}")


if __name__ == "__main__":
    main()
