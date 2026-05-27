import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a PTQ experiment record for an ONNX model.")
    parser.add_argument("--model", default="results/baseline/model_fp32.onnx")
    parser.add_argument("--calibration", default="data/calibration")
    parser.add_argument("--output-dir", default="results/compressed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "stage": "ptq",
        "input_model": args.model,
        "calibration": args.calibration,
        "status": "placeholder",
        "note": "Wire this script to ONNX Runtime quantization or the VM quant-tool bridge.",
    }
    (output_dir / "ptq_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output_dir / 'ptq_report.json'}")


if __name__ == "__main__":
    main()
