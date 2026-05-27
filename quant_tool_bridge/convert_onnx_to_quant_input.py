import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare metadata for quant-tool input conversion.")
    parser.add_argument("--model", default="results/baseline/model_fp32.onnx")
    parser.add_argument("--output", default="results/quantized/quant_input_manifest.json")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"model": args.model, "status": "ready"}, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
