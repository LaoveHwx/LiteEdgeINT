import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize quant-tool output files.")
    parser.add_argument("--input-dir", default="results/quantized")
    parser.add_argument("--output", default="results/quantized/quant_summary.json")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    files = sorted(str(path.relative_to(input_dir)) for path in input_dir.glob("*") if path.is_file())
    summary = {"input_dir": str(input_dir), "files": files}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
