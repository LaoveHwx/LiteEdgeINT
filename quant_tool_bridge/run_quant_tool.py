import argparse
import json
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Call an external quant-tool from the VM.")
    parser.add_argument("--quant-tool", required=True, help="Path to the external quant-tool directory or binary.")
    parser.add_argument("--model", required=True, help="Input ONNX model.")
    parser.add_argument("--calibration", required=True, help="Calibration data directory.")
    parser.add_argument("--output", required=True, help="Output directory for quantized artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Only write the command plan.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    quant_tool = Path(args.quant_tool)
    executable = quant_tool if quant_tool.is_file() else quant_tool / "quant-tool"
    command = [
        str(executable),
        "--model",
        args.model,
        "--calibration",
        args.calibration,
        "--output",
        str(output),
    ]

    plan = {"command": command, "dry_run": args.dry_run}
    (output / "quant_tool_command.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    if not executable.exists():
        raise SystemExit(f"quant-tool executable not found: {executable}")

    subprocess.run(command, check=True)
    print(f"quant-tool finished, outputs should be in {output}")


if __name__ == "__main__":
    main()
