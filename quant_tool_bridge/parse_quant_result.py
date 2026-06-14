import argparse
import json
from pathlib import Path
from typing import Any


def normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="解析 quant-tool M1 输出报告。")
    parser.add_argument("--input-dir", default="results/quantized")
    parser.add_argument("--output", default="results/quantized/quant_summary.json")
    parser.add_argument("--report-name", default="quant_report.json")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(str(path.relative_to(input_dir)) for path in input_dir.glob("*") if path.is_file())
    report_path = input_dir / args.report_name

    summary = {
        "input_dir": str(input_dir),
        "files": files,
        "report_path": str(report_path),
        "has_quant_report": report_path.is_file(),
        "m1_boundary_confirmed": False,
    }

    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        status = report.get("status")
        onnx_supported = normalize_bool(report.get("onnx_supported"))
        int8_weight_path = input_dir / "int8_weight.bin"
        quant_params_path = input_dir / "quant_params.json"
        summary.update(
            {
                "status": status,
                "onnx_supported": onnx_supported,
                "status_is_unsupported": status == "unsupported",
                "onnx_supported_is_false": onnx_supported is False,
                "status_is_success": status == "success",
                "m1_boundary_confirmed": status == "unsupported" and onnx_supported is False,
                "m2a_artifacts_present": int8_weight_path.is_file() and quant_params_path.is_file(),
                "int8_weight_path": str(int8_weight_path),
                "quant_params_path": str(quant_params_path),
                "report": report,
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已写入 {output}")


if __name__ == "__main__":
    main()
