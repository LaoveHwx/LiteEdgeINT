import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal PTQ experiment for an ONNX model.")
    parser.add_argument("--model", default="results/baseline/model_fp32.onnx")
    parser.add_argument("--calibration", default="data/calibration")
    parser.add_argument("--output-dir", default="results/compressed")
    parser.add_argument("--output-model", default="model_dynamic_int8.onnx")
    return parser.parse_args()


def file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_model = output_dir / args.output_model

    status = "ok"
    error = None
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(model_path),
            model_output=str(output_model),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
    except Exception as exc:
        status = "failed"
        error = str(exc)

    input_size = file_size(model_path)
    output_size = file_size(output_model)
    reduction = None
    if input_size and output_size:
        reduction = 1.0 - (output_size / input_size)

    report = {
        "stage": "ptq",
        "method": "onnxruntime.quantization.quantize_dynamic",
        "op_types_to_quantize": ["MatMul", "Gemm"],
        "input_model": str(model_path),
        "calibration": args.calibration,
        "output_model": str(output_model),
        "status": status,
        "input_size_bytes": input_size,
        "output_size_bytes": output_size,
        "size_reduction_ratio": reduction,
        "note": "第一版 PTQ 只量化 MatMul/Gemm 权重，Conv 暂时保留 FP32，确保压缩模型可以在 ONNX Runtime CPU 中正常推理。完整 Conv INT8 量化留到静态 PTQ 或虚拟机 quant-tool 阶段处理。",
    }
    if error:
        report["error"] = error
    report["report_language"] = "zh-CN"
    report["stage_name"] = "训练后量化 PTQ"
    report["status_note"] = "成功" if status == "ok" else "失败"
    (output_dir / "ptq_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if status != "ok":
        raise SystemExit(f"PTQ failed: {error}")
    print(f"Wrote {output_dir / 'ptq_report.json'}")
    print(f"Wrote {output_model}")


if __name__ == "__main__":
    main()
