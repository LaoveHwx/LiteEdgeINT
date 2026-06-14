import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.models import build_tinycnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse TinyCNN Conv-BN-ReLU blocks and export ONNX.")
    parser.add_argument("--checkpoint", default="results/baseline/tinycnn.pth")
    parser.add_argument("--output", default="results/compressed/bn_fusion_report.json")
    parser.add_argument("--output-model", default="results/compressed/model_bn_fused.onnx")
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_model = Path(args.output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_tinycnn(num_classes=checkpoint.get("num_classes", 10))
    model.load_state_dict(checkpoint["model"])
    model.eval()

    torch.ao.quantization.fuse_modules(
        model,
        [["features.0", "features.1", "features.2"], ["features.4", "features.5", "features.6"]],
        inplace=True,
    )

    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        model,
        dummy,
        str(output_model),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )

    checker_status = "not_run"
    checker_error = None
    try:
        import onnx

        onnx_model = onnx.load(str(output_model))
        onnx.checker.check_model(onnx_model)
        checker_status = "ok"
    except Exception as exc:
        checker_status = "failed"
        checker_error = str(exc)

    report = {
        "report_language": "zh-CN",
        "stage": "bn_fusion",
        "stage_name": "BN Fusion 算子融合",
        "checkpoint": args.checkpoint,
        "output_model": str(output_model),
        "status": "ok" if checker_status == "ok" else "failed",
        "status_note": "成功" if checker_status == "ok" else "失败",
        "checker": checker_status,
        "checker_note": "ONNX checker 通过" if checker_status == "ok" else "ONNX checker 失败",
        "fused_blocks": [["features.0", "features.1", "features.2"], ["features.4", "features.5", "features.6"]],
        "note": "已融合 TinyCNN 中的 Conv-BN-ReLU 模块，并导出 ONNX，用于后续部署对比。",
    }
    if checker_error:
        report["error"] = checker_error

    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if report["status"] != "ok":
        raise SystemExit(f"BN fusion export failed: {checker_error}")
    print(f"Wrote {output}")
    print(f"Wrote {output_model}")


if __name__ == "__main__":
    main()
