import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.models import build_tinycnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export TinyCNN checkpoint to ONNX.")
    parser.add_argument("--checkpoint", default="results/baseline/tinycnn.pth")
    parser.add_argument("--output", default="results/baseline/model_fp32.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--report", default="results/baseline/onnx_check_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_tinycnn(num_classes=checkpoint.get("num_classes", 10))
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )

    status = {"onnx_path": str(output), "opset": args.opset, "checker": "not_run"}
    try:
        import onnx

        onnx_model = onnx.load(str(output))
        onnx.checker.check_model(onnx_model)
        status["checker"] = "ok"
    except Exception as exc:
        status["checker"] = "failed"
        status["error"] = str(exc)

    report.write_text(
        "# ONNX 导出报告\n\n"
        f"- ONNX 模型路径：`{status['onnx_path']}`\n"
        f"- Opset 版本：`{status['opset']}`\n"
        f"- ONNX checker：`{status['checker']}`\n\n"
        "## 原始记录\n\n```json\n"
        + json.dumps(status, indent=2, ensure_ascii=False)
        + "\n```\n",
        encoding="utf-8",
    )
    print(f"Exported ONNX to {output}")
    print(f"Wrote report to {report}")


if __name__ == "__main__":
    main()
