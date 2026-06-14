import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="调用虚拟机中的 EdgeAIquant_toolkit 工程 CLI，并校验 quant_report.json。"
    )
    parser.add_argument(
        "--quant-tool",
        required=True,
        help="quant-tool 可执行文件或仓库目录，例如 /home/lar/workspace/EdgeAIquant_toolkit。",
    )
    parser.add_argument("--model", required=True, help="输入 ONNX 模型路径。")
    parser.add_argument("--calibration", required=True, help="校准数据目录。")
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        required=True,
        help="quant-tool 输出目录，会在其中生成 quant_report.json。",
    )
    parser.add_argument("--bit-width", type=int, default=8, help="量化位宽，M1 默认使用 8。")
    parser.add_argument("--platform", default="cpu", help="目标平台，M1 默认使用 cpu。")
    parser.add_argument("--report-name", default="quant_report.json", help="quant-tool 报告文件名。")
    parser.add_argument(
        "--expected-status",
        choices=("auto", "unsupported", "success"),
        default="auto",
        help="期望报告状态。auto 同时接受 M1 unsupported 与 M2-A success。",
    )
    parser.add_argument(
        "--require-artifacts",
        action="store_true",
        help="要求输出目录中存在 int8_weight.bin 与 quant_params.json。",
    )
    parser.add_argument("--dry-run", action="store_true", help="只写入命令计划，不实际调用 quant-tool。")
    return parser.parse_args()


def resolve_executable(quant_tool_arg: str) -> str:
    quant_tool = Path(quant_tool_arg)
    if quant_tool.is_file():
        return str(quant_tool)

    candidates = [
        quant_tool / "output" / "bin" / "edgequant_tool",
        quant_tool / "edgequant_tool",
        quant_tool / "bin" / "edgequant_tool",
        quant_tool / "quant-tool",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    normalized = quant_tool_arg.rstrip("/")
    binary_names = {"edgequant_tool", "quant-tool"}
    if normalized.split("/")[-1] in binary_names:
        return quant_tool_arg
    if quant_tool_arg.startswith("/"):
        return f"{normalized}/output/bin/edgequant_tool"
    return str(candidates[0])


def load_report(report_path: Path) -> dict[str, Any]:
    if not report_path.is_file():
        raise SystemExit(f"未找到 quant-tool 报告文件: {report_path}")
    try:
        return json.loads(report_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"quant-tool 报告不是合法 JSON: {report_path}; {exc}") from exc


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


def is_foreign_posix_path(path_text: str) -> bool:
    return os.name == "nt" and path_text.startswith("/")


def report_display_path(output_dir_arg: str, report_name: str, report_path: Path) -> str:
    if output_dir_arg.startswith("/"):
        return f"{output_dir_arg.rstrip('/')}/{report_name}"
    return report_path.as_posix()


def validate_report(
    report: dict[str, Any],
    report_path: Path,
    expected_status: str,
    require_artifacts: bool,
) -> dict[str, Any]:
    status = report.get("status")
    onnx_supported = normalize_bool(report.get("onnx_supported"))
    output_dir = report_path.parent
    int8_weight_path = output_dir / "int8_weight.bin"
    quant_params_path = output_dir / "quant_params.json"

    checks = {
        "report_path": str(report_path),
        "status": status,
        "onnx_supported": onnx_supported,
        "status_is_unsupported": status == "unsupported",
        "onnx_supported_is_false": onnx_supported is False,
        "status_is_success": status == "success",
        "int8_weight_exists": int8_weight_path.is_file(),
        "quant_params_exists": quant_params_path.is_file(),
        "int8_weight_path": str(int8_weight_path),
        "quant_params_path": str(quant_params_path),
    }

    if expected_status == "unsupported" and not checks["status_is_unsupported"]:
        raise SystemExit(
            f"quant-tool 报告校验失败: 期望 status == 'unsupported'，实际为 {status!r}。"
        )
    if expected_status == "success" and not checks["status_is_success"]:
        raise SystemExit(
            f"quant-tool 报告校验失败: 期望 status == 'success'，实际为 {status!r}。"
        )
    if expected_status == "auto" and status not in {"unsupported", "success"}:
        raise SystemExit(f"quant-tool 报告校验失败: 未知 status={status!r}。")

    if status == "unsupported" and onnx_supported is not False:
        raise SystemExit("M1 边界校验失败: status=unsupported 时必须 onnx_supported=false。")
    if (status == "success" or require_artifacts) and (
        not checks["int8_weight_exists"] or not checks["quant_params_exists"]
    ):
        raise SystemExit(
            "M2-A 产物校验失败: 需要 int8_weight.bin 和 quant_params.json 同时存在。"
        )

    return checks


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    plan_output_dir = output_dir
    if args.dry_run and is_foreign_posix_path(args.output_dir):
        plan_output_dir = Path("results") / "quant_tool_bridge_dry_run"
    plan_output_dir.mkdir(parents=True, exist_ok=True)

    executable = resolve_executable(args.quant_tool)
    command = [
        executable,
        "--model",
        args.model,
        "--calibration",
        args.calibration,
        "--output-dir",
        args.output_dir,
        "--bit-width",
        str(args.bit_width),
        "--platform",
        args.platform,
    ]

    report_path = output_dir / args.report_name
    report_path_for_command = report_display_path(args.output_dir, args.report_name, report_path)
    plan = {
        "command": command,
        "dry_run": args.dry_run,
        "expected_report": report_path_for_command,
        "expected_status": args.expected_status,
        "require_artifacts": args.require_artifacts,
        "note": "M1 会返回 unsupported；M2-A 会返回 success 并生成 int8_weight.bin + quant_params.json。",
    }
    (plan_output_dir / "quant_tool_command.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    if not Path(executable).exists():
        raise SystemExit(f"未找到 quant-tool 可执行文件: {executable}")

    subprocess.run(command, check=True)
    report = load_report(report_path)
    checks = validate_report(report, report_path, args.expected_status, args.require_artifacts)

    summary = {
        "quant_tool_finished": True,
        "m1_boundary_confirmed": checks["status_is_unsupported"] and checks["onnx_supported_is_false"],
        "m2a_artifacts_present": checks["int8_weight_exists"] and checks["quant_params_exists"],
        "checks": checks,
        "report": report,
    }
    summary_path = output_dir / "quant_tool_bridge_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"quant-tool 已完成，报告路径: {report_path}")
    if summary["m1_boundary_confirmed"]:
        print("M1 边界已确认: status == 'unsupported' 且 onnx_supported == false。")
    if summary["m2a_artifacts_present"]:
        print("M2-A 产物已确认: int8_weight.bin 与 quant_params.json 均存在。")
    print(f"bridge 摘要已写入: {summary_path}")


if __name__ == "__main__":
    main()
