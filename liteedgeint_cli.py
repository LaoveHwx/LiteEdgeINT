# 打包v.1版本

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_VM_ROOT = "/home/lar/workspace/zorp"
DEFAULT_QUANT_TOOL = "/home/lar/workspace/EdgeAIquant_toolkit"

# 阶段 13 主机侧 calibrated 产物目录（13-A/13-B 主线）。
CALIB_DIR = "results/stage13/quantized_m3_calibrated"
QT = "quant_tool_bridge"


def build_stage13a_commands(vm_root: str, quant_tool: str) -> list[str]:
    params = f"{vm_root}/quantized_m2a/quant_params.json"
    return [
        f"cd {vm_root}",
        "python3 quant_tool_bridge/validate_int8_contract_v2.py "
        f"--params {params} "
        f"--output {vm_root}/quantized_m2a/int8_contract_v2_check.json "
        "--allow-incomplete",
        f"cd {quant_tool}",
        "git status --short",
        "git tag --list | sort",
        "find src include tests scripts -maxdepth 3 -type f | sort",
        'grep -R "quant_params\\|int8_weight\\|calibration\\|initializer\\|scale\\|bias" '
        "-n src include tests scripts | head -120",
    ]


def build_stage13b_vm_commands(vm_root: str) -> list[str]:
    """阶段 13-B 在虚拟机重建 int8_infer 并跑真实 INT8 完整前向。

    前置：把更新后的 runtime_cpp 源码与 calibrated 产物
    （quant_params.json/int8_weight.bin/int32_bias.bin/input_i8.bin）同步到虚拟机。
    """
    art = f"{vm_root}/quantized_m3_calibrated"
    return [
        f"cd {vm_root}/runtime_cpp",
        "rm -rf build",
        "cmake -S . -B build",
        "cmake --build build -j",
        f"ART={art}",
        "./build/int8_infer "
        "--params $ART/quant_params.json "
        "--weights $ART/int8_weight.bin "
        "--report $ART/runtime_loader_report_13b.json "
        "--int8-infer-report $ART/runtime_int8_inference.json "
        "--input-i8 $ART/input_i8.bin "
        "--bias-weights $ART/int32_bias.bin "
        "--inference-sample-count 32",
        "grep combined_logits_checksum $ART/runtime_int8_inference.json",
    ]


def cmd_stage13_plan(args: argparse.Namespace) -> None:
    plan = {
        "report_language": "zh-CN",
        "stage": "13",
        "title": "真实 INT8 推理补齐与开发版工具化",
        "steps": [
            {
                "id": "13-A",
                "name": "真实 INT8 契约补齐",
                "status": "done",
                "outputs": [
                    f"{CALIB_DIR}/quant_params.json (v2, status=success)",
                    f"{CALIB_DIR}/int32_bias.bin",
                    f"{CALIB_DIR}/int8_contract_v2_check.json",
                ],
            },
            {
                "id": "13-B",
                "name": "真实推理对齐",
                "status": "done",
                "outputs": [
                    f"{CALIB_DIR}/input_i8.bin",
                    f"{CALIB_DIR}/runtime_int8_inference.json (虚拟机)",
                    "results/stage13/int8_reference/int8_reference_logits.json",
                    f"{CALIB_DIR}/runtime_int8_fp32_compare.json",
                ],
            },
            {
                "id": "13-C",
                "name": "开发版工具化与可重复打包",
                "status": "in_progress",
                "outputs": ["统一入口 liteedgeint_cli.py", "results/dev_package/stage13/"],
            },
        ],
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False))


def cmd_vm_commands(args: argparse.Namespace) -> None:
    if args.stage == "13a":
        commands = build_stage13a_commands(args.vm_root, args.quant_tool)
        print("# 运行位置：Linux 虚拟机")
        print("# 目的：阶段 13-A，检查 M2-A 产物距离 v2 契约的缺口，并查看 quant-tool 代码位置。")
        print("\n".join(commands))
    elif args.stage == "13b":
        commands = build_stage13b_vm_commands(args.vm_root)
        print("# 运行位置：Linux 虚拟机")
        print("# 目的：阶段 13-B，重建 int8_infer 并跑真实 INT8 完整前向。")
        print("# 前置：同步 runtime_cpp 源码与 calibrated 产物到虚拟机。")
        print("# 预期：编译零 warning，combined_logits_checksum=5516080。")
        print("\n".join(commands))
    else:
        raise SystemExit(f"暂不支持的阶段: {args.stage}")


def _run_step(desc: str, argv: list[str]) -> dict:
    print(f"\n=== {desc} ===")
    print("$ " + " ".join(argv))
    result = subprocess.run(argv, text=True)
    ok = result.returncode == 0
    print(f"[{'OK' if ok else 'FAIL'}] {desc} (returncode={result.returncode})")
    return {"step": desc, "argv": argv, "returncode": result.returncode, "ok": ok}


def cmd_host_pipeline(args: argparse.Namespace) -> None:
    """按序运行阶段 13-A/13-B 的主机脚本，形成可重复开发版链路。

    需要在装有 numpy / onnxruntime 的环境（如 conda HSystem）中运行。
    """
    py = sys.executable
    steps = [
        ("13-A activation calibration + requant 注入", [py, f"{QT}/apply_activation_calibration.py"]),
        ("13-A v2 契约检查", [py, f"{QT}/validate_int8_contract_v2.py", "--params", f"{CALIB_DIR}/quant_params.json"]),
        ("13-B 校准样本量化为 int8 输入", [py, f"{QT}/prepare_int8_input.py"]),
        ("13-B Python INT8 参考前向", [py, f"{QT}/int8_reference_infer.py"]),
        ("13-B INT8 vs FP32 对齐", [py, f"{QT}/compare_int8_fp32_logits.py"]),
    ]
    results = []
    for desc, argv in steps:
        outcome = _run_step(desc, argv)
        results.append(outcome)
        if not outcome["ok"] and not args.keep_going:
            print(f"\n链路在「{desc}」中断（returncode={outcome['returncode']}）。")
            break

    summary = {
        "report_language": "zh-CN",
        "stage": "13-host-pipeline",
        "status": "success" if all(r["ok"] for r in results) else "failed",
        "steps": results,
        "note": "host-pipeline 仅运行主机侧步骤；C++ Runtime 真实 INT8 推理需在虚拟机执行 vm-commands --stage 13b。",
    }
    out = Path(CALIB_DIR) / "host_pipeline_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nhost-pipeline 汇总已写入: {out}  (status={summary['status']})")


def cmd_package(args: argparse.Namespace) -> None:
    """收集阶段 13 关键产物与报告，生成开发版打包目录与中文汇总。"""
    pkg = Path(args.output_dir)
    pkg.mkdir(parents=True, exist_ok=True)

    # 小体积文本产物直接复制；大二进制只登记路径与大小。
    text_artifacts = [
        f"{CALIB_DIR}/quant_params.json",
        f"{CALIB_DIR}/int8_contract_v2_check.json",
        f"{CALIB_DIR}/host_calibration_summary.json",
        f"{CALIB_DIR}/int8_input_meta.json",
        f"{CALIB_DIR}/runtime_int8_fp32_compare.json",
        f"{CALIB_DIR}/runtime_int8_inference.json",
        "results/stage13/int8_reference/int8_reference_logits.json",
        "docs/stage13a_m3_calibration_report.md",
        "docs/stage13b_int8_alignment_report.md",
    ]
    binary_artifacts = [
        f"{CALIB_DIR}/int8_weight.bin",
        f"{CALIB_DIR}/int32_bias.bin",
        f"{CALIB_DIR}/input_i8.bin",
    ]

    copied = []
    missing = []
    for rel in text_artifacts:
        src = Path(rel)
        if src.is_file():
            dst = pkg / src.name
            shutil.copy2(src, dst)
            copied.append({"name": src.name, "source": rel, "bytes": src.stat().st_size})
        else:
            missing.append(rel)

    binaries = []
    for rel in binary_artifacts:
        src = Path(rel)
        if src.is_file():
            binaries.append({"name": src.name, "source": rel, "bytes": src.stat().st_size})
        else:
            missing.append(rel)

    # 从对齐报告读关键指标（若存在）。
    alignment = {}
    cmp_path = Path(f"{CALIB_DIR}/runtime_int8_fp32_compare.json")
    if cmp_path.is_file():
        doc = json.loads(cmp_path.read_text(encoding="utf-8-sig"))
        alignment = {
            "int8_source": doc.get("int8_source"),
            "int8_vs_fp32": doc.get("int8_vs_fp32"),
            "accuracy_vs_label": doc.get("accuracy_vs_label"),
            "runtime_vs_reference": doc.get("runtime_vs_reference"),
        }

    manifest = {
        "report_language": "zh-CN",
        "stage": "13-C-dev-package",
        "status": "success",
        "package_dir": str(pkg).replace("\\", "/"),
        "copied_artifacts": copied,
        "binary_artifacts": binaries,
        "missing": missing,
        "alignment": alignment,
        "vm_root": args.vm_root,
        "vm_commands_13b": build_stage13b_vm_commands(args.vm_root),
        "note": "开发版可重复打包，不是最终发布版；后续 quant-tool/Runtime/剪枝/蒸馏增强时扩展同一入口。",
    }
    (pkg / "stage13_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    iv = alignment.get("int8_vs_fp32") or {}
    av = alignment.get("accuracy_vs_label") or {}
    lines = [
        "# LiteEdgeINT 阶段 13 开发版打包汇总",
        "",
        "本目录是阶段 13（真实 INT8 推理补齐 + 开发版工具化）的可重复打包结果。",
        "",
        "## 链路",
        "",
        "```text",
        "FP32 ONNX -> quant-tool 权重/bias/graph -> 主机 activation calibration (13-A)",
        "-> v2 quant_params.json (status=success) -> 主机量化输入 input_i8.bin (13-B)",
        "-> C++ Runtime 完整 INT8 前向 (虚拟机) -> 与 FP32 ONNX Runtime 对齐",
        "```",
        "",
        "## 对齐结果",
        "",
        f"- INT8 源: {alignment.get('int8_source', '未知')}",
        f"- INT8 vs FP32 top1 一致率: {iv.get('top1_agreement', '?')} 个一致"
        f"（比率 {iv.get('top1_agreement_rate', '?')}）",
        f"- logits 最大绝对误差: {iv.get('logits_max_abs_err', '?')}",
        f"- logits 平均绝对误差: {iv.get('logits_mean_abs_err', '?')}",
        f"- INT8 对标签准确率: {av.get('int8_top1_accuracy', '?')}（FakeData，仅工程对照）",
        f"- FP32 对标签准确率: {av.get('fp32_top1_accuracy', '?')}",
    ]
    rvr = alignment.get("runtime_vs_reference") or {}
    if rvr.get("checked"):
        lines.append(f"- C++ 与 Python 参考逐位一致: {rvr.get('exact_int32_match')}")
    lines += [
        "",
        "## 产物",
        "",
        "文本/报告（已复制到本目录）:",
        "",
    ]
    for item in copied:
        lines.append(f"- `{item['name']}` ({item['bytes']} B) <- `{item['source']}`")
    lines += ["", "二进制（按路径登记，未复制）:", ""]
    for item in binaries:
        lines.append(f"- `{item['name']}` ({item['bytes']} B) <- `{item['source']}`")
    if missing:
        lines += ["", "缺失（尚未生成或未拷回）:", ""]
        for rel in missing:
            lines.append(f"- `{rel}`")
    lines += [
        "",
        "## 复现",
        "",
        "主机（conda HSystem）:",
        "",
        "```bash",
        "python liteedgeint_cli.py host-pipeline",
        "```",
        "",
        "虚拟机（重建并跑 C++ INT8 推理）:",
        "",
        "```bash",
        "python liteedgeint_cli.py vm-commands --stage 13b",
        "```",
        "",
        "拷回 `runtime_int8_inference.json` 后再次 `host-pipeline` 即可得到 `int8_source=cpp_runtime` 的最终对齐。",
        "",
    ]
    (pkg / "stage13_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"开发版打包完成: {pkg}")
    print(f"- 复制文本产物 {len(copied)} 个，登记二进制 {len(binaries)} 个，缺失 {len(missing)} 个。")
    if alignment:
        print(f"- 对齐: top1_agreement_rate={iv.get('top1_agreement_rate')}, int8_source={alignment.get('int8_source')}")


def cmd_write_dev_plan(args: argparse.Namespace) -> None:
    output = Path(args.output)
    payload = {
        "report_language": "zh-CN",
        "stage": "13-dev-package-plan",
        "status": "planned",
        "vm_root": args.vm_root,
        "quant_tool": args.quant_tool,
        "host_pipeline": "python liteedgeint_cli.py host-pipeline",
        "vm_commands_13b": build_stage13b_vm_commands(args.vm_root),
        "package": f"python liteedgeint_cli.py package --output-dir {args.output_pkg}",
        "note": "这是开发版可重复运行入口的计划文件，不代表最终发布包。",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"开发版运行计划已写入: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LiteEdgeINT 开发版工具入口。")
    subparsers = parser.add_subparsers(dest="command", required=True)

    stage13_plan = subparsers.add_parser("stage13-plan", help="输出阶段 13 三步计划。")
    stage13_plan.set_defaults(func=cmd_stage13_plan)

    vm_commands = subparsers.add_parser("vm-commands", help="输出需要在虚拟机运行的命令。")
    vm_commands.add_argument("--stage", choices=["13a", "13b"], default="13b")
    vm_commands.add_argument("--vm-root", default=DEFAULT_VM_ROOT)
    vm_commands.add_argument("--quant-tool", default=DEFAULT_QUANT_TOOL)
    vm_commands.set_defaults(func=cmd_vm_commands)

    host_pipeline = subparsers.add_parser("host-pipeline", help="按序运行阶段 13-A/13-B 主机脚本。")
    host_pipeline.add_argument("--keep-going", action="store_true", help="某步失败也继续后续步骤。")
    host_pipeline.set_defaults(func=cmd_host_pipeline)

    package = subparsers.add_parser("package", help="收集阶段 13 产物与中文汇总到开发版目录。")
    package.add_argument("--output-dir", default="results/dev_package/stage13")
    package.add_argument("--vm-root", default=DEFAULT_VM_ROOT)
    package.set_defaults(func=cmd_package)

    dev_plan = subparsers.add_parser("write-dev-plan", help="写出开发版运行计划 JSON。")
    dev_plan.add_argument("--output", default="results/dev_package/stage13_dev_plan.json")
    dev_plan.add_argument("--output-pkg", default="results/dev_package/stage13")
    dev_plan.add_argument("--vm-root", default=DEFAULT_VM_ROOT)
    dev_plan.add_argument("--quant-tool", default=DEFAULT_QUANT_TOOL)
    dev_plan.set_defaults(func=cmd_write_dev_plan)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
