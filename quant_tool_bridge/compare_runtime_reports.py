import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"未找到报告文件: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"报告不是合法 JSON: {path}; {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"报告顶层必须是 JSON object: {path}")
    return payload


def tensors_by_name(report: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    tensors = report.get("tensors")
    if not isinstance(tensors, list):
        raise SystemExit(f"{label} 报告缺少 tensors 列表。")

    result = {}
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise SystemExit(f"{label} 报告包含非 object tensor 条目。")
        name = tensor.get("name")
        if not isinstance(name, str) or not name:
            raise SystemExit(f"{label} 报告 tensor 缺少 name。")
        if name in result:
            raise SystemExit(f"{label} 报告 tensor name 重复: {name}")
        result[name] = tensor
    return result


def shape_of(tensor: dict[str, Any]) -> list[int]:
    shape = tensor.get("shape")
    if not isinstance(shape, list):
        raise SystemExit(f"tensor {tensor.get('name')} 缺少 shape。")
    return [int(dim) for dim in shape]


def int_field(tensor: dict[str, Any], key: str) -> int:
    value = tensor.get(key)
    if not isinstance(value, int):
        raise SystemExit(f"tensor {tensor.get('name')} 的 {key} 不是整数: {value!r}")
    return value


def float_close(a: Any, b: Any, tol: float = 1e-12) -> bool:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    return abs(float(a) - float(b)) <= tol


def compare_reports(artifact_report: dict[str, Any], runtime_report: dict[str, Any]) -> dict[str, Any]:
    if artifact_report.get("status") != "success":
        raise SystemExit(f"Python artifact 报告 status 不是 success: {artifact_report.get('status')!r}")
    if runtime_report.get("status") != "success":
        raise SystemExit(f"C++ runtime 报告 status 不是 success: {runtime_report.get('status')!r}")

    artifact_summary = artifact_report.get("summary", {})
    if not isinstance(artifact_summary, dict):
        raise SystemExit("Python artifact 报告 summary 不是 object。")

    artifact_tensors = tensors_by_name(artifact_report, "Python artifact")
    runtime_tensors = tensors_by_name(runtime_report, "C++ runtime")

    artifact_names = set(artifact_tensors)
    runtime_names = set(runtime_tensors)
    if artifact_names != runtime_names:
        raise SystemExit(
            "tensor 名称集合不一致: "
            f"only_python={sorted(artifact_names - runtime_names)}, "
            f"only_runtime={sorted(runtime_names - artifact_names)}"
        )

    expected_count = artifact_summary.get("tensor_count", len(artifact_tensors))
    runtime_count = runtime_report.get("tensor_count")
    if runtime_count != expected_count:
        raise SystemExit(f"tensor_count 不一致: Python={expected_count}, C++={runtime_count}")

    expected_weight_size = artifact_summary.get("weight_size_bytes")
    runtime_weight_size = runtime_report.get("weight_size_bytes")
    if runtime_weight_size != expected_weight_size:
        raise SystemExit(
            f"weight_size_bytes 不一致: Python={expected_weight_size}, C++={runtime_weight_size}"
        )

    tensor_checks = []
    for name in sorted(artifact_tensors):
        left = artifact_tensors[name]
        right = runtime_tensors[name]

        checks = {
            "name": name,
            "shape_match": shape_of(left) == shape_of(right),
            "offset_match": int_field(left, "offset") == int_field(right, "offset_bytes"),
            "size_match": int_field(left, "size_bytes") == int_field(right, "size_bytes"),
            "elements_match": int_field(left, "numel") == int_field(right, "elements"),
            "data_type_match": right.get("data_type") in {"int8", "i8", "s8"},
            "scale_match": True,
            "zero_point_match": True,
        }

        if "scale" in left and "scale" in right:
            checks["scale_match"] = float_close(left.get("scale"), right.get("scale"))
        if "zero_point" in left and "zero_point" in right:
            checks["zero_point_match"] = left.get("zero_point") == right.get("zero_point")

        failed = [key for key, value in checks.items() if key != "name" and not value]
        if failed:
            raise SystemExit(f"tensor {name} 对比失败: {failed}")
        tensor_checks.append(checks)

    return {
        "report_language": "zh-CN",
        "stage": "10-B-runtime-report-consistency",
        "status": "success",
        "tensor_count": expected_count,
        "weight_size_bytes": expected_weight_size,
        "checks": {
            "status_match": True,
            "tensor_names_match": True,
            "tensor_count_match": True,
            "weight_size_match": True,
            "tensor_metadata_match": True,
        },
        "tensor_checks": tensor_checks,
        "note": "本报告只证明 Python M2-B 验证报告与 C++ Runtime loader 报告一致，不执行推理。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Python M2-B 报告与 C++ Runtime loader 报告。")
    parser.add_argument("--artifact-report", required=True, help="artifact_validation_report.json 路径。")
    parser.add_argument("--runtime-report", required=True, help="runtime_loader_report.json 路径。")
    parser.add_argument("--output", required=True, help="对比报告输出路径。")
    args = parser.parse_args()

    artifact_report = load_json(Path(args.artifact_report))
    runtime_report = load_json(Path(args.runtime_report))
    comparison = compare_reports(artifact_report, runtime_report)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-B 报告一致性检查通过")
    print(f"tensor_count={comparison['tensor_count']}")
    print(f"weight_size_bytes={comparison['weight_size_bytes']}")
    print(f"对比报告已写入: {output_path}")


if __name__ == "__main__":
    main()
