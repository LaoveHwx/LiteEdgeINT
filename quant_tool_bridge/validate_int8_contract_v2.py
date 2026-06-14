import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "tool_name",
    "tool_version",
    "bit_width",
    "byte_order",
    "weight_file",
    "model",
    "tensors",
}

REQUIRED_V2_KEYS = {
    "activations",
    "requantization",
    "graph",
}

REQUIRED_TENSOR_KEYS = {
    "name",
    "role",
    "data_type",
    "shape",
    "scale",
    "zero_point",
    "offset_bytes",
    "size_bytes",
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"未找到 quant 参数文件: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"quant 参数文件不是合法 JSON: {path}; {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("quant_params.json 顶层必须是 JSON object。")
    return payload


def as_list(payload: dict[str, Any], key: str) -> list[Any]:
    value = payload.get(key)
    return value if isinstance(value, list) else []


def check_contract(params: dict[str, Any]) -> dict[str, Any]:
    missing_top_level = sorted(key for key in REQUIRED_TOP_LEVEL_KEYS if key not in params)
    missing_v2 = sorted(key for key in REQUIRED_V2_KEYS if key not in params)

    tensors = as_list(params, "tensors")
    tensor_issues = []
    role_counts: dict[str, int] = {}
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, dict):
            tensor_issues.append({"index": index, "issue": "tensor 条目不是 object"})
            continue
        role = str(tensor.get("role", "unknown"))
        role_counts[role] = role_counts.get(role, 0) + 1
        missing = sorted(key for key in REQUIRED_TENSOR_KEYS if key not in tensor)
        if missing:
            tensor_issues.append(
                {
                    "index": index,
                    "name": tensor.get("name", f"tensor_{index}"),
                    "missing_keys": missing,
                }
            )

    activations = as_list(params, "activations")
    requantization = as_list(params, "requantization")
    graph = as_list(params, "graph")
    biases = as_list(params, "biases")

    missing_semantic_items = []
    if not activations:
        missing_semantic_items.append("缺少 activation scale/calibration 信息。")
    if not requantization:
        missing_semantic_items.append("缺少 int32 accumulator 到 int8/logits 的 requant 参数。")
    if not graph:
        missing_semantic_items.append("缺少 Runtime graph/layer 映射。")
    if role_counts.get("bias", 0) == 0 and not biases:
        missing_semantic_items.append("缺少 bias tensor 或 bias 量化信息。")

    complete = not missing_top_level and not missing_v2 and not tensor_issues and not missing_semantic_items
    return {
        "complete": complete,
        "schema_version": params.get("schema_version"),
        "missing_top_level_keys": missing_top_level,
        "missing_v2_keys": missing_v2,
        "tensor_count": len(tensors),
        "role_counts": role_counts,
        "tensor_issues": tensor_issues,
        "activation_count": len(activations),
        "bias_count": role_counts.get("bias", 0) + len(biases),
        "requantization_count": len(requantization),
        "graph_step_count": len(graph),
        "missing_semantic_items": missing_semantic_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="阶段 13-A 检查器：检查 quant_params.json 是否满足真实 INT8 v2 契约。"
    )
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument(
        "--output",
        default=None,
        help="检查报告输出路径；默认写到 params 同目录 int8_contract_v2_check.json。",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="允许当前产物不完整，用于记录 M2-A 到 v2 的缺口。",
    )
    args = parser.parse_args()

    params_path = Path(args.params)
    params = load_json(params_path)
    result = check_contract(params)

    report = {
        "report_language": "zh-CN",
        "stage": "13-A-int8-contract-v2-check",
        "status": "success" if result["complete"] else "incomplete",
        "params_path": str(params_path),
        "checks": result,
        "note": (
            "status=incomplete 表示当前产物仍是 M2-A/M2-B 边界，尚未满足真实 INT8 推理所需契约。"
        ),
    }

    output_path = (
        Path(args.output)
        if args.output
        else params_path.parent / "int8_contract_v2_check.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"阶段 13-A v2 契约检查完成: status={report['status']}")
    print(f"tensor_count={result['tensor_count']}")
    print(f"activation_count={result['activation_count']}")
    print(f"bias_count={result['bias_count']}")
    print(f"requantization_count={result['requantization_count']}")
    print(f"graph_step_count={result['graph_step_count']}")
    print(f"检查报告已写入: {output_path}")

    if not result["complete"] and not args.allow_incomplete:
        raise SystemExit("当前 quant_params.json 尚未满足 v2 契约。")


if __name__ == "__main__":
    main()
