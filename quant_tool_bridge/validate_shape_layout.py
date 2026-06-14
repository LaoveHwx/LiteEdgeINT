import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_STAGE = "10-H-runtime-shape-layout-skeleton"
EXPECTED_STEPS = [
    ("input", "input", [-1, 3, 32, 32], [-1, 3, 32, 32], "NCHW", "NCHW", None),
    ("features.0", "conv2d", [-1, 3, 32, 32], [-1, 16, 32, 32], "NCHW", "NCHW", "onnx::Conv_30"),
    ("features.1", "batchnorm2d", [-1, 16, 32, 32], [-1, 16, 32, 32], "NCHW", "NCHW", None),
    ("features.2", "relu", [-1, 16, 32, 32], [-1, 16, 32, 32], "NCHW", "NCHW", None),
    ("features.3", "maxpool2d", [-1, 16, 32, 32], [-1, 16, 16, 16], "NCHW", "NCHW", None),
    ("features.4", "conv2d", [-1, 16, 16, 16], [-1, 32, 16, 16], "NCHW", "NCHW", "onnx::Conv_33"),
    ("features.5", "batchnorm2d", [-1, 32, 16, 16], [-1, 32, 16, 16], "NCHW", "NCHW", None),
    ("features.6", "relu", [-1, 32, 16, 16], [-1, 32, 16, 16], "NCHW", "NCHW", None),
    ("features.7", "maxpool2d", [-1, 32, 16, 16], [-1, 32, 8, 8], "NCHW", "NCHW", None),
    ("classifier.0", "flatten", [-1, 32, 8, 8], [-1, 2048], "NCHW", "NC", None),
    ("classifier.1", "gemm", [-1, 2048], [-1, 64], "NC", "NC", "classifier.1.weight"),
    ("classifier.2", "relu", [-1, 64], [-1, 64], "NC", "NC", None),
    ("classifier.3", "gemm", [-1, 64], [-1, 10], "NC", "NC", "classifier.3.weight"),
    ("logits", "output", [-1, 10], [-1, 10], "NC", "NC", None),
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"未找到 JSON 文件: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"JSON 文件无法解析: {path}; {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON 顶层必须是 object: {path}")
    return payload


def require_bool(value: Any, expected: bool, field: str) -> None:
    if value is not expected:
        raise SystemExit(f"{field} 应为 {expected}，实际为 {value!r}")


def require_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise SystemExit(f"{field} 必须是 list。")
    return value


def tensors_by_name(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tensors = params.get("tensors")
    if not isinstance(tensors, list):
        raise SystemExit("quant_params.json 缺少 tensors 列表。")
    result: dict[str, dict[str, Any]] = {}
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise SystemExit("quant_params.json 中存在非 object tensor。")
        name = tensor.get("name")
        if not isinstance(name, str) or not name:
            raise SystemExit("quant_params.json 中存在缺少 name 的 tensor。")
        result[name] = tensor
    return result


def as_shape(value: Any, field: str) -> list[int]:
    if not isinstance(value, list) or not all(isinstance(dim, int) for dim in value):
        raise SystemExit(f"{field} 必须是整数 shape list，实际为 {value!r}")
    return value


def assert_step_matches(step: dict[str, Any], expected: tuple[Any, ...], index: int) -> dict[str, Any]:
    layer_id, op_type, input_shape, output_shape, input_layout, output_layout, weight_tensor = expected
    if step.get("order") != index:
        raise SystemExit(f"第 {index} 个 step 的 order 不正确: {step.get('order')!r}")
    comparisons = {
        "layer_id_match": step.get("layer_id") == layer_id,
        "op_type_match": step.get("op_type") == op_type,
        "input_shape_match": step.get("input_shape") == input_shape,
        "output_shape_match": step.get("output_shape") == output_shape,
        "input_layout_match": step.get("input_layout") == input_layout,
        "output_layout_match": step.get("output_layout") == output_layout,
        "weight_tensor_match": step.get("weight_tensor") == weight_tensor,
    }
    failed = [name for name, ok in comparisons.items() if not ok]
    if failed:
        raise SystemExit(f"step {index} ({layer_id}) shape/layout 对比失败: {failed}")
    return {"layer_id": layer_id, **comparisons}


def validate_weighted_step(step: dict[str, Any], tensor: dict[str, Any]) -> dict[str, Any]:
    name = step.get("weight_tensor")
    weight_shape = as_shape(tensor.get("shape"), f"tensor {name} shape")
    report_weight_shape = as_shape(step.get("weight_shape"), f"step {name} weight_shape")
    if report_weight_shape != weight_shape:
        raise SystemExit(f"{name} 的 weight_shape 与 quant_params.json 不一致。")

    op_type = step.get("op_type")
    input_shape = as_shape(step.get("input_shape"), f"step {name} input_shape")
    output_shape = as_shape(step.get("output_shape"), f"step {name} output_shape")

    if op_type == "conv2d":
        if len(weight_shape) != 4 or len(input_shape) != 4 or len(output_shape) != 4:
            raise SystemExit(f"{name} Conv shape 维度不合法。")
        if input_shape[1] != weight_shape[1] or output_shape[1] != weight_shape[0]:
            raise SystemExit(f"{name} Conv 通道数与权重 shape 不匹配。")
        semantic_match = True
    elif op_type == "gemm":
        if len(weight_shape) != 2 or len(input_shape) != 2 or len(output_shape) != 2:
            raise SystemExit(f"{name} Gemm shape 维度不合法。")
        if input_shape[1] != weight_shape[1] or output_shape[1] != weight_shape[0]:
            raise SystemExit(f"{name} Gemm 输入/输出维度与权重 shape 不匹配。")
        semantic_match = True
    else:
        raise SystemExit(f"加权 step 的 op_type 不支持: {op_type!r}")

    return {
        "layer_id": step.get("layer_id"),
        "weight_tensor": name,
        "weight_shape_match": True,
        "semantic_shape_match": semantic_match,
    }


def validate_shape_layout(params: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    if report.get("stage") != EXPECTED_STAGE:
        raise SystemExit(f"shape/layout 报告 stage 不正确: {report.get('stage')!r}")
    if report.get("status") != "success":
        raise SystemExit(f"shape/layout 报告 status 不是 success: {report.get('status')!r}")
    require_bool(report.get("full_inference_ready"), False, "full_inference_ready")
    require_bool(report.get("feature_map_execution_ready"), False, "feature_map_execution_ready")

    checks = report.get("checks")
    if not isinstance(checks, dict):
        raise SystemExit("shape/layout 报告缺少 checks object。")
    require_bool(checks.get("all_required_weight_shapes_match"), True, "checks.all_required_weight_shapes_match")
    require_bool(checks.get("flatten_contract_declared"), True, "checks.flatten_contract_declared")
    require_bool(checks.get("full_inference_ready"), False, "checks.full_inference_ready")

    steps = require_list(report.get("steps"), "steps")
    if len(steps) != len(EXPECTED_STEPS):
        raise SystemExit(f"step 数量不正确: {len(steps)}")

    tensor_map = tensors_by_name(params)
    step_checks = []
    weighted_step_checks = []
    for index, (step, expected) in enumerate(zip(steps, EXPECTED_STEPS), start=1):
        if not isinstance(step, dict):
            raise SystemExit(f"step {index} 不是 object。")
        step_checks.append(assert_step_matches(step, expected, index))
        weight_tensor = step.get("weight_tensor")
        if weight_tensor is None:
            continue
        if weight_tensor not in tensor_map:
            raise SystemExit(f"shape/layout 报告引用了不存在的权重: {weight_tensor}")
        weighted_step_checks.append(validate_weighted_step(step, tensor_map[weight_tensor]))

    flatten_step = steps[9]
    flatten_input = as_shape(flatten_step.get("input_shape"), "flatten input_shape")
    flatten_output = as_shape(flatten_step.get("output_shape"), "flatten output_shape")
    flatten_elements = flatten_input[1] * flatten_input[2] * flatten_input[3]
    if flatten_elements != 2048 or flatten_output != [-1, 2048]:
        raise SystemExit("Flatten 2048 契约不成立。")

    blocking_items = require_list(report.get("blocking_items"), "blocking_items")
    if not blocking_items:
        raise SystemExit("shape/layout 报告必须保留 blocking_items。")

    return {
        "report_language": "zh-CN",
        "stage": "10-H-shape-layout-validation",
        "status": "success",
        "source_stage": report.get("stage"),
        "model_name": report.get("model_name"),
        "step_count": len(steps),
        "weighted_step_count": len(weighted_step_checks),
        "flatten_elements": flatten_elements,
        "feature_map_execution_ready": False,
        "full_inference_ready": False,
        "checks": {
            "step_sequence_match": True,
            "shape_layout_match": True,
            "weighted_shapes_match_quant_params": True,
            "flatten_contract_match": True,
            "blocking_items_present": True,
            "full_inference_not_claimed": True,
        },
        "weighted_step_checks": weighted_step_checks,
        "blocking_items": blocking_items,
        "note": "本报告证明 10-H shape/layout skeleton 与 TinyCNN 结构和 quant_params.json 权重 shape 一致；它不执行完整 feature map 推理，也不代表性能结论。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 C++ Runtime 10-H shape/layout skeleton。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--shape-layout-report", required=True, help="runtime_shape_layout_report.json 路径。")
    parser.add_argument("--output", required=True, help="验证报告输出路径。")
    args = parser.parse_args()

    params = load_json(Path(args.params))
    shape_layout = load_json(Path(args.shape_layout_report))
    report = validate_shape_layout(params, shape_layout)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-H Runtime shape/layout skeleton 验证通过")
    print(f"step_count={report['step_count']}")
    print(f"weighted_step_count={report['weighted_step_count']}")
    print(f"flatten_elements={report['flatten_elements']}")
    print(f"验证报告已写入: {output}")


if __name__ == "__main__":
    main()
