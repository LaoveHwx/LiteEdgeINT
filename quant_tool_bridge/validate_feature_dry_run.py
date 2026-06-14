import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_STAGE = "10-I-runtime-feature-map-dry-run-skeleton"

EXPECTED_BUFFERS = {
    "input_i8": ([1, 3, 32, 32], "NCHW", "int8_activation_placeholder", "allocated", 3072),
    "conv1_i8": ([1, 16, 32, 32], "NCHW", "int8_activation_placeholder", "allocated", 16384),
    "pool1_i8": ([1, 16, 16, 16], "NCHW", "int8_activation_placeholder", "allocated", 4096),
    "conv2_i8": ([1, 32, 16, 16], "NCHW", "int8_activation_placeholder", "allocated", 8192),
    "pool2_i8": ([1, 32, 8, 8], "NCHW", "int8_activation_placeholder", "allocated", 2048),
    "flatten_i8": ([1, 2048], "NC", "int8_activation_view", "view_alias", 0),
    "fc1_i8": ([1, 64], "NC", "int8_activation_placeholder", "allocated", 64),
    "logits_i32": ([1, 10], "NC", "int32_accumulator_placeholder", "allocated", 40),
}

EXPECTED_STEPS = [
    ("input", "input", None, "input_i8", None),
    ("features.0", "conv2d", "input_i8", "conv1_i8", "onnx::Conv_30"),
    ("features.1", "batchnorm2d", "conv1_i8", "conv1_i8", None),
    ("features.2", "relu", "conv1_i8", "conv1_i8", None),
    ("features.3", "maxpool2d", "conv1_i8", "pool1_i8", None),
    ("features.4", "conv2d", "pool1_i8", "conv2_i8", "onnx::Conv_33"),
    ("features.5", "batchnorm2d", "conv2_i8", "conv2_i8", None),
    ("features.6", "relu", "conv2_i8", "conv2_i8", None),
    ("features.7", "maxpool2d", "conv2_i8", "pool2_i8", None),
    ("classifier.0", "flatten", "pool2_i8", "flatten_i8", None),
    ("classifier.1", "gemm", "flatten_i8", "fc1_i8", "classifier.1.weight"),
    ("classifier.2", "relu", "fc1_i8", "fc1_i8", None),
    ("classifier.3", "gemm", "fc1_i8", "logits_i32", "classifier.3.weight"),
    ("logits", "output", "logits_i32", "logits_i32", None),
]

EXPECTED_WEIGHT_SHAPES = {
    "onnx::Conv_30": [16, 3, 3, 3],
    "onnx::Conv_33": [32, 16, 3, 3],
    "classifier.1.weight": [64, 2048],
    "classifier.3.weight": [10, 64],
}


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


def buffer_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    buffers = require_list(report.get("buffers"), "buffers")
    result: dict[str, dict[str, Any]] = {}
    for buffer in buffers:
        if not isinstance(buffer, dict):
            raise SystemExit("buffers 中存在非 object 条目。")
        buffer_id = buffer.get("id")
        if not isinstance(buffer_id, str) or not buffer_id:
            raise SystemExit("buffers 中存在缺少 id 的条目。")
        result[buffer_id] = buffer
    return result


def validate_buffers(report: dict[str, Any]) -> list[dict[str, Any]]:
    buffers = buffer_map(report)
    if set(buffers) != set(EXPECTED_BUFFERS):
        raise SystemExit(f"buffer 集合不匹配: {sorted(buffers)}")

    checks = []
    allocated_bytes = 0
    for buffer_id, (shape, layout, dtype, allocation_kind, expected_bytes) in EXPECTED_BUFFERS.items():
        buffer = buffers[buffer_id]
        comparisons = {
            "shape_match": buffer.get("shape") == shape,
            "layout_match": buffer.get("layout") == layout,
            "dtype_match": buffer.get("dtype") == dtype,
            "allocation_kind_match": buffer.get("allocation_kind") == allocation_kind,
            "bytes_match": buffer.get("bytes") == expected_bytes,
        }
        failed = [name for name, ok in comparisons.items() if not ok]
        if failed:
            raise SystemExit(f"buffer {buffer_id} 对比失败: {failed}")
        allocated_bytes += expected_bytes
        checks.append({"id": buffer_id, **comparisons})

    if report.get("allocated_activation_bytes") != allocated_bytes:
        raise SystemExit(
            f"allocated_activation_bytes 不匹配: report={report.get('allocated_activation_bytes')}, expected={allocated_bytes}"
        )
    return checks


def validate_steps(report: dict[str, Any], params: dict[str, Any]) -> list[dict[str, Any]]:
    steps = require_list(report.get("steps"), "steps")
    if len(steps) != len(EXPECTED_STEPS):
        raise SystemExit(f"step 数量不正确: {len(steps)}")
    buffers = buffer_map(report)
    tensors = tensors_by_name(params)
    step_checks = []

    for index, (step, expected) in enumerate(zip(steps, EXPECTED_STEPS), start=1):
        if not isinstance(step, dict):
            raise SystemExit(f"step {index} 不是 object。")
        layer_id, op_type, input_buffer, output_buffer, weight_tensor = expected
        comparisons = {
            "order_match": step.get("order") == index,
            "layer_id_match": step.get("layer_id") == layer_id,
            "op_type_match": step.get("op_type") == op_type,
            "input_buffer_match": step.get("input_buffer") == input_buffer,
            "output_buffer_match": step.get("output_buffer") == output_buffer,
            "weight_tensor_match": step.get("weight_tensor") == weight_tensor,
            "numeric_status_match": step.get("numeric_status") in {"no_numeric_execution", "no_dequant_or_postprocess"},
        }
        failed = [name for name, ok in comparisons.items() if not ok]
        if failed:
            raise SystemExit(f"step {index} ({layer_id}) 对比失败: {failed}")

        if input_buffer is not None and input_buffer not in buffers:
            raise SystemExit(f"step {index} 引用了不存在的 input_buffer: {input_buffer}")
        if output_buffer not in buffers:
            raise SystemExit(f"step {index} 引用了不存在的 output_buffer: {output_buffer}")
        if weight_tensor is not None:
            tensor = tensors.get(weight_tensor)
            if tensor is None:
                raise SystemExit(f"step {index} 引用了不存在的权重: {weight_tensor}")
            if tensor.get("shape") != EXPECTED_WEIGHT_SHAPES[weight_tensor]:
                raise SystemExit(f"权重 {weight_tensor} shape 不匹配: {tensor.get('shape')!r}")

        step_checks.append({"layer_id": layer_id, **comparisons})
    return step_checks


def validate_feature_dry_run(params: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    if report.get("stage") != EXPECTED_STAGE:
        raise SystemExit(f"dry-run 报告 stage 不正确: {report.get('stage')!r}")
    if report.get("status") != "success":
        raise SystemExit(f"dry-run 报告 status 不是 success: {report.get('status')!r}")
    require_bool(report.get("numeric_execution_performed"), False, "numeric_execution_performed")
    require_bool(report.get("feature_map_execution_ready"), False, "feature_map_execution_ready")
    require_bool(report.get("full_inference_ready"), False, "full_inference_ready")

    checks = report.get("checks")
    if not isinstance(checks, dict):
        raise SystemExit("dry-run 报告缺少 checks object。")
    require_bool(checks.get("buffers_declared"), True, "checks.buffers_declared")
    require_bool(checks.get("flatten_view_alias_declared"), True, "checks.flatten_view_alias_declared")
    require_bool(checks.get("numeric_execution_performed"), False, "checks.numeric_execution_performed")
    require_bool(checks.get("full_inference_ready"), False, "checks.full_inference_ready")

    buffer_checks = validate_buffers(report)
    step_checks = validate_steps(report, params)
    blocking_items = require_list(report.get("blocking_items"), "blocking_items")
    if not blocking_items:
        raise SystemExit("dry-run 报告必须保留 blocking_items。")

    expected_scratch = (1 * 16 * 32 * 32 * 4) + (1 * 32 * 16 * 16 * 4) + (1 * 64 * 4) + (1 * 10 * 4)
    if report.get("estimated_accumulator_scratch_bytes") != expected_scratch:
        raise SystemExit("estimated_accumulator_scratch_bytes 不匹配。")

    return {
        "report_language": "zh-CN",
        "stage": "10-I-feature-dry-run-validation",
        "status": "success",
        "source_stage": report.get("stage"),
        "model_name": report.get("model_name"),
        "step_count": len(step_checks),
        "buffer_count": len(buffer_checks),
        "weighted_step_count": 4,
        "allocated_activation_bytes": report.get("allocated_activation_bytes"),
        "estimated_accumulator_scratch_bytes": report.get("estimated_accumulator_scratch_bytes"),
        "numeric_execution_performed": False,
        "feature_map_execution_ready": False,
        "full_inference_ready": False,
        "checks": {
            "buffer_contract_match": True,
            "step_buffer_links_match": True,
            "weighted_steps_reference_real_weights": True,
            "scratch_bytes_match": True,
            "blocking_items_present": True,
            "full_inference_not_claimed": True,
        },
        "buffer_checks": buffer_checks,
        "step_checks": step_checks,
        "blocking_items": blocking_items,
        "note": "本报告证明 10-I feature map dry-run skeleton 的 buffer、shape、layout、读写关系和权重引用均自洽；它不执行真实数值推理，也不代表性能结论。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 C++ Runtime 10-I feature map dry-run skeleton。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--feature-dry-run-report", required=True, help="runtime_feature_dry_run_report.json 路径。")
    parser.add_argument("--output", required=True, help="验证报告输出路径。")
    args = parser.parse_args()

    params = load_json(Path(args.params))
    dry_run = load_json(Path(args.feature_dry_run_report))
    report = validate_feature_dry_run(params, dry_run)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-I Runtime feature map dry-run skeleton 验证通过")
    print(f"step_count={report['step_count']}")
    print(f"buffer_count={report['buffer_count']}")
    print(f"allocated_activation_bytes={report['allocated_activation_bytes']}")
    print(f"estimated_accumulator_scratch_bytes={report['estimated_accumulator_scratch_bytes']}")
    print(f"验证报告已写入: {output}")


if __name__ == "__main__":
    main()
