import argparse
import json
from pathlib import Path
from typing import Any


TENSOR_TO_OPERATION = {
    "onnx::Conv_30": ("conv1_single_point_all_output_channels", "conv2d_single_point", 11),
    "onnx::Conv_33": ("conv2_single_point_all_output_channels", "conv2d_single_point", 13),
    "classifier.1.weight": ("fc1_single_batch_all_rows", "gemm_single_batch", 17),
    "classifier.3.weight": ("fc2_single_batch_all_rows", "gemm_single_batch", 19),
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


def read_i8_weights(path: Path) -> list[int]:
    if not path.is_file():
        raise SystemExit(f"未找到 int8 权重文件: {path}")
    raw = path.read_bytes()
    return [value - 256 if value >= 128 else value for value in raw]


def as_int(value: Any, field: str, name: str) -> int:
    if not isinstance(value, int):
        raise SystemExit(f"{name} 的 {field} 不是整数: {value!r}")
    return value


def synthetic_i8(index: int, salt: int) -> int:
    return ((index * 17 + salt * 31) % 127) - 63


def make_synthetic_input(size: int, salt: int) -> list[int]:
    return [synthetic_i8(index, salt) for index in range(size)]


def checksum(values: list[int]) -> int:
    return sum((index + 1) * value for index, value in enumerate(values))


def dot(lhs: list[int], rhs: list[int]) -> int:
    if len(lhs) != len(rhs):
        raise SystemExit(f"dot 长度不一致: {len(lhs)} vs {len(rhs)}")
    return sum(a * b for a, b in zip(lhs, rhs))


def tensors_by_name(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tensors = params.get("tensors")
    if not isinstance(tensors, list):
        raise SystemExit("quant_params.json 缺少 tensors 列表。")
    result = {}
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise SystemExit("quant_params.json 中存在非 object tensor。")
        name = tensor.get("name")
        if not isinstance(name, str) or not name:
            raise SystemExit("quant_params.json 中存在缺少 name 的 tensor。")
        result[name] = tensor
    return result


def operations_by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    operations = report.get("operations")
    if not isinstance(operations, list):
        raise SystemExit("kernel smoke 报告缺少 operations 列表。")
    result = {}
    for operation in operations:
        if not isinstance(operation, dict):
            raise SystemExit("kernel smoke 报告中存在非 object operation。")
        name = operation.get("name")
        if not isinstance(name, str) or not name:
            raise SystemExit("kernel smoke 报告中存在缺少 name 的 operation。")
        result[name] = operation
    return result


def shape_of(tensor: dict[str, Any], name: str) -> list[int]:
    shape = tensor.get("shape")
    if not isinstance(shape, list):
        raise SystemExit(f"tensor {name} 缺少 shape。")
    return [as_int(dim, "shape", name) for dim in shape]


def tensor_values(tensor: dict[str, Any], weights: list[int]) -> list[int]:
    name = str(tensor.get("name"))
    offset = as_int(tensor.get("offset_bytes"), "offset_bytes", name)
    size = as_int(tensor.get("size_bytes"), "size_bytes", name)
    end = offset + size
    if offset < 0 or size <= 0 or end > len(weights):
        raise SystemExit(f"tensor {name} 的 offset/size 越界。")
    return weights[offset:end]


def run_conv(shape: list[int], values: list[int], salt: int) -> tuple[list[int], list[int]]:
    if len(shape) != 4:
        raise SystemExit(f"Conv shape 必须为 4D: {shape}")
    oc, ic, kh, kw = shape
    kernel_size = ic * kh * kw
    synthetic_input = make_synthetic_input(kernel_size, salt)
    outputs = []
    for out_channel in range(oc):
        start = out_channel * kernel_size
        outputs.append(dot(synthetic_input, values[start:start + kernel_size]))
    return synthetic_input, outputs


def run_gemm(shape: list[int], values: list[int], salt: int) -> tuple[list[int], list[int]]:
    if len(shape) != 2:
        raise SystemExit(f"Gemm shape 必须为 2D: {shape}")
    rows, cols = shape
    synthetic_input = make_synthetic_input(cols, salt)
    outputs = []
    for row in range(rows):
        start = row * cols
        outputs.append(dot(synthetic_input, values[start:start + cols]))
    return synthetic_input, outputs


def compare_operation(
    tensor_name: str,
    tensor: dict[str, Any],
    weights: list[int],
    operation: dict[str, Any],
    sample_count: int,
) -> dict[str, Any]:
    expected_op_name, expected_op_type, salt = TENSOR_TO_OPERATION[tensor_name]
    values = tensor_values(tensor, weights)
    shape = shape_of(tensor, tensor_name)

    if expected_op_type == "conv2d_single_point":
        synthetic_input, outputs = run_conv(shape, values, salt)
    else:
        synthetic_input, outputs = run_gemm(shape, values, salt)

    expected = {
        "name": expected_op_name,
        "op_type": expected_op_type,
        "weight_tensor": tensor_name,
        "weight_shape": shape,
        "input_salt": salt,
        "input_size": len(synthetic_input),
        "input_first_values": synthetic_input[:sample_count],
        "output_count": len(outputs),
        "first_outputs": outputs[:sample_count],
        "output_min": min(outputs),
        "output_max": max(outputs),
        "output_checksum": checksum(outputs),
    }

    comparisons = {
        "op_type_match": operation.get("op_type") == expected["op_type"],
        "weight_tensor_match": operation.get("weight_tensor") == expected["weight_tensor"],
        "weight_shape_match": operation.get("weight_shape") == expected["weight_shape"],
        "input_salt_match": operation.get("input_salt") == expected["input_salt"],
        "input_size_match": operation.get("input_size") == expected["input_size"],
        "input_first_values_match": operation.get("input_first_values") == expected["input_first_values"],
        "output_count_match": operation.get("output_count") == expected["output_count"],
        "first_outputs_match": operation.get("first_outputs") == expected["first_outputs"],
        "output_min_match": operation.get("output_min") == expected["output_min"],
        "output_max_match": operation.get("output_max") == expected["output_max"],
        "output_checksum_match": operation.get("output_checksum") == expected["output_checksum"],
    }
    failed = [key for key, ok in comparisons.items() if not ok]
    if failed:
        raise SystemExit(f"operation {expected_op_name} 对比失败: {failed}")

    return {
        "name": expected_op_name,
        **comparisons,
        "output_checksum": expected["output_checksum"],
    }


def compare(params: dict[str, Any], weights: list[int], kernel_report: dict[str, Any]) -> dict[str, Any]:
    if kernel_report.get("status") != "success":
        raise SystemExit(f"kernel smoke 报告 status 不是 success: {kernel_report.get('status')!r}")

    operation_map = operations_by_name(kernel_report)
    tensor_map = tensors_by_name(params)
    sample_count = None
    operation_checks = []
    combined_checksum = 0

    for tensor_name, (op_name, _op_type, _salt) in TENSOR_TO_OPERATION.items():
        if tensor_name not in tensor_map:
            raise SystemExit(f"quant_params.json 缺少 tensor: {tensor_name}")
        if op_name not in operation_map:
            raise SystemExit(f"kernel smoke 报告缺少 operation: {op_name}")
        operation = operation_map[op_name]
        first_outputs = operation.get("first_outputs")
        if not isinstance(first_outputs, list):
            raise SystemExit(f"operation {op_name} 缺少 first_outputs。")
        if sample_count is None:
            sample_count = len(first_outputs)

        check = compare_operation(tensor_name, tensor_map[tensor_name], weights, operation, sample_count)
        combined_checksum += check["output_checksum"]
        operation_checks.append(check)

    if kernel_report.get("combined_output_checksum") != combined_checksum:
        raise SystemExit(
            "combined_output_checksum 不一致: "
            f"Python={combined_checksum}, C++={kernel_report.get('combined_output_checksum')}"
        )

    return {
        "report_language": "zh-CN",
        "stage": "10-EF-kernel-smoke-python-cpp-consistency",
        "status": "success",
        "operation_count": len(operation_checks),
        "combined_output_checksum": combined_checksum,
        "checks": {
            "operation_set_match": True,
            "operation_metadata_match": True,
            "operation_outputs_match": True,
            "combined_output_checksum_match": True,
        },
        "operation_checks": operation_checks,
        "note": "本报告证明 Python 参考计算与 C++ Runtime 10-EF kernel smoke 输出一致，不代表完整模型推理。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Python 参考计算与 C++ Runtime 10-EF kernel smoke 报告。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--weights", required=True, help="int8_weight.bin 路径。")
    parser.add_argument("--kernel-smoke-report", required=True, help="runtime_kernel_smoke.json 路径。")
    parser.add_argument("--output", required=True, help="对比报告输出路径。")
    args = parser.parse_args()

    params = load_json(Path(args.params))
    weights = read_i8_weights(Path(args.weights))
    kernel_report = load_json(Path(args.kernel_smoke_report))
    report = compare(params, weights, kernel_report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-EF kernel smoke 一致性检查通过")
    print(f"operation_count={report['operation_count']}")
    print(f"combined_output_checksum={report['combined_output_checksum']}")
    print(f"对比报告已写入: {output}")


if __name__ == "__main__":
    main()
