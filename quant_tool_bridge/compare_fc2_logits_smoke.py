import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_STAGE = "10-O-runtime-fc2-logits-smoke"
CONV1_WEIGHT_NAME = "onnx::Conv_30"
CONV2_WEIGHT_NAME = "onnx::Conv_33"
FC1_WEIGHT_NAME = "classifier.1.weight"
FC2_WEIGHT_NAME = "classifier.3.weight"
INPUT_SHAPE = [1, 3, 32, 32]
CONV1_SHAPE = [1, 16, 32, 32]
POOL1_SHAPE = [1, 16, 16, 16]
CONV2_SHAPE = [1, 32, 16, 16]
FC1_SHAPE = [1, 64]
LOGITS_SHAPE = [1, 10]
CONV1_WEIGHT_SHAPE = [16, 3, 3, 3]
CONV2_WEIGHT_SHAPE = [32, 16, 3, 3]
FC1_WEIGHT_SHAPE = [64, 2048]
FC2_WEIGHT_SHAPE = [10, 64]
INPUT_SALT = 23
REQUANT_DIVISOR = 512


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
    return [value - 256 if value >= 128 else value for value in path.read_bytes()]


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


def as_int(value: Any, field: str) -> int:
    if not isinstance(value, int):
        raise SystemExit(f"{field} 不是整数: {value!r}")
    return value


def as_dict(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SystemExit(f"{field} 不是 object: {value!r}")
    return value


def as_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise SystemExit(f"{field} 不是 list: {value!r}")
    return value


def synthetic_i8(index: int, salt: int) -> int:
    return ((index * 17 + salt * 31) % 127) - 63


def make_synthetic_input(size: int, salt: int) -> list[int]:
    return [synthetic_i8(index, salt) for index in range(size)]


def checksum(values: list[int]) -> int:
    return sum((index + 1) * value for index, value in enumerate(values))


def tensor_values(tensor: dict[str, Any], weights: list[int]) -> list[int]:
    name = str(tensor.get("name"))
    offset = as_int(tensor.get("offset_bytes"), f"{name}.offset_bytes")
    size = as_int(tensor.get("size_bytes"), f"{name}.size_bytes")
    end = offset + size
    if offset < 0 or size <= 0 or end > len(weights):
        raise SystemExit(f"tensor {name} offset/size 越界。")
    return weights[offset:end]


def conv2d_same_nchw(input_values: list[int], weight_values: list[int], input_shape: list[int], weight_shape: list[int]) -> list[int]:
    batch, input_channels, input_height, input_width = input_shape
    output_channels, weight_input_channels, kernel_height, kernel_width = weight_shape
    if batch != 1 or input_channels != weight_input_channels:
        raise SystemExit("Conv shape 设置不合法。")

    padding = 1
    output = [0] * (batch * output_channels * input_height * input_width)
    for n in range(batch):
        for oc in range(output_channels):
            for oh in range(input_height):
                for ow in range(input_width):
                    acc = 0
                    for ic in range(input_channels):
                        for kh in range(kernel_height):
                            ih = oh + kh - padding
                            if ih < 0 or ih >= input_height:
                                continue
                            for kw in range(kernel_width):
                                iw = ow + kw - padding
                                if iw < 0 or iw >= input_width:
                                    continue
                                input_index = ((n * input_channels + ic) * input_height + ih) * input_width + iw
                                weight_index = ((oc * input_channels + ic) * kernel_height + kh) * kernel_width + kw
                                acc += input_values[input_index] * weight_values[weight_index]
                    output_index = ((n * output_channels + oc) * input_height + oh) * input_width + ow
                    output[output_index] = acc
    return output


def relu_int32(values: list[int]) -> list[int]:
    return [max(0, value) for value in values]


def requantize_relu_to_i8(values: list[int], divisor: int) -> list[int]:
    if divisor <= 0:
        raise SystemExit("requant divisor 必须为正整数。")
    output = []
    for value in values:
        quantized = max(0, value) // divisor
        output.append(max(0, min(127, quantized)))
    return output


def maxpool2d_2x2_stride2_nchw_i8(values: list[int], input_shape: list[int]) -> list[int]:
    batch, channels, height, width = input_shape
    if batch != 1 or height % 2 != 0 or width % 2 != 0:
        raise SystemExit("Pool shape 设置不合法。")
    if len(values) != batch * channels * height * width:
        raise SystemExit("Pool 输入长度不正确。")

    output_height = height // 2
    output_width = width // 2
    output = [0] * (batch * channels * output_height * output_width)
    for n in range(batch):
        for c in range(channels):
            for oh in range(output_height):
                for ow in range(output_width):
                    max_value = -128
                    for kh in range(2):
                        for kw in range(2):
                            index = ((n * channels + c) * height + oh * 2 + kh) * width + ow * 2 + kw
                            max_value = max(max_value, values[index])
                    output_index = ((n * channels + c) * output_height + oh) * output_width + ow
                    output[output_index] = max_value
    return output


def gemm_single_batch(activation: list[int], weight_values: list[int], weight_shape: list[int]) -> list[int]:
    rows, cols = weight_shape
    if len(activation) != cols:
        raise SystemExit("GEMM 输入长度与权重列数不一致。")
    output = []
    for row in range(rows):
        offset = row * cols
        acc = 0
        for col in range(cols):
            acc += activation[col] * weight_values[offset + col]
        output.append(acc)
    return output


def expected_summary(values: list[int], sample_count: int) -> dict[str, Any]:
    return {
        "count": len(values),
        "first_values": values[:sample_count],
        "min": min(values),
        "max": max(values),
        "checksum": checksum(values),
    }


def compare_summary(name: str, report_block: dict[str, Any], values: list[int]) -> tuple[dict[str, bool], dict[str, Any]]:
    first_values = as_list(report_block.get("first_values"), f"{name}.first_values")
    if not first_values:
        raise SystemExit(f"{name}.first_values 不能为空。")
    expected = expected_summary(values, len(first_values))
    comparisons = {
        "count_match": report_block.get("count") == expected["count"],
        "first_values_match": first_values == expected["first_values"],
        "min_match": report_block.get("min") == expected["min"],
        "max_match": report_block.get("max") == expected["max"],
        "checksum_match": report_block.get("checksum") == expected["checksum"],
    }
    failed = [field for field, ok in comparisons.items() if not ok]
    if failed:
        raise SystemExit(f"{name} 对比失败: {failed}")
    return comparisons, expected


def compare(params: dict[str, Any], weights: list[int], smoke_report: dict[str, Any]) -> dict[str, Any]:
    if smoke_report.get("stage") != EXPECTED_STAGE:
        raise SystemExit(f"FC2 logits smoke stage 不正确: {smoke_report.get('stage')!r}")
    if smoke_report.get("status") != "success":
        raise SystemExit(f"FC2 logits smoke status 不是 success: {smoke_report.get('status')!r}")
    if smoke_report.get("full_inference_ready") is not False:
        raise SystemExit("10-O 仍不应声明 full_inference_ready。")
    if smoke_report.get("activation_calibration_ready") is not False:
        raise SystemExit("10-O 仍未完成真实 activation calibration。")
    if smoke_report.get("bias_ready") is not False:
        raise SystemExit("10-O 仍未完成 bias 处理。")
    if smoke_report.get("temporary_activation_contract") is not True:
        raise SystemExit("10-O 必须明确声明 temporary_activation_contract=true。")
    if smoke_report.get("fc1_weight_tensor") != FC1_WEIGHT_NAME:
        raise SystemExit("FC2 smoke 的 fc1_weight_tensor 不正确。")
    if smoke_report.get("fc2_weight_tensor") != FC2_WEIGHT_NAME:
        raise SystemExit("FC2 smoke 的 fc2_weight_tensor 不正确。")

    tensor_map = tensors_by_name(params)
    required = {
        CONV1_WEIGHT_NAME: CONV1_WEIGHT_SHAPE,
        CONV2_WEIGHT_NAME: CONV2_WEIGHT_SHAPE,
        FC1_WEIGHT_NAME: FC1_WEIGHT_SHAPE,
        FC2_WEIGHT_NAME: FC2_WEIGHT_SHAPE,
    }
    tensor_values_by_name: dict[str, list[int]] = {}
    for name, shape in required.items():
        tensor = tensor_map.get(name)
        if tensor is None:
            raise SystemExit(f"quant_params.json 缺少权重: {name}")
        if tensor.get("shape") != shape:
            raise SystemExit(f"{name} shape 不匹配: {tensor.get('shape')!r}")
        tensor_values_by_name[name] = tensor_values(tensor, weights)

    input_values = make_synthetic_input(INPUT_SHAPE[0] * INPUT_SHAPE[1] * INPUT_SHAPE[2] * INPUT_SHAPE[3], INPUT_SALT)
    conv1_output = conv2d_same_nchw(input_values, tensor_values_by_name[CONV1_WEIGHT_NAME], INPUT_SHAPE, CONV1_WEIGHT_SHAPE)
    conv1_relu_output = relu_int32(conv1_output)
    conv1_requant_output = requantize_relu_to_i8(conv1_relu_output, REQUANT_DIVISOR)
    pool1_output = maxpool2d_2x2_stride2_nchw_i8(conv1_requant_output, CONV1_SHAPE)
    conv2_output = conv2d_same_nchw(pool1_output, tensor_values_by_name[CONV2_WEIGHT_NAME], POOL1_SHAPE, CONV2_WEIGHT_SHAPE)
    conv2_relu_output = relu_int32(conv2_output)
    conv2_requant_output = requantize_relu_to_i8(conv2_relu_output, REQUANT_DIVISOR)
    pool2_output = maxpool2d_2x2_stride2_nchw_i8(conv2_requant_output, CONV2_SHAPE)
    fc1_output = gemm_single_batch(pool2_output, tensor_values_by_name[FC1_WEIGHT_NAME], FC1_WEIGHT_SHAPE)
    fc1_relu_output = relu_int32(fc1_output)
    fc1_requant_output = requantize_relu_to_i8(fc1_relu_output, REQUANT_DIVISOR)
    logits_output = gemm_single_batch(fc1_requant_output, tensor_values_by_name[FC2_WEIGHT_NAME], FC2_WEIGHT_SHAPE)

    fc1_block = as_dict(smoke_report.get("fc1_output"), "fc1_output")
    fc1_requant_block = as_dict(smoke_report.get("fc1_requant_output"), "fc1_requant_output")
    logits_block = as_dict(smoke_report.get("logits_output"), "logits_output")
    if fc1_block.get("shape") != FC1_SHAPE:
        raise SystemExit("fc1_output shape 不正确。")
    if fc1_requant_block.get("shape") != FC1_SHAPE:
        raise SystemExit("fc1_requant_output shape 不正确。")
    if logits_block.get("shape") != LOGITS_SHAPE:
        raise SystemExit("logits_output shape 不正确。")

    fc1_checks, fc1_expected = compare_summary("fc1_output", fc1_block, fc1_output)
    fc1_requant_checks, fc1_requant_expected = compare_summary("fc1_requant_output", fc1_requant_block, fc1_requant_output)
    logits_checks, logits_expected = compare_summary("logits_output", logits_block, logits_output)

    return {
        "report_language": "zh-CN",
        "stage": "10-O-fc2-logits-python-cpp-consistency",
        "status": "success",
        "source_stage": smoke_report.get("stage"),
        "op_name": smoke_report.get("op_name"),
        "fc1_shape": FC1_SHAPE,
        "logits_shape": LOGITS_SHAPE,
        "fc1_sample_count": len(as_list(fc1_block.get("first_values"), "fc1_output.first_values")),
        "logits_sample_count": len(as_list(logits_block.get("first_values"), "logits_output.first_values")),
        "fc1_checksum": fc1_expected["checksum"],
        "fc1_requant_checksum": fc1_requant_expected["checksum"],
        "logits_checksum": logits_expected["checksum"],
        "checks": {
            "metadata_match": True,
            "fc1_output_match": True,
            "fc1_requant_output_match": True,
            "logits_output_match": True,
            "full_inference_not_claimed": True,
            "activation_calibration_not_claimed": True,
            "bias_not_claimed": True,
        },
        "comparison_details": {
            "fc1_output": fc1_checks,
            "fc1_requant_output": fc1_requant_checks,
            "logits_output": logits_checks,
        },
        "note": "本报告证明 Python 参考实现与 C++ Runtime 10-O FC1 后处理到 FC2/logits smoke 输出一致；它使用临时 activation requant 规则且不包含 bias，不代表真实量化精度或完整模型推理。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Python 参考实现与 C++ Runtime 10-O FC2/logits smoke。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--weights", required=True, help="int8_weight.bin 路径。")
    parser.add_argument("--fc2-logits-smoke-report", required=True, help="runtime_fc2_logits_smoke.json 路径。")
    parser.add_argument("--output", required=True, help="对比报告输出路径。")
    args = parser.parse_args()

    params = load_json(Path(args.params))
    weights = read_i8_weights(Path(args.weights))
    smoke_report = load_json(Path(args.fc2_logits_smoke_report))
    report = compare(params, weights, smoke_report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-O FC1 后处理到 FC2/logits smoke 一致性检查通过")
    print(f"fc1_sample_count={report['fc1_sample_count']}")
    print(f"logits_sample_count={report['logits_sample_count']}")
    print(f"fc1_checksum={report['fc1_checksum']}")
    print(f"fc1_requant_checksum={report['fc1_requant_checksum']}")
    print(f"logits_checksum={report['logits_checksum']}")
    print(f"对比报告已写入: {output}")


if __name__ == "__main__":
    main()
