import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_STAGE = "10-J-runtime-conv1-feature-map-smoke"
WEIGHT_NAME = "onnx::Conv_30"
INPUT_SHAPE = [1, 3, 32, 32]
OUTPUT_SHAPE = [1, 16, 32, 32]
WEIGHT_SHAPE = [16, 3, 3, 3]
INPUT_SALT = 23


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


def conv2d_same_nchw(input_values: list[int], weight_values: list[int]) -> list[int]:
    batch, input_channels, input_height, input_width = INPUT_SHAPE
    output_channels, weight_input_channels, kernel_height, kernel_width = WEIGHT_SHAPE
    if batch != 1 or input_channels != weight_input_channels:
        raise SystemExit("Conv1 shape 设置不合法。")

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


def compare(params: dict[str, Any], weights: list[int], smoke_report: dict[str, Any]) -> dict[str, Any]:
    if smoke_report.get("stage") != EXPECTED_STAGE:
        raise SystemExit(f"Conv1 feature smoke stage 不正确: {smoke_report.get('stage')!r}")
    if smoke_report.get("status") != "success":
        raise SystemExit(f"Conv1 feature smoke status 不是 success: {smoke_report.get('status')!r}")
    if smoke_report.get("full_inference_ready") is not False:
        raise SystemExit("Conv1 feature smoke 不应声明 full_inference_ready。")
    if smoke_report.get("numeric_execution_performed") is not True:
        raise SystemExit("Conv1 feature smoke 应声明 numeric_execution_performed=true。")
    if smoke_report.get("weight_tensor") != WEIGHT_NAME:
        raise SystemExit("Conv1 feature smoke 的 weight_tensor 不正确。")
    if smoke_report.get("input_shape") != INPUT_SHAPE or smoke_report.get("output_shape") != OUTPUT_SHAPE:
        raise SystemExit("Conv1 feature smoke 的 input/output shape 不正确。")
    if smoke_report.get("input_salt") != INPUT_SALT:
        raise SystemExit("Conv1 feature smoke 的 input_salt 不正确。")

    tensor_map = tensors_by_name(params)
    tensor = tensor_map.get(WEIGHT_NAME)
    if tensor is None:
        raise SystemExit(f"quant_params.json 缺少权重: {WEIGHT_NAME}")
    if tensor.get("shape") != WEIGHT_SHAPE:
        raise SystemExit(f"{WEIGHT_NAME} shape 不匹配: {tensor.get('shape')!r}")

    weight_values = tensor_values(tensor, weights)
    input_values = make_synthetic_input(INPUT_SHAPE[0] * INPUT_SHAPE[1] * INPUT_SHAPE[2] * INPUT_SHAPE[3], INPUT_SALT)
    output_values = conv2d_same_nchw(input_values, weight_values)

    sample_count = as_int(smoke_report.get("sample_count"), "sample_count")
    expected = {
        "input_first_values": input_values[:sample_count],
        "output_count": len(output_values),
        "first_outputs": output_values[:sample_count],
        "output_min": min(output_values),
        "output_max": max(output_values),
        "output_checksum": checksum(output_values),
    }
    comparisons = {
        "input_first_values_match": smoke_report.get("input_first_values") == expected["input_first_values"],
        "output_count_match": smoke_report.get("output_count") == expected["output_count"],
        "first_outputs_match": smoke_report.get("first_outputs") == expected["first_outputs"],
        "output_min_match": smoke_report.get("output_min") == expected["output_min"],
        "output_max_match": smoke_report.get("output_max") == expected["output_max"],
        "output_checksum_match": smoke_report.get("output_checksum") == expected["output_checksum"],
    }
    failed = [name for name, ok in comparisons.items() if not ok]
    if failed:
        raise SystemExit(f"Conv1 feature smoke 对比失败: {failed}")

    return {
        "report_language": "zh-CN",
        "stage": "10-J-conv1-feature-smoke-python-cpp-consistency",
        "status": "success",
        "source_stage": smoke_report.get("stage"),
        "op_name": smoke_report.get("op_name"),
        "weight_tensor": WEIGHT_NAME,
        "input_shape": INPUT_SHAPE,
        "output_shape": OUTPUT_SHAPE,
        "output_count": len(output_values),
        "sample_count": sample_count,
        "output_checksum": expected["output_checksum"],
        "checks": {
            "metadata_match": True,
            "input_generation_match": True,
            "output_values_match": True,
            "output_checksum_match": True,
            "full_inference_not_claimed": True,
        },
        "comparison_details": comparisons,
        "note": "本报告证明 Python 参考实现与 C++ Runtime Conv1 full feature map smoke 输出一致；它只覆盖第一层卷积，不代表完整模型推理或性能结论。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Python 参考实现与 C++ Runtime 10-J Conv1 full feature map smoke。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--weights", required=True, help="int8_weight.bin 路径。")
    parser.add_argument("--conv1-feature-smoke-report", required=True, help="runtime_conv1_feature_smoke.json 路径。")
    parser.add_argument("--output", required=True, help="对比报告输出路径。")
    args = parser.parse_args()

    params = load_json(Path(args.params))
    weights = read_i8_weights(Path(args.weights))
    smoke_report = load_json(Path(args.conv1_feature_smoke_report))
    report = compare(params, weights, smoke_report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-J Conv1 full feature map smoke 一致性检查通过")
    print(f"output_count={report['output_count']}")
    print(f"sample_count={report['sample_count']}")
    print(f"output_checksum={report['output_checksum']}")
    print(f"对比报告已写入: {output}")


if __name__ == "__main__":
    main()
