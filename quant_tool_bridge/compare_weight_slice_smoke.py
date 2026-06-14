import argparse
import json
from pathlib import Path
from typing import Any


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
        raise SystemExit(f"tensor {name} 的 {field} 不是整数: {value!r}")
    return value


def checksum(values: list[int]) -> int:
    return sum((index + 1) * value for index, value in enumerate(values))


def params_tensors(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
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


def smoke_tensors(smoke: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tensors = smoke.get("tensors")
    if not isinstance(tensors, list):
        raise SystemExit("C++ slice smoke 报告缺少 tensors 列表。")

    result = {}
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise SystemExit("C++ slice smoke 报告中存在非 object tensor。")
        name = tensor.get("name")
        if not isinstance(name, str) or not name:
            raise SystemExit("C++ slice smoke 报告中存在缺少 name 的 tensor。")
        result[name] = tensor
    return result


def shape_of(tensor: dict[str, Any], name: str) -> list[int]:
    shape = tensor.get("shape")
    if not isinstance(shape, list):
        raise SystemExit(f"tensor {name} 缺少 shape。")
    return [as_int(dim, "shape", name) for dim in shape]


def compare(
    params: dict[str, Any],
    weights: list[int],
    cpp_smoke: dict[str, Any],
) -> dict[str, Any]:
    sample_count = as_int(cpp_smoke.get("sample_count"), "sample_count", "report")
    param_map = params_tensors(params)
    smoke_map = smoke_tensors(cpp_smoke)

    if set(param_map) != set(smoke_map):
        raise SystemExit(
            "tensor 名称集合不一致: "
            f"only_params={sorted(set(param_map) - set(smoke_map))}, "
            f"only_smoke={sorted(set(smoke_map) - set(param_map))}"
        )

    tensor_checks = []
    combined_checksum = 0
    for name in sorted(param_map):
        param_tensor = param_map[name]
        smoke_tensor = smoke_map[name]
        offset = as_int(param_tensor.get("offset_bytes"), "offset_bytes", name)
        size = as_int(param_tensor.get("size_bytes"), "size_bytes", name)
        end = offset + size
        if offset < 0 or size <= 0 or end > len(weights):
            raise SystemExit(f"tensor {name} 的 offset/size 越界。")

        values = weights[offset:end]
        first_values = values[:sample_count]
        tensor_checksum = checksum(values)
        combined_checksum += tensor_checksum

        expected = {
            "shape": shape_of(param_tensor, name),
            "offset_bytes": offset,
            "size_bytes": size,
            "first_values": first_values,
            "min": min(values),
            "max": max(values),
            "checksum": tensor_checksum,
        }

        comparisons = {
            "shape_match": expected["shape"] == shape_of(smoke_tensor, name),
            "offset_match": expected["offset_bytes"] == smoke_tensor.get("offset_bytes"),
            "size_match": expected["size_bytes"] == smoke_tensor.get("size_bytes"),
            "first_values_match": expected["first_values"] == smoke_tensor.get("first_values"),
            "min_match": expected["min"] == smoke_tensor.get("min"),
            "max_match": expected["max"] == smoke_tensor.get("max"),
            "checksum_match": expected["checksum"] == smoke_tensor.get("checksum"),
        }
        failed = [key for key, ok in comparisons.items() if not ok]
        if failed:
            raise SystemExit(f"tensor {name} slice smoke 对比失败: {failed}")

        tensor_checks.append({"name": name, **comparisons, "checksum": tensor_checksum})

    cpp_combined_checksum = cpp_smoke.get("combined_checksum")
    if combined_checksum != cpp_combined_checksum:
        raise SystemExit(
            f"combined_checksum 不一致: Python={combined_checksum}, C++={cpp_combined_checksum}"
        )

    if len(weights) != cpp_smoke.get("weight_size_bytes"):
        raise SystemExit(
            f"weight_size_bytes 不一致: Python={len(weights)}, C++={cpp_smoke.get('weight_size_bytes')}"
        )

    return {
        "report_language": "zh-CN",
        "stage": "10-D-weight-slice-python-cpp-consistency",
        "status": "success",
        "tensor_count": len(tensor_checks),
        "weight_size_bytes": len(weights),
        "sample_count": sample_count,
        "combined_checksum": combined_checksum,
        "checks": {
            "tensor_names_match": True,
            "weight_size_match": True,
            "combined_checksum_match": True,
            "tensor_slice_values_match": True,
        },
        "tensor_checks": tensor_checks,
        "note": "本报告证明 Python 独立切片与 C++ Runtime 权重切片 smoke 完全一致，不执行推理。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Python 与 C++ 的 int8 权重切片 smoke 报告。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--weights", required=True, help="int8_weight.bin 路径。")
    parser.add_argument("--cpp-smoke-report", required=True, help="runtime_weight_slice_smoke.json 路径。")
    parser.add_argument("--output", required=True, help="对比报告输出路径。")
    args = parser.parse_args()

    params = load_json(Path(args.params))
    weights = read_i8_weights(Path(args.weights))
    cpp_smoke = load_json(Path(args.cpp_smoke_report))
    report = compare(params, weights, cpp_smoke)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-D 权重切片一致性检查通过")
    print(f"tensor_count={report['tensor_count']}")
    print(f"weight_size_bytes={report['weight_size_bytes']}")
    print(f"combined_checksum={report['combined_checksum']}")
    print(f"对比报告已写入: {output}")


if __name__ == "__main__":
    main()
