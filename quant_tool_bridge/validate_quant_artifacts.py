import argparse
import json
from pathlib import Path
from typing import Any


TENSOR_LIST_KEYS = (
    "tensors",
    "weights",
    "weight_tensors",
    "quantized_tensors",
    "initializers",
)
OFFSET_KEYS = ("offset", "offset_bytes", "byte_offset", "data_offset", "data_offset_bytes", "file_offset")
SIZE_KEYS = ("size_bytes", "nbytes", "num_bytes", "byte_size", "bytes", "length")
SHAPE_KEYS = ("shape", "dims", "dimensions")
NAME_KEYS = ("name", "tensor_name", "initializer_name")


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


def get_first(item: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in item:
            return item[key]
    return None


def find_tensor_entries(params: dict[str, Any]) -> list[dict[str, Any]]:
    for key in TENSOR_LIST_KEYS:
        value = params.get(key)
        if isinstance(value, list):
            return [entry for entry in value if isinstance(entry, dict)]
        if isinstance(value, dict):
            entries = []
            for name, entry in value.items():
                if isinstance(entry, dict):
                    normalized = dict(entry)
                    normalized.setdefault("name", name)
                    entries.append(normalized)
            return entries
    raise SystemExit(
        "quant_params.json 中未找到权重 tensor 列表，支持字段: "
        + ", ".join(TENSOR_LIST_KEYS)
    )


def as_int(value: Any, field_name: str, tensor_name: str) -> int:
    if isinstance(value, bool):
        raise SystemExit(f"tensor {tensor_name} 的 {field_name} 不是整数。")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    raise SystemExit(f"tensor {tensor_name} 的 {field_name} 不是整数: {value!r}")


def parse_shape(value: Any, tensor_name: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise SystemExit(f"tensor {tensor_name} 缺少合法 shape。")
    shape = [as_int(dim, "shape", tensor_name) for dim in value]
    if any(dim <= 0 for dim in shape):
        raise SystemExit(f"tensor {tensor_name} 的 shape 必须全部为正数: {shape}")
    return shape


def product(values: list[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def infer_size_bytes(entry: dict[str, Any], shape: list[int], tensor_name: str) -> int:
    raw_size = get_first(entry, SIZE_KEYS)
    if raw_size is not None:
        return as_int(raw_size, "size_bytes", tensor_name)

    numel = entry.get("numel")
    if numel is not None:
        return as_int(numel, "numel", tensor_name)

    dtype = str(entry.get("dtype", entry.get("quant_dtype", entry.get("data_type", "int8")))).lower()
    if dtype not in {"int8", "uint8", "i8", "s8"}:
        raise SystemExit(
            f"tensor {tensor_name} 缺少 size_bytes，且 dtype={dtype!r} 无法按 1 byte 推断。"
        )
    return product(shape)


def normalize_entry(entry: dict[str, Any], index: int) -> dict[str, Any]:
    name = get_first(entry, NAME_KEYS) or f"tensor_{index}"
    name = str(name)
    offset = as_int(get_first(entry, OFFSET_KEYS), "offset", name)
    shape = parse_shape(get_first(entry, SHAPE_KEYS), name)
    size_bytes = infer_size_bytes(entry, shape, name)

    if offset < 0:
        raise SystemExit(f"tensor {name} 的 offset 不能为负数。")
    if size_bytes <= 0:
        raise SystemExit(f"tensor {name} 的 size_bytes 必须为正数。")

    expected_int8_size = product(shape)
    size_matches_shape = size_bytes == expected_int8_size
    if not size_matches_shape:
        raise SystemExit(
            f"tensor {name} 的 size_bytes={size_bytes} 与 int8 shape 元素数 "
            f"{expected_int8_size} 不一致。"
        )

    return {
        "name": name,
        "offset": offset,
        "size_bytes": size_bytes,
        "end": offset + size_bytes,
        "shape": shape,
        "numel": expected_int8_size,
    }


def validate_ranges(tensors: list[dict[str, Any]], weight_size: int, allow_gaps: bool) -> dict[str, Any]:
    if not tensors:
        raise SystemExit("quant_params.json 中没有任何权重 tensor。")

    sorted_tensors = sorted(tensors, key=lambda item: item["offset"])
    cursor = 0
    gaps = []
    for item in sorted_tensors:
        if item["offset"] < cursor:
            raise SystemExit(
                f"tensor {item['name']} 的区间与前一个 tensor 重叠: "
                f"offset={item['offset']}, cursor={cursor}"
            )
        if item["offset"] > cursor:
            gaps.append({"start": cursor, "end": item["offset"]})
        cursor = item["end"]

    if cursor > weight_size:
        raise SystemExit(
            f"权重 bin 大小不足: 最大访问位置 {cursor}, 文件大小 {weight_size}。"
        )
    if cursor != weight_size:
        raise SystemExit(
            f"权重总字节数不一致: tensor 末尾 {cursor}, 文件大小 {weight_size}。"
        )
    if gaps and not allow_gaps:
        raise SystemExit(f"权重 bin 中存在未声明空洞: {gaps}")

    return {
        "tensor_count": len(tensors),
        "weight_size_bytes": weight_size,
        "declared_size_bytes": sum(item["size_bytes"] for item in tensors),
        "max_end": cursor,
        "has_gaps": bool(gaps),
        "gaps": gaps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="M2-B 只读验证器：检查 int8_weight.bin 与 quant_params.json 的消费契约。"
    )
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--weights", required=True, help="int8_weight.bin 路径。")
    parser.add_argument(
        "--output",
        default=None,
        help="验证报告输出路径；默认写到 params 同目录 artifact_validation_report.json。",
    )
    parser.add_argument(
        "--allow-gaps",
        action="store_true",
        help="允许 int8_weight.bin 中存在未声明空洞。默认不允许。",
    )
    parser.add_argument("--expected-tensor-count", type=int, default=None, help="期望权重 tensor 数量。")
    parser.add_argument("--expected-weight-size-bytes", type=int, default=None, help="期望 int8_weight.bin 字节数。")
    args = parser.parse_args()

    params_path = Path(args.params)
    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise SystemExit(f"未找到权重 bin 文件: {weights_path}")

    params = load_json(params_path)
    raw_entries = find_tensor_entries(params)
    tensors = [normalize_entry(entry, index) for index, entry in enumerate(raw_entries)]
    weight_size = weights_path.stat().st_size
    range_summary = validate_ranges(tensors, weight_size, args.allow_gaps)

    if args.expected_tensor_count is not None and len(tensors) != args.expected_tensor_count:
        raise SystemExit(
            f"权重 tensor 数量不一致: 期望 {args.expected_tensor_count}, 实际 {len(tensors)}。"
        )
    if args.expected_weight_size_bytes is not None and weight_size != args.expected_weight_size_bytes:
        raise SystemExit(
            f"权重文件大小不一致: 期望 {args.expected_weight_size_bytes}, 实际 {weight_size}。"
        )

    report = {
        "report_language": "zh-CN",
        "status": "success",
        "stage": "M2-B-read-only-contract-validation",
        "params_path": str(params_path),
        "weights_path": str(weights_path),
        "checks": {
            "params_json_valid": True,
            "weights_file_exists": True,
            "offset_size_ranges_valid": True,
            "shape_matches_int8_size": True,
            "total_bytes_match": True,
            "expected_tensor_count_match": (
                args.expected_tensor_count is None or len(tensors) == args.expected_tensor_count
            ),
            "expected_weight_size_match": (
                args.expected_weight_size_bytes is None
                or weight_size == args.expected_weight_size_bytes
            ),
        },
        "summary": range_summary,
        "tensors": tensors,
        "note": "本验证器只检查权重消费协议，不执行推理，也不调用 C++ kernel。",
    }

    output_path = (
        Path(args.output)
        if args.output
        else params_path.parent / "artifact_validation_report.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"M2-B 只读验证通过，tensor 数量: {len(tensors)}")
    print(f"权重总字节数: {weight_size}")
    print(f"验证报告已写入: {output_path}")


if __name__ == "__main__":
    main()
