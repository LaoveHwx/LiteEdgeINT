import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_STAGE = "10-G-runtime-execution-plan-skeleton"
DEFAULT_EXPECTED_WEIGHTS = [
    "onnx::Conv_30",
    "onnx::Conv_33",
    "classifier.1.weight",
    "classifier.3.weight",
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


def require_bool(value: Any, expected: bool, field: str) -> None:
    if value is not expected:
        raise SystemExit(f"{field} 应为 {expected}，实际为 {value!r}")


def require_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise SystemExit(f"{field} 必须是 list。")
    return value


def shape_of_tensor(tensor: dict[str, Any], name: str) -> list[int]:
    shape = tensor.get("shape")
    if not isinstance(shape, list) or not all(isinstance(dim, int) for dim in shape):
        raise SystemExit(f"tensor {name} 的 shape 不合法: {shape!r}")
    return shape


def validate_plan(params: dict[str, Any], plan: dict[str, Any], expected_weights: list[str]) -> dict[str, Any]:
    if plan.get("stage") != EXPECTED_STAGE:
        raise SystemExit(f"执行计划 stage 不正确: {plan.get('stage')!r}")
    if plan.get("status") != "success":
        raise SystemExit(f"执行计划 status 不是 success: {plan.get('status')!r}")
    require_bool(plan.get("full_inference_ready"), False, "full_inference_ready")

    checks = plan.get("checks")
    if not isinstance(checks, dict):
        raise SystemExit("执行计划缺少 checks object。")
    require_bool(checks.get("all_required_int8_weights_present"), True, "checks.all_required_int8_weights_present")
    require_bool(checks.get("full_inference_ready"), False, "checks.full_inference_ready")

    params_tensors = tensors_by_name(params)
    missing_weights = [name for name in expected_weights if name not in params_tensors]
    if missing_weights:
        raise SystemExit(f"quant_params.json 缺少执行计划需要的权重: {missing_weights}")

    declared_weights = require_list(plan.get("required_int8_weights"), "required_int8_weights")
    if set(declared_weights) != set(expected_weights):
        raise SystemExit(f"required_int8_weights 与预期不一致: {declared_weights!r}")

    steps = require_list(plan.get("steps"), "steps")
    if not steps:
        raise SystemExit("执行计划 steps 不能为空。")

    weighted_step_checks = []
    seen_weight_steps: set[str] = set()
    for step in steps:
        if not isinstance(step, dict):
            raise SystemExit("执行计划 steps 中存在非 object 条目。")
        weight_name = step.get("weight_tensor")
        if weight_name is None:
            continue
        if not isinstance(weight_name, str) or not weight_name:
            raise SystemExit(f"step 的 weight_tensor 不合法: {weight_name!r}")
        if weight_name not in params_tensors:
            raise SystemExit(f"执行计划引用了 quant_params.json 中不存在的权重: {weight_name}")

        expected_shape = shape_of_tensor(params_tensors[weight_name], weight_name)
        if step.get("weight_shape") != expected_shape:
            raise SystemExit(
                f"执行计划中 {weight_name} 的 weight_shape 不匹配: "
                f"plan={step.get('weight_shape')!r}, params={expected_shape!r}"
            )

        seen_weight_steps.add(weight_name)
        weighted_step_checks.append(
            {
                "layer_id": step.get("layer_id"),
                "weight_tensor": weight_name,
                "weight_shape_match": True,
                "weight_status": step.get("weight_status"),
                "kernel_status": step.get("kernel_status"),
                "full_layer_status": step.get("full_layer_status"),
            }
        )

    if set(seen_weight_steps) != set(expected_weights):
        raise SystemExit(f"执行计划加权层集合与预期不一致: {sorted(seen_weight_steps)!r}")

    blocking_items = require_list(plan.get("blocking_items"), "blocking_items")
    if not blocking_items:
        raise SystemExit("执行计划必须列出 blocking_items，避免误判为完整推理已完成。")

    return {
        "report_language": "zh-CN",
        "stage": "10-G-runtime-plan-validation",
        "status": "success",
        "plan_stage": plan.get("stage"),
        "model_name": plan.get("model_name"),
        "execution_step_count": len(steps),
        "required_int8_weight_count": len(expected_weights),
        "weighted_step_count": len(weighted_step_checks),
        "full_inference_ready": False,
        "checks": {
            "plan_status_success": True,
            "required_weights_match": True,
            "weighted_steps_match_quant_params": True,
            "blocking_items_present": True,
            "full_inference_not_claimed": True,
        },
        "weighted_step_checks": weighted_step_checks,
        "blocking_items": blocking_items,
        "note": "本报告证明 10-G 执行计划 skeleton 与 quant_params.json 中的权重映射一致；它不执行完整模型推理，也不代表性能结论。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 C++ Runtime 10-G 执行计划 skeleton。")
    parser.add_argument("--params", required=True, help="quant_params.json 路径。")
    parser.add_argument("--execution-plan-report", required=True, help="runtime_execution_plan.json 路径。")
    parser.add_argument("--output", required=True, help="验证报告输出路径。")
    parser.add_argument(
        "--expected-weight",
        action="append",
        default=None,
        help="预期必须出现的权重 tensor 名称；默认使用 TinyCNN M2-A 的四个权重。",
    )
    args = parser.parse_args()

    params = load_json(Path(args.params))
    plan = load_json(Path(args.execution_plan_report))
    expected_weights = args.expected_weight or DEFAULT_EXPECTED_WEIGHTS
    report = validate_plan(params, plan, expected_weights)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("10-G Runtime 执行计划 skeleton 验证通过")
    print(f"execution_step_count={report['execution_step_count']}")
    print(f"weighted_step_count={report['weighted_step_count']}")
    print(f"验证报告已写入: {output}")


if __name__ == "__main__":
    main()
