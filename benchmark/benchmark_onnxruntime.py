import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np


def preload_cuda_dependencies() -> dict:
    status = {"attempted": True, "torch_loaded": False, "cuda_available": False}
    try:
        import torch

        status["torch_loaded"] = True
        status["torch_version"] = torch.__version__
        status["torch_cuda"] = torch.version.cuda
        status["torch_cudnn"] = torch.backends.cudnn.version()
        status["cuda_available"] = torch.cuda.is_available()
    except Exception as exc:
        status["error"] = str(exc)
    return status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ONNX Runtime providers.")
    parser.add_argument("--model", default="results/baseline/model_fp32.onnx")
    parser.add_argument("--output", default="results/onnxruntime/backend_latency.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument(
        "--providers",
        nargs="*",
        default=["CPUExecutionProvider", "CUDAExecutionProvider", "OpenVINOExecutionProvider"],
    )
    parser.add_argument(
        "--skip-torch-preload",
        action="store_true",
        help="Do not import torch before ONNX Runtime CUDA benchmarking.",
    )
    return parser.parse_args()


def benchmark_provider(ort, model_path: str, provider: str, sample: np.ndarray, warmup: int, runs: int) -> dict:
    available = ort.get_available_providers()
    if provider not in available:
        return {"provider": provider, "available": False, "reason": "provider_not_available"}

    try:
        session = ort.InferenceSession(model_path, providers=[provider])
    except Exception as exc:
        return {"provider": provider, "available": False, "reason": str(exc)}

    actual_providers = session.get_providers()
    if provider not in actual_providers:
        return {
            "provider": provider,
            "available": False,
            "reason": "provider_fallback",
            "actual_providers": actual_providers,
        }

    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {input_name: sample})

    latencies_ms = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {input_name: sample})
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "provider": provider,
        "available": True,
        "actual_providers": actual_providers,
        "runs": runs,
        "mean_ms": statistics.mean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "throughput_fps": 1000.0 * sample.shape[0] / statistics.mean(latencies_ms),
    }


def main() -> None:
    args = parse_args()
    preload_status = None
    if "CUDAExecutionProvider" in args.providers and not args.skip_torch_preload:
        preload_status = preload_cuda_dependencies()

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("onnxruntime is not installed. Install onnxruntime or onnxruntime-gpu first.") from exc

    sample = np.random.randn(args.batch_size, 3, 32, 32).astype(np.float32)
    results = {
        "report_language": "zh-CN",
        "report_name": "ONNX Runtime 后端推理性能结果",
        "model": args.model,
        "available_providers": ort.get_available_providers(),
        "cuda_dependency_preload": preload_status,
        "benchmarks": [
            benchmark_provider(ort, args.model, provider, sample, args.warmup, args.runs)
            for provider in args.providers
        ],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
