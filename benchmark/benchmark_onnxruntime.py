import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np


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
    return parser.parse_args()


def benchmark_provider(ort, model_path: str, provider: str, sample: np.ndarray, warmup: int, runs: int) -> dict:
    available = ort.get_available_providers()
    if provider not in available:
        return {"provider": provider, "available": False, "reason": "provider_not_available"}

    try:
        session = ort.InferenceSession(model_path, providers=[provider])
    except Exception as exc:
        return {"provider": provider, "available": False, "reason": str(exc)}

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
        "runs": runs,
        "mean_ms": statistics.mean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "throughput_fps": 1000.0 * sample.shape[0] / statistics.mean(latencies_ms),
    }


def main() -> None:
    args = parse_args()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("onnxruntime is not installed. Install onnxruntime or onnxruntime-gpu first.") from exc

    sample = np.random.randn(args.batch_size, 3, 32, 32).astype(np.float32)
    results = {
        "model": args.model,
        "available_providers": ort.get_available_providers(),
        "benchmarks": [
            benchmark_provider(ort, args.model, provider, sample, args.warmup, args.runs)
            for provider in args.providers
        ],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
