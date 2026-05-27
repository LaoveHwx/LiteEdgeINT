import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize ONNX Runtime backend latency JSON.")
    parser.add_argument("--input", default="results/onnxruntime/backend_latency.json")
    parser.add_argument("--output", default="results/onnxruntime/backend_compare_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    lines = ["# Backend Compare Report", ""]
    for item in data.get("benchmarks", []):
        if not item.get("available"):
            lines.append(f"- {item['provider']}: unavailable ({item.get('reason', 'unknown')})")
        else:
            lines.append(
                f"- {item['provider']}: mean {item['mean_ms']:.3f} ms, "
                f"median {item['median_ms']:.3f} ms, throughput {item['throughput_fps']:.2f} FPS"
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
