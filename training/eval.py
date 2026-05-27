import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.dataset import build_loaders
from training.train import evaluate, resolve_device
from training.models import build_tinycnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a TinyCNN checkpoint.")
    parser.add_argument("--checkpoint", default="results/baseline/tinycnn.pth")
    parser.add_argument("--dataset", choices=["fake", "cifar10"], default="fake")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fake-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default="results/baseline/eval_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    _, val_loader = build_loaders(args.dataset, args.data_dir, args.batch_size, args.num_workers, args.fake_size)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_tinycnn(checkpoint.get("num_classes", 10)).to(device)
    model.load_state_dict(checkpoint["model"])
    loss, acc = evaluate(model, val_loader, device)
    result = {"loss": loss, "accuracy": acc, "device": str(device)}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
