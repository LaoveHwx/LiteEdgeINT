import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn, optim
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.dataset import build_loaders
from training.models import build_tinycnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TinyCNN for LiteEdgeINT.")
    parser.add_argument("--dataset", choices=["fake", "cifar10"], default="fake")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="results/baseline")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fake-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def evaluate(model: nn.Module, loader, device: torch.device) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    train_loader, val_loader = build_loaders(
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        fake_size=args.fake_size,
    )

    model = build_tinycnn(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        val_loss, val_acc = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(seen, 1),
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "device": str(device),
        }
        history.append(row)
        print(row)

    checkpoint = output_dir / "tinycnn.pth"
    torch.save(
        {
            "model": model.state_dict(),
            "num_classes": 10,
            "input_shape": [1, 3, 32, 32],
            "history": history,
        },
        checkpoint,
    )
    metrics_report = {
        "report_language": "zh-CN",
        "report_name": "TinyCNN 基线训练指标",
        "summary": "TinyCNN 已完成最小训练，用于跑通后续 ONNX 导出、压缩和 benchmark 流程。",
        "metrics": history,
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(metrics_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
