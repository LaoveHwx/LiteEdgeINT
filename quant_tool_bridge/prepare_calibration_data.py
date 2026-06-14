import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.dataset import build_loaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare calibration samples for quant-tool.")
    parser.add_argument("--dataset", choices=["fake", "cifar10"], default="fake")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/calibration")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fake-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    sample_dir = output_dir / "samples_npy"
    sample_dir.mkdir(parents=True, exist_ok=True)

    fake_size = max(args.fake_size, args.num_samples * 5)
    _, val_loader = build_loaders(
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        fake_size=fake_size,
    )

    samples = []
    labels = []
    count = 0
    for images, target in val_loader:
        for index in range(images.shape[0]):
            if count >= args.num_samples:
                break
            sample = images[index : index + 1].numpy().astype(np.float32)
            label = int(target[index].item())
            filename = f"sample_{count:04d}.npy"
            path = sample_dir / filename
            np.save(path, sample)
            samples.append(
                {
                    "index": count,
                    "file": str(path.as_posix()),
                    "shape": list(sample.shape),
                    "dtype": "float32",
                    "label": label,
                }
            )
            labels.append({"index": count, "label": label})
            count += 1
        if count >= args.num_samples:
            break

    if len(samples) < args.num_samples:
        raise SystemExit(f"Only prepared {len(samples)} samples, expected {args.num_samples}. Increase --fake-size.")

    manifest = {
        "report_language": "zh-CN",
        "report_name": "校准数据清单",
        "dataset": args.dataset,
        "source_size": fake_size if args.dataset == "fake" else "cifar10_train_split",
        "output_dir": str(output_dir.as_posix()),
        "sample_dir": str(sample_dir.as_posix()),
        "num_samples": len(samples),
        "input_name": "input",
        "layout": "NCHW",
        "shape_per_sample": [1, 3, 32, 32],
        "dtype": "float32",
        "normalization": "ToTensor 后按 mean=(0.5,0.5,0.5)、std=(0.5,0.5,0.5) 归一化",
        "samples": samples,
        "summary": "本轮校准数据用于后续虚拟机 quant-tool 阶段。当前先使用 FakeData 跑通流程，等全链路稳定后可切换到 CIFAR-10 或真实数据。",
    }

    (output_dir / "calibration_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "labels.json").write_text(
        json.dumps({"report_language": "zh-CN", "labels": labels}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "calibration_report.md").write_text(
        "# 校准数据准备报告\n\n"
        f"- 数据集来源：`{args.dataset}`\n"
        f"- 样本数量：`{len(samples)}`\n"
        f"- 样本目录：`{sample_dir.as_posix()}`\n"
        "- 样本格式：每个样本一个 `.npy` 文件\n"
        "- Tensor 布局：`NCHW`\n"
        "- Tensor 形状：`[1, 3, 32, 32]`\n"
        "- 数据类型：`float32`\n"
        "- 归一化：ToTensor 后使用 mean=(0.5,0.5,0.5)、std=(0.5,0.5,0.5)\n\n"
        "## 产物路径\n\n"
        f"- 清单：`{(output_dir / 'calibration_manifest.json').as_posix()}`\n"
        f"- 标签：`{(output_dir / 'labels.json').as_posix()}`\n"
        f"- 样本目录：`{sample_dir.as_posix()}`\n\n"
        "## 说明\n\n"
        "当前校准数据用于跑通后续虚拟机 quant-tool 调用流程。"
        "如果 quant-tool 要求图片、二进制或其他输入格式，可基于本清单再做格式转换。\n",
        encoding="utf-8",
    )

    print(f"Wrote {output_dir / 'calibration_manifest.json'}")
    print(f"Wrote {output_dir / 'labels.json'}")
    print(f"Wrote {output_dir / 'calibration_report.md'}")
    print(f"Wrote {len(samples)} samples to {sample_dir}")


if __name__ == "__main__":
    main()
