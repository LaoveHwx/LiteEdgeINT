import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record BN fusion experiment metadata.")
    parser.add_argument("--checkpoint", default="results/baseline/tinycnn.pth")
    parser.add_argument("--output", default="results/compressed/bn_fusion_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "stage": "bn_fusion",
                "checkpoint": args.checkpoint,
                "status": "planned",
                "note": "TinyCNN has Conv-BN-ReLU blocks. Fuse after baseline accuracy is stable.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
