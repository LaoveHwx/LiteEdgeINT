import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Layout transform placeholder.")
    parser.add_argument("--output", default="results/compressed/layout_transform_note.md")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# Layout Transform\n\nOnly change layout after benchmark or gem5 data shows a memory bottleneck.\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
