import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Distillation placeholder.")
    parser.add_argument("--output", default="results/compressed/distillation_note.md")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# Distillation\n\nUse a larger teacher model once TinyCNN baseline is stable.\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
