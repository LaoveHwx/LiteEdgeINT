import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pruning placeholder.")
    parser.add_argument("--output", default="results/compressed/pruning_note.md")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# Pruning\n\nStart with structured channel pruning after baseline export.\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
