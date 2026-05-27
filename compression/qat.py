import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="QAT placeholder.")
    parser.add_argument("--output", default="results/compressed/qat_note.md")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# QAT\n\nPlanned for version 2 after PTQ is validated.\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
