import argparse
import json
from pathlib import Path


KEYS = {
    "simTicks": "sim_ticks",
    "simInsts": "sim_insts",
    "system.cpu.numCycles": "cpu_cycles",
    "system.cpu.icache.overallMisses::total": "icache_misses",
    "system.cpu.dcache.overallMisses::total": "dcache_misses",
}


def parse_stats(path: Path) -> dict:
    values = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key, raw_value = parts[0], parts[1]
        if key in KEYS:
            try:
                values[KEYS[key]] = float(raw_value)
            except ValueError:
                values[KEYS[key]] = raw_value
    if "cpu_cycles" in values and "sim_insts" in values and values["sim_insts"]:
        values["cpi"] = values["cpu_cycles"] / values["sim_insts"]
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a gem5 stats.txt file.")
    parser.add_argument("--stats", default="results/gem5/stats.txt")
    parser.add_argument("--output", default="results/gem5/summary.json")
    args = parser.parse_args()
    summary = parse_stats(Path(args.stats))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
