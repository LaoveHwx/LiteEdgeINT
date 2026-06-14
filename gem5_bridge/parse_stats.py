import argparse
import json
from pathlib import Path


KEYS = {
    "simTicks": "sim_ticks",
    "simInsts": "sim_insts",
    "system.cpu.numCycles": "cpu_cycles",
    "system.cpu.icache.overallMisses::total": "icache_misses",
    "system.cpu.icache.overallAccesses::total": "icache_accesses",
    "system.cpu.icache.demandMisses::total": "icache_demand_misses",
    "system.cpu.icache.demandAccesses::total": "icache_demand_accesses",
    "system.cpu.dcache.overallMisses::total": "dcache_misses",
    "system.cpu.dcache.overallAccesses::total": "dcache_accesses",
    "system.cpu.dcache.demandMisses::total": "dcache_demand_misses",
    "system.cpu.dcache.demandAccesses::total": "dcache_demand_accesses",
    "system.cpu.branchPred.condPredicted": "branch_cond_predicted",
    "system.cpu.branchPred.condIncorrect": "branch_cond_incorrect",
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
    if "icache_misses" in values and "icache_accesses" in values and values["icache_accesses"]:
        values["icache_miss_rate"] = values["icache_misses"] / values["icache_accesses"]
    if "dcache_misses" in values and "dcache_accesses" in values and values["dcache_accesses"]:
        values["dcache_miss_rate"] = values["dcache_misses"] / values["dcache_accesses"]
    if "branch_cond_incorrect" in values and "branch_cond_predicted" in values and values["branch_cond_predicted"]:
        values["branch_mispredict_rate"] = values["branch_cond_incorrect"] / values["branch_cond_predicted"]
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
