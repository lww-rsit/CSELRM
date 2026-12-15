"""Aggregate comparable evaluation JSONs across distinct seeds."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def summarize(paths, output):
    results = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if len(results) < 2:
        raise ValueError("At least two seeds required for sample standard deviation")
    seeds = [r["seed"] for r in results]
    if len(set(seeds)) != len(seeds) or None in seeds:
        raise ValueError("Each result must have a distinct recorded seed")
    def protocol(r):
        return (r["split"], r["similarity"], r["images"], r["captions"], r["config"]["model"],
                r["config"]["optimization"], r["provenance"]["sha256"])
    if any(protocol(r) != protocol(results[0]) for r in results):
        raise ValueError("Cannot pool different methods, datasets or protocols")
    if any(r.get("allow_unreviewed", True) or r.get("training_allow_unreviewed", True) for r in results):
        raise ValueError("Cannot aggregate unreviewed runs")
    rows = []
    for direction in ("T2I", "I2T"):
        for k in (1, 5, 10):
            values = [r[direction][f"R@{k}"] for r in results]
            rows.append([f"{direction}_R@{k}", statistics.mean(values), statistics.stdev(values), len(values)])
    values = [r["mR"] for r in results]
    rows.append(["mR", statistics.mean(values), statistics.stdev(values), len(values)])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "mean", "sample_std", "seeds"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+")
    parser.add_argument("--output", default="results/summary.csv")
    args = parser.parse_args()
    summarize(args.results, args.output)
