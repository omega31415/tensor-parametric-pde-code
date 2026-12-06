"""Run the three-dimensional rank study from the supplementary material."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark import BenchmarkRunner, DEFAULT_CONFIG, DEFAULT_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "rank_errors.csv")
    args = parser.parse_args()
    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["rank_study"] = {"3": config["rank_study"]["3"]}
    runner = BenchmarkRunner(config, "full", DEFAULT_WEIGHTS)
    runner.direct_rank_suite()
    if len(runner.rows) != 63 or any(row["status"] != "ok" for row in runner.rows):
        raise RuntimeError("The three-dimensional study did not finish all 63 comparisons")
    fields = ["case", "method", "output_rank", "potential_relative_l2",
              "electric_relative_l2", "error_evaluation"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runner.rows)


if __name__ == "__main__":
    main()
