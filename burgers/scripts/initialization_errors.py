"""Evaluate the four GN training histories on the paper's 512 by 512 grid."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate_fields import evaluate_prediction, inverse_fourier_reference
from make_initial_checkpoint import file_sha256

METHODS = ("engd_naive", "engd_defect_only", "engd_l2_only", "engd_l2_defect")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "output/seed_91110008")
    parser.add_argument("--reference", type=Path, default=ROOT / "output/reference/T_0.npy")
    args = parser.parse_args()
    torch.set_num_threads(2)
    reference = inverse_fourier_reference(np.load(args.reference, allow_pickle=False), 512).real
    norm = np.linalg.norm(reference)
    rows = []
    for name in METHODS:
        training = args.run / "training" / name
        complete = json.loads((training / "complete.json").read_text(encoding="utf-8"))
        if complete["step_completed"] != 300:
            raise ValueError(f"Incomplete training for {name}")
        for step in range(0, 301, 25):
            if step == 300:
                path = training / complete["final_checkpoint"]
                if file_sha256(path) != complete["final_checkpoint_sha256"]:
                    raise ValueError(f"Final checkpoint digest mismatch for {name}")
            else:
                path = training / "checkpoints" / f"resume_step_{step:06d}.pt"
            prediction, _ = evaluate_prediction(path, 512, "cpu")
            rows.append((name, step, np.linalg.norm(prediction - reference) / norm))
    with (args.run / "gn_initialization_errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "step", "relative_l2"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
