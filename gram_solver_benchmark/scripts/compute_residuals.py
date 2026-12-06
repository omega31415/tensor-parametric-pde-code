"""Evaluate the true residual samples used in the two paper figures."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark import GRID, MAX_ITER, METHODS, VERSION, build_setup, digest, solve
import sketches
import systems


def checked_records(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != VERSION or manifest.get("max_iter") != MAX_ITER:
        raise ValueError("Unexpected benchmark version or iteration cap")
    records = [json.loads(line) for line in
               (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    replay_path = directory / "residual_histories.jsonl"
    replay = {}
    if replay_path.is_file():
        for line in replay_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            replay[(row["system"], row["lambda"], row["ell"], row["method"], row["repeat"])] = row
    index = {}
    for r in records:
        key = (r["system"], r["lambda"], r["ell"], r["method"], r["repeat"])
        if key in index:
            raise ValueError(f"Duplicate record: {key}")
        if r["repeat"] == 0 and not r.get("error") and "true_residual_iterations" not in r:
            history = replay.get(key)
            if history is None or history["iterations"] != r["iterations"] or not math.isclose(
                history["final_true_relative_residual"], r["final_true_relative_residual"], rel_tol=1e-7
            ):
                raise ValueError(f"Missing or inconsistent true residual history: {key}")
            r.update(true_residual_iterations=history["true_residual_iterations"],
                     true_relative_residuals=history["true_relative_residuals"])
        index[key] = r
    for system in manifest["systems"]:
        ells, lambdas = GRID[system]
        for ridge in lambdas:
            cases = [(0, "CG")] + [(ell, m) for ell in ells for m in METHODS]
            for ell, method in cases:
                for repeat in range(manifest["repeats"]):
                    key = (system, ridge, ell, method, repeat)
                    if key not in index:
                        raise ValueError(f"Incomplete benchmark: {key}")
    return records, index, manifest


def supplement_residuals(index, manifest, data_dir):
    """Measure early and short-run residuals under the archived PCG refresh rule."""
    torch.set_num_threads(manifest["threads"])
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    expected_hashes = {Path(path).name: value for path, value in manifest["input_sha256"].items()}

    for source in systems.PROBLEMS:
        if source.key not in manifest["systems"]:
            continue
        problem = replace(source, matrix_path=data_dir / source.matrix_path.name,
                          rhs_path=data_dir / source.rhs_path.name)
        for path in (problem.matrix_path, problem.rhs_path):
            if digest(path) != expected_hashes[path.name]:
                raise ValueError(f"Input differs from the archived benchmark: {path}")
        matrix, rhs = systems.load_system(problem)
        ells, lambdas = GRID[problem.key]
        for ridge in lambdas:
            cases = [(0, "CG")] + [(ell, method) for ell in ells for method in METHODS]
            for ell, method in cases:
                row = index[(problem.key, ridge, ell, method, 0)]
                if row.get("error"):
                    continue
                factors = None
                if method != "CG":
                    seed = row["seed"]
                    local, dense = sketches.generate_nested_omega_parents(
                        problem, ell, dtype=matrix.dtype, device=matrix.device, seed=seed)
                    factors, _ = build_setup(
                        matrix, problem, ell, ridge, method, local, dense,
                        manifest["inverse_iterations"], seed + 30011 + round(-math.log10(ridge) * 97))
                steps = row["true_residual_iterations"]
                values = row["true_relative_residuals"]
                checkpoints = dict(zip(steps, values))
                # The fast panels are short enough to show each PCG update.
                # Keep the archived sampling after the first refresh elsewhere.
                sample_through = row["iterations"] if row["iterations"] <= 30 else steps[1]
                # Each capped replay follows the original path up to k and then
                # measures the true residual of x_k as its normal final check.
                samples = checkpoints.copy()
                for k in range(1, sample_through + 1):
                    result, _ = solve(matrix, rhs, ridge, factors, max_iter=k)
                    if result.iterations != k or result.breakdown:
                        raise ValueError(f"Residual replay stopped unexpectedly: {problem.key}, {ell}, {ridge}, {method}, {k}")
                    residual = result.final_true_relative_residual
                    if k in checkpoints and not math.isclose(residual, checkpoints[k], rel_tol=1e-7):
                        raise ValueError(f"Residual replay disagrees with archive: {problem.key}, {ell}, {ridge}, {method}, {k}")
                    samples.setdefault(k, residual)
                sample_steps = sorted(samples)
                row["true_residual_iterations"] = sample_steps
                row["true_relative_residuals"] = [samples[k] for k in sample_steps]
        del matrix, rhs
        print(f"Verified supplemental true residuals for {problem.key}.", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "inputs" / "gram-inputs")
    parser.add_argument("--run", type=Path, default=ROOT / "output" / "cg_alg32_transport_ns")
    args = parser.parse_args()
    _, index, manifest = checked_records(args.run)
    if any(row.get("error") for row in index.values()):
        raise ValueError("A solver case failed. Inspect records.jsonl before evaluating residuals.")
    supplement_residuals(index, manifest, args.data_dir)
    destination = args.run / "paper_residuals.jsonl"
    with destination.open("w", encoding="utf-8") as stream:
        for key, row in index.items():
            if key[-1] == 0:
                stream.write(json.dumps(row) + "\n")
