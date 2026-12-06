"""Evaluate an interior Burgers field on the paper's 512 by 512 grid."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from evaluate_fields import evaluate_prediction, inverse_fourier_reference
from make_initial_checkpoint import file_sha256, write_json
from provenance import validate_completed_source_run


def validate_evolution_snapshot(args):
    run_dir = args.source_run_manifest.resolve().parent
    final_checkpoint = run_dir / "checkpoints/final_state_dict.pt"
    source, evidence = validate_completed_source_run(
        args.source_run_manifest, method=args.method, seed=args.seed,
        checkpoint_sha256=file_sha256(final_checkpoint),
    )
    step = args.source_step
    expected = run_dir / "checkpoints" / f"step_{step:06d}_state_dict.pt"
    if not 0 < step < source["num_steps"] or args.checkpoint.resolve() != expected:
        raise ValueError("--source-step must identify a saved interior step of the source run")
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
        matching = [row for row in csv.DictReader(stream) if int(row["step"]) == step]
    if len(matching) != 1 or not math.isclose(
        float(matching[0]["time"]), args.time, rel_tol=0, abs_tol=1e-12,
    ):
        raise ValueError("source history does not contain the requested step and time")
    return source, {**evidence, "snapshot_step": step,
                    "snapshot_sha256": file_sha256(args.checkpoint)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference", "output-dir", "source-run-manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--lambda-evo", type=float, required=True)
    parser.add_argument("--grid-size", type=int, choices=[512], default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    source, evidence = validate_evolution_snapshot(args)
    if not math.isclose(args.lambda_evo, source["lambda_evo"], rel_tol=1e-14):
        raise ValueError("Regularization differs from the source trajectory")
    ref = inverse_fourier_reference(np.load(args.reference, allow_pickle=False), args.grid_size)
    if np.linalg.norm(ref.imag) >= 1e-12 * np.linalg.norm(ref.real):
        raise ValueError("Expected a real Fourier reference field")
    prediction, _ = evaluate_prediction(args.checkpoint, args.grid_size, args.device)
    error = prediction - ref.real
    relative_l2 = float(np.linalg.norm(error) / np.linalg.norm(ref.real))
    if not np.isfinite(relative_l2):
        raise ValueError("Nonfinite relative field error")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        raise FileExistsError(f"Field evaluation already complete in {out}")
    grid = np.arange(args.grid_size) * (2 * np.pi / args.grid_size)
    np.savez_compressed(out / "fields.npz", grid_x=grid, grid_y=grid, prediction=prediction,
                        reference=ref, error=error, abs_error=np.abs(error), relative_l2=relative_l2)
    metrics = dict(method=args.method, seed=args.seed, time=args.time, relative_l2=relative_l2,
                   source_step=args.source_step, source_run_id=source["run_id"],
                   source_run_evidence=evidence, reference_sha256=file_sha256(args.reference))
    write_json(out / "field_metrics.json", metrics)
    write_json(out / "complete.json", {"status": "complete", "relative_l2": relative_l2})


if __name__ == "__main__":
    main()
