#!/usr/bin/env python3
"""Evaluate a Burgers TNN and a complex Fourier reference on a 512^2 grid."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from make_initial_checkpoint import (
    MODEL_SPEC,
    atomic_torch_save,
    build_model,
    extract_model_state_dict,
    file_sha256,
    resolve_device,
    write_json,
)
from provenance import (
    runtime_provenance,
    validate_completed_source_run,
    validate_completed_source_run_semantic,
)


METHOD_IDS = (
    "adam_lbfgs",
    "engd_naive",
    "engd_l2_only",
    "engd_defect_only",
    "engd_l2_defect",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def inverse_fourier_reference(coefficients: np.ndarray, grid_size: int = 512) -> np.ndarray:
    """Reproduce try_0.005.ipynb's shifted zero-pad and norm='forward' IFFT."""
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    if coefficients.ndim != 2 or coefficients.shape[0] != coefficients.shape[1]:
        raise ValueError(f"reference coefficients must be a square matrix, got {coefficients.shape}")
    if coefficients.shape[0] % 2 != 1:
        raise ValueError("reference coefficient matrix must have odd side length")
    if grid_size < coefficients.shape[0]:
        raise ValueError("grid_size cannot be smaller than the reference spectral width")
    shifted = np.fft.ifftshift(coefficients)
    max_k = shifted.shape[0] // 2
    padded = np.zeros((grid_size, grid_size), dtype=np.complex128)
    padded[: max_k + 1, : max_k + 1] = shifted[: max_k + 1, : max_k + 1]
    padded[: max_k + 1, -max_k:] = shifted[: max_k + 1, -max_k:]
    padded[-max_k:, : max_k + 1] = shifted[-max_k:, : max_k + 1]
    padded[-max_k:, -max_k:] = shifted[-max_k:, -max_k:]
    return np.fft.ifft2(padded, norm="forward").astype(np.complex128, copy=False)


def evaluate_prediction(
    checkpoint: Path, grid_size: int, device: str | torch.device
) -> tuple[np.ndarray, dict[str, Any]]:
    resolved = torch.device(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(resolved)
    model.load_state_dict(extract_model_state_dict(payload), strict=True)
    model.eval()
    grid = torch.arange(grid_size, dtype=torch.float64, device=resolved) * (2.0 * torch.pi / grid_size)
    with torch.no_grad():
        phi = model(torch.zeros((), dtype=torch.float64, device=resolved), grid)
        prediction = torch.einsum("p,px,py->xy", model.scaling_par(), phi[0], phi[1])
    if prediction.dtype != torch.float64:
        raise TypeError(f"model field must be torch.float64, got {prediction.dtype}")
    metadata: dict[str, Any] = {
        "checkpoint_wrapped": isinstance(payload, dict) and "model_state_dict" in payload,
        "source_seed": payload.get("seed") if isinstance(payload, dict) else None,
        "model_spec": dict(MODEL_SPEC),
        "torch_dtype": str(prediction.dtype),
    }
    return prediction.detach().cpu().numpy().astype(np.float64, copy=False), metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--initial-checkpoint", dest="checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-id")
    parser.add_argument("--method", choices=METHOD_IDS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--lambda-evo", type=float)
    parser.add_argument("--source-run-manifest", type=Path, required=True)
    parser.add_argument(
        "--skip-hash-validation",
        action="store_true",
        help=(
            "validate semantic source identity/completeness and omit all SHA "
            "computation, comparison, and output fields"
        ),
    )
    return parser


def field_hash_metadata(
    checkpoint: Path,
    reference: Path,
    fields_path: Path,
    *,
    skip_hash_validation: bool,
) -> dict[str, str]:
    if skip_hash_validation:
        return {}
    return {
        "checkpoint_sha256": file_sha256(checkpoint),
        "reference_coefficients_sha256": file_sha256(reference),
        "field_npz_sha256": file_sha256(fields_path),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.grid_size <= 0:
        raise ValueError("grid_size must be positive")
    if args.grid_size != 512:
        raise ValueError("the experiment contract requires a 512x512 evaluation grid")
    if args.time < 0.0 or not math.isfinite(args.time):
        raise ValueError("time must be finite and non-negative")
    if args.time > 0.0 and args.lambda_evo is None:
        raise ValueError("a positive evaluation time requires --lambda-evo")
    if args.lambda_evo is not None and (
        args.lambda_evo <= 0.0 or not math.isfinite(args.lambda_evo)
    ):
        raise ValueError("lambda_evo must be finite and positive")
    device = resolve_device(args.device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "complete.json"
    if complete_path.exists():
        raise FileExistsError(f"completed evaluation already exists: {complete_path}")

    raw_reference = np.load(args.reference, allow_pickle=False).astype(np.complex128, copy=False)
    if raw_reference.dtype != np.complex128:
        raise TypeError("reference coefficients were not converted to complex128")
    reference_complex = inverse_fourier_reference(raw_reference, args.grid_size)
    prediction, model_metadata = evaluate_prediction(args.checkpoint, args.grid_size, device)
    # Keep the reference field in complex128 exactly as contracted.  The model
    # prediction remains float64 and is promoted only for the error norm.
    reference = reference_complex
    error = prediction.astype(np.complex128, copy=False) - reference
    abs_error = np.abs(error)
    denominator = np.linalg.norm(reference.ravel())
    if denominator == 0.0 or not math.isfinite(float(denominator)):
        raise FloatingPointError("reference field has a zero or non-finite L2 norm")
    relative_l2 = float(np.linalg.norm(error.ravel()) / denominator)
    imaginary_relative = float(
        np.linalg.norm(reference_complex.imag.ravel())
        / max(float(np.linalg.norm(reference_complex.ravel())), np.finfo(np.float64).tiny)
    )
    grid = np.arange(args.grid_size, dtype=np.float64) * (2.0 * np.pi / args.grid_size)
    fields_path = output_dir / "fields.npz"
    np.savez_compressed(
        fields_path,
        grid_x=grid,
        grid_y=grid.copy(),
        prediction=prediction,
        reference=reference,
        error=error,
        abs_error=abs_error,
        relative_l2=np.asarray(relative_l2, dtype=np.float64),
    )
    run_id = args.run_id or f"field_{args.checkpoint.stem}_{args.reference.stem}"
    finished_at = utc_now()
    metrics = {
        "format_version": 1,
        "artifact_kind": "field_evaluation",
        "status": "complete",
        "run_id": run_id,
        "method": args.method,
        "seed": args.seed,
        "time": args.time,
        "lambda_evo": args.lambda_evo,
        "grid_size": args.grid_size,
        "relative_l2": relative_l2,
        "reference_imaginary_relative_l2": imaginary_relative,
        "reference_coefficients_dtype": str(raw_reference.dtype),
        "prediction_dtype": str(prediction.dtype),
        "checkpoint": str(args.checkpoint.resolve()),
        "reference_coefficients": str(args.reference.resolve()),
        "field_npz": "fields.npz",
        "finished_at": finished_at,
        "provenance": runtime_provenance(
            entrypoint=Path(__file__),
            argv=[str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
            include_hashes=not args.skip_hash_validation,
        ),
        "hash_validation": not args.skip_hash_validation,
        **model_metadata,
    }
    metrics.update(
        field_hash_metadata(
            args.checkpoint,
            args.reference,
            fields_path,
            skip_hash_validation=args.skip_hash_validation,
        )
    )
    if args.source_run_manifest is not None:
        if args.skip_hash_validation:
            source, source_evidence = validate_completed_source_run_semantic(
                args.source_run_manifest,
                method=args.method,
                seed=args.seed,
                checkpoint_path=args.checkpoint,
            )
        else:
            source, source_evidence = validate_completed_source_run(
                args.source_run_manifest,
                method=args.method,
                seed=args.seed,
                checkpoint_sha256=metrics["checkpoint_sha256"],
            )
        if args.time > 0.0 and not math.isclose(
            float(source.get("lambda_evo")), float(args.lambda_evo), rel_tol=1e-14
        ):
            raise ValueError("field source manifest lambda_evo mismatch")
        metrics["source_run_manifest"] = str(args.source_run_manifest.resolve())
        metrics["source_run_id"] = source.get("run_id")
        metrics["source_run_evidence"] = source_evidence
    write_json(output_dir / "field_metrics.json", metrics)
    write_json(output_dir / "run_manifest.json", metrics)
    completion = {
        "status": "complete",
        "run_id": run_id,
        "field_npz": "fields.npz",
        "relative_l2": relative_l2,
        "checkpoint": str(args.checkpoint.resolve()),
        "reference": str(args.reference.resolve()),
        "finished_at": finished_at,
        "hash_validation": not args.skip_hash_validation,
    }
    if not args.skip_hash_validation:
        completion["field_npz_sha256"] = metrics["field_npz_sha256"]
    write_json(complete_path, completion)
    print(json.dumps({"status": "complete", "run_id": run_id, "relative_l2": relative_l2}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
