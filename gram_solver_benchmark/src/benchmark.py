"""Numerical setup, solve and benchmarks for the paper's Gram systems."""
import csv
import hashlib
import json
import math
import statistics
import time
from typing import Any

import torch

import sketches
import solver
import systems


GRID = {
    "hyp7950": ((16, 24, 32), (1e-7, 1e-5)),
    "ns3030": ((128, 256, 384), (1e-4, 1e-2)),
}
METHODS = ("Global-Alg3.2", "Raw", "BR")
MAX_ITER = 1200
RTOL = 1e-8
REFRESH = 10
VERSION = "cg-alg32-absolute-lambda-v2"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_setup(matrix, problem, ell, ridge, method, local_omega, global_omega,
                inverse_iterations=12, seed=1):
    """Build the preconditioner using the paper's QR and Cholesky formulas.

Input Gaussian draws are prepared outside setup timing, as in the old data.
The timer includes QR/filtering, assembly, lift, factorization and scale estimate.
"""
    start = time.perf_counter()
    if method == "Global-Alg3.2":
        basis = torch.linalg.qr(global_omega, mode="reduced")[0]
        sample = matrix @ basis
        core = sketches.symmetric(basis.T @ sample)
    elif method in ("Raw", "BR"):
        omega = local_omega
        if method == "BR":
            blocks = systems.block_views(matrix, problem)
            omega = torch.stack([blocks[i] @ omega[i]
                                 for i in range(problem.block_count)])
        local_basis = torch.linalg.qr(omega, mode="reduced")[0]
        lifted = sketches.build_block_sample(
            matrix, problem, ell, local_basis, local_setup_seconds=0.0)
        basis, sample, core = lifted.basis, lifted.sample, lifted.core
    else:
        raise ValueError(method)
    factors = solver.build_algorithm32_nystrom(
        basis, sample, core, ridge, inverse_iterations=inverse_iterations,
        generator=torch.Generator(device=basis.device).manual_seed(seed),
    )
    return factors, time.perf_counter() - start


def solve(matrix, rhs, ridge, factors=None, max_iter=MAX_ITER):
    callback = None if factors is None else (
        lambda r: solver.apply_nystrom_inverse_fused(factors, r))
    start = time.perf_counter()
    result = solver.pcg(lambda x: matrix @ x, rhs, ridge,
                        preconditioner_fused=callback, rtol=RTOL, atol=0.0,
                        max_iter=max_iter, residual_refresh=REFRESH,
                        residual_gap_restart=0.1)
    return result, time.perf_counter() - start


def attach_full_residual_payload(
    record: dict[str, Any], result: solver.PCGResult, residual_refresh: int
) -> None:
    record.update(
        {
            "recursive_residual_iterations": list(
                range(len(result.recursive_residual_history))
            ),
            "recursive_relative_residuals": [
                float(value) for value in result.recursive_residual_history
            ],
            "true_residual_refresh": int(residual_refresh),
            "true_residual_history_complete": bool(
                result.true_residual_iterations
                == list(range(result.iterations + 1))
            ),
        }
    )


def run_case(matrix, rhs, problem, ell, ridge, method, seed, repeat,
             local_omega=None, global_omega=None, inverse_iterations=12):
    row = dict(system=problem.key, method=method, ell=ell,
               total_rank=problem.block_count * ell, **{"lambda": ridge},
               seed=seed, repeat=repeat, max_iter=MAX_ITER, rtol=RTOL,
               true_residual_refresh=REFRESH, error=None)
    try:
        factors, setup = (None, 0.0) if method == "CG" else build_setup(
            matrix, problem, ell, ridge, method, local_omega, global_omega,
            inverse_iterations, seed + 30011 + int(round(-math.log10(ridge) * 97)))
        result, elapsed = solve(matrix, rhs, ridge, factors)
        row.update(setup_seconds=setup, solve_seconds=elapsed,
                   total_seconds=setup + elapsed,
                   iterations=result.iterations, converged=result.converged,
                   matvec_count=result.matvec_count, breakdown=result.breakdown,
                   final_true_relative_residual=result.final_true_relative_residual,
                   factorization="identity" if factors is None else "thin QR and Cholesky",
                   timing_kind="measured CPU wall time")
        attach_full_residual_payload(row, result, REFRESH)
        row.update(true_residual_iterations=list(result.true_residual_iterations),
                   true_relative_residuals=list(result.true_residual_history))
        if factors is not None:
            row.update(stabilization_shift=factors.stabilization_shift,
                       beta=factors.preconditioner_scale,
                       beta_inverse_iterations=factors.scale_inverse_iterations,
                       beta_rayleigh_residual=factors.scale_rayleigh_residual)
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", converged=False)
    return row


def summarize(records):
    groups = {}
    for row in records:
        key = (row["system"], row["lambda"], row["ell"], row["method"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, rows in groups.items():
        item = dict(zip(("system", "lambda", "ell", "method"), key))
        good = [r for r in rows if not r.get("error")]
        item.update(repeats=len(rows), valid_repeats=len(good),
                    converged_repeats=sum(r.get("converged", False) for r in rows))
        if good:
            for field in ("setup_seconds", "solve_seconds", "total_seconds", "iterations",
                          "matvec_count", "final_true_relative_residual"):
                values = [r[field] for r in good]
                for suffix, function in (("median", statistics.median), ("min", min), ("max", max)):
                    item[field + "_" + suffix] = function(values)
        summaries.append(item)
    return summaries


def write_summary(output, records):
    summary = summarize(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)
