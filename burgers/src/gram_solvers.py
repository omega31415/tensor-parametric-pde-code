"""Shared Gram-system backends for Burgers training and evolution.

The BR-PCG numerical core is preserved verbatim in ``src/br_pcg.py``.
This module supplies only the Burgers matrix-free Gram action, the block
callbacks required by the released BR construction, and a common diagnostic
contract for BR-PCG and explicit ``torch.linalg.solve``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Any, Literal, Sequence

import opt_einsum as oe
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BR_RELEASE_SOLVER = PROJECT_ROOT / "src" / "br_pcg.py"
BR_RELEASE_SOLVER_SHA256 = (
    "882aec125eea808ca4f46c93126a18ef8a8d8e5b7dc253f64bef3f248bbbb3b1"
)
LinearSolverName = Literal["br_pcg", "direct"]
BRPreconditionerName = Literal["stable_nystrom", "sample_core_ridge"]


def apply_br_preconditioner_fused(
    release: Any,
    factors: Any,
    variant: BRPreconditionerName,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply either released BR preconditioner through PCG's fused contract."""

    if variant == "sample_core_ridge":
        return release.apply_sample_core_with_inner(factors, value)
    if variant == "stable_nystrom":
        return release.apply_nystrom_inverse_fused(factors, value)
    raise ValueError(f"unknown BR preconditioner: {variant}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_BR_RELEASE: ModuleType | None = None


def _json_safe_diagnostic_scalar(value: Any) -> float | str | None:
    """Preserve a diagnostic scalar without emitting nonstandard JSON numbers."""

    if value is None:
        return None
    candidate = float(value)
    if math.isnan(candidate):
        return "nan"
    if candidate == float("inf"):
        return "+inf"
    if candidate == float("-inf"):
        return "-inf"
    return candidate


def _stage_start(reference: torch.Tensor) -> float:
    if (
        os.environ.get("BURGERS_PROFILE_STAGES", "0") == "1"
        and reference.device.type == "cuda"
    ):
        torch.cuda.synchronize(reference.device)
    return time.perf_counter()


def _stage_elapsed(reference: torch.Tensor, started: float) -> float:
    if (
        os.environ.get("BURGERS_PROFILE_STAGES", "0") == "1"
        and reference.device.type == "cuda"
    ):
        torch.cuda.synchronize(reference.device)
    return time.perf_counter() - started


def _direct_shift_and_solve(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    lambda_reg: float,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Shift and solve once with synchronized wall-clock stage timings."""

    if matrix.device.type == "cuda":
        torch.cuda.synchronize(matrix.device)
    shift_started = time.perf_counter()
    shifted_matrix = matrix.clone()
    shifted_matrix.diagonal().add_(float(lambda_reg))
    if matrix.device.type == "cuda":
        torch.cuda.synchronize(matrix.device)
    shift_seconds = time.perf_counter() - shift_started
    solve_started = time.perf_counter()
    solution = torch.linalg.solve(shifted_matrix, rhs)
    if matrix.device.type == "cuda":
        torch.cuda.synchronize(matrix.device)
    solve_seconds = time.perf_counter() - solve_started
    return shifted_matrix, solution, shift_seconds, solve_seconds


def _normalize_columns_without_overflow(value: torch.Tensor) -> torch.Tensor:
    """Normalize columns without first forming a potentially overflowing norm."""

    scales = torch.amax(torch.abs(value), dim=0, keepdim=True)
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0.0).any()):
        raise FloatingPointError("inverse iteration produced an invalid column scale")
    scaled = value / scales
    norms = torch.linalg.vector_norm(scaled, dim=0, keepdim=True)
    if not bool(torch.isfinite(norms).all()) or bool((norms <= 0.0).any()):
        raise FloatingPointError("inverse iteration produced an invalid scaled norm")
    return scaled / norms


def _scaled_triangular_direction_solve(
    factor: torch.Tensor,
    rhs: torch.Tensor,
    *,
    upper: bool,
) -> torch.Tensor:
    """Solve for a direction with exact power-of-two RHS backoff on overflow."""

    for exponent in (0, -128, -256, -512, -768, -1024):
        scaled_rhs = rhs * math.ldexp(1.0, exponent)
        solved = torch.linalg.solve_triangular(factor, scaled_rhs, upper=upper)
        if bool(torch.isfinite(solved).all()):
            try:
                return _normalize_columns_without_overflow(solved)
            except FloatingPointError:
                pass
    raise FloatingPointError(
        "inverse iteration triangular solve remained invalid after power-of-two scaling"
    )


def _paper_nystrom_shift(sample: torch.Tensor) -> float:
    """Return Algorithm 2.1's ``eps(||GQ||_F)`` stabilization shift."""

    norm = torch.linalg.vector_norm(sample).detach().abs().reshape(())
    infinity = torch.full_like(norm, float("inf"))
    spacing = torch.nextafter(norm, infinity) - norm
    candidate = float(spacing.item())
    if not math.isfinite(candidate) or candidate <= 0.0:
        candidate = torch.finfo(sample.dtype).eps * max(float(norm.item()), 1.0)
    if not math.isfinite(candidate) or candidate <= 0.0:
        raise FloatingPointError("automatic Nystrom stabilization shift is invalid")
    return candidate


def _scaled_smallest_ritz_rayleigh_from_cholesky(
    matrix: torch.Tensor,
    factor: torch.Tensor,
    *,
    inverse_iterations: int,
    generator: torch.Generator | None = None,
) -> tuple[float, float, int]:
    """Automatic beta estimate with normalization between triangular solves.

    Splitting ``A^{-1}v = L^{-T}(L^{-1}v)`` and normalizing after each
    triangular solve changes only an irrelevant scalar in exact arithmetic.
    It prevents the intermediate vector from overflowing for the very small
    Burgers ridges while retaining the release algorithm's inverse-iteration
    Rayleigh estimate.
    """

    if inverse_iterations < 0:
        raise ValueError("inverse_iterations must be nonnegative")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Rayleigh matrix must be square")
    rank = int(matrix.shape[0])
    if rank == 0:
        raise ValueError("Rayleigh matrix must be nonempty")
    if rank == 1:
        value = float(matrix[0, 0].item())
        return value, 0.0, 0
    if generator is None:
        indices = torch.arange(
            1, rank + 1, dtype=matrix.dtype, device=matrix.device
        )
        vectors = torch.stack((torch.ones_like(indices), torch.sin(indices)), dim=1)
    else:
        vectors = torch.randn(
            rank,
            2,
            dtype=matrix.dtype,
            device=matrix.device,
            generator=generator,
        )
    vectors = _normalize_columns_without_overflow(vectors)
    iteration_profile: list[dict[str, float | int]] = []
    for iteration in range(inverse_iterations):
        started = _stage_start(matrix)
        lower_solved = _scaled_triangular_direction_solve(
            factor, vectors, upper=False
        )
        lower_seconds = _stage_elapsed(matrix, started)
        started = _stage_start(matrix)
        vectors = _scaled_triangular_direction_solve(
            factor.T, lower_solved, upper=True
        )
        upper_seconds = _stage_elapsed(matrix, started)
        iteration_profile.append(
            {
                "iteration": iteration + 1,
                "lower_triangular_seconds": lower_seconds,
                "upper_triangular_seconds": upper_seconds,
            }
        )
    started = _stage_start(matrix)
    products = matrix @ vectors
    quotients = torch.sum(vectors * products, dim=0)
    selected = int(torch.argmin(quotients).item())
    estimate = quotients[selected]
    residual = torch.linalg.vector_norm(
        products[:, selected] - estimate * vectors[:, selected]
    )
    if not bool(torch.isfinite(estimate)) or float(estimate.item()) <= 0.0:
        raise FloatingPointError("smallest Ritz estimate is non-positive or non-finite")
    if not bool(torch.isfinite(residual)):
        raise FloatingPointError("smallest Ritz residual is non-finite")
    _scaled_smallest_ritz_rayleigh_from_cholesky.last_profile = {
        "iterations": iteration_profile,
        "rayleigh_and_residual_seconds": _stage_elapsed(matrix, started),
    }
    return float(estimate.item()), float(residual.item()), inverse_iterations


_scaled_smallest_ritz_rayleigh_from_cholesky.last_profile = {}


def _cholesky_qr_reusing_gram(
    release: ModuleType,
    value: torch.Tensor,
    *,
    max_passes: int,
    max_cholesky_attempts: int,
    shift_growth: float,
) -> tuple[torch.Tensor, int, float]:
    """CholeskyQR with per-pass timings and reuse of the previous post-pass Gram."""

    if max_passes < 2:
        raise ValueError("CholeskyQR requires at least two passes")
    q = value
    tolerance = 100.0 * torch.finfo(value.dtype).eps * max(value.shape)
    error = float("inf")
    gram: torch.Tensor | None = None
    pass_profile: list[dict[str, Any]] = []
    for pass_index in range(1, max_passes + 1):
        row: dict[str, Any] = {"pass": pass_index, "input_gram_reused": gram is not None}
        if gram is None:
            started = _stage_start(value)
            gram = q.T @ q
            gram = 0.5 * (gram + gram.T)
            row["input_gram_seconds"] = _stage_elapsed(value, started)
        else:
            row["input_gram_seconds"] = 0.0
        started = _stage_start(value)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        used_diagonal_retry = int(info.max().item()) != 0
        if used_diagonal_retry:
            factor, _, _ = release._cholesky_with_diagonal_retry(
                gram,
                release._floating_spacing(torch.linalg.vector_norm(gram)),
                max_cholesky_attempts,
                shift_growth,
            )
        row["cholesky_seconds"] = _stage_elapsed(value, started)
        row["used_diagonal_retry"] = used_diagonal_retry
        started = _stage_start(value)
        q = torch.linalg.solve_triangular(factor, q.T, upper=False).T
        row["triangular_solve_seconds"] = _stage_elapsed(value, started)
        started = _stage_start(value)
        next_gram = q.T @ q
        next_gram = 0.5 * (next_gram + next_gram.T)
        diagonal = next_gram.diagonal()
        saved_diagonal = diagonal.clone()
        diagonal.sub_(1.0)
        try:
            error = float(torch.max(torch.abs(next_gram)).item())
        finally:
            diagonal.copy_(saved_diagonal)
        row["post_gram_and_check_seconds"] = _stage_elapsed(value, started)
        row["orthogonality_max_abs"] = error
        pass_profile.append(row)
        if pass_index >= 2 and error <= tolerance:
            _cholesky_qr_reusing_gram.last_profile = pass_profile
            return q, pass_index, error
        gram = next_gram
    _cholesky_qr_reusing_gram.last_profile = pass_profile
    if not math.isfinite(error) or error > max(1.0e-7, 10.0 * tolerance):
        raise RuntimeError(
            f"CholeskyQR failed to produce an orthonormal basis; error={error:.3e}"
        )
    return q, max_passes, error


_cholesky_qr_reusing_gram.last_profile = []


def _build_block_nystrom_sample_preallocated(
    release: ModuleType,
    block_column_matmat: Any,
    basis: torch.Tensor,
    block_sizes: Sequence[int],
    block_ranks: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Released block lift with slice writes instead of list-plus-cat temporaries."""

    sizes = tuple(int(size) for size in block_sizes)
    ranks = tuple(int(rank) for rank in block_ranks)
    if not sizes or len(sizes) != len(ranks):
        raise ValueError("block_sizes and block_ranks must have the same nonzero length")
    if any(size <= 0 for size in sizes) or any(rank < 0 for rank in ranks):
        raise ValueError("block sizes must be positive and effective ranks nonnegative")
    order = sum(sizes)
    total_rank = sum(ranks)
    if total_rank == 0 or basis.shape != (order, total_rank):
        raise ValueError("basis and block partition are incompatible")
    row_offsets = [0]
    column_offsets = [0]
    for size, rank in zip(sizes, ranks):
        row_offsets.append(row_offsets[-1] + size)
        column_offsets.append(column_offsets[-1] + rank)
    total_started = _stage_start(basis)
    sample = basis.new_empty((order, total_rank))
    block_matmat_seconds = 0.0
    structured_work = 0
    parallel_lift = (
        os.environ.get("BURGERS_BR_PARALLEL_LIFT", "0") == "1"
        and basis.device.type == "cuda"
        and len(sizes) > 1
    )
    if parallel_lift:
        current_stream = torch.cuda.current_stream(basis.device)
        streams = [torch.cuda.Stream(device=basis.device) for _ in sizes]
        lift_start = torch.cuda.Event(enable_timing=True)
        lift_end = torch.cuda.Event(enable_timing=True)
        lift_start.record(current_stream)
        for stream in streams:
            stream.wait_stream(current_stream)
        for index, (size, rank, stream) in enumerate(zip(sizes, ranks, streams)):
            row_begin, row_end = row_offsets[index], row_offsets[index + 1]
            column_begin, column_end = column_offsets[index], column_offsets[index + 1]
            local_basis = basis[row_begin:row_end, column_begin:column_end]
            with torch.cuda.stream(stream):
                sample[:, column_begin:column_end].copy_(
                    block_column_matmat(index, local_basis)
                )
            structured_work += order * size * rank
        for stream in streams:
            current_stream.wait_stream(stream)
        lift_end.record(current_stream)
        lift_end.synchronize()
        block_matmat_seconds = float(lift_start.elapsed_time(lift_end)) / 1000.0
    else:
        for index, (size, rank) in enumerate(zip(sizes, ranks)):
            row_begin, row_end = row_offsets[index], row_offsets[index + 1]
            column_begin, column_end = column_offsets[index], column_offsets[index + 1]
            local_basis = basis[row_begin:row_end, column_begin:column_end]
            started = _stage_start(basis)
            sample[:, column_begin:column_end] = block_column_matmat(index, local_basis)
            block_matmat_seconds += _stage_elapsed(basis, started)
            structured_work += order * size * rank
    started = _stage_start(basis)
    core = basis.new_empty((total_rank, total_rank))
    core_work = 0
    if parallel_lift:
        current_stream = torch.cuda.current_stream(basis.device)
        streams = [torch.cuda.Stream(device=basis.device) for _ in sizes]
        core_start = torch.cuda.Event(enable_timing=True)
        core_end = torch.cuda.Event(enable_timing=True)
        core_start.record(current_stream)
        for stream in streams:
            stream.wait_stream(current_stream)
        for index, (size, rank, stream) in enumerate(zip(sizes, ranks, streams)):
            row_begin, row_end = row_offsets[index], row_offsets[index + 1]
            column_begin, column_end = column_offsets[index], column_offsets[index + 1]
            local_basis = basis[row_begin:row_end, column_begin:column_end]
            with torch.cuda.stream(stream):
                core[column_begin:column_end, :].copy_(
                    local_basis.T @ sample[row_begin:row_end, :]
                )
            core_work += size * rank * total_rank
        for stream in streams:
            current_stream.wait_stream(stream)
        core = 0.5 * (core + core.T)
        core_end.record(current_stream)
        core_end.synchronize()
        core_seconds = float(core_start.elapsed_time(core_end)) / 1000.0
    else:
        for index, (size, rank) in enumerate(zip(sizes, ranks)):
            row_begin, row_end = row_offsets[index], row_offsets[index + 1]
            column_begin, column_end = column_offsets[index], column_offsets[index + 1]
            local_basis = basis[row_begin:row_end, column_begin:column_end]
            core[column_begin:column_end, :] = (
                local_basis.T @ sample[row_begin:row_end, :]
            )
            core_work += size * rank * total_rank
        core = 0.5 * (core + core.T)
        core_seconds = _stage_elapsed(basis, started)
    diagnostics = release.BlockSampleDiagnostics(
        block_matmat_count=sum(rank > 0 for rank in ranks),
        sampled_columns=total_rank,
        structured_multiply_work=structured_work,
        dense_multiply_work=order * order * total_rank,
        core_multiply_work=core_work,
        block_matmat_seconds=block_matmat_seconds,
        core_seconds=core_seconds,
        elapsed_seconds=_stage_elapsed(basis, total_started),
    )
    return sample, core, diagnostics


def _build_beta_corrected_stable_nystrom(
    release: ModuleType,
    matmat: Any,
    test_matrix: torch.Tensor,
    lambda_reg: float,
    *,
    sample_matrix: torch.Tensor | None = None,
    core_matrix: torch.Tensor | None = None,
    test_gram_matrix: torch.Tensor | None = None,
    test_matrix_is_orthonormal: bool = False,
    test_gram_is_exact_identity: bool = False,
    initial_shift: float | None = None,
    max_cholesky_attempts: int = 12,
    shift_growth: float = 10.0,
    max_cholesky_qr_passes: int = 3,
    ritz_inverse_iterations: int = 10,
    ritz_bisection_steps: int = 0,
    exact_capture: bool = False,
    ritz_generator: torch.Generator | None = None,
) -> Any:
    """Build a Cholesky-only Nystrom preconditioner with a corrected tail scale.

    The numerical shift is retained only in the small denominator so that its
    Cholesky factor remains positive definite.  Inverse iteration therefore
    estimates ``beta_shifted = lambda_min(S_nu + lambda I)``.  The scale used
    by PCG removes the sampling shift and is floored by the actual diagonal
    regularization: ``beta = max(beta_shifted - nu, lambda + jitter)``.
    """

    if sample_matrix is None or core_matrix is None or not test_matrix_is_orthonormal:
        return release._build_stable_nystrom_shift_removing(
            matmat,
            test_matrix,
            lambda_reg,
            sample_matrix=sample_matrix,
            core_matrix=core_matrix,
            test_gram_matrix=test_gram_matrix,
            test_matrix_is_orthonormal=test_matrix_is_orthonormal,
            initial_shift=initial_shift,
            max_cholesky_attempts=max_cholesky_attempts,
            shift_growth=shift_growth,
            max_cholesky_qr_passes=max_cholesky_qr_passes,
            ritz_inverse_iterations=ritz_inverse_iterations,
            ritz_bisection_steps=ritz_bisection_steps,
            exact_capture=exact_capture,
            ritz_generator=ritz_generator,
        )
    if lambda_reg <= 0.0:
        raise ValueError("lambda_reg must be strictly positive")
    if exact_capture or ritz_bisection_steps != 0:
        raise ValueError("shift-retained path does not use exact capture or bisection")
    x = test_matrix
    y = sample_matrix
    start = _stage_start(x)
    stage_seconds: dict[str, float] = {}
    rank = int(x.shape[1])
    stage_started = _stage_start(x)
    if test_gram_is_exact_identity:
        # The caller has already established orthonormality from the block QR
        # construction.  A materialized L-by-L identity contains no additional
        # numerical information and is prohibitively large at the production
        # rank (L=6000).  Retain validation for callers that do provide a
        # tensor, but allow the trusted certificate to be tensor-free.
        if test_gram_matrix is not None and (
            test_gram_matrix.shape != (rank, rank)
            or test_gram_matrix.dtype != x.dtype
            or test_gram_matrix.device != x.device
            or not bool(torch.isfinite(test_gram_matrix).all().item())
        ):
            raise ValueError("test-space Gram certificate is incompatible")
    elif test_gram_matrix is None:
        identity = torch.eye(rank, dtype=x.dtype, device=x.device)
        observed_gram = x.T @ x
        tolerance = 100.0 * torch.finfo(x.dtype).eps * max(x.shape)
        if not torch.allclose(observed_gram, identity, rtol=tolerance, atol=tolerance):
            raise ValueError("shift-retained path requires an orthonormal test matrix")
    else:
        identity = torch.eye(rank, dtype=x.dtype, device=x.device)
        tolerance = 100.0 * torch.finfo(x.dtype).eps * max(x.shape)
        if not torch.allclose(
            test_gram_matrix, identity, rtol=tolerance, atol=tolerance
        ):
            raise ValueError("shift-retained path requires an orthonormal test matrix")
    stage_seconds["test_space_validation"] = _stage_elapsed(x, stage_started)
    stage_started = _stage_start(x)
    unshifted_core = core_matrix.clone()
    unshifted_core.add_(core_matrix.T).mul_(0.5)
    shift = _paper_nystrom_shift(y) if initial_shift is None else float(initial_shift)
    cholesky = None
    attempts = 0
    for attempts in range(1, max_cholesky_attempts + 1):
        shifted_core = unshifted_core.clone()
        shifted_core.diagonal().add_(shift)
        candidate, info = torch.linalg.cholesky_ex(shifted_core, check_errors=False)
        if int(info.max().item()) == 0:
            cholesky = candidate
            break
        shift *= shift_growth
    if cholesky is None:
        raise RuntimeError(
            "Cholesky of X.T (G + nu I) X failed after automatic shift retries"
        )
    shifted_sample = torch.add(y, x, alpha=shift)
    del candidate, shifted_core, unshifted_core
    stage_seconds["shifted_core_cholesky"] = _stage_elapsed(x, stage_started)
    stage_started = _stage_start(x)
    sample_factor = torch.linalg.solve_triangular(
        cholesky, shifted_sample.T, upper=False
    ).T
    del cholesky, shifted_sample
    stage_seconds["sample_triangular_solve"] = _stage_elapsed(x, stage_started)
    stage_started = _stage_start(x)
    range_basis, qr_passes, orthogonality_error = release._cholesky_qr(
        sample_factor,
        max_passes=max_cholesky_qr_passes,
        max_cholesky_attempts=max_cholesky_attempts,
        shift_growth=shift_growth,
    )
    stage_seconds["cholesky_qr"] = _stage_elapsed(x, stage_started)
    stage_started = _stage_start(x)
    coordinate_factor = range_basis.T @ sample_factor
    shifted_coordinate = coordinate_factor @ coordinate_factor.T
    shifted_coordinate = 0.5 * (shifted_coordinate + shifted_coordinate.T)
    del coordinate_factor
    stage_seconds["coordinate_assembly"] = _stage_elapsed(x, stage_started)
    stage_started = _stage_start(x)
    denominator = shifted_coordinate.clone()
    denominator.diagonal().add_(float(lambda_reg))
    inverse_cholesky, info = torch.linalg.cholesky_ex(denominator, check_errors=False)
    if int(info.max().item()) == 0:
        jitter = 0.0
        inverse_regularization = float(lambda_reg)
        inverse_attempts = 1
    else:
        inverse_cholesky, jitter, retry_attempts = release._cholesky_with_diagonal_retry(
            denominator,
            release._floating_spacing(torch.linalg.vector_norm(denominator)),
            max_cholesky_attempts,
            shift_growth,
        )
        inverse_regularization = float(lambda_reg) + jitter
        inverse_attempts = 1 + retry_attempts
        denominator.diagonal().add_(float(jitter))
    stage_seconds["denominator_cholesky"] = _stage_elapsed(x, stage_started)
    stage_started = _stage_start(x)
    shifted_scale, rayleigh_residual, inverse_iterations = (
        _scaled_smallest_ritz_rayleigh_from_cholesky(
            denominator,
            inverse_cholesky,
            inverse_iterations=ritz_inverse_iterations,
            generator=ritz_generator,
        )
    )
    stage_seconds["beta_inverse_iteration"] = _stage_elapsed(x, stage_started)
    preconditioner_scale = max(
        float(shifted_scale) - float(shift),
        float(inverse_regularization),
    )
    total_seconds = _stage_elapsed(x, start)
    factors = release.NystromFactors(
        sample_factor=sample_factor,
        range_basis=range_basis,
        shifted_coordinate_matrix=shifted_coordinate,
        corrected_coordinate_matrix=shifted_coordinate,
        core_cholesky=inverse_cholesky,
        lambda_reg=float(lambda_reg),
        inverse_regularization=float(inverse_regularization),
        preconditioner_jitter=float(jitter),
        stabilization_shift=float(shift),
        shifted_ritz_lower=0.0,
        shifted_ritz_upper=0.0,
        corrected_ritz_lower=0.0,
        corrected_ritz_upper=0.0,
        certified_tail_scale=0.0,
        scale_estimate=float(preconditioner_scale),
        scale_rayleigh_residual=float(rayleigh_residual),
        scale_inverse_iterations=int(inverse_iterations),
        preconditioner_scale=float(preconditioner_scale),
        exact_capture=False,
        sketch_rank=rank,
        cholesky_attempts=attempts,
        core_cholesky_attempts=inverse_attempts,
        cholesky_qr_passes=qr_passes,
        orthogonality_error=orthogonality_error,
        ritz_bisection_steps=0,
        matmat_count=0,
        setup_seconds=total_seconds,
    )
    factors.shift_retained_in_small_denominator = True
    factors.shifted_scale_estimate = float(shifted_scale)
    factors.beta_shift_correction = float(shift)
    factors.beta_floor = float(inverse_regularization)
    factors.beta_correction = "max(beta_shifted - nu, lambda_plus_jitter)"
    factors.preconditioner_coordinate = "S_nu + (lambda + jitter) I"
    factors.target_operator = "G + lambda I"
    factors.factor_stage_seconds = stage_seconds
    factors.cholesky_qr_pass_profile = list(
        getattr(_cholesky_qr_reusing_gram, "last_profile", [])
    )
    factors.beta_inverse_iteration_profile = dict(
        getattr(_scaled_smallest_ritz_rayleigh_from_cholesky, "last_profile", {})
    )
    return factors


def _retarget_beta_corrected_nystrom(
    release: ModuleType,
    base: Any,
    lambda_reg: float,
    *,
    inverse_iterations: int,
    generator: torch.Generator | None,
    max_cholesky_attempts: int = 12,
    shift_growth: float = 10.0,
) -> Any:
    """Reuse the lambda-independent Nystrom range and retarget only the ridge."""

    coordinate = base.shifted_coordinate_matrix
    start = _stage_start(coordinate)
    rank = int(coordinate.shape[0])
    stage_seconds: dict[str, float] = {}
    started = _stage_start(coordinate)
    denominator = coordinate.clone()
    denominator.diagonal().add_(float(lambda_reg))
    inverse_cholesky, info = torch.linalg.cholesky_ex(
        denominator, check_errors=False
    )
    if int(info.max().item()) == 0:
        jitter = 0.0
        inverse_regularization = float(lambda_reg)
        inverse_attempts = 1
    else:
        inverse_cholesky, jitter, retry_attempts = release._cholesky_with_diagonal_retry(
            denominator,
            release._floating_spacing(torch.linalg.vector_norm(denominator)),
            max_cholesky_attempts,
            shift_growth,
        )
        inverse_regularization = float(lambda_reg) + jitter
        inverse_attempts = 1 + retry_attempts
        denominator.diagonal().add_(float(jitter))
    stage_seconds["denominator_cholesky"] = _stage_elapsed(coordinate, started)
    started = _stage_start(coordinate)
    shifted_scale, rayleigh_residual, completed_iterations = (
        _scaled_smallest_ritz_rayleigh_from_cholesky(
            denominator,
            inverse_cholesky,
            inverse_iterations=inverse_iterations,
            generator=generator,
        )
    )
    stage_seconds["beta_inverse_iteration"] = _stage_elapsed(coordinate, started)
    preconditioner_scale = max(
        float(shifted_scale) - float(base.stabilization_shift),
        float(inverse_regularization),
    )
    factors = release.NystromFactors(
        sample_factor=base.sample_factor,
        range_basis=base.range_basis,
        shifted_coordinate_matrix=coordinate,
        corrected_coordinate_matrix=coordinate,
        core_cholesky=inverse_cholesky,
        lambda_reg=float(lambda_reg),
        inverse_regularization=float(inverse_regularization),
        preconditioner_jitter=float(jitter),
        stabilization_shift=float(base.stabilization_shift),
        shifted_ritz_lower=0.0,
        shifted_ritz_upper=0.0,
        corrected_ritz_lower=0.0,
        corrected_ritz_upper=0.0,
        certified_tail_scale=0.0,
        scale_estimate=float(preconditioner_scale),
        scale_rayleigh_residual=float(rayleigh_residual),
        scale_inverse_iterations=int(completed_iterations),
        preconditioner_scale=float(preconditioner_scale),
        exact_capture=False,
        sketch_rank=rank,
        cholesky_attempts=int(base.cholesky_attempts),
        core_cholesky_attempts=inverse_attempts,
        cholesky_qr_passes=int(base.cholesky_qr_passes),
        orthogonality_error=float(base.orthogonality_error),
        ritz_bisection_steps=0,
        matmat_count=0,
        setup_seconds=_stage_elapsed(coordinate, start),
    )
    factors.shift_retained_in_small_denominator = True
    factors.shifted_scale_estimate = float(shifted_scale)
    factors.beta_shift_correction = float(base.stabilization_shift)
    factors.beta_floor = float(inverse_regularization)
    factors.beta_correction = "max(beta_shifted - nu, lambda_plus_jitter)"
    factors.preconditioner_coordinate = "S_nu + (lambda + jitter) I"
    factors.target_operator = "G + lambda I"
    factors.factor_stage_seconds = stage_seconds
    factors.cholesky_qr_pass_profile = []
    factors.beta_inverse_iteration_profile = dict(
        getattr(_scaled_smallest_ritz_rayleigh_from_cholesky, "last_profile", {})
    )
    factors.reused_lambda_independent_base = True
    factors.base_lambda_reg = float(base.lambda_reg)
    return factors


def load_br_release() -> ModuleType:
    """Load the pinned algorithm-release module without changing ``sys.path``."""

    global _BR_RELEASE
    if _BR_RELEASE is not None:
        return _BR_RELEASE
    observed = file_sha256(BR_RELEASE_SOLVER)
    if observed != BR_RELEASE_SOLVER_SHA256:
        raise RuntimeError(
            "vendored BR-PCG solver hash mismatch: "
            f"expected={BR_RELEASE_SOLVER_SHA256}, observed={observed}"
        )
    module_name = "burgers_vendored_br_pcg_release"
    specification = importlib.util.spec_from_file_location(module_name, BR_RELEASE_SOLVER)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot load BR-PCG release from {BR_RELEASE_SOLVER}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    # Preserve the released estimator mathematically while making its two
    # triangular solves scale safe for the Burgers near-null systems.
    module._smallest_ritz_rayleigh_from_cholesky = (
        _scaled_smallest_ritz_rayleigh_from_cholesky
    )
    module._cholesky_qr_original = module._cholesky_qr

    def cholesky_qr_reusing_gram(*args: Any, **kwargs: Any) -> Any:
        return _cholesky_qr_reusing_gram(module, *args, **kwargs)

    module._cholesky_qr = cholesky_qr_reusing_gram
    module._build_block_nystrom_sample_original = module.build_block_nystrom_sample

    def build_block_nystrom_sample_preallocated(*args: Any, **kwargs: Any) -> Any:
        return _build_block_nystrom_sample_preallocated(module, *args, **kwargs)

    module.build_block_nystrom_sample = build_block_nystrom_sample_preallocated
    module._build_stable_nystrom_shift_removing = module.build_stable_nystrom

    def build_beta_corrected_stable_nystrom(*args: Any, **kwargs: Any) -> Any:
        return _build_beta_corrected_stable_nystrom(module, *args, **kwargs)

    module.build_stable_nystrom = build_beta_corrected_stable_nystrom
    _BR_RELEASE = module
    return module


@dataclass(frozen=True)
class LinearSolverConfig:
    backend: LinearSolverName
    br_local_rank: int = 2500
    br_preconditioner: BRPreconditionerName = "stable_nystrom"
    br_initial_shift: float | None = None
    br_preconditioner_scale: float | None = None
    rtol: float = 1.0e-10
    atol: float = 0.0
    max_iter: int = 1200
    residual_refresh: int = 10
    residual_gap_restart: float = 0.1
    inverse_iterations: int = 12
    accept_inexact: bool = False
    seed: int = 0

    def validate(self, block_size: int) -> None:
        if self.backend not in {"br_pcg", "direct"}:
            raise ValueError(f"unknown linear solver backend: {self.backend}")
        if self.br_preconditioner not in {"stable_nystrom", "sample_core_ridge"}:
            raise ValueError(
                f"unknown BR preconditioner: {self.br_preconditioner}"
            )
        if self.br_initial_shift is not None and (
            not math.isfinite(self.br_initial_shift) or self.br_initial_shift <= 0.0
        ):
            raise ValueError("br_initial_shift must be finite and positive when supplied")
        if self.br_preconditioner_scale is not None and (
            not math.isfinite(self.br_preconditioner_scale)
            or self.br_preconditioner_scale <= 0.0
        ):
            raise ValueError(
                "br_preconditioner_scale must be finite and positive when supplied"
            )
        if (
            self.br_preconditioner_scale is not None
            and self.br_preconditioner != "stable_nystrom"
        ):
            raise ValueError(
                "br_preconditioner_scale is only defined for stable_nystrom"
            )
        if self.br_local_rank <= 0:
            raise ValueError("br_local_rank must be positive")
        if self.backend == "br_pcg" and self.br_local_rank > block_size:
            raise ValueError("br_local_rank must not exceed block_size for BR-PCG")
        if self.rtol < 0.0 or self.atol < 0.0:
            raise ValueError("linear solver tolerances must be nonnegative")
        if self.max_iter <= 0 or self.residual_refresh <= 0:
            raise ValueError("PCG iteration counts must be positive")
        if not 0.0 < self.residual_gap_restart <= 1.0:
            raise ValueError("residual_gap_restart must be in (0, 1]")
        if self.inverse_iterations < 0:
            raise ValueError("inverse_iterations must be nonnegative")
        if not isinstance(self.accept_inexact, bool):
            raise TypeError("accept_inexact must be boolean")

    def manifest(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["br_release_solver"] = str(BR_RELEASE_SOLVER)
        payload["br_release_solver_sha256"] = BR_RELEASE_SOLVER_SHA256
        payload["direct_implementation"] = "torch.linalg.solve"
        payload["equation"] = "(G + lambda I) x = b"
        payload["automatic_beta_estimator"] = (
            "cholesky_inverse_iteration_with_scaled_triangular_direction_solves"
        )
        payload["nystrom_shift_policy"] = (
            "eps(frobenius_norm(GQ))_with_full_factor_geometric_retry"
            if self.br_initial_shift is None
            else "fixed_initial_shift_with_full_factor_geometric_retry"
        )
        payload["nystrom_shift_removal"] = (
            "tail_beta_only_max(beta_shifted-nu,lambda_plus_jitter);"
            "shift_retained_in_small_denominator;no_eigendecomposition"
        )
        return payload


class LinearSolveFailure(RuntimeError):
    def __init__(self, message: str, diagnostics: dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass
class BurgersGramOperator:
    """Matrix-free parameter Gram operator with two parameter blocks."""

    weights: torch.Tensor
    int_outer: torch.Tensor
    phi: torch.Tensor
    phi_grad: torch.Tensor
    phi_else_i: torch.Tensor
    phi_else_ij: torch.Tensor

    def __post_init__(self) -> None:
        self._profile_enabled = os.environ.get("BURGERS_PROFILE_STAGES", "0") == "1"
        self._timing_calls: dict[str, list[float]] = {}
        self._contraction_backend = os.environ.get(
            "BURGERS_CONTRACTION_BACKEND", "opt_einsum"
        )
        if self._contraction_backend not in {"opt_einsum", "bmm", "hybrid"}:
            raise ValueError(
                "BURGERS_CONTRACTION_BACKEND must be opt_einsum, bmm, or hybrid"
            )
        self._bmm_cache_ready = False
        self._weighted_phi_bmm: torch.Tensor | None = None
        self._phi_grad_flat_bmm: torch.Tensor | None = None
        self._coupling_coeff_bmm: torch.Tensor | None = None
        if self.phi.ndim != 3 or self.phi_grad.ndim != 4:
            raise ValueError("phi/phi_grad have incompatible ranks")
        if self.phi.shape[:3] != self.phi_grad.shape[:3]:
            raise ValueError("phi and phi_grad disagree on dim/rank/quadrature")
        if self.weights.ndim != 1 or self.weights.numel() != self.phi.shape[2]:
            raise ValueError("quadrature weights have incompatible shape")
        dim, rank = int(self.phi.shape[0]), int(self.phi.shape[1])
        if dim != 2:
            raise ValueError("the Burgers Gram adapter requires dim=2")
        if self.int_outer.shape != (rank, rank):
            raise ValueError("int_outer has incompatible shape")
        if self.phi_else_i.shape != (dim, rank, rank):
            raise ValueError("phi_else_i has incompatible shape")
        if self.phi_else_ij.shape != (dim, dim, rank, rank):
            raise ValueError("phi_else_ij has incompatible shape")
        if self._contraction_backend in {"bmm", "hybrid"} and (
            bool(torch.count_nonzero(self.phi_else_ij[0, 0]).item())
            or bool(torch.count_nonzero(self.phi_else_ij[1, 1]).item())
        ):
            raise ValueError(
                "bmm/hybrid Burgers contractions require zero diagonal "
                "phi_else_ij blocks"
            )
        tensors = (
            self.weights,
            self.int_outer,
            self.phi,
            self.phi_grad,
            self.phi_else_i,
            self.phi_else_ij,
        )
        reference = self.phi
        if any(value.dtype != reference.dtype or value.device != reference.device for value in tensors):
            raise ValueError("Gram tensors must share one dtype and device")
        if not reference.dtype.is_floating_point:
            raise TypeError("Gram tensors must be floating point")
        if any(not bool(torch.isfinite(value).all().item()) for value in tensors):
            raise ValueError("Gram tensors must be finite")
        self._weighted_else_i = self.phi_else_i * self.int_outer[None, :, :]
        self._weighted_else_ij = (
            self.phi_else_ij * self.int_outer[None, None, :, :]
        )

    def _timing_start(self) -> float | None:
        if not self._profile_enabled:
            return None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _timing_end(self, name: str, started: float | None) -> None:
        if started is None:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._timing_calls.setdefault(name, []).append(time.perf_counter() - started)

    def timing_diagnostics(self) -> dict[str, Any]:
        return {
            name: {
                "call_count": len(values),
                "total_seconds": sum(values),
                "call_seconds": list(values),
            }
            for name, values in self._timing_calls.items()
        }

    def clear_timing_diagnostics(self) -> None:
        self._timing_calls.clear()

    def clear_transient_contraction_cache(self) -> None:
        """Drop backend-specific work buffers to reproduce a fresh operator step."""

        self._bmm_cache_ready = False
        self._weighted_phi_bmm = None
        self._phi_grad_flat_bmm = None
        self._coupling_coeff_bmm = None

    def _ensure_bmm_cache(self) -> None:
        if self._bmm_cache_ready:
            return
        started = self._timing_start()
        self._weighted_phi_bmm = self.phi * self.weights[None, None, :]
        self._phi_grad_flat_bmm = self.phi_grad.reshape(
            self.dim,
            self.phi_grad.shape[1] * self.phi_grad.shape[2],
            self.block_size,
        )
        phi_kj = self.phi.transpose(1, 2)
        off_diagonal = torch.stack(
            (self._weighted_else_ij[0, 1], self._weighted_else_ij[1, 0])
        )
        self._coupling_coeff_bmm = (
            off_diagonal[:, :, None, :] * phi_kj[:, None, :, :]
        )
        self._bmm_cache_ready = True
        self._timing_end("bmm.cache_prepare", started)

    def _structured_matmat_bmm(self, value: torch.Tensor) -> torch.Tensor:
        self._ensure_bmm_cache()
        assert self._weighted_phi_bmm is not None
        assert self._phi_grad_flat_bmm is not None
        assert self._coupling_coeff_bmm is not None
        rank = int(self.phi.shape[1])
        quadrature = int(self.phi.shape[2])
        nrhs = int(value.shape[2])
        started = self._timing_start()
        c_value = torch.bmm(self._phi_grad_flat_bmm, value).reshape(
            self.dim, rank, quadrature, nrhs
        )
        self._timing_end("bmm.structured.c_value", started)
        started = self._timing_start()
        mixed = torch.matmul(
            self._weighted_phi_bmm[:, None, :, :],
            c_value.permute(0, 3, 2, 1),
        ).permute(0, 2, 3, 1)
        self._timing_end("bmm.structured.mixed", started)
        started = self._timing_start()
        gamma_diagonal = torch.bmm(
            self._weighted_else_i,
            c_value.reshape(self.dim, rank, quadrature * nrhs),
        ).reshape(self.dim, rank, quadrature, nrhs)
        self._timing_end("bmm.structured.gamma_diagonal", started)
        started = self._timing_start()
        for output_block in range(self.dim):
            source_block = 1 - output_block
            gamma_diagonal[output_block].add_(
                torch.bmm(
                    self._coupling_coeff_bmm[output_block],
                    mixed[source_block],
                )
            )
        self._timing_end("bmm.structured.gamma_coupling", started)
        started = self._timing_start()
        gamma_diagonal.mul_(self.weights[None, None, :, None])
        result = torch.bmm(
            self._phi_grad_flat_bmm.transpose(1, 2),
            gamma_diagonal.reshape(self.dim, rank * quadrature, nrhs),
        )
        self._timing_end("bmm.structured.output_projection", started)
        return result

    def _block_diagonal_matmat_bmm(
        self, block: int, value: torch.Tensor
    ) -> torch.Tensor:
        self._ensure_bmm_cache()
        assert self._phi_grad_flat_bmm is not None
        rank = int(self.phi.shape[1])
        quadrature = int(self.phi.shape[2])
        nrhs = int(value.shape[1])
        flat = self._phi_grad_flat_bmm[block]
        started = self._timing_start()
        c_value = (flat @ value).reshape(rank, quadrature, nrhs)
        self._timing_end(f"bmm.block_diagonal.{block}.c_value", started)
        started = self._timing_start()
        gamma = (
            self._weighted_else_i[block]
            @ c_value.reshape(rank, quadrature * nrhs)
        ).reshape(rank, quadrature, nrhs)
        self._timing_end(f"bmm.block_diagonal.{block}.gamma", started)
        started = self._timing_start()
        result = flat.T @ (
            gamma * self.weights[None, :, None]
        ).reshape(rank * quadrature, nrhs)
        self._timing_end(f"bmm.block_diagonal.{block}.output_projection", started)
        return result

    def _block_column_matmat_bmm(
        self, block: int, value: torch.Tensor
    ) -> torch.Tensor:
        self._ensure_bmm_cache()
        assert self._weighted_phi_bmm is not None
        assert self._phi_grad_flat_bmm is not None
        assert self._coupling_coeff_bmm is not None
        rank = int(self.phi.shape[1])
        quadrature = int(self.phi.shape[2])
        nrhs = int(value.shape[1])
        flat = self._phi_grad_flat_bmm[block]
        started = self._timing_start()
        c_value = (flat @ value).reshape(rank, quadrature, nrhs)
        self._timing_end(f"bmm.block_column.{block}.c_value", started)
        started = self._timing_start()
        mixed = torch.matmul(
            self._weighted_phi_bmm[block][None, :, :],
            c_value.permute(2, 1, 0),
        ).permute(1, 2, 0)
        self._timing_end(f"bmm.block_column.{block}.mixed", started)
        other = 1 - block
        started = self._timing_start()
        off_diagonal_gamma = torch.bmm(
            self._coupling_coeff_bmm[other], mixed
        )
        self._timing_end(
            f"bmm.block_column.{block}.off_diagonal_gamma", started
        )
        started = self._timing_start()
        diagonal_gamma = (
            self._weighted_else_i[block]
            @ c_value.reshape(rank, quadrature * nrhs)
        ).reshape(rank, quadrature, nrhs)
        self._timing_end(f"bmm.block_column.{block}.diagonal_gamma", started)
        gamma = torch.empty(
            (self.dim, rank, quadrature, nrhs),
            dtype=value.dtype,
            device=value.device,
        )
        gamma[block] = diagonal_gamma
        gamma[other] = off_diagonal_gamma
        started = self._timing_start()
        result = torch.bmm(
            self._phi_grad_flat_bmm.transpose(1, 2),
            (gamma * self.weights[None, None, :, None]).reshape(
                self.dim, rank * quadrature, nrhs
            ),
        )
        self._timing_end(f"bmm.block_column.{block}.output_projection", started)
        return result.reshape(self.order, nrhs)

    @property
    def dim(self) -> int:
        return int(self.phi.shape[0])

    @property
    def block_size(self) -> int:
        return int(self.phi_grad.shape[-1])

    @property
    def order(self) -> int:
        return self.dim * self.block_size

    @property
    def dtype(self) -> torch.dtype:
        return self.phi.dtype

    @property
    def device(self) -> torch.device:
        return self.phi.device

    def structured_matmat(self, value: torch.Tensor) -> torch.Tensor:
        """Apply G to ``value`` shaped ``(dim, block_size, nrhs)``."""

        if value.ndim != 3 or value.shape[:2] != (self.dim, self.block_size):
            raise ValueError("structured Gram input has incompatible shape")
        if value.dtype != self.dtype or value.device != self.device:
            raise ValueError("Gram input has incompatible dtype/device")
        if self._contraction_backend in {"bmm", "hybrid"}:
            return self._structured_matmat_bmm(value)
        started = self._timing_start()
        c_value = oe.contract(
            "aml,aikm->aikl", value, self.phi_grad, backend="torch"
        )
        self._timing_end("structured.c_value", started)
        started = self._timing_start()
        mixed = oe.contract(
            "k,bik,bjkl->bijl", self.weights, self.phi, c_value, backend="torch"
        )
        self._timing_end("structured.mixed", started)
        started = self._timing_start()
        gamma_diagonal = oe.contract(
            "aij,ajkl->aikl", self._weighted_else_i, c_value, backend="torch"
        )
        self._timing_end("structured.gamma_diagonal", started)
        started = self._timing_start()
        gamma_coupling = oe.contract(
            "abij,ajk,bijl->aikl",
            self._weighted_else_ij,
            self.phi,
            mixed,
            backend="torch",
        )
        self._timing_end("structured.gamma_coupling", started)
        gamma = gamma_diagonal + gamma_coupling
        started = self._timing_start()
        result = oe.contract(
            "k,aikl,aikm->aml",
            self.weights,
            gamma,
            self.phi_grad,
            backend="torch",
        )
        self._timing_end("structured.output_projection", started)
        return result

    def matmat(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 2 or value.shape[0] != self.order:
            raise ValueError("Gram matmat input has incompatible shape")
        structured = value.reshape(self.dim, self.block_size, value.shape[1])
        return self.structured_matmat(structured).reshape(self.order, value.shape[1])

    def matvec(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 1 or value.numel() != self.order:
            raise ValueError("Gram matvec input has incompatible shape")
        return self.matmat(value[:, None])[:, 0]

    def block_diagonal_matmat(self, block: int, value: torch.Tensor) -> torch.Tensor:
        if block not in range(self.dim):
            raise IndexError(block)
        if value.ndim != 2 or value.shape[0] != self.block_size:
            raise ValueError("diagonal-block input has incompatible shape")
        if self._contraction_backend == "bmm":
            return self._block_diagonal_matmat_bmm(block, value)
        started = self._timing_start()
        c_value = oe.contract(
            "ml,ikm->ikl", value, self.phi_grad[block], backend="torch"
        )
        self._timing_end(f"block_diagonal.{block}.c_value", started)
        started = self._timing_start()
        gamma = oe.contract(
            "ij,jkl->ikl", self._weighted_else_i[block], c_value, backend="torch"
        )
        self._timing_end(f"block_diagonal.{block}.gamma", started)
        started = self._timing_start()
        result = oe.contract(
            "k,ikl,ikm->ml",
            self.weights,
            gamma,
            self.phi_grad[block],
            backend="torch",
        )
        self._timing_end(f"block_diagonal.{block}.output_projection", started)
        return result

    def block_column_matmat(self, block: int, value: torch.Tensor) -> torch.Tensor:
        if block not in range(self.dim):
            raise IndexError(block)
        if value.ndim != 2 or value.shape[0] != self.block_size:
            raise ValueError("block-column input has incompatible shape")
        if self._contraction_backend == "bmm":
            return self._block_column_matmat_bmm(block, value)
        started = self._timing_start()
        c_value = oe.contract(
            "ml,ikm->ikl", value, self.phi_grad[block], backend="torch"
        )
        self._timing_end(f"block_column.{block}.c_value", started)
        started = self._timing_start()
        mixed = oe.contract(
            "k,ik,jkl->ijl",
            self.weights,
            self.phi[block],
            c_value,
            backend="torch",
        )
        self._timing_end(f"block_column.{block}.mixed", started)
        started = self._timing_start()
        other = 1 - block
        off_diagonal_gamma = oe.contract(
            "ij,jk,ijl->ikl",
            self._weighted_else_ij[other, block],
            self.phi[other],
            mixed,
            backend="torch",
        )
        self._timing_end(f"block_column.{block}.off_diagonal_gamma", started)
        started = self._timing_start()
        diagonal_gamma = oe.contract(
            "ij,jkl->ikl",
            self._weighted_else_i[block],
            c_value,
            backend="torch",
        )
        self._timing_end(f"block_column.{block}.diagonal_gamma", started)
        gamma = torch.empty(
            (self.dim, *diagonal_gamma.shape),
            dtype=diagonal_gamma.dtype,
            device=diagonal_gamma.device,
        )
        gamma[block] = diagonal_gamma
        gamma[other] = off_diagonal_gamma
        started = self._timing_start()
        result = oe.contract(
            "k,aikl,aikm->aml",
            self.weights,
            gamma,
            self.phi_grad,
            backend="torch",
        )
        self._timing_end(f"block_column.{block}.output_projection", started)
        return result.reshape(self.order, value.shape[1])

    def explicit_matrix(self) -> torch.Tensor:
        """Assemble the same Gram matrix without an order-sized identity matmat."""

        started = self._timing_start()
        phi_all_grad = oe.contract(
            "k,iakl,ibk->iabl",
            self.weights,
            self.phi_grad,
            self.phi,
            backend="torch",
        )
        self._timing_end("explicit.phi_all_grad", started)
        started = self._timing_start()
        off_diagonal = oe.contract(
            "abpq,apqm,bqpn->abmn",
            self._weighted_else_ij,
            phi_all_grad,
            phi_all_grad,
            backend="torch",
        )
        self._timing_end("explicit.off_diagonal", started)
        started = self._timing_start()
        cache = oe.contract(
            "dij,djkl->dikl",
            self._weighted_else_i,
            self.phi_grad,
            backend="torch",
        )
        self._timing_end("explicit.diagonal_cache", started)
        started = self._timing_start()
        diagonal = oe.contract(
            "k,dikm,dikn->dmn",
            self.weights,
            self.phi_grad,
            cache,
            backend="torch",
        )
        self._timing_end("explicit.diagonal", started)
        started = self._timing_start()
        matrix = torch.empty(
            (self.order, self.order), dtype=self.dtype, device=self.device
        )
        for row in range(self.dim):
            row_slice = slice(row * self.block_size, (row + 1) * self.block_size)
            for column in range(self.dim):
                column_slice = slice(
                    column * self.block_size, (column + 1) * self.block_size
                )
                source = diagonal[row] if row == column else off_diagonal[row, column]
                matrix[row_slice, column_slice].copy_(source)
        self._timing_end("explicit.block_pack", started)
        return matrix


def _derived_seed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def _relative_residual(
    operator: BurgersGramOperator,
    solution: torch.Tensor,
    rhs: torch.Tensor,
    lambda_reg: float,
) -> float:
    residual = rhs - (operator.matvec(solution) + float(lambda_reg) * solution)
    normalization = max(
        float(torch.linalg.vector_norm(rhs).item()), torch.finfo(rhs.dtype).tiny
    )
    return float(torch.linalg.vector_norm(residual).item()) / normalization


def _action_residual_metrics(
    operator: BurgersGramOperator,
    solution: torch.Tensor,
    rhs: torch.Tensor,
    lambda_reg: float,
) -> dict[str, float]:
    """Measure a solve without treating a tiny RHS as the only scale.

    The actionwise backward indicator is conservative with respect to the
    actually evaluated terms and remains informative when ``Gx`` and
    ``lambda*x`` nearly cancel.  The raw RHS-relative residual is retained.
    """

    gram_action = operator.matvec(solution)
    ridge_action = float(lambda_reg) * solution
    residual = rhs - gram_action - ridge_action
    rhs_norm = float(torch.linalg.vector_norm(rhs).item())
    residual_norm = float(torch.linalg.vector_norm(residual).item())
    gram_norm = float(torch.linalg.vector_norm(gram_action).item())
    ridge_norm = float(torch.linalg.vector_norm(ridge_action).item())
    solution_norm = float(torch.linalg.vector_norm(solution).item())
    tiny = torch.finfo(rhs.dtype).tiny
    return {
        "absolute_residual_l2": residual_norm,
        "rhs_norm": rhs_norm,
        "solution_norm_l2": solution_norm,
        "gram_action_norm_l2": gram_norm,
        "ridge_action_norm_l2": ridge_norm,
        "true_relative_residual": residual_norm / max(rhs_norm, tiny),
        "actionwise_backward_error_l2": residual_norm
        / max(rhs_norm + gram_norm + ridge_norm, tiny),
    }


def _dense_backward_metrics(
    matrix: torch.Tensor,
    solution: torch.Tensor,
    rhs: torch.Tensor,
) -> dict[str, float]:
    residual = rhs - matrix @ solution
    residual_l2 = float(torch.linalg.vector_norm(residual).item())
    residual_linf = float(
        torch.linalg.vector_norm(residual, ord=float("inf")).item()
    )
    rhs_l2 = float(torch.linalg.vector_norm(rhs).item())
    rhs_linf = float(torch.linalg.vector_norm(rhs, ord=float("inf")).item())
    solution_linf = float(
        torch.linalg.vector_norm(solution, ord=float("inf")).item()
    )
    matrix_linf = float(torch.linalg.matrix_norm(matrix, ord=float("inf")).item())
    tiny = torch.finfo(rhs.dtype).tiny
    return {
        "dense_absolute_residual_l2": residual_l2,
        "dense_absolute_residual_linf": residual_linf,
        "dense_relative_residual_l2": residual_l2 / max(rhs_l2, tiny),
        "dense_normwise_backward_error_linf": residual_linf
        / max(matrix_linf * solution_linf + rhs_linf, tiny),
        "shifted_matrix_norm_linf": matrix_linf,
    }


class GramSystemSolver:
    """Reusable setup for all shifted systems associated with one Gram matrix."""

    def __init__(self, operator: BurgersGramOperator, config: LinearSolverConfig):
        config.validate(operator.block_size)
        self.operator = operator
        self.config = config
        shift_safety_text = os.environ.get("BURGERS_BR_SHIFT_SAFETY_FACTOR", "10")
        try:
            self._shift_safety_factor = float(shift_safety_text)
        except ValueError as error:
            raise ValueError(
                "BURGERS_BR_SHIFT_SAFETY_FACTOR must be a finite positive number"
            ) from error
        if (
            not math.isfinite(self._shift_safety_factor)
            or self._shift_safety_factor <= 0.0
        ):
            raise ValueError(
                "BURGERS_BR_SHIFT_SAFETY_FACTOR must be a finite positive number"
            )
        self._local_qr_backend = os.environ.get(
            "BURGERS_BR_LOCAL_QR_BACKEND", "serial"
        )
        if self._local_qr_backend not in {"serial", "streams", "batched"}:
            raise ValueError(
                "BURGERS_BR_LOCAL_QR_BACKEND must be serial, streams, or batched"
            )
        verify_local_orthogonality = os.environ.get(
            "BURGERS_BR_VERIFY_LOCAL_ORTHOGONALITY", "1"
        )
        if verify_local_orthogonality not in {"0", "1"}:
            raise ValueError(
                "BURGERS_BR_VERIFY_LOCAL_ORTHOGONALITY must be 0 or 1"
            )
        self._verify_local_orthogonality = verify_local_orthogonality == "1"
        self._explicit: torch.Tensor | None = None
        self._basis: torch.Tensor | None = None
        self._sample: torch.Tensor | None = None
        self._core: torch.Tensor | None = None
        self._setup_diagnostics: dict[str, Any] = {}
        self._factor_cache: dict[float, Any] = {}
        self._stable_base_factors: Any | None = None
        self._factor_retry_diagnostics: dict[float, dict[str, Any]] = {}

    def _ensure_direct(self) -> torch.Tensor:
        if self._explicit is None:
            if self.operator.device.type == "cuda":
                torch.cuda.synchronize(self.operator.device)
            start = time.perf_counter()
            explicit = self.operator.explicit_matrix()
            if self.operator.device.type == "cuda":
                torch.cuda.synchronize(self.operator.device)
            assembly_seconds = time.perf_counter() - start
            validation_started = time.perf_counter()
            if not bool(torch.isfinite(explicit).all().item()):
                raise LinearSolveFailure(
                    "explicit Gram matrix is non-finite",
                    {"backend": "direct", "stage": "validation"},
                )
            validation_seconds = time.perf_counter() - validation_started
            self._explicit = explicit
            self._setup_diagnostics = {
                "backend": "direct",
                "order": self.operator.order,
                "assembly_seconds": assembly_seconds,
                "validation_seconds": validation_seconds,
                "setup_seconds": assembly_seconds + validation_seconds,
                "matrix_bytes": self._explicit.numel() * self._explicit.element_size(),
            }
        return self._explicit

    def _local_qr_diagnostics(
        self,
        sketch: torch.Tensor,
        triangular: torch.Tensor,
    ) -> dict[str, Any]:
        diagonal = torch.abs(torch.diagonal(triangular))
        scale = max(float(diagonal.max().item()), torch.finfo(sketch.dtype).tiny)
        tolerance = torch.finfo(sketch.dtype).eps * max(sketch.shape) * scale
        numerical_rank = int((diagonal > tolerance).sum().item())
        return {
            "numerical_rank": numerical_rank,
            "requested_rank": int(sketch.shape[1]),
            "min_relative_r_diagonal": float(diagonal.min().item()) / scale,
            "qr_completion_columns": int(max(sketch.shape[1] - numerical_rank, 0)),
        }

    def _complete_local_qr(self, sketch: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        basis, triangular = torch.linalg.qr(sketch, mode="reduced")
        return basis, self._local_qr_diagnostics(sketch, triangular)

    def _ensure_br_sample(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._basis is not None and self._sample is not None and self._core is not None:
            return self._basis, self._sample, self._core
        release = load_br_release()
        start = _stage_start(self.operator.phi)
        stage_seconds: dict[str, float] = {}
        allocation_at_start = (
            int(torch.cuda.memory_allocated(self.operator.device))
            if self.operator.device.type == "cuda"
            else 0
        )
        if self.operator.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.operator.device)
        stage_started = _stage_start(self.operator.phi)
        generator = torch.Generator(device=self.operator.device).manual_seed(
            _derived_seed(self.config.seed, "br-local-omega")
        )
        # This is the release's rank-stable Gaussian layout: fixed-width
        # column chunks ensure that increasing only ell preserves every
        # previously drawn column bit for bit.
        chunk_width = 32
        omega_parent = torch.empty(
            self.operator.order,
            self.config.br_local_rank,
            dtype=self.operator.dtype,
            device=self.operator.device,
        )
        for column_start in range(0, self.config.br_local_rank, chunk_width):
            column_stop = min(
                column_start + chunk_width, self.config.br_local_rank
            )
            chunk = torch.randn(
                self.operator.order,
                chunk_width,
                dtype=self.operator.dtype,
                device=self.operator.device,
                generator=generator,
            )
            omega_parent[:, column_start:column_stop] = chunk[
                :, : column_stop - column_start
            ]
        stage_seconds["omega_generation"] = _stage_elapsed(
            self.operator.phi, stage_started
        )
        local_omegas = omega_parent.reshape(
            self.operator.dim,
            self.operator.block_size,
            self.config.br_local_rank,
        )
        local_bases: list[torch.Tensor] = []
        local_rows: list[dict[str, Any]] = []
        block_filter_seconds = 0.0
        local_qr_seconds = 0.0
        effective_qr_backend = (
            self._local_qr_backend
            if self.operator.device.type == "cuda"
            else "serial"
        )
        if effective_qr_backend == "serial":
            for block in range(self.operator.dim):
                omega = local_omegas[block]
                stage_started = _stage_start(self.operator.phi)
                filtered = self.operator.block_diagonal_matmat(block, omega)
                filter_seconds = _stage_elapsed(self.operator.phi, stage_started)
                stage_started = _stage_start(self.operator.phi)
                local_basis, row = self._complete_local_qr(filtered)
                qr_seconds = _stage_elapsed(self.operator.phi, stage_started)
                row["block"] = block
                row["block_filter_seconds"] = filter_seconds
                row["local_qr_seconds"] = qr_seconds
                block_filter_seconds += filter_seconds
                local_qr_seconds += qr_seconds
                local_bases.append(local_basis)
                local_rows.append(row)
        elif effective_qr_backend == "streams":
            current_stream = torch.cuda.current_stream(self.operator.device)
            streams = [
                torch.cuda.Stream(device=self.operator.device)
                for _ in range(self.operator.dim)
            ]
            filter_starts = [
                torch.cuda.Event(enable_timing=True) for _ in streams
            ]
            filter_ends = [torch.cuda.Event(enable_timing=True) for _ in streams]
            qr_ends = [torch.cuda.Event(enable_timing=True) for _ in streams]
            wall_start = torch.cuda.Event(enable_timing=True)
            wall_end = torch.cuda.Event(enable_timing=True)
            filtered_rows: list[torch.Tensor | None] = [None] * self.operator.dim
            basis_rows: list[torch.Tensor | None] = [None] * self.operator.dim
            triangular_rows: list[torch.Tensor | None] = [None] * self.operator.dim
            wall_start.record(current_stream)
            for stream in streams:
                stream.wait_stream(current_stream)
            for block, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    filter_starts[block].record(stream)
                    filtered_rows[block] = self.operator.block_diagonal_matmat(
                        block, local_omegas[block]
                    )
                    filter_ends[block].record(stream)
                    basis_rows[block], triangular_rows[block] = torch.linalg.qr(
                        filtered_rows[block], mode="reduced"
                    )
                    qr_ends[block].record(stream)
            for stream in streams:
                current_stream.wait_stream(stream)
            wall_end.record(current_stream)
            wall_end.synchronize()
            stage_seconds["parallel_filter_qr_wall"] = (
                float(wall_start.elapsed_time(wall_end)) / 1000.0
            )
            filter_measurements: list[float] = []
            qr_measurements: list[float] = []
            for block in range(self.operator.dim):
                filtered = filtered_rows[block]
                local_basis = basis_rows[block]
                triangular = triangular_rows[block]
                assert filtered is not None
                assert local_basis is not None
                assert triangular is not None
                filter_seconds = (
                    float(filter_starts[block].elapsed_time(filter_ends[block]))
                    / 1000.0
                )
                qr_seconds = (
                    float(filter_ends[block].elapsed_time(qr_ends[block]))
                    / 1000.0
                )
                row = self._local_qr_diagnostics(filtered, triangular)
                row["block"] = block
                row["block_filter_seconds"] = filter_seconds
                row["local_qr_seconds"] = qr_seconds
                filter_measurements.append(filter_seconds)
                qr_measurements.append(qr_seconds)
                local_bases.append(local_basis)
                local_rows.append(row)
            block_filter_seconds = max(filter_measurements, default=0.0)
            local_qr_seconds = max(qr_measurements, default=0.0)
        else:
            current_stream = torch.cuda.current_stream(self.operator.device)
            streams = [
                torch.cuda.Stream(device=self.operator.device)
                for _ in range(self.operator.dim)
            ]
            filter_start = torch.cuda.Event(enable_timing=True)
            filter_end = torch.cuda.Event(enable_timing=True)
            filtered_rows: list[torch.Tensor | None] = [None] * self.operator.dim
            filter_start.record(current_stream)
            for stream in streams:
                stream.wait_stream(current_stream)
            for block, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    filtered_rows[block] = self.operator.block_diagonal_matmat(
                        block, local_omegas[block]
                    )
            for stream in streams:
                current_stream.wait_stream(stream)
            filter_end.record(current_stream)
            filter_end.synchronize()
            block_filter_seconds = float(filter_start.elapsed_time(filter_end)) / 1000.0
            filtered = [value for value in filtered_rows if value is not None]
            if len(filtered) != self.operator.dim:
                raise AssertionError("batched local filter did not produce every block")
            qr_start = torch.cuda.Event(enable_timing=True)
            qr_end = torch.cuda.Event(enable_timing=True)
            qr_start.record(current_stream)
            batched_sketch = torch.stack(filtered, dim=0)
            batched_basis, batched_triangular = torch.linalg.qr(
                batched_sketch, mode="reduced"
            )
            qr_end.record(current_stream)
            qr_end.synchronize()
            local_qr_seconds = float(qr_start.elapsed_time(qr_end)) / 1000.0
            stage_seconds["batched_qr_including_stack"] = local_qr_seconds
            for block in range(self.operator.dim):
                row = self._local_qr_diagnostics(
                    batched_sketch[block], batched_triangular[block]
                )
                row["block"] = block
                row["block_filter_seconds"] = block_filter_seconds
                row["local_qr_seconds"] = local_qr_seconds
                local_bases.append(batched_basis[block])
                local_rows.append(row)
        stage_seconds["block_filter_matmat"] = block_filter_seconds
        stage_seconds["local_qr"] = local_qr_seconds
        del local_omegas, omega_parent
        stage_started = _stage_start(self.operator.phi)
        basis = torch.block_diag(*local_bases)
        stage_seconds["block_diagonal_basis_assembly"] = _stage_elapsed(
            self.operator.phi, stage_started
        )
        stage_started = _stage_start(self.operator.phi)
        sample, core, lift = release.build_block_nystrom_sample(
            self.operator.block_column_matmat,
            basis,
            (self.operator.block_size,) * self.operator.dim,
            (self.config.br_local_rank,) * self.operator.dim,
        )
        stage_seconds["global_nystrom_lift_and_core"] = _stage_elapsed(
            self.operator.phi, stage_started
        )
        if self._verify_local_orthogonality:
            stage_started = _stage_start(self.operator.phi)
            local_orthogonality_maxima: list[float] = []
            local_orthogonality_fro_sq = 0.0
            for local_basis in local_bases:
                local_gram = local_basis.T @ local_basis
                local_gram = 0.5 * (local_gram + local_gram.T)
                local_gram.diagonal().sub_(1.0)
                local_orthogonality_maxima.append(
                    float(torch.max(torch.abs(local_gram)).item())
                )
                local_fro = float(torch.linalg.vector_norm(local_gram).item())
                local_orthogonality_fro_sq += local_fro * local_fro
            orthogonality_max_abs: float | None = max(
                local_orthogonality_maxima, default=0.0
            )
            orthogonality_fro: float | None = math.sqrt(
                local_orthogonality_fro_sq
            )
            stage_seconds["blockwise_basis_orthogonality_check"] = _stage_elapsed(
                self.operator.phi, stage_started
            )
            orthogonality_certificate_mode = "verified_blockwise_full_gram"
        else:
            orthogonality_max_abs = None
            orthogonality_fro = None
            stage_seconds["blockwise_basis_orthogonality_check"] = 0.0
            orthogonality_certificate_mode = "trusted_qr_output_check_disabled"
        self._basis = basis
        self._sample, self._core = sample, core
        total_setup_seconds = _stage_elapsed(self.operator.phi, start)
        peak_memory = (
            int(torch.cuda.max_memory_allocated(self.operator.device))
            if self.operator.device.type == "cuda"
            else 0
        )
        self._setup_diagnostics = {
            "backend": "br_pcg",
            "order": self.operator.order,
            "block_count": self.operator.dim,
            "local_rank": self.config.br_local_rank,
            "total_rank": int(basis.shape[1]),
            "local_qr_backend": effective_qr_backend,
            "parallel_global_lift": (
                os.environ.get("BURGERS_BR_PARALLEL_LIFT", "0") == "1"
                and self.operator.device.type == "cuda"
            ),
            "automatic_shift_safety_factor": self._shift_safety_factor,
            "local_qr": local_rows,
            "lift": asdict(lift),
            "setup_seconds": total_setup_seconds,
            "stage_seconds": stage_seconds,
            "setup_peak_memory_bytes": peak_memory,
            "setup_peak_memory_increase_bytes": max(
                peak_memory - allocation_at_start, 0
            ),
            "basis_bytes": basis.numel() * basis.element_size(),
            "sample_bytes": sample.numel() * sample.element_size(),
            "core_bytes": core.numel() * core.element_size(),
            "basis_gram_bytes": 0,
            "basis_gram_materialized": False,
            "basis_orthogonality_verification_enabled": (
                self._verify_local_orthogonality
            ),
            "basis_orthogonality_certificate_mode": (
                orthogonality_certificate_mode
            ),
            "basis_orthogonality_max_abs": orthogonality_max_abs,
            "basis_orthogonality_fro": orthogonality_fro,
            "pipeline": "Q_i=qr(G_ii Omega_i); Y=GQ; W=Q^T Y; true Nystrom",
            "omega_layout": "release_fixed_width_32_gaussian_column_chunks",
            "preconditioner_variant": self.config.br_preconditioner,
        }
        return basis, sample, core

    def _br_factors(self, lambda_reg: float) -> Any:
        key = float(lambda_reg)
        if key in self._factor_cache:
            return self._factor_cache[key]
        release = load_br_release()
        basis, sample, core = self._ensure_br_sample()
        if self.config.br_preconditioner == "sample_core_ridge":
            # The sample-core release path represents exactly the same
            # H=Y W^dagger Y.T model, but pivot-screens a numerically singular
            # PSD W before building the ridge inverse.  Unlike CholeskyQR it
            # remains well defined when the requested BR rank exceeds the
            # numerically resolved range of GQ.
            factors = release.build_sample_core_ridge_preconditioner(
                sample,
                core,
                key,
            )
        else:
            initial_shift = (
                self._shift_safety_factor * _paper_nystrom_shift(sample)
                if self.config.br_initial_shift is None
                else float(self.config.br_initial_shift)
            )
            shift = initial_shift
            retry_errors: list[str] = []
            maximum_factor_attempts = 12
            factors = None
            reused_lambda_independent_base = False
            if self._stable_base_factors is not None:
                generator = torch.Generator(device=self.operator.device).manual_seed(
                    _derived_seed(self.config.seed, f"br-beta:{key:.17e}")
                )
                try:
                    factors = _retarget_beta_corrected_nystrom(
                        release,
                        self._stable_base_factors,
                        key,
                        inverse_iterations=self.config.inverse_iterations,
                        generator=generator,
                    )
                    reused_lambda_independent_base = True
                    factor_attempt = 1
                except (RuntimeError, FloatingPointError) as error:
                    retry_errors.append(
                        "lambda-independent base reuse failed: " + str(error)
                    )
            for factor_attempt in range(1, maximum_factor_attempts + 1):
                if factors is not None:
                    break
                generator = torch.Generator(device=self.operator.device).manual_seed(
                    _derived_seed(self.config.seed, f"br-beta:{key:.17e}")
                )
                try:
                    factors = release.build_stable_nystrom(
                        None,
                        basis,
                        key,
                        sample_matrix=sample,
                        core_matrix=core,
                        test_gram_matrix=None,
                        test_matrix_is_orthonormal=True,
                        test_gram_is_exact_identity=True,
                        initial_shift=shift,
                        ritz_inverse_iterations=self.config.inverse_iterations,
                        ritz_generator=generator,
                    )
                    break
                except (RuntimeError, FloatingPointError) as error:
                    message = str(error)
                    retryable = (
                        "CholeskyQR failed to produce an orthonormal basis" in message
                        or "Cholesky of X.T (G + nu I) X failed" in message
                        or "inverse iteration" in message
                        or "smallest Ritz" in message
                    )
                    if not retryable:
                        raise
                    retry_errors.append(message)
                    shift *= 10.0
            if factors is None:
                raise LinearSolveFailure(
                    "automatic Nystrom shift retry exhausted",
                    {
                        "backend": "br_pcg",
                        "stage": "stable_nystrom_factor",
                        "lambda_reg": key,
                        "initial_stabilization_shift": initial_shift,
                        "last_attempted_stabilization_shift": shift / 10.0,
                        "factor_attempts": maximum_factor_attempts,
                        "retry_errors": retry_errors,
                    },
                )
            if not reused_lambda_independent_base:
                self._stable_base_factors = factors
            self._factor_retry_diagnostics[key] = {
                "initial_stabilization_shift": initial_shift,
                "automatic_shift_safety_factor": self._shift_safety_factor,
                "factor_attempts": factor_attempt,
                "factor_retry_count": factor_attempt - 1,
                "factor_retry_errors": retry_errors,
                "reused_lambda_independent_base": reused_lambda_independent_base,
                "base_lambda_reg": (
                    None
                    if self._stable_base_factors is None
                    else float(self._stable_base_factors.lambda_reg)
                ),
                "shift_retained_in_small_denominator": bool(
                    getattr(factors, "shift_retained_in_small_denominator", False)
                ),
                "shifted_scale_estimate": float(
                    getattr(factors, "shifted_scale_estimate", float("nan"))
                ),
                "beta_shift_correction": float(
                    getattr(factors, "beta_shift_correction", float("nan"))
                ),
                "beta_floor": float(
                    getattr(factors, "beta_floor", float("nan"))
                ),
                "beta_correction": getattr(factors, "beta_correction", None),
                "preconditioner_coordinate": getattr(
                    factors, "preconditioner_coordinate", None
                ),
                "target_operator": getattr(factors, "target_operator", None),
                "factor_stage_seconds": getattr(
                    factors, "factor_stage_seconds", {}
                ),
            }
            if self.config.br_preconditioner_scale is not None:
                factors = replace(
                    factors,
                    preconditioner_scale=float(
                        self.config.br_preconditioner_scale
                    ),
                )
        self._factor_cache[key] = factors
        return factors

    def _apply_br_preconditioner(
        self, release: Any, factors: Any, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_br_preconditioner_fused(
            release, factors, self.config.br_preconditioner, value
        )

    def solve(self, rhs: torch.Tensor, lambda_reg: float, *, role: str) -> tuple[torch.Tensor, dict[str, Any]]:
        if rhs.ndim != 1 or rhs.numel() != self.operator.order:
            raise ValueError("right-hand side has incompatible shape")
        if rhs.dtype != self.operator.dtype or rhs.device != self.operator.device:
            raise ValueError("right-hand side has incompatible dtype/device")
        if not bool(torch.isfinite(rhs).all().item()):
            raise ValueError("right-hand side must be finite")
        if not math.isfinite(lambda_reg) or lambda_reg <= 0.0:
            raise ValueError("lambda_reg must be finite and positive")
        rhs_norm = float(torch.linalg.vector_norm(rhs).item())
        if rhs_norm == 0.0:
            return torch.zeros_like(rhs), {
                "backend": self.config.backend,
                "role": role,
                "lambda_reg": float(lambda_reg),
                "converged": True,
                "iterations": 0,
                "final_true_relative_residual": 0.0,
                "breakdown": None,
                "zero_rhs": True,
            }

        if self.config.backend == "direct":
            matrix = self._ensure_direct()
            try:
                shifted_matrix, solution, ridge_shift_seconds, elapsed = (
                    _direct_shift_and_solve(matrix, rhs, lambda_reg)
                )
            except RuntimeError as error:
                diagnostics = {
                    "backend": "direct",
                    "role": role,
                    "lambda_reg": float(lambda_reg),
                    "stage": "ridge_shift_or_solve",
                    "error": str(error),
                }
                raise LinearSolveFailure("direct ridge shift or solve failed", diagnostics) from error
            action_metrics = _action_residual_metrics(
                self.operator, solution, rhs, lambda_reg
            )
            dense_metrics = _dense_backward_metrics(shifted_matrix, solution, rhs)
            relative = action_metrics["true_relative_residual"]
            target_relative = max(
                self.config.rtol, self.config.atol / max(rhs_norm, torch.finfo(rhs.dtype).tiny)
            )
            residual_tolerance_satisfied = (
                math.isfinite(relative) and relative <= target_relative
            )
            accepted_inexact = bool(
                self.config.accept_inexact
                and not residual_tolerance_satisfied
                and bool(torch.isfinite(solution).all().item())
                and math.isfinite(relative)
            )
            converged = residual_tolerance_satisfied or accepted_inexact
            diagnostics = {
                "backend": "direct",
                "role": role,
                "lambda_reg": float(lambda_reg),
                "converged": converged,
                "residual_tolerance_satisfied": residual_tolerance_satisfied,
                "accepted_inexact": accepted_inexact,
                "iterations": 1,
                "final_true_relative_residual": relative,
                "breakdown": (
                    None
                    if converged
                    else (
                        "non-finite true relative residual"
                        if not math.isfinite(relative)
                        else "true relative residual exceeds tolerance"
                    )
                ),
                "solve_seconds": elapsed,
                "ridge_shift_seconds": ridge_shift_seconds,
                "rhs_norm": rhs_norm,
                "target_relative_residual": target_relative,
                **action_metrics,
                **dense_metrics,
            }
        else:
            release = load_br_release()
            factors = self._br_factors(lambda_reg)
            result = release.pcg(
                self.operator.matvec,
                rhs,
                float(lambda_reg),
                preconditioner_fused=lambda value: self._apply_br_preconditioner(
                    release, factors, value
                ),
                rtol=self.config.rtol,
                atol=self.config.atol,
                max_iter=self.config.max_iter,
                residual_refresh=self.config.residual_refresh,
                residual_gap_restart=self.config.residual_gap_restart,
            )
            best_x = getattr(result, "best_x", None)
            best_iteration = int(getattr(result, "best_iteration", 0))
            best_x_is_compatible = bool(
                isinstance(best_x, torch.Tensor)
                and best_x.shape == rhs.shape
                and best_x.dtype == rhs.dtype
                and best_x.device == rhs.device
            )
            best_x_is_finite = bool(
                best_x_is_compatible
                and bool(torch.isfinite(best_x).all().item())
            )
            accepted_breakdown_best = bool(
                self.config.accept_inexact
                and result.breakdown
                == "non-positive or non-finite p.T (G+lambda I) p"
                and best_iteration > 0
                and best_x_is_finite
            )
            solution = best_x if accepted_breakdown_best else result.x
            action_metrics = _action_residual_metrics(
                self.operator, solution, rhs, lambda_reg
            )
            returned_relative = action_metrics["true_relative_residual"]
            target_relative = max(
                self.config.rtol,
                self.config.atol
                / max(rhs_norm, torch.finfo(rhs.dtype).tiny),
            )
            residual_tolerance_satisfied = bool(
                math.isfinite(returned_relative)
                and returned_relative <= target_relative
            )
            release_converged = bool(result.converged)
            accepted_max_iter_inexact = bool(
                self.config.accept_inexact
                and not release_converged
                and result.breakdown is None
                and int(result.iterations) == int(self.config.max_iter)
                and bool(torch.isfinite(solution).all().item())
            )
            accepted_inexact = accepted_max_iter_inexact or accepted_breakdown_best
            diagnostics = {
                "backend": "br_pcg",
                "br_preconditioner": self.config.br_preconditioner,
                "role": role,
                "lambda_reg": float(lambda_reg),
                "converged": residual_tolerance_satisfied or accepted_inexact,
                "release_converged": release_converged,
                "residual_tolerance_satisfied": residual_tolerance_satisfied,
                "accepted_inexact": accepted_inexact,
                "accepted_max_iter_inexact": accepted_max_iter_inexact,
                "accepted_breakdown_best": accepted_breakdown_best,
                "iterations": int(result.iterations),
                "returned_iteration": (
                    best_iteration
                    if accepted_breakdown_best
                    else int(result.iterations)
                ),
                "best_iteration": best_iteration,
                "best_true_relative_residual": _json_safe_diagnostic_scalar(
                    getattr(result, "best_true_relative_residual", float("inf"))
                ),
                "best_true_residual_matvec_count": int(
                    getattr(result, "best_true_residual_matvec_count", 0)
                ),
                "matvec_count": int(result.matvec_count),
                "preconditioner_apply_count": int(result.preconditioner_apply_count),
                "preconditioner_seconds": float(result.preconditioner_seconds),
                "solve_seconds": float(result.elapsed_seconds),
                "final_true_relative_residual": returned_relative,
                "release_final_true_relative_residual": float(
                    result.final_true_relative_residual
                ),
                "breakdown": result.breakdown,
                "breakdown_pap": _json_safe_diagnostic_scalar(
                    getattr(result, "breakdown_pap", None)
                ),
                "breakdown_p_norm_l2": _json_safe_diagnostic_scalar(
                    getattr(result, "breakdown_p_norm_l2", None)
                ),
                "breakdown_ap_norm_l2": _json_safe_diagnostic_scalar(
                    getattr(result, "breakdown_ap_norm_l2", None)
                ),
                "breakdown_relative_curvature": _json_safe_diagnostic_scalar(
                    getattr(result, "breakdown_relative_curvature", None)
                ),
                "rhs_norm": rhs_norm,
                "target_relative_residual": target_relative,
                "true_residual_iterations": list(result.true_residual_iterations),
                "true_relative_residuals": list(result.true_residual_history),
                "recursive_relative_residuals": list(
                    result.recursive_residual_history
                ),
                **action_metrics,
            }
            if self.config.br_preconditioner == "sample_core_ridge":
                diagnostics.update(
                    {
                        "preconditioner_input_rank": int(factors.input_rank),
                        "preconditioner_retained_rank": int(factors.rank),
                        "preconditioner_core_tolerance": float(
                            factors.core_tolerance_used
                        ),
                        "preconditioner_screening_attempts": int(
                            factors.screening_attempts
                        ),
                        "preconditioner_refinement_apply_count": int(
                            factors.refinement_apply_count
                        ),
                        "preconditioner_refinement_step_count": int(
                            factors.refinement_step_count
                        ),
                    }
                )
            else:
                diagnostics.update(
                    {
                        "preconditioner_scale": float(
                            factors.preconditioner_scale
                        ),
                        "stabilization_shift": float(
                            factors.stabilization_shift
                        ),
                        "preconditioner_jitter": float(
                            factors.preconditioner_jitter
                        ),
                        "scale_rayleigh_residual": float(
                            factors.scale_rayleigh_residual
                        ),
                        **self._factor_retry_diagnostics.get(float(lambda_reg), {}),
                    }
                )
        if not bool(torch.isfinite(solution).all().item()):
            diagnostics["converged"] = False
            diagnostics["accepted_inexact"] = False
            diagnostics["breakdown"] = "non-finite solution"
        if not diagnostics["converged"]:
            raise LinearSolveFailure(
                f"{self.config.backend} failed for {role}", diagnostics
            )
        return solution, diagnostics

    def solve_many(
        self,
        rhs_matrix: torch.Tensor,
        lambda_reg: float,
        roles: Sequence[str],
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Solve several systems with one Gram matrix and one shift.

        Direct uses one multi-right-hand-side ``torch.linalg.solve`` call.
        BR-PCG solves the columns independently while reusing the cached block
        sample and the same shifted Nystrom factors.
        """

        if rhs_matrix.ndim != 2 or rhs_matrix.shape[0] != self.operator.order:
            raise ValueError("right-hand-side matrix has incompatible shape")
        role_names = tuple(roles)
        if len(role_names) != rhs_matrix.shape[1] or not role_names:
            raise ValueError("roles must contain one entry per right-hand side")
        if any(not isinstance(role, str) or not role for role in role_names):
            raise ValueError("all solve roles must be nonempty strings")
        if (
            rhs_matrix.dtype != self.operator.dtype
            or rhs_matrix.device != self.operator.device
        ):
            raise ValueError("right-hand-side matrix has incompatible dtype/device")
        if not bool(torch.isfinite(rhs_matrix).all().item()):
            raise ValueError("right-hand-side matrix must be finite")
        if not math.isfinite(lambda_reg) or lambda_reg <= 0.0:
            raise ValueError("lambda_reg must be finite and positive")

        if self.config.backend == "br_pcg":
            solutions: list[torch.Tensor] = []
            diagnostics: list[dict[str, Any]] = []
            for column, role in enumerate(role_names):
                try:
                    solution, row = self.solve(
                        rhs_matrix[:, column], lambda_reg, role=role
                    )
                except LinearSolveFailure as error:
                    failed_row = dict(error.diagnostics)
                    failed_row["column"] = column
                    aggregate = {
                        "backend": "br_pcg",
                        "lambda_reg": float(lambda_reg),
                        "failed_column": column,
                        "failed_role": role,
                        "rhs_diagnostics": diagnostics + [failed_row],
                        "not_attempted_roles": list(role_names[column + 1 :]),
                    }
                    raise LinearSolveFailure(
                        f"br_pcg failed for column {column} ({role})", aggregate
                    ) from error
                row = dict(row)
                row["column"] = column
                diagnostics.append(row)
                solutions.append(solution)
            return torch.stack(solutions, dim=1), diagnostics

        rhs_norms = torch.linalg.vector_norm(rhs_matrix, dim=0)
        zero_rhs = rhs_norms == 0.0
        if bool(zero_rhs.all().item()):
            diagnostics = [
                {
                    "backend": "direct",
                    "role": role,
                    "column": column,
                    "lambda_reg": float(lambda_reg),
                    "converged": True,
                    "iterations": 0,
                    "final_true_relative_residual": 0.0,
                    "target_relative_residual": max(
                        self.config.rtol,
                        self.config.atol / torch.finfo(rhs_matrix.dtype).tiny,
                    ),
                    "breakdown": None,
                    "zero_rhs": True,
                    "rhs_norm": 0.0,
                    "shared_multi_rhs_solve": False,
                    "rhs_count": len(role_names),
                }
                for column, role in enumerate(role_names)
            ]
            return torch.zeros_like(rhs_matrix), diagnostics

        matrix = self._ensure_direct()
        try:
            (
                shifted_matrix,
                solution_matrix,
                ridge_shift_seconds,
                elapsed,
            ) = _direct_shift_and_solve(
                matrix,
                rhs_matrix,
                lambda_reg,
            )
        except RuntimeError as error:
            diagnostics = [
                {
                    "backend": "direct",
                    "role": role,
                    "column": column,
                    "lambda_reg": float(lambda_reg),
                    "converged": False,
                    "iterations": 0,
                    "breakdown": "direct ridge shift or solve failed",
                    "stage": "ridge_shift_or_solve",
                    "error": str(error),
                    "zero_rhs": bool(zero_rhs[column].item()),
                    "rhs_norm": float(rhs_norms[column].item()),
                    "shared_multi_rhs_solve": True,
                    "rhs_count": len(role_names),
                }
                for column, role in enumerate(role_names)
            ]
            aggregate = {
                "backend": "direct",
                "lambda_reg": float(lambda_reg),
                "failed_columns": list(range(len(role_names))),
                "rhs_diagnostics": diagnostics,
            }
            raise LinearSolveFailure(
                "direct multi-RHS ridge shift or solve failed", aggregate
            ) from error
        gram_action_matrix = self.operator.matmat(solution_matrix)
        ridge_action_matrix = float(lambda_reg) * solution_matrix
        residual_matrix = rhs_matrix - gram_action_matrix - ridge_action_matrix
        residual_norms = torch.linalg.vector_norm(residual_matrix, dim=0)
        dense_residual_matrix = rhs_matrix - shifted_matrix @ solution_matrix
        dense_residual_l2 = torch.linalg.vector_norm(dense_residual_matrix, dim=0)
        dense_residual_linf = torch.linalg.vector_norm(
            dense_residual_matrix, ord=float("inf"), dim=0
        )
        rhs_linf = torch.linalg.vector_norm(
            rhs_matrix, ord=float("inf"), dim=0
        )
        solution_linf = torch.linalg.vector_norm(
            solution_matrix, ord=float("inf"), dim=0
        )
        shifted_matrix_linf = float(
            torch.linalg.matrix_norm(shifted_matrix, ord=float("inf")).item()
        )
        gram_action_norms = torch.linalg.vector_norm(gram_action_matrix, dim=0)
        ridge_action_norms = torch.linalg.vector_norm(ridge_action_matrix, dim=0)
        solution_norms = torch.linalg.vector_norm(solution_matrix, dim=0)
        diagnostics = []
        failed_columns: list[int] = []
        finite_columns = torch.isfinite(solution_matrix).all(dim=0)
        for column, role in enumerate(role_names):
            rhs_norm = float(rhs_norms[column].item())
            normalization = max(rhs_norm, torch.finfo(rhs_matrix.dtype).tiny)
            relative = float(residual_norms[column].item()) / normalization
            target_relative = max(
                self.config.rtol, self.config.atol / normalization
            )
            finite_solution = bool(finite_columns[column].item())
            action_denominator = max(
                rhs_norm
                + float(gram_action_norms[column].item())
                + float(ridge_action_norms[column].item()),
                torch.finfo(rhs_matrix.dtype).tiny,
            )
            dense_backward_denominator = max(
                shifted_matrix_linf * float(solution_linf[column].item())
                + float(rhs_linf[column].item()),
                torch.finfo(rhs_matrix.dtype).tiny,
            )
            residual_tolerance_satisfied = (
                finite_solution
                and math.isfinite(relative)
                and relative <= target_relative
            )
            accepted_inexact = bool(
                self.config.accept_inexact
                and not residual_tolerance_satisfied
                and finite_solution
                and math.isfinite(relative)
            )
            converged = residual_tolerance_satisfied or accepted_inexact
            if not converged:
                failed_columns.append(column)
            diagnostics.append(
                {
                    "backend": "direct",
                    "role": role,
                    "column": column,
                    "lambda_reg": float(lambda_reg),
                    "converged": converged,
                    "residual_tolerance_satisfied": residual_tolerance_satisfied,
                    "accepted_inexact": accepted_inexact,
                    "iterations": 0 if bool(zero_rhs[column].item()) else 1,
                    "final_true_relative_residual": relative,
                    "target_relative_residual": target_relative,
                    "breakdown": (
                        None
                        if converged
                        else (
                            "non-finite solution"
                            if not finite_solution
                            else (
                                "non-finite true relative residual"
                                if not math.isfinite(relative)
                                else "true relative residual exceeds tolerance"
                            )
                        )
                    ),
                    "solve_seconds": elapsed,
                    "ridge_shift_seconds": ridge_shift_seconds,
                    "rhs_norm": rhs_norm,
                    "zero_rhs": bool(zero_rhs[column].item()),
                    "shared_multi_rhs_solve": True,
                    "rhs_count": len(role_names),
                    "absolute_residual_l2": float(residual_norms[column].item()),
                    "solution_norm_l2": float(solution_norms[column].item()),
                    "gram_action_norm_l2": float(
                        gram_action_norms[column].item()
                    ),
                    "ridge_action_norm_l2": float(
                        ridge_action_norms[column].item()
                    ),
                    "true_relative_residual": relative,
                    "actionwise_backward_error_l2": float(
                        residual_norms[column].item()
                    )
                    / action_denominator,
                    "dense_absolute_residual_l2": float(
                        dense_residual_l2[column].item()
                    ),
                    "dense_absolute_residual_linf": float(
                        dense_residual_linf[column].item()
                    ),
                    "dense_relative_residual_l2": float(
                        dense_residual_l2[column].item()
                    )
                    / normalization,
                    "dense_normwise_backward_error_linf": float(
                        dense_residual_linf[column].item()
                    )
                    / dense_backward_denominator,
                    "shifted_matrix_norm_linf": shifted_matrix_linf,
                }
            )
        if failed_columns:
            aggregate = {
                "backend": "direct",
                "lambda_reg": float(lambda_reg),
                "failed_columns": failed_columns,
                "failed_roles": [role_names[index] for index in failed_columns],
                "rhs_diagnostics": diagnostics,
            }
            raise LinearSolveFailure(
                "direct multi-RHS solve failed the true-residual contract",
                aggregate,
            )
        return solution_matrix, diagnostics

    def setup_diagnostics(self) -> dict[str, Any]:
        return dict(self._setup_diagnostics)
