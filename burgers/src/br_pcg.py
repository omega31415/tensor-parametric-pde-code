"""Iterative solvers and Cholesky-only Nystrom preconditioners.

The raw and locally filtered block bases select structured test spaces.  They
are not themselves Nystrom approximations: a global lift is still required.
For a block-diagonal test matrix Q, :func:`build_block_nystrom_sample`
evaluates that lift block by block so structural zeros do not turn into dense
work.  :func:`build_paired_block_test_bases` constructs ``orth(Omega_i)`` and
``orth(G_ii Omega_i)`` from the same Gaussian draws for controlled comparisons.

When bases ``S_i`` for the theorem-specific spaces
``range(G_ii E_{alpha_i})`` are available, use
:func:`build_alpha_aware_block_range_basis`.  It includes every ``S_i``
exactly and sketches only the compressed diagonal block
``(I-S_i S_i.T) G_ii (I-S_i S_i.T)``.  The returned block-diagonal basis must
still be passed through the same global true-Nystrom lift; it is not a local
Rayleigh--Ritz approximation.  If the certified compressed coupling
``C=S K S.T`` is also available, :func:`build_alpha_aware_nystrom_sample`
performs this true lift without a dense global Gram action.  The existing
``*_J.pth`` files do not provide
the ``E_{alpha_i}`` metadata needed to certify ``S_i``, so their experiment
runners intentionally continue to use the full-block Raw/Filtered builders.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Callable, Optional, Sequence, Tuple, Union
import warnings

import torch


Tensor = torch.Tensor
MatMat = Callable[[Tensor], Tensor]
BlockMatMat = Callable[[int, Tensor], Tensor]


@dataclass
class BlockRangeDiagnostics:
    requested_ranks: Tuple[int, ...]
    effective_ranks: Tuple[int, ...]
    block_matmat_count: int
    local_multiply_work: int
    block_matmat_seconds: float
    orthogonalization_seconds: float
    setup_seconds: float

    @property
    def setup_time(self) -> float:
        return self.setup_seconds


@dataclass
class AlphaAwareBlockRangeDiagnostics:
    """Diagnostics for the theorem-aware block range construction.

    ``alpha_ranks`` count the deterministic columns that are included from
    ``S_i = range(G_ii E_{alpha_i})``.  ``complement_effective_ranks`` count
    only the random compressed-block columns.  Their sums are the block ranks
    required by :func:`build_block_nystrom_sample`.
    """

    block_sizes: Tuple[int, ...]
    alpha_ranks: Tuple[int, ...]
    requested_random_ranks: Tuple[int, ...]
    complement_effective_ranks: Tuple[int, ...]
    effective_ranks: Tuple[int, ...]
    block_matmat_count: int
    local_multiply_work: int
    projection_work: int
    block_matmat_seconds: float
    orthogonalization_seconds: float
    setup_seconds: float
    max_orthogonality_error: float

    @property
    def setup_time(self) -> float:
        return self.setup_seconds


@dataclass
class AlphaAwareSampleDiagnostics:
    """Work counters for a lift that explicitly uses ``C = S K S.T``.

    The counters cover only the lift after certified ``S_i`` bases and the
    compressed coupling matrix ``K`` have been supplied.  Recovering or
    certifying those model-specific objects is deliberately excluded.
    """

    diagonal_block_matmat_count: int
    coupling_matmat_count: int
    sampled_columns: int
    diagonal_sample_work: int
    compressed_coupling_work: int
    structured_core_work: int
    theorem_structured_work: int
    generic_block_sample_work: int
    generic_block_core_work: int
    dense_global_sample_work: int
    dense_global_core_work: int
    diagonal_sample_seconds: float
    compressed_coupling_seconds: float
    structured_core_seconds: float
    elapsed_seconds: float

    @property
    def generic_to_theorem_work_ratio(self) -> float:
        generic = self.generic_block_sample_work + self.generic_block_core_work
        return generic / max(self.theorem_structured_work, 1)

    @property
    def dense_to_theorem_work_ratio(self) -> float:
        dense = self.dense_global_sample_work + self.dense_global_core_work
        return dense / max(self.theorem_structured_work, 1)


@dataclass
class BlockSampleDiagnostics:
    """Cost counters for a sparsity-aware global block lift."""

    block_matmat_count: int
    sampled_columns: int
    structured_multiply_work: int
    dense_multiply_work: int
    core_multiply_work: int
    block_matmat_seconds: float
    core_seconds: float
    elapsed_seconds: float

    @property
    def dense_to_structured_ratio(self) -> float:
        return self.dense_multiply_work / max(self.structured_multiply_work, 1)


@dataclass
class NystromFactors:
    """Cholesky-only factors for the PCG.pdf (5.3) preconditioner.

    ``sample_factor`` is the ENGD-style factor

        B = (G + nu I) X [X.T (G + nu I) X]^{-1/2}.

    CholeskyQR2 produces an orthonormal ``range_basis`` U and a coordinate
    matrix S with ``B B.T = U S U.T``.  The numerical shift is removed in
    coordinates, and (5.3) is applied to ``U (S - nu I) U.T``.  The default
    scale is a Rayleigh estimate obtained by inverse iteration with the final
    denominator Cholesky factor; optional bisection is diagnostic only.
    """

    sample_factor: Tensor
    range_basis: Tensor
    shifted_coordinate_matrix: Tensor
    corrected_coordinate_matrix: Tensor
    core_cholesky: Tensor
    lambda_reg: float
    inverse_regularization: float
    preconditioner_jitter: float
    stabilization_shift: float
    shifted_ritz_lower: float
    shifted_ritz_upper: float
    corrected_ritz_lower: float
    corrected_ritz_upper: float
    certified_tail_scale: float
    scale_estimate: float
    scale_rayleigh_residual: float
    scale_inverse_iterations: int
    preconditioner_scale: float
    exact_capture: bool
    sketch_rank: int
    cholesky_attempts: int
    core_cholesky_attempts: int
    cholesky_qr_passes: int
    orthogonality_error: float
    ritz_bisection_steps: int
    matmat_count: int
    setup_seconds: float

    @property
    def basis(self) -> Tensor:
        """Compatibility alias for the low-rank sample factor B."""

        return self.sample_factor

    @property
    def shift(self) -> float:
        return self.stabilization_shift

    @property
    def nu(self) -> float:
        """Numerical shift used only in the stabilized Nystrom sample."""

        return self.stabilization_shift

    @property
    def zeta(self) -> float:
        """Extra diagonal jitter used only by the inverse small system."""

        return self.preconditioner_jitter

    @property
    def setup_time(self) -> float:
        return self.setup_seconds


@dataclass
class ActiveCouplingSpace:
    r"""A block-diagonal active space for ``C = S0 K S0.T``.

    ``local_bases[i]`` spans retained left singular directions of block row
    ``K(i,:)`` lifted through ``source_block_bases[i]``.  For an exact space,
    ``C = P_B C P_B``.  With truncated block ranks, ``eta_c_double`` is the
    theorem-relevant certificate

    .. math::

       \eta_C = \|(I-P_B)C(I-P_B)\|_2.

    ``coupling_projection_error`` is the stronger, generally larger
    ``||C-P_B C P_B||_2``.  It is needed when an implementation replaces the
    full coupling action by its projected action; it is not needed by the
    shorted-residual bound when the true global lift ``Y=GQ`` is used.
    """

    source_block_bases: Tuple[Tensor, ...]
    source_basis: Tensor
    coupling_core: Tensor
    local_coordinate_bases: Tuple[Tensor, ...]
    local_bases: Tuple[Tensor, ...]
    basis: Tensor
    block_sizes: Tuple[int, ...]
    source_ranks: Tuple[int, ...]
    requested_ranks: Tuple[int, ...]
    numerical_ranks: Tuple[int, ...]
    retained_ranks: Tuple[int, ...]
    eta_c_double: float
    coupling_projection_error: float
    exact_coupling_capture: bool
    rank_tolerance: float
    setup_seconds: float

    @property
    def eta_c(self) -> float:
        """Compatibility shorthand for the double-sided certificate."""

        return self.eta_c_double

    @property
    def setup_time(self) -> float:
        return self.setup_seconds

    def apply_coupling(self, value: Tensor) -> Tensor:
        """Apply the full certified coupling ``S0 K S0.T``."""

        _validate_floating_tensor(value, "coupling input")
        if value.ndim not in (1, 2) or value.shape[0] != self.source_basis.shape[0]:
            raise ValueError("coupling input has incompatible shape")
        is_vector = value.ndim == 1
        rhs = value[:, None] if is_vector else value
        result = self.source_basis @ (
            self.coupling_core @ (self.source_basis.T @ rhs)
        )
        return result[:, 0] if is_vector else result


@dataclass
class TrueNystromFactor:
    r"""Unshifted factor ``B`` of a true Nyström model ``H=B B.T``."""

    factor: Tensor
    sample: Tensor
    core_matrix: Tensor
    sketch_rank: int
    retained_rank: int
    factorization: str
    eigenvalue_tolerance: float
    discarded_sample_norm: float
    discarded_model_norm: float
    setup_seconds: float

    @property
    def basis(self) -> Tensor:
        return self.factor

    @property
    def test_rank(self) -> int:
        return self.sketch_rank

    @property
    def setup_time(self) -> float:
        return self.setup_seconds


@dataclass
class NystromRidgePreconditioner:
    r"""Factors for ``lambda (B B.T + lambda I)^{-1}``.

    Only the small matrix ``B.T B + lambda I`` is factorized.  The same
    unshifted Nyström model can therefore be reused for multiple ridge
    parameters without rebuilding ``B``.
    """

    factor: Tensor
    core_matrix: Tensor
    core_cholesky: Tensor
    lambda_reg: float
    rank: int
    setup_seconds: float

    @property
    def setup_time(self) -> float:
        return self.setup_seconds

    def apply(self, value: Tensor) -> Tensor:
        return apply_with_inner(self, value)[0]

    def apply_and_inner(self, value: Tensor) -> tuple[Tensor, Tensor]:
        return apply_with_inner(self, value)

    def __call__(self, value: Tensor) -> Tensor:
        return self.apply(value)


@dataclass
class LocalFrobeniusCertificate:
    r"""A no-eigendecomposition certificate for a local shorted residual.

    For a symmetric positive-semidefinite block ``A`` and any full-rank
    coordinate matrix ``Q``, this describes

    ``E = A - A Q (Q.T A Q)^{-1} Q.T A``.

    ``frobenius_residual`` is ``||E||_F``.  The computation uses only matrix
    products, a Cholesky factorization of ``Q.T A Q``, and triangular solves.
    """

    rank: int
    block_frobenius_norm: float
    squared_frobenius_residual: float
    frobenius_residual: float
    raw_frobenius_residual: float
    solve_residual_norm: float
    solve_residual_inflation: float
    roundoff_inflation: float
    inverse_norm_upper_bound: float
    inverse_bound_residual_norm: float
    inverse_bound_residual_upper: float
    inverse_bound_mode: str
    trace_residual: float
    core_matrix: Tensor
    core_cholesky: Tensor
    setup_seconds: float


@dataclass
class FrobeniusAdaptiveBRDiagnostics:
    """Diagnostics for the Frobenius-certified adaptive block range."""

    block_sizes: Tuple[int, ...]
    local_bases: Tuple[Tensor, ...]
    local_ranks: Tuple[int, ...]
    consumed_draw_columns: Tuple[int, ...]
    frobenius_residuals: Tuple[float, ...]
    raw_frobenius_residuals: Tuple[float, ...]
    solve_residual_inflations: Tuple[float, ...]
    roundoff_inflations: Tuple[float, ...]
    inverse_bound_residuals: Tuple[float, ...]
    inverse_bound_modes: Tuple[str, ...]
    local_budgets: Tuple[float, ...]
    certificate: float
    certified_condition_upper_bound: float
    certified: bool
    stop_reason: str
    lambda_reg: float
    target_condition_number: float
    total_error_budget: float
    total_rank: int
    uniform_rank_upper_bound: int
    filtered_matmat_count: int
    certificate_matmat_count: int
    filtered_multiply_work: int
    certificate_multiply_work: int
    filtering_seconds: float
    orthogonalization_seconds: float
    certificate_seconds: float
    setup_seconds: float

    @property
    def effective_ranks(self) -> Tuple[int, ...]:
        """Compatibility alias used by the structured block lift."""

        return self.local_ranks

    @property
    def setup_time(self) -> float:
        return self.setup_seconds

    @property
    def fallback_to_cg(self) -> bool:
        """Whether a caller should reject the uncertified model."""

        return not self.certified


@dataclass
class SampleCoreRidgePreconditioner:
    r"""Cholesky-only representation of ``lambda(H+lambda I)^{-1}``.

    Here ``H=Y W^{-1} Y.T``.  After an unshifted pivoted-Cholesky screen,
    retained coordinates are energy-normalized by triangular solves:
    if ``W=L L.T``, then ``B=Y L^{-T}`` and exactly ``H=B B.T``.
    This is a coordinate change, not a spectral truncation or ridge shift.
    A numerically singular PSD ``W`` is reduced to a positive principal
    subset; no SVD or eigensolver is used.
    """

    sample: Tensor
    core_matrix: Tensor
    normal_matrix: Tensor
    normal_scaling: Tensor
    balanced_normal_matrix: Tensor
    normal_cholesky: Tensor
    lambda_reg: float
    input_rank: int
    rank: int
    retained_indices: Tuple[int, ...]
    core_tolerance_used: float
    screening_attempts: int
    max_refinement_steps: int
    refinement_trigger: float
    refinement_apply_count: int
    refinement_step_count: int
    setup_seconds: float

    @property
    def setup_time(self) -> float:
        return self.setup_seconds

    def apply(self, value: Tensor) -> Tensor:
        return apply_sample_core_with_inner(self, value)[0]

    def apply_and_inner(self, value: Tensor) -> tuple[Tensor, Tensor]:
        return apply_sample_core_with_inner(self, value)

    def __call__(self, value: Tensor) -> Tensor:
        return self.apply(value)


@dataclass
class NystromEffectiveDimensionCertificate:
    r"""No-SVD rank certificate for a true Nystr枚m model.

    In exact arithmetic,

    ``effective_dimension = tr(H (H + lambda I)^-1)``,

    where ``H=Y W^{-1}Y.T`` is the model stored by a
    :class:`SampleCoreRidgePreconditioner`.  The floating implementation also
    reports a conservative lower bound obtained from a Neumann-certified
    small-core solve.  If every requested column survived the unshifted
    pivoted-Cholesky screen and

    ``requested_rank <= 3 * effective_dimension_lower_bound``,

    then the requested block rank is no larger than the standard global
    Gaussian Nystr枚m sufficient rank

    ``min(rank(G), 2 ceil(1.5 d_eff(G,lambda)) + 1)``.
    """

    requested_rank: int
    input_rank: int
    retained_rank: int
    all_requested_columns_retained: bool
    effective_dimension: float
    effective_dimension_lower_bound: float
    certificate_mode: str
    solve_residual_norm: float
    inverse_bound_residual_norm: float
    inverse_bound_residual_upper: float
    inverse_norm_upper_bound: float
    trace_error_upper_bound: float
    same_rank_as_global_certified: bool
    global_rank_bound_certified: bool
    global_rank_additive_overhead: int
    rank_margin: float
    setup_seconds: float


@dataclass
class DiagonalFusionMajorantCertificate:
    r"""Certificate for ``G <= diag(a_i G_ii)`` from a compressed carrier.

    The exact input model is

    ``G = D + S K S.T``,

    where ``D=diag(G_ii)`` and ``S=diag(S_i)``.  ``normalized_core`` is the
    restriction of ``D^{-1/2} S K S.T D^{-1/2}`` to its carrier range.
    A successful Cholesky test of

    ``diag((a_i-1) I) - normalized_core``

    proves the advertised diagonal Loewner majorant without an SVD or an
    eigendecomposition.
    """

    coefficients: Tuple[float, ...]
    block_carrier_ranks: Tuple[int, ...]
    normalized_core: Tensor
    certified: bool
    cholesky_minimum_diagonal: float
    objective_upper_bound: float
    bisection_steps: int
    setup_seconds: float


@dataclass
class FusionCertifiedBRResult:
    r"""Combined deterministic condition-number and rank audit for BR/Raw."""

    universal_sum_error_bound: float
    selected_error_bound: float
    selected_error_bound_kind: str
    certified_condition_upper_bound: float
    condition_target: float
    condition_certified: bool
    rank_certificate: NystromEffectiveDimensionCertificate
    same_rank_as_global_certified: bool
    global_rank_bound_certified: bool
    global_rank_additive_overhead: int
    rank_overhead_accepted: bool
    fully_certified: bool


@dataclass
class RayleighRitzFactors:
    """Factors for the legacy Rayleigh--Ritz/Galerkin baseline."""

    basis: Tensor
    core_cholesky: Tensor
    lambda_reg: float
    core_regularization: float
    tail_scale: float
    sketch_rank: int
    cholesky_attempts: int
    matmat_count: int
    setup_seconds: float

    @property
    def setup_time(self) -> float:
        return self.setup_seconds


@dataclass
class PCGResult:
    x: Tensor
    recursive_residual_history: list[float]
    true_residual_iterations: list[int]
    true_residual_matvec_counts: list[int]
    true_residual_history: list[float]
    converged: bool
    iterations: int
    matvec_count: int
    preconditioner_apply_count: int
    preconditioner_seconds: float
    elapsed_seconds: float
    final_true_relative_residual: float
    breakdown: Optional[str]
    # Backward-compatible optional fields: older callers can still construct
    # PCGResult with the original positional/keyword arguments.  ``best_x`` is
    # selected only among iterates whose true residual was freshly evaluated.
    best_x: Optional[Tensor] = None
    best_iteration: int = 0
    best_true_relative_residual: float = math.inf
    best_true_residual_matvec_count: int = 0
    breakdown_pap: Optional[float] = None
    breakdown_p_norm_l2: Optional[float] = None
    breakdown_ap_norm_l2: Optional[float] = None
    breakdown_relative_curvature: Optional[float] = None

    @property
    def preconditioner_time(self) -> float:
        return self.preconditioner_seconds

    @property
    def solve_time(self) -> float:
        return self.elapsed_seconds

    @property
    def elapsed(self) -> float:
        """Compatibility alias for total solver wall time."""

        return self.elapsed_seconds

    @property
    def residual_history(self) -> list[float]:
        """Compatibility alias for freshly recomputed relative residuals."""

        return self.true_residual_history

    @property
    def residual_iterations(self) -> list[int]:
        return self.true_residual_iterations

    @property
    def residual_matvec_counts(self) -> list[int]:
        return self.true_residual_matvec_counts


def generate_projection_matrix(
    n: int,
    m: int,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
    method: str = "gaussian",
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Generate a Gaussian or sparse test matrix."""

    if not 0 < m <= n:
        raise ValueError(f"projection dimension must satisfy 0 < m <= n; got {m}, {n}")
    if method == "gaussian":
        return torch.randn(n, m, device=device, dtype=dtype, generator=generator) / math.sqrt(m)
    if method == "sparse":
        probability = torch.full((n, m), 1.0 / 3.0, device=device, dtype=dtype)
        mask = torch.bernoulli(probability, generator=generator)
        signs = torch.sign(torch.randn(n, m, device=device, dtype=dtype, generator=generator))
        return math.sqrt(3.0 / m) * mask * signs
    raise ValueError("method must be 'gaussian' or 'sparse'")


def _validate_floating_tensor(value: Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor) or not value.dtype.is_floating_point:
        raise TypeError(f"{name} must be a floating-point torch.Tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _orthonormalize(value: Tensor, tolerance: Optional[float] = None) -> Tensor:
    """Thin QR followed by rank revelation on its small triangular factor."""

    _validate_floating_tensor(value, "range sketch")
    if value.ndim != 2 or value.shape[1] == 0:
        raise ValueError("range sketch must be two-dimensional with at least one column")
    if value.shape[1] > value.shape[0]:
        raise ValueError("range sketch cannot have more columns than rows")
    q, r = torch.linalg.qr(value, mode="reduced")
    left, singular_values, _ = torch.linalg.svd(r, full_matrices=False)
    if tolerance is None:
        scale = (
            float(singular_values[0].item())
            if singular_values.numel()
            else 0.0
        )
        tolerance = (
            torch.finfo(value.dtype).eps
            * max(value.shape)
            * max(scale, torch.finfo(value.dtype).tiny)
        )
    effective_rank = int((singular_values > tolerance).sum().item())
    if effective_rank == 0:
        return value.new_zeros((value.shape[0], 0))
    return q @ left[:, :effective_rank]


def _pivoted_cholesky_psd_indices(
    matrix: Tensor,
    *,
    diagonal_tolerance: float,
) -> Tensor:
    """Return a positive principal subset using diagonal-pivoted Cholesky.

    This is deliberately a small-core helper.  It is used both for column
    screening of a Gram matrix and for a semidefinite Nystr枚m core.  The
    returned indices are ordered by the pivots.  A negative Schur-complement
    diagonal beyond roundoff is treated as evidence that the input is not
    positive semidefinite.
    """

    _validate_floating_tensor(matrix, "pivoted Cholesky matrix")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("pivoted Cholesky matrix must be square")
    if not math.isfinite(float(diagonal_tolerance)) or diagonal_tolerance < 0.0:
        raise ValueError("diagonal_tolerance must be finite and nonnegative")
    size = int(matrix.shape[0])
    if size == 0:
        return torch.empty(0, dtype=torch.long, device=matrix.device)

    eps = torch.finfo(matrix.dtype).eps
    symmetric = 0.5 * (matrix + matrix.T)
    scale = max(
        float(torch.max(torch.abs(torch.diagonal(symmetric))).item()),
        torch.finfo(matrix.dtype).tiny,
    )
    symmetry_error = float(torch.linalg.vector_norm(matrix - matrix.T).item())
    if symmetry_error > 100.0 * eps * max(size, 1) * max(
        float(torch.linalg.vector_norm(matrix).item()), scale
    ):
        raise ValueError("pivoted Cholesky matrix must be symmetric")

    permutation = torch.arange(size, dtype=torch.long, device=matrix.device)
    residual_diagonal = torch.diagonal(symmetric).clone()
    factor = matrix.new_zeros((size, size))
    negative_tolerance = max(
        float(diagonal_tolerance),
        100.0 * eps * max(size, 1) * scale,
    )
    rank = 0
    for column in range(size):
        relative_pivot = int(
            torch.argmax(residual_diagonal[column:]).item()
        )
        pivot = column + relative_pivot
        pivot_value = float(residual_diagonal[pivot].item())
        if pivot_value <= diagonal_tolerance:
            minimum_remaining = float(
                torch.min(residual_diagonal[column:]).item()
            )
            if minimum_remaining < -negative_tolerance:
                raise ValueError("pivoted Cholesky matrix is not positive semidefinite")
            break

        if pivot != column:
            saved_index = permutation[column].clone()
            permutation[column] = permutation[pivot]
            permutation[pivot] = saved_index
            saved_diagonal = residual_diagonal[column].clone()
            residual_diagonal[column] = residual_diagonal[pivot]
            residual_diagonal[pivot] = saved_diagonal
            if column:
                saved_row = factor[column, :column].clone()
                factor[column, :column] = factor[pivot, :column]
                factor[pivot, :column] = saved_row

        diagonal = torch.sqrt(torch.clamp(residual_diagonal[column], min=0.0))
        if float(diagonal.item()) == 0.0:
            break
        factor[column, column] = diagonal
        rank = column + 1
        if column + 1 == size:
            continue
        column_entries = symmetric[
            permutation[column + 1 :], permutation[column]
        ]
        if column:
            column_entries = column_entries - (
                factor[column + 1 :, :column] @ factor[column, :column]
            )
        new_entries = column_entries / diagonal
        factor[column + 1 :, column] = new_entries
        residual_diagonal[column + 1 :] -= new_entries * new_entries

        minimum_residual = float(
            torch.min(residual_diagonal[column + 1 :]).item()
        )
        if minimum_residual < -negative_tolerance:
            raise ValueError("pivoted Cholesky matrix is not positive semidefinite")
        residual_diagonal[column + 1 :] = torch.clamp(
            residual_diagonal[column + 1 :], min=0.0
        )
    return permutation[:rank]


def _positive_principal_subspace_size_no_svd(
    matrix: Tensor,
    *,
    diagonal_tolerance: float,
) -> int:
    r"""Return a certified SPD principal-submatrix size of a symmetric matrix.

    Unlike :func:`_pivoted_cholesky_psd_indices`, the full input may be
    indefinite.  Symmetric diagonal pivoting continues only while the next
    Schur-complement pivot is strictly positive.  The selected leading
    principal submatrix therefore has a valid unshifted Cholesky
    factorization and supplies a concrete positive subspace; no claim is made
    that its dimension equals the matrix's full positive inertia.
    """

    _validate_floating_tensor(matrix, "symmetric inertia probe")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("symmetric inertia probe must be square")
    tolerance = float(diagonal_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("diagonal_tolerance must be finite and nonnegative")
    order = int(matrix.shape[0])
    if order == 0:
        return 0
    working = 0.5 * (matrix + matrix.T)
    permutation = torch.arange(
        order, dtype=torch.long, device=matrix.device
    )
    factor = matrix.new_zeros((order, order))
    residual_diagonal = torch.diagonal(working).clone()
    selected = 0
    for column in range(order):
        relative = int(
            torch.argmax(residual_diagonal[column:]).item()
        )
        pivot = column + relative
        pivot_value = float(residual_diagonal[pivot].item())
        if not math.isfinite(pivot_value) or pivot_value <= tolerance:
            break
        if pivot != column:
            working[[column, pivot], :] = working[[pivot, column], :]
            working[:, [column, pivot]] = working[:, [pivot, column]]
            residual_diagonal[[column, pivot]] = residual_diagonal[
                [pivot, column]
            ]
            permutation[[column, pivot]] = permutation[[pivot, column]]
            if column:
                factor[[column, pivot], :column] = factor[
                    [pivot, column], :column
                ]
        diagonal = math.sqrt(
            max(float(residual_diagonal[column].item()), 0.0)
        )
        if diagonal <= math.sqrt(max(tolerance, 0.0)):
            break
        factor[column, column] = diagonal
        selected += 1
        if column + 1 == order:
            break
        column_entries = working[column + 1 :, column]
        if column:
            column_entries = (
                column_entries
                - factor[column + 1 :, :column]
                @ factor[column, :column]
            )
        new_entries = column_entries / diagonal
        factor[column + 1 :, column] = new_entries
        residual_diagonal[column + 1 :] -= (
            new_entries * new_entries
        )
    return selected


def rank_revealing_qr_no_svd(
    value: Tensor,
    tolerance: Optional[float] = None,
    *,
    reorthogonalization_passes: int = 2,
) -> Tensor:
    r"""Build an orthonormal range basis without an SVD or eigensolver.

    A diagonal-pivoted Cholesky factorization of ``value.T @ value`` first
    screens dependent columns.  Thin QR is then applied twice (by default) to
    the selected columns.  The second pass removes the loss of orthogonality
    caused by a moderately ill-conditioned first pass.

    ``tolerance`` is an absolute threshold on a residual column norm, not on
    the squared Gram diagonal.  The routine may return an empty basis.
    """

    _validate_floating_tensor(value, "range sketch")
    if value.ndim != 2:
        raise ValueError("range sketch must be a matrix")
    if value.shape[1] == 0:
        return value.new_zeros((value.shape[0], 0))
    if reorthogonalization_passes < 2:
        raise ValueError("reorthogonalization_passes must be at least two")

    column_norms = torch.linalg.vector_norm(value, dim=0)
    scale = (
        float(torch.max(column_norms).item())
        if column_norms.numel()
        else 0.0
    )
    if tolerance is None:
        tolerance = (
            torch.finfo(value.dtype).eps
            * max(value.shape)
            * max(scale, torch.finfo(value.dtype).tiny)
        )
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")
    if scale <= tolerance:
        return value.new_zeros((value.shape[0], 0))

    gram = value.T @ value
    gram = 0.5 * (gram + gram.T)
    selected_indices = _pivoted_cholesky_psd_indices(
        gram,
        diagonal_tolerance=tolerance * tolerance,
    )
    if selected_indices.numel() == 0:
        return value.new_zeros((value.shape[0], 0))

    selected = value[:, selected_indices]
    q, triangular = torch.linalg.qr(selected, mode="reduced")
    diagonal = torch.abs(torch.diagonal(triangular))
    effective_rank = 0
    for entry in diagonal:
        if float(entry.item()) <= tolerance:
            break
        effective_rank += 1
    if effective_rank == 0:
        return value.new_zeros((value.shape[0], 0))
    q = q[:, :effective_rank]
    for _ in range(1, reorthogonalization_passes):
        q, _ = torch.linalg.qr(q, mode="reduced")
    return q


def energy_orthonormalize_basis_no_svd(
    block: Tensor,
    basis: Tensor,
    *,
    rank_tolerance: Optional[float] = None,
    correction_passes: int = 2,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Return an ``A``-orthonormal basis for the same sampled range.

    For ``A=L L.T`` and an Euclidean-orthonormal input ``Q``, form

    ``Z=L.T Q`` and ``U=orth(Z)``.

    Then

    ``Q_A=L^{-T}U,  Q_A.T A Q_A=I``,

    and ``range(Q_A)=range(Q)`` in exact arithmetic (after any explicitly
    rank-revealed energy directions are removed).  This is a coordinate
    change inside the block test space, so a global true Nystr枚m lift is
    unchanged mathematically.  Numerically it replaces a potentially
    ill-conditioned local energy core by the identity and makes the
    Frobenius residual certificate stable.

    The returned tuple is ``(Q_A, A Q_A, orth(Q_A))``.  The last factor is an
    ordinary Euclidean basis used only to extend a nested sketch.  No shift,
    SVD, or eigendecomposition is used.  A singular whole block is rejected;
    such callers need a separately certified range-reduced Cholesky factor.
    """

    _validate_floating_tensor(block, "energy block")
    _validate_floating_tensor(basis, "energy basis")
    if block.ndim != 2 or block.shape[0] != block.shape[1]:
        raise ValueError("energy block must be square")
    if basis.ndim != 2 or basis.shape[0] != block.shape[0]:
        raise ValueError("energy basis has incompatible shape")
    if block.dtype != basis.dtype or block.device != basis.device:
        raise ValueError("energy block and basis must share dtype and device")
    if int(correction_passes) < 1:
        raise ValueError("correction_passes must be positive")
    if basis.shape[1] == 0:
        empty = basis.new_zeros((basis.shape[0], 0))
        return empty, empty, empty

    symmetric_block = 0.5 * (block + block.T)
    block_cholesky, info = torch.linalg.cholesky_ex(
        symmetric_block, check_errors=False
    )
    if int(info.max().item()) != 0:
        raise ValueError(
            "energy orthonormalization requires an unshifted positive "
            "definite block"
        )
    energy_image = block_cholesky.T @ basis
    energy_basis = rank_revealing_qr_no_svd(
        energy_image, rank_tolerance
    )
    if energy_basis.shape[1] == 0:
        empty = basis.new_zeros((basis.shape[0], 0))
        return empty, empty, empty
    transformed = torch.linalg.solve_triangular(
        block_cholesky.T,
        energy_basis,
        upper=True,
    )
    response = symmetric_block @ transformed

    # Rebalance the small computed energy Gram.  Each pass is an invertible
    # right-coordinate change and therefore preserves the represented range.
    for _ in range(int(correction_passes)):
        core = transformed.T @ response
        core = 0.5 * (core + core.T)
        core_cholesky, core_info = torch.linalg.cholesky_ex(
            core, check_errors=False
        )
        if int(core_info.max().item()) != 0:
            raise FloatingPointError(
                "computed energy core is not positive definite"
            )
        transformed = torch.linalg.solve_triangular(
            core_cholesky,
            transformed.T,
            upper=False,
        ).T
        response = torch.linalg.solve_triangular(
            core_cholesky,
            response.T,
            upper=False,
        ).T
    euclidean_basis = rank_revealing_qr_no_svd(transformed)
    if euclidean_basis.shape[1] != transformed.shape[1]:
        raise FloatingPointError(
            "energy-normalized basis lost Euclidean numerical rank"
        )
    return transformed, response, euclidean_basis


def _floating_spacing(value: Tensor) -> float:
    scalar = value.detach().abs().reshape(())
    infinity = torch.full_like(scalar, float("inf"))
    spacing = torch.nextafter(scalar, infinity) - scalar
    fallback = torch.finfo(scalar.dtype).eps * max(float(scalar.item()), 1.0)
    candidate = float(spacing.item())
    if not math.isfinite(candidate) or candidate <= 0.0:
        candidate = fallback
    return max(candidate, torch.finfo(scalar.dtype).tiny)


def _cholesky_with_diagonal_retry(
    matrix: Tensor,
    initial_diagonal_shift: float,
    max_attempts: int,
    growth: float,
) -> tuple[Tensor, float, int]:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Cholesky input must be square")
    identity = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    shift = max(float(initial_diagonal_shift), 0.0)
    if shift == 0.0:
        shift = torch.finfo(matrix.dtype).tiny
    for attempt in range(1, max_attempts + 1):
        factor, info = torch.linalg.cholesky_ex(matrix + shift * identity, check_errors=False)
        if int(info.max().item()) == 0:
            return factor, shift, attempt
        shift *= growth
    raise RuntimeError(
        f"Cholesky failed after {max_attempts} attempts; final diagonal shift={shift / growth:.3e}"
    )


def build_active_coupling_space(
    source_block_bases: Sequence[Tensor],
    coupling_core: Tensor,
    ranks: Optional[Union[int, Sequence[int]]] = None,
    *,
    rank_tolerance: Optional[float] = None,
    validation_tolerance: Optional[float] = None,
) -> ActiveCouplingSpace:
    r"""Build exact or blockwise-truncated active coupling spaces.

    The inputs certify ``C=S0 K S0.T``, with
    ``S0=block_diag(source_block_bases)`` and zero diagonal blocks in ``K``.
    ``ranks=None`` retains the numerical range of every block row of ``K``.
    Otherwise the requested rank is applied per block after ordering the left
    singular vectors by singular value.
    """

    start = perf_counter()
    spaces = tuple(source_block_bases)
    if not spaces:
        raise ValueError("source_block_bases must be nonempty")
    _validate_floating_tensor(coupling_core, "coupling_core")
    if coupling_core.ndim != 2 or coupling_core.shape[0] != coupling_core.shape[1]:
        raise ValueError("coupling_core must be square")

    dtype = spaces[0].dtype
    device = spaces[0].device
    block_sizes: list[int] = []
    source_ranks: list[int] = []
    for index, space in enumerate(spaces):
        _validate_floating_tensor(space, f"source block basis {index}")
        if space.ndim != 2 or space.shape[1] > space.shape[0]:
            raise ValueError(f"source block basis {index} has invalid shape")
        if space.dtype != dtype or space.device != device:
            raise ValueError("all inputs must use the same dtype and device")
        block_sizes.append(int(space.shape[0]))
        source_ranks.append(int(space.shape[1]))
    total_source_rank = sum(source_ranks)
    if coupling_core.shape != (total_source_rank, total_source_rank):
        raise ValueError(
            f"coupling_core has shape {tuple(coupling_core.shape)}; expected "
            f"{(total_source_rank, total_source_rank)}"
        )
    if coupling_core.dtype != dtype or coupling_core.device != device:
        raise ValueError("all inputs must use the same dtype and device")

    eps = torch.finfo(dtype).eps
    scale = max(
        float(torch.linalg.matrix_norm(coupling_core, ord=2).item()),
        torch.finfo(dtype).tiny,
    )
    validation = (
        500.0 * eps * max(total_source_rank, max(block_sizes), 1)
        if validation_tolerance is None
        else float(validation_tolerance)
    )
    if not math.isfinite(validation) or validation < 0.0:
        raise ValueError("validation_tolerance must be finite and nonnegative")
    symmetry_error = float(
        torch.linalg.vector_norm(coupling_core - coupling_core.T).item()
    )
    if symmetry_error > validation * scale:
        raise ValueError("coupling_core must be symmetric")
    coupling_core = 0.5 * (coupling_core + coupling_core.T)

    offsets = [0]
    for source_rank in source_ranks:
        offsets.append(offsets[-1] + source_rank)
    for index, source_rank in enumerate(source_ranks):
        begin, end = offsets[index], offsets[index + 1]
        if source_rank:
            diagonal_norm = float(
                torch.linalg.vector_norm(coupling_core[begin:end, begin:end]).item()
            )
            if diagonal_norm > validation * scale:
                raise ValueError("diagonal blocks of coupling_core must vanish")

    for index, space in enumerate(spaces):
        source_rank = source_ranks[index]
        if source_rank:
            identity = torch.eye(source_rank, dtype=dtype, device=device)
            gram_error = float(torch.max(torch.abs(space.T @ space - identity)).item())
            if gram_error > validation:
                raise ValueError(
                    f"source block basis {index} must have orthonormal columns"
                )

    if ranks is None:
        requested_input: Optional[Tuple[int, ...]] = None
    elif isinstance(ranks, int):
        requested_input = (int(ranks),) * len(spaces)
    else:
        requested_input = tuple(int(rank) for rank in ranks)
        if len(requested_input) != len(spaces):
            raise ValueError("ranks and source_block_bases must have the same length")
    if requested_input is not None and any(rank < 0 for rank in requested_input):
        raise ValueError("requested active ranks must be nonnegative")

    singular_data: list[tuple[Tensor, Tensor]] = []
    maximum_singular_value = 0.0
    for index, source_rank in enumerate(source_ranks):
        if source_rank == 0:
            singular_data.append(
                (
                    coupling_core.new_zeros((0, 0)),
                    coupling_core.new_zeros((0,)),
                )
            )
            continue
        begin, end = offsets[index], offsets[index + 1]
        left, singular_values, _ = torch.linalg.svd(
            coupling_core[begin:end, :], full_matrices=False
        )
        singular_data.append((left, singular_values))
        if singular_values.numel():
            maximum_singular_value = max(
                maximum_singular_value, float(singular_values[0].item())
            )
    tolerance = (
        eps
        * max(total_source_rank, 1)
        * max(maximum_singular_value, torch.finfo(dtype).tiny)
        if rank_tolerance is None
        else float(rank_tolerance)
    )
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("rank_tolerance must be finite and nonnegative")

    coordinate_bases: list[Tensor] = []
    local_bases: list[Tensor] = []
    numerical_ranks: list[int] = []
    retained_ranks: list[int] = []
    requested_ranks: list[int] = []
    all_nonzero_singular_directions_retained = True
    for index, (space, source_rank, singular_pair) in enumerate(
        zip(spaces, source_ranks, singular_data)
    ):
        left, singular_values = singular_pair
        numerical_rank = int((singular_values > tolerance).sum().item())
        requested_rank = (
            numerical_rank
            if requested_input is None
            else min(requested_input[index], source_rank)
        )
        retained_rank = min(requested_rank, numerical_rank)
        if bool((singular_values[retained_rank:] != 0.0).any()):
            all_nonzero_singular_directions_retained = False
        coordinate_basis = left[:, :retained_rank]
        coordinate_bases.append(coordinate_basis)
        local_bases.append(space @ coordinate_basis)
        numerical_ranks.append(numerical_rank)
        requested_ranks.append(requested_rank)
        retained_ranks.append(retained_rank)

    source_basis = torch.block_diag(*spaces)
    basis = torch.block_diag(*local_bases)
    coordinate_basis = torch.block_diag(*coordinate_bases)
    if coordinate_basis.shape[1]:
        coordinate_projector = coordinate_basis @ coordinate_basis.T
    else:
        coordinate_projector = coupling_core.new_zeros(
            (total_source_rank, total_source_rank)
        )
    identity = torch.eye(total_source_rank, dtype=dtype, device=device)
    complement = identity - coordinate_projector
    double_residual = complement @ coupling_core @ complement
    projection_residual = (
        coupling_core - coordinate_projector @ coupling_core @ coordinate_projector
    )
    eta_c_double = float(
        torch.linalg.matrix_norm(double_residual, ord=2).item()
    )
    coupling_projection_error = float(
        torch.linalg.matrix_norm(projection_residual, ord=2).item()
    )
    exact_threshold = 20.0 * max(validation * scale, tolerance)
    return ActiveCouplingSpace(
        source_block_bases=spaces,
        source_basis=source_basis,
        coupling_core=coupling_core,
        local_coordinate_bases=tuple(coordinate_bases),
        local_bases=tuple(local_bases),
        basis=basis,
        block_sizes=tuple(block_sizes),
        source_ranks=tuple(source_ranks),
        requested_ranks=tuple(requested_ranks),
        numerical_ranks=tuple(numerical_ranks),
        retained_ranks=tuple(retained_ranks),
        eta_c_double=eta_c_double,
        coupling_projection_error=coupling_projection_error,
        exact_coupling_capture=(
            all_nonzero_singular_directions_retained
            and coupling_projection_error <= exact_threshold
        ),
        rank_tolerance=float(tolerance),
        setup_seconds=perf_counter() - start,
    )


def build_block_range_basis(
    block_matmat: BlockMatMat,
    block_sizes: Sequence[int],
    ranks: Union[int, Sequence[int]],
    *,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float64,
    device: Union[str, torch.device] = "cpu",
    qr_tolerance: Optional[float] = None,
) -> tuple[Tensor, BlockRangeDiagnostics]:
    """Construct ``Q = diag(Q_i)`` from ``Q_i = orth(G_ii Omega_i)``."""

    start = perf_counter()
    sizes = tuple(int(size) for size in block_sizes)
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("block_sizes must contain positive integers")
    if isinstance(ranks, int):
        requested = (int(ranks),) * len(sizes)
    else:
        requested = tuple(int(rank) for rank in ranks)
    if len(requested) != len(sizes):
        raise ValueError("ranks and block_sizes must have the same length")

    local_bases: list[Tensor] = []
    effective: list[int] = []
    local_work = 0
    block_matmat_seconds = 0.0
    orthogonalization_seconds = 0.0
    for index, (size, requested_rank) in enumerate(zip(sizes, requested)):
        if requested_rank <= 0:
            raise ValueError("all requested block ranks must be positive")
        rank = min(requested_rank, size)
        omega = torch.randn(size, rank, dtype=dtype, device=device, generator=generator)
        operation_start = perf_counter()
        sketch = block_matmat(index, omega)
        block_matmat_seconds += perf_counter() - operation_start
        _validate_floating_tensor(sketch, f"block sketch {index}")
        if sketch.shape != (size, rank):
            raise ValueError(
                f"block_matmat({index}, omega) returned {tuple(sketch.shape)}; expected {(size, rank)}"
            )
        operation_start = perf_counter()
        local_basis = _orthonormalize(sketch, qr_tolerance)
        orthogonalization_seconds += perf_counter() - operation_start
        local_bases.append(local_basis)
        effective.append(local_basis.shape[1])
        local_work += size * size * rank

    if sum(effective) == 0:
        raise RuntimeError("all block sketches were numerically rank deficient")
    basis = torch.block_diag(*local_bases)
    diagnostics = BlockRangeDiagnostics(
        requested_ranks=requested,
        effective_ranks=tuple(effective),
        block_matmat_count=len(sizes),
        local_multiply_work=local_work,
        block_matmat_seconds=block_matmat_seconds,
        orthogonalization_seconds=orthogonalization_seconds,
        setup_seconds=perf_counter() - start,
    )
    return basis, diagnostics


def build_alpha_aware_block_range_basis(
    diagonal_blocks: Sequence[Tensor],
    alpha_bases: Sequence[Tensor],
    local_gaussian_blocks: Sequence[Tensor],
    *,
    qr_tolerance: Optional[float] = None,
    validation_tolerance: Optional[float] = None,
) -> tuple[Tensor, AlphaAwareBlockRangeDiagnostics]:
    r"""Construct the theorem-aware block-diagonal test basis.

    The inputs for block ``i`` are a PSD diagonal Gram block ``G_ii``, an
    orthonormal basis ``S_i`` for the known space
    ``A_i = range(G_ii E_{alpha_i})``, and a reproducible Gaussian draw
    ``Omega_i``.  This routine forms, without materializing a dense projector,

    .. math::

       \bar B_i=(I-S_iS_i^T)G_{ii}(I-S_iS_i^T),\qquad
       R_i=\operatorname{orth}(\bar B_i\Omega_i),\qquad
       Q_i=[S_i,R_i].

    It returns ``Q = block_diag(Q_i)``.  The strong range theorem is used only
    through the supplied ``S_i`` spaces; the caller remains responsible for
    certifying those spaces from the model's ``E_{alpha_i}`` columns.

    This is a *test-space builder*, not a Nystrom approximation.  When a
    certified coupling core ``K`` is available, complete the theorem-aware lift
    with :func:`build_alpha_aware_nystrom_sample`; otherwise the generic
    :func:`build_block_nystrom_sample` is algebraically equivalent but more
    expensive.  Then use :func:`build_stable_nystrom`,
    :func:`apply_nystrom_inverse`, and :func:`pcg`.  If
    ``q_i = dim(S_i) + dim(R_i)``, the generic structured global lift
    costs ``sum_i O(N m_i q_i)`` instead of ``O(N^2 sum_i q_i)`` for a dense
    global test matrix.  The extra local work here is
    ``sum_i O(m_i^2 ell_i + m_i dim(S_i) ell_i)``.

    No SVD or symmetric eigendecomposition is used.  Empty ``S_i`` and empty
    ``Omega_i`` matrices are allowed, but the assembled basis must contain at
    least one column.
    """

    start = perf_counter()
    blocks = tuple(diagonal_blocks)
    spaces = tuple(alpha_bases)
    draws = tuple(local_gaussian_blocks)
    if not blocks or len(blocks) != len(spaces) or len(blocks) != len(draws):
        raise ValueError(
            "diagonal_blocks, alpha_bases, and local_gaussian_blocks must "
            "have the same nonzero length"
        )

    reference_dtype = blocks[0].dtype if isinstance(blocks[0], torch.Tensor) else None
    reference_device = blocks[0].device if isinstance(blocks[0], torch.Tensor) else None
    local_bases: list[Tensor] = []
    block_sizes: list[int] = []
    alpha_ranks: list[int] = []
    requested_random_ranks: list[int] = []
    complement_ranks: list[int] = []
    effective_ranks: list[int] = []
    block_matmat_count = 0
    local_multiply_work = 0
    projection_work = 0
    block_matmat_seconds = 0.0
    orthogonalization_seconds = 0.0
    max_orthogonality_error = 0.0

    for index, (block, alpha_basis, omega) in enumerate(zip(blocks, spaces, draws)):
        _validate_floating_tensor(block, f"diagonal block {index}")
        _validate_floating_tensor(alpha_basis, f"alpha basis {index}")
        _validate_floating_tensor(omega, f"local Gaussian block {index}")
        if block.ndim != 2 or block.shape[0] != block.shape[1]:
            raise ValueError(f"diagonal block {index} must be square")
        size = int(block.shape[0])
        if alpha_basis.ndim != 2 or alpha_basis.shape[0] != size:
            raise ValueError(
                f"alpha basis {index} must have {size} rows; got {tuple(alpha_basis.shape)}"
            )
        if omega.ndim != 2 or omega.shape[0] != size:
            raise ValueError(
                f"local Gaussian block {index} must have {size} rows; got {tuple(omega.shape)}"
            )
        if alpha_basis.shape[1] > size or omega.shape[1] > size:
            raise ValueError(f"block {index} has more test columns than rows")
        if (
            block.dtype != reference_dtype
            or alpha_basis.dtype != reference_dtype
            or omega.dtype != reference_dtype
            or block.device != reference_device
            or alpha_basis.device != reference_device
            or omega.device != reference_device
        ):
            raise ValueError("all block inputs must use the same dtype and device")

        eps = torch.finfo(block.dtype).eps
        default_tolerance = 100.0 * eps * max(size, 1)
        tolerance = (
            default_tolerance
            if validation_tolerance is None
            else float(validation_tolerance)
        )
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("validation_tolerance must be finite and nonnegative")
        block_scale = max(float(torch.linalg.vector_norm(block).item()), 1.0)
        symmetry_error = float(torch.linalg.vector_norm(block - block.T).item())
        if symmetry_error > tolerance * block_scale:
            raise ValueError(
                f"diagonal block {index} is not symmetric within tolerance; "
                f"relative Frobenius error={symmetry_error / block_scale:.3e}"
            )

        alpha_rank = int(alpha_basis.shape[1])
        random_rank = int(omega.shape[1])
        if alpha_rank:
            alpha_gram = alpha_basis.T @ alpha_basis
            identity = torch.eye(
                alpha_rank, dtype=block.dtype, device=block.device
            )
            alpha_error = float(torch.max(torch.abs(alpha_gram - identity)).item())
            if alpha_error > tolerance:
                raise ValueError(
                    f"alpha basis {index} must have orthonormal columns; "
                    f"max Gram error={alpha_error:.3e}"
                )

        if random_rank:
            # Compute Bbar_i Omega_i as P_i G_ii P_i Omega_i, P_i=I-S_iS_i.T,
            # without forming either P_i or Bbar_i.
            projected_omega = omega
            if alpha_rank:
                projected_omega = omega - alpha_basis @ (alpha_basis.T @ omega)
                projection_work += 2 * size * alpha_rank * random_rank
            operation_start = perf_counter()
            response = block @ projected_omega
            block_matmat_seconds += perf_counter() - operation_start
            block_matmat_count += 1
            local_multiply_work += size * size * random_rank
            if alpha_rank:
                response = response - alpha_basis @ (alpha_basis.T @ response)
                # A second projection controls loss of orthogonality when S_i
                # is known much more accurately than the compressed response.
                response = response - alpha_basis @ (alpha_basis.T @ response)
                projection_work += 4 * size * alpha_rank * random_rank

            operation_start = perf_counter()
            complement_basis = _orthonormalize(response, qr_tolerance)
            if alpha_rank and complement_basis.shape[1]:
                complement_rank_before = int(complement_basis.shape[1])
                complement_basis = complement_basis - alpha_basis @ (
                    alpha_basis.T @ complement_basis
                )
                projection_work += 2 * size * alpha_rank * complement_rank_before
                complement_basis = _orthonormalize(complement_basis, qr_tolerance)
            orthogonalization_seconds += perf_counter() - operation_start
        else:
            complement_basis = block.new_zeros((size, 0))

        local_basis = torch.cat((alpha_basis, complement_basis), dim=1)
        if local_basis.shape[1]:
            local_identity = torch.eye(
                local_basis.shape[1], dtype=block.dtype, device=block.device
            )
            local_error = float(
                torch.max(torch.abs(local_basis.T @ local_basis - local_identity)).item()
            )
            max_orthogonality_error = max(max_orthogonality_error, local_error)
            if local_error > 10.0 * max(tolerance, torch.finfo(block.dtype).eps):
                raise RuntimeError(
                    f"assembled block basis {index} lost orthogonality; "
                    f"max Gram error={local_error:.3e}"
                )

        local_bases.append(local_basis)
        block_sizes.append(size)
        alpha_ranks.append(alpha_rank)
        requested_random_ranks.append(random_rank)
        complement_ranks.append(int(complement_basis.shape[1]))
        effective_ranks.append(int(local_basis.shape[1]))

    if sum(effective_ranks) == 0:
        raise RuntimeError("the assembled alpha-aware block basis is empty")

    basis = torch.block_diag(*local_bases)
    diagnostics = AlphaAwareBlockRangeDiagnostics(
        block_sizes=tuple(block_sizes),
        alpha_ranks=tuple(alpha_ranks),
        requested_random_ranks=tuple(requested_random_ranks),
        complement_effective_ranks=tuple(complement_ranks),
        effective_ranks=tuple(effective_ranks),
        block_matmat_count=block_matmat_count,
        local_multiply_work=local_multiply_work,
        projection_work=projection_work,
        block_matmat_seconds=block_matmat_seconds,
        orthogonalization_seconds=orthogonalization_seconds,
        setup_seconds=perf_counter() - start,
        max_orthogonality_error=max_orthogonality_error,
    )
    return basis, diagnostics


def build_dense_block_range_basis(
    matrix: Tensor,
    block_sizes: Sequence[int],
    ranks: Union[int, Sequence[int]],
    *,
    generator: Optional[torch.Generator] = None,
    qr_tolerance: Optional[float] = None,
) -> tuple[Tensor, BlockRangeDiagnostics]:
    """Batched dense-matrix version of :func:`build_block_range_basis`.

    Equal-size/equal-rank blocks use batched multiplication and batched thin QR.
    Unequal partitions use the general callback implementation.
    """

    if not isinstance(matrix, torch.Tensor) or not matrix.dtype.is_floating_point:
        raise TypeError("Gram matrix must be a floating-point torch.Tensor")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    sizes = tuple(int(size) for size in block_sizes)
    if isinstance(ranks, int):
        requested = (int(ranks),) * len(sizes)
    else:
        requested = tuple(int(rank) for rank in ranks)
    if not sizes or len(sizes) != len(requested) or sum(sizes) != matrix.shape[0]:
        raise ValueError("matrix, block sizes, and ranks are incompatible")
    if any(size <= 0 for size in sizes) or any(rank <= 0 for rank in requested):
        raise ValueError("block sizes and ranks must be positive")

    if len(set(sizes)) != 1 or len(set(requested)) != 1:
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)

        def diagonal_action(index: int, omega: Tensor) -> Tensor:
            begin, end = offsets[index], offsets[index + 1]
            return matrix[begin:end, begin:end] @ omega

        return build_block_range_basis(
            diagonal_action,
            sizes,
            requested,
            generator=generator,
            dtype=matrix.dtype,
            device=matrix.device,
            qr_tolerance=qr_tolerance,
        )

    start = perf_counter()
    block_count = len(sizes)
    block_size = sizes[0]
    requested_rank = min(requested[0], block_size)
    omega = torch.randn(
        block_count,
        block_size,
        requested_rank,
        dtype=matrix.dtype,
        device=matrix.device,
        generator=generator,
    )
    four_dimensional = matrix.reshape(block_count, block_size, block_count, block_size)
    indices = torch.arange(block_count, device=matrix.device)
    diagonal_blocks = four_dimensional[indices, :, indices, :]
    operation_start = perf_counter()
    sketches = torch.bmm(diagonal_blocks, omega)
    block_matmat_seconds = perf_counter() - operation_start
    operation_start = perf_counter()
    q_batch, r_batch = torch.linalg.qr(sketches, mode="reduced")

    local_bases: list[Tensor] = []
    effective: list[int] = []
    for index in range(block_count):
        left, singular_values, _ = torch.linalg.svd(
            r_batch[index], full_matrices=False
        )
        if qr_tolerance is None:
            scale = (
                float(singular_values[0].item())
                if singular_values.numel()
                else 0.0
            )
            tolerance = (
                torch.finfo(matrix.dtype).eps
                * max(block_size, requested_rank)
                * max(scale, torch.finfo(matrix.dtype).tiny)
            )
        else:
            tolerance = float(qr_tolerance)
        effective_rank = int(
            (singular_values > tolerance).sum().item()
        )
        if effective_rank > 0:
            local_bases.append(
                q_batch[index] @ left[:, :effective_rank]
            )
            effective.append(effective_rank)
        else:
            local_bases.append(matrix.new_zeros((block_size, 0)))
            effective.append(0)
    if sum(effective) == 0:
        raise RuntimeError("all block sketches were numerically rank deficient")

    basis = torch.block_diag(*local_bases)
    orthogonalization_seconds = perf_counter() - operation_start
    diagnostics = BlockRangeDiagnostics(
        requested_ranks=requested,
        effective_ranks=tuple(effective),
        block_matmat_count=1,
        local_multiply_work=sum(
            size * size * min(size, rank) for size, rank in zip(sizes, requested)
        ),
        block_matmat_seconds=block_matmat_seconds,
        orthogonalization_seconds=orthogonalization_seconds,
        setup_seconds=perf_counter() - start,
    )
    return basis, diagnostics


def build_paired_block_test_bases(
    block_matmat: BlockMatMat,
    block_sizes: Sequence[int],
    ranks: Union[int, Sequence[int]],
    *,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float64,
    device: Union[str, torch.device] = "cpu",
    qr_tolerance: Optional[float] = None,
) -> tuple[Tensor, Tensor, BlockRangeDiagnostics, BlockRangeDiagnostics]:
    """Build raw and locally filtered block test spaces from the same draws.

    For every block, exactly one Gaussian matrix ``Omega_i`` is generated and
    the two bases are

    ``X_raw,i = orth(Omega_i)`` and ``X_BR,i = orth(G_ii Omega_i)``.

    The function returns ``(X_raw, X_BR, raw_info, br_info)``.  QR changes only
    coordinates inside each selected range; the multiplication by ``G_ii`` is
    the operation that changes the test space.  No spectral factorization is
    used.  The two effective ranks can differ when a diagonal block is
    numerically rank deficient, and callers that require equal total rank must
    check the reported ``effective_ranks``.
    """

    sizes = tuple(int(size) for size in block_sizes)
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("block_sizes must contain positive integers")
    if isinstance(ranks, int):
        requested = (int(ranks),) * len(sizes)
    else:
        requested = tuple(int(rank) for rank in ranks)
    if len(requested) != len(sizes):
        raise ValueError("ranks and block_sizes must have the same length")
    if any(rank <= 0 for rank in requested):
        raise ValueError("all requested block ranks must be positive")

    raw_parts: list[Tensor] = []
    br_parts: list[Tensor] = []
    raw_effective: list[int] = []
    br_effective: list[int] = []
    generation_seconds = 0.0
    raw_qr_seconds = 0.0
    br_qr_seconds = 0.0
    block_matmat_seconds = 0.0
    local_work = 0
    for index, (size, requested_rank) in enumerate(zip(sizes, requested)):
        rank = min(requested_rank, size)
        operation_start = perf_counter()
        omega = torch.randn(size, rank, dtype=dtype, device=device, generator=generator)
        generation_seconds += perf_counter() - operation_start

        operation_start = perf_counter()
        raw_part = _orthonormalize(omega, qr_tolerance)
        raw_qr_seconds += perf_counter() - operation_start

        operation_start = perf_counter()
        filtered_sketch = block_matmat(index, omega)
        block_matmat_seconds += perf_counter() - operation_start
        _validate_floating_tensor(filtered_sketch, f"filtered block sketch {index}")
        if filtered_sketch.shape != (size, rank):
            raise ValueError(
                f"block_matmat({index}, omega) returned {tuple(filtered_sketch.shape)}; "
                f"expected {(size, rank)}"
            )
        operation_start = perf_counter()
        br_part = _orthonormalize(filtered_sketch, qr_tolerance)
        br_qr_seconds += perf_counter() - operation_start

        raw_parts.append(raw_part)
        br_parts.append(br_part)
        raw_effective.append(raw_part.shape[1])
        br_effective.append(br_part.shape[1])
        local_work += size * size * rank

    if sum(raw_effective) == 0:
        raise RuntimeError("all raw block test matrices were numerically rank deficient")
    if sum(br_effective) == 0:
        raise RuntimeError("all filtered block sketches were numerically rank deficient")

    raw_basis = torch.block_diag(*raw_parts)
    br_basis = torch.block_diag(*br_parts)
    raw_info = BlockRangeDiagnostics(
        requested_ranks=requested,
        effective_ranks=tuple(raw_effective),
        block_matmat_count=0,
        local_multiply_work=0,
        block_matmat_seconds=0.0,
        orthogonalization_seconds=raw_qr_seconds,
        setup_seconds=generation_seconds + raw_qr_seconds,
    )
    br_info = BlockRangeDiagnostics(
        requested_ranks=requested,
        effective_ranks=tuple(br_effective),
        block_matmat_count=len(sizes),
        local_multiply_work=local_work,
        block_matmat_seconds=block_matmat_seconds,
        orthogonalization_seconds=br_qr_seconds,
        setup_seconds=generation_seconds + block_matmat_seconds + br_qr_seconds,
    )
    return raw_basis, br_basis, raw_info, br_info


def build_dense_paired_block_test_bases(
    matrix: Tensor,
    block_sizes: Sequence[int],
    ranks: Union[int, Sequence[int]],
    *,
    generator: Optional[torch.Generator] = None,
    qr_tolerance: Optional[float] = None,
) -> tuple[Tensor, Tensor, BlockRangeDiagnostics, BlockRangeDiagnostics]:
    """Dense wrapper for :func:`build_paired_block_test_bases`.

    Equal-size/equal-rank partitions use batched diagonal-block products and
    batched thin QR.  This is the timing-relevant path for the current Gram
    experiments.
    """

    if not isinstance(matrix, torch.Tensor) or not matrix.dtype.is_floating_point:
        raise TypeError("Gram matrix must be a floating-point torch.Tensor")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    sizes = tuple(int(size) for size in block_sizes)
    if isinstance(ranks, int):
        requested = (int(ranks),) * len(sizes)
    else:
        requested = tuple(int(rank) for rank in ranks)
    if not sizes or len(sizes) != len(requested) or sum(sizes) != matrix.shape[0]:
        raise ValueError("matrix, block sizes, and ranks are incompatible")
    if any(size <= 0 for size in sizes) or any(rank <= 0 for rank in requested):
        raise ValueError("block sizes and ranks must be positive")

    if len(set(sizes)) != 1 or len(set(requested)) != 1:
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)

        def diagonal_action(index: int, omega: Tensor) -> Tensor:
            begin, end = offsets[index], offsets[index + 1]
            return matrix[begin:end, begin:end] @ omega

        return build_paired_block_test_bases(
            diagonal_action,
            sizes,
            requested,
            generator=generator,
            dtype=matrix.dtype,
            device=matrix.device,
            qr_tolerance=qr_tolerance,
        )

    block_count = len(sizes)
    block_size = sizes[0]
    requested_rank = min(requested[0], block_size)
    operation_start = perf_counter()
    omega = torch.randn(
        block_count,
        block_size,
        requested_rank,
        dtype=matrix.dtype,
        device=matrix.device,
        generator=generator,
    )
    generation_seconds = perf_counter() - operation_start

    operation_start = perf_counter()
    raw_q, raw_r = torch.linalg.qr(omega, mode="reduced")
    raw_qr_seconds = perf_counter() - operation_start

    four_dimensional = matrix.reshape(block_count, block_size, block_count, block_size)
    indices = torch.arange(block_count, device=matrix.device)
    diagonal_blocks = four_dimensional[indices, :, indices, :]
    operation_start = perf_counter()
    filtered_sketch = torch.bmm(diagonal_blocks, omega)
    block_matmat_seconds = perf_counter() - operation_start
    operation_start = perf_counter()
    br_q, br_r = torch.linalg.qr(filtered_sketch, mode="reduced")
    br_qr_seconds = perf_counter() - operation_start

    def retained_parts(q_batch: Tensor, r_batch: Tensor) -> tuple[list[Tensor], tuple[int, ...]]:
        parts: list[Tensor] = []
        effective: list[int] = []
        for index in range(block_count):
            left, singular_values, _ = torch.linalg.svd(
                r_batch[index], full_matrices=False
            )
            if qr_tolerance is None:
                scale = (
                    float(singular_values[0].item())
                    if singular_values.numel()
                    else 0.0
                )
                tolerance = (
                    torch.finfo(matrix.dtype).eps
                    * max(block_size, requested_rank)
                    * max(scale, torch.finfo(matrix.dtype).tiny)
                )
            else:
                tolerance = float(qr_tolerance)
            rank = int((singular_values > tolerance).sum().item())
            parts.append(q_batch[index] @ left[:, :rank])
            effective.append(rank)
        return parts, tuple(effective)

    reveal_start = perf_counter()
    raw_parts, raw_effective = retained_parts(raw_q, raw_r)
    raw_reveal_seconds = perf_counter() - reveal_start
    reveal_start = perf_counter()
    br_parts, br_effective = retained_parts(br_q, br_r)
    br_reveal_seconds = perf_counter() - reveal_start
    if sum(raw_effective) == 0:
        raise RuntimeError("all raw block test matrices were numerically rank deficient")
    if sum(br_effective) == 0:
        raise RuntimeError("all filtered block sketches were numerically rank deficient")

    raw_basis = torch.block_diag(*raw_parts)
    br_basis = torch.block_diag(*br_parts)
    raw_info = BlockRangeDiagnostics(
        requested_ranks=requested,
        effective_ranks=raw_effective,
        block_matmat_count=0,
        local_multiply_work=0,
        block_matmat_seconds=0.0,
        orthogonalization_seconds=raw_qr_seconds + raw_reveal_seconds,
        setup_seconds=(
            generation_seconds + raw_qr_seconds + raw_reveal_seconds
        ),
    )
    br_info = BlockRangeDiagnostics(
        requested_ranks=requested,
        effective_ranks=br_effective,
        block_matmat_count=1,
        local_multiply_work=sum(
            size * size * min(size, rank) for size, rank in zip(sizes, requested)
        ),
        block_matmat_seconds=block_matmat_seconds,
        orthogonalization_seconds=br_qr_seconds + br_reveal_seconds,
        setup_seconds=(
            generation_seconds
            + block_matmat_seconds
            + br_qr_seconds
            + br_reveal_seconds
        ),
    )
    return raw_basis, br_basis, raw_info, br_info


def _roundoff_gamma(operation_count: int, eps: float) -> float:
    """Return the standard conservative ``gamma_k`` rounding factor."""

    count = max(int(operation_count), 0)
    product = count * float(eps)
    if product >= 0.5:
        return float("inf")
    return product / max(1.0 - product, torch.finfo(torch.float64).tiny)


def _next_float_up(value: float, reference: Tensor) -> float:
    scalar = torch.tensor(
        float(value), dtype=reference.dtype, device=reference.device
    )
    infinity = torch.full_like(scalar, float("inf"))
    return float(torch.nextafter(scalar, infinity).item())


def local_nystrom_frobenius_certificate(
    block: Tensor,
    basis: Tensor,
    *,
    response: Optional[Tensor] = None,
    second_response: Optional[Tensor] = None,
    core_matrix: Optional[Tensor] = None,
) -> LocalFrobeniusCertificate:
    r"""Compute a conservative local shorted-residual Frobenius bound.

    With ``Y=AQ``, ``W=Q.T A Q``, and the computed Cholesky solve
    ``Xhat=cholsolve(Y.T,W)``, the stable primary residual is formed explicitly
    as ``Ehat=A-Y Xhat``.  If ``T=W Xhat-Y.T``, then in exact arithmetic

    ``||E||_F <= ||Ehat||_F
       + ||Y||_F ||W^-1||_2 ||T||_F``.

    The implementation computes an approximate inverse ``Z`` and certifies
    ``||W^-1||_2 <= ||Z||_F/(1-rho)`` from an inflated
    ``rho >= ||I-WZ||_F < 1`` Neumann test.  It then adds conservative
    matrix-product and norm roundoff envelopes and rounds the reported value
    toward positive infinity.  ``trace_residual`` retains the inexpensive
    algebraic trace difference for diagnostics only; it is not a certificate.

    Incremental callers may supply ``response=AQ``.  ``second_response`` is
    accepted for compatibility with the previous trace-difference
    implementation but is no longer needed.  A failed unshifted Cholesky is
    reported rather than repaired with a shift.
    """

    start = perf_counter()
    _validate_floating_tensor(block, "diagonal block")
    _validate_floating_tensor(basis, "local BR basis")
    if block.ndim != 2 or block.shape[0] != block.shape[1]:
        raise ValueError("diagonal block must be square")
    size = int(block.shape[0])
    if basis.ndim != 2 or basis.shape[0] != size:
        raise ValueError("local BR basis has incompatible shape")
    if basis.dtype != block.dtype or basis.device != block.device:
        raise ValueError("diagonal block and local BR basis must share dtype and device")

    eps = torch.finfo(block.dtype).eps
    block_norm = float(torch.linalg.vector_norm(block).item())
    symmetry_tolerance = 100.0 * eps * max(size, 1) * max(block_norm, 1.0)
    if float(torch.linalg.vector_norm(block - block.T).item()) > symmetry_tolerance:
        raise ValueError("diagonal block must be symmetric")
    rank = int(basis.shape[1])
    if rank == 0:
        norm_roundoff = _roundoff_gamma(size * size, eps) * block_norm
        reported = _next_float_up(block_norm + norm_roundoff, block)
        return LocalFrobeniusCertificate(
            rank=0,
            block_frobenius_norm=block_norm,
            squared_frobenius_residual=_next_float_up(
                reported * reported, block
            ),
            frobenius_residual=reported,
            raw_frobenius_residual=block_norm,
            solve_residual_norm=0.0,
            solve_residual_inflation=0.0,
            roundoff_inflation=norm_roundoff,
            inverse_norm_upper_bound=0.0,
            inverse_bound_residual_norm=0.0,
            inverse_bound_residual_upper=0.0,
            inverse_bound_mode="empty_exact",
            trace_residual=float(torch.trace(block).item()),
            core_matrix=block.new_zeros((0, 0)),
            core_cholesky=block.new_zeros((0, 0)),
            setup_seconds=perf_counter() - start,
        )

    if response is None:
        local_response = block @ basis
    else:
        _validate_floating_tensor(response, "local response")
        if response.shape != basis.shape:
            raise ValueError("local response has incompatible shape")
        local_response = response
    if second_response is not None:
        _validate_floating_tensor(second_response, "second local response")
        if second_response.shape != basis.shape:
            raise ValueError("second local response has incompatible shape")

    if core_matrix is None:
        core = basis.T @ local_response
    else:
        _validate_floating_tensor(core_matrix, "local Nystrom core")
        if core_matrix.shape != (rank, rank):
            raise ValueError("local Nystrom core has incompatible shape")
        core = core_matrix
    core = 0.5 * (core + core.T)
    cholesky, info = torch.linalg.cholesky_ex(core, check_errors=False)
    if int(info.max().item()) != 0:
        raise ValueError(
            "local Nystrom core is not numerically positive definite; "
            "screen the basis with rank_revealing_qr_no_svd"
        )

    right_hand_side = local_response.T
    coefficients = torch.cholesky_solve(
        right_hand_side, cholesky, upper=False
    )
    computed_model = local_response @ coefficients
    explicit_residual = block - computed_model
    raw_residual = float(torch.linalg.vector_norm(explicit_residual).item())

    solve_residual = core @ coefficients - right_hand_side
    solve_residual_norm = float(
        torch.linalg.vector_norm(solve_residual).item()
    )
    identity = torch.eye(rank, dtype=block.dtype, device=block.device)
    approximate_inverse = torch.cholesky_solve(
        identity, cholesky, upper=False
    )
    inverse_product = core @ approximate_inverse
    inverse_residual = identity - inverse_product
    inverse_residual_norm = float(
        torch.linalg.vector_norm(inverse_residual).item()
    )
    approximate_inverse_norm = float(
        torch.linalg.vector_norm(approximate_inverse).item()
    )
    response_norm = float(torch.linalg.vector_norm(local_response).item())
    coefficient_norm = float(torch.linalg.vector_norm(coefficients).item())
    core_norm = float(torch.linalg.vector_norm(core).item())
    inverse_product_norm = float(
        torch.linalg.vector_norm(inverse_product).item()
    )
    model_norm = float(torch.linalg.vector_norm(computed_model).item())
    core_product = core @ coefficients
    core_product_norm = float(torch.linalg.vector_norm(core_product).item())

    gamma_rank = _roundoff_gamma(rank, eps)
    gamma_small_norm = _roundoff_gamma(rank * rank, eps)
    inverse_residual_roundoff = (
        gamma_rank * core_norm * approximate_inverse_norm
        + eps * (math.sqrt(float(rank)) + inverse_product_norm)
        + gamma_small_norm * inverse_residual_norm
    )
    inverse_residual_upper = _next_float_up(
        inverse_residual_norm + inverse_residual_roundoff,
        block,
    )
    if (
        not math.isfinite(inverse_residual_upper)
        or inverse_residual_upper >= 1.0
    ):
        raise FloatingPointError(
            "Neumann inverse-norm certificate unavailable: inflated "
            f"||I-WZ||_F={inverse_residual_upper:.3e} is not below one"
        )
    approximate_inverse_norm_upper = _next_float_up(
        approximate_inverse_norm * (1.0 + gamma_small_norm),
        block,
    )
    inverse_core_upper = _next_float_up(
        approximate_inverse_norm_upper
        / (1.0 - inverse_residual_upper),
        block,
    )

    solve_residual_inflation = (
        response_norm * inverse_core_upper * solve_residual_norm
    )
    gamma_norm = _roundoff_gamma(size * size, eps)
    model_roundoff = (
        gamma_rank * response_norm * coefficient_norm
        + eps * (block_norm + model_norm)
        + gamma_norm * raw_residual
    )
    solve_residual_roundoff = (
        gamma_rank * core_norm * coefficient_norm
        + eps * (core_product_norm + response_norm)
    )
    roundoff_inflation = (
        model_roundoff
        + response_norm
        * inverse_core_upper
        * solve_residual_roundoff
    )
    if not all(
        math.isfinite(value)
        for value in (
            raw_residual,
            solve_residual_inflation,
            roundoff_inflation,
        )
    ):
        raise FloatingPointError("local Frobenius bound overflowed")
    reported_residual = _next_float_up(
        raw_residual + solve_residual_inflation + roundoff_inflation,
        block,
    )

    block_trace = float(torch.trace(block).item())
    trace_residual = block_trace - float(torch.trace(computed_model).item())
    return LocalFrobeniusCertificate(
        rank=rank,
        block_frobenius_norm=block_norm,
        squared_frobenius_residual=_next_float_up(
            reported_residual * reported_residual, block
        ),
        frobenius_residual=reported_residual,
        raw_frobenius_residual=raw_residual,
        solve_residual_norm=solve_residual_norm,
        solve_residual_inflation=solve_residual_inflation,
        roundoff_inflation=roundoff_inflation,
        inverse_norm_upper_bound=inverse_core_upper,
        inverse_bound_residual_norm=inverse_residual_norm,
        inverse_bound_residual_upper=inverse_residual_upper,
        inverse_bound_mode="neumann_frobenius",
        trace_residual=trace_residual,
        core_matrix=core,
        core_cholesky=cholesky,
        setup_seconds=perf_counter() - start,
    )


def compute_local_nystrom_frobenius_certificate(
    block: Tensor,
    basis: Tensor,
    **kwargs: object,
) -> LocalFrobeniusCertificate:
    """Compatibility wrapper for :func:`local_nystrom_frobenius_certificate`."""

    return local_nystrom_frobenius_certificate(block, basis, **kwargs)


def _energy_screened_local_frobenius_certificate(
    block: Tensor,
    basis: Tensor,
    response: Tensor,
    *,
    desired_upper_bound: float,
    max_attempts: int = 14,
) -> tuple[LocalFrobeniusCertificate, Tensor, Tensor]:
    r"""Stabilize a local certificate by discarding unresolved energy columns.

    Euclidean QR can retain columns whose ``Q.T A Q`` energy is below working
    precision relative to the leading sampled energy.  Inverting those
    directions makes a rigorous solve-error envelope useless even when they
    have no material effect on the shorted residual.

    This helper applies diagonal-pivoted Cholesky to the *unshifted* energy
    core and retries the exact same local certificate on positive principal
    subsets.  It never alters ``A`` or adds a ridge.  Every returned model is
    therefore still a true Nystr枚m shorting for a smaller test space, so its
    certificate remains valid.  The candidate with the smallest certified
    upper bound is returned.
    """

    if int(max_attempts) <= 0:
        raise ValueError("max_attempts must be positive")
    rank = int(basis.shape[1])
    if rank == 0:
        certificate = local_nystrom_frobenius_certificate(
            block, basis, response=response
        )
        return certificate, basis, response
    core = basis.T @ response
    core = 0.5 * (core + core.T)
    eps = torch.finfo(block.dtype).eps
    scale = max(
        float(torch.max(torch.abs(torch.diagonal(core))).item()),
        torch.finfo(block.dtype).tiny,
    )
    tolerance = eps * max(rank, int(block.shape[0]), 1) * scale
    best: Optional[tuple[LocalFrobeniusCertificate, Tensor, Tensor]] = None
    seen: set[Tuple[int, ...]] = set()

    for attempt in range(int(max_attempts)):
        if attempt == 0:
            retained = torch.arange(
                rank, dtype=torch.long, device=basis.device
            )
        else:
            retained = _pivoted_cholesky_psd_indices(
                core, diagonal_tolerance=tolerance
            )
            tolerance *= 10.0
        key = tuple(int(value) for value in retained.tolist())
        if not key or key in seen:
            continue
        seen.add(key)
        candidate_basis = basis[:, retained]
        candidate_response = response[:, retained]
        candidate_core = candidate_basis.T @ candidate_response
        candidate_core = 0.5 * (
            candidate_core + candidate_core.T
        )
        core_cholesky, core_info = torch.linalg.cholesky_ex(
            candidate_core, check_errors=False
        )
        if int(core_info.max().item()) != 0:
            continue
        # An invertible right-coordinate change leaves the test space and its
        # Nyström shorting unchanged.  Scale the retained columns so their
        # A-energy core is the identity; this removes the artificial inverse
        # condition number from the residual certificate.
        candidate_basis = torch.linalg.solve_triangular(
            core_cholesky,
            candidate_basis.T,
            upper=False,
        ).T
        candidate_response = torch.linalg.solve_triangular(
            core_cholesky,
            candidate_response.T,
            upper=False,
        ).T
        for _ in range(2):
            corrected_core = candidate_basis.T @ candidate_response
            corrected_core = 0.5 * (
                corrected_core + corrected_core.T
            )
            correction, correction_info = torch.linalg.cholesky_ex(
                corrected_core, check_errors=False
            )
            if int(correction_info.max().item()) != 0:
                break
            candidate_basis = torch.linalg.solve_triangular(
                correction,
                candidate_basis.T,
                upper=False,
            ).T
            candidate_response = torch.linalg.solve_triangular(
                correction,
                candidate_response.T,
                upper=False,
            ).T
        try:
            certificate = local_nystrom_frobenius_certificate(
                block,
                candidate_basis,
                response=candidate_response,
            )
        except (FloatingPointError, ValueError):
            continue
        if (
            best is None
            or certificate.frobenius_residual
            < best[0].frobenius_residual
        ):
            best = (certificate, candidate_basis, candidate_response)
        if certificate.frobenius_residual <= float(desired_upper_bound):
            break
        # Once the inverse test is comfortably away from one, further
        # screening usually increases the approximation residual.  Retain the
        # current best rather than spending all fallback attempts.
        if (
            certificate.inverse_bound_residual_upper <= 1.0e-3
            and attempt > 0
        ):
            break
    if best is None:
        raise FloatingPointError(
            "no unshifted energy-screened local certificate was verified"
        )
    return best


def energy_normalize_local_nystrom_basis_no_svd(
    block: Tensor,
    basis: Tensor,
) -> tuple[Tensor, Tensor, LocalFrobeniusCertificate]:
    r"""Stably re-coordinate one local Nystr枚m test space.

    The returned basis spans the same numerically resolved subspace as the
    input, but its unshifted ``Q.T A Q`` core is energy-normalized.  The tuple
    is ``(basis, A@basis, certificate)``.  This operation is recommended for
    fixed-rank Raw/BR baselines as well as for the adaptive builder; otherwise
    two mathematically identical test spaces can receive radically different
    floating certificates merely because one core is poorly scaled.
    """

    _validate_floating_tensor(block, "energy block")
    _validate_floating_tensor(basis, "local Nystrom basis")
    if block.ndim != 2 or block.shape[0] != block.shape[1]:
        raise ValueError("energy block must be square")
    if basis.ndim != 2 or basis.shape[0] != block.shape[0]:
        raise ValueError("local Nystrom basis has incompatible shape")
    response = block @ basis
    certificate, normalized, normalized_response = (
        _energy_screened_local_frobenius_certificate(
            block,
            basis,
            response,
            desired_upper_bound=float("inf"),
        )
    )
    return normalized, normalized_response, certificate


def _rank_parameter_tuple(
    value: Union[int, Sequence[int]],
    count: int,
    name: str,
    *,
    allow_zero: bool,
) -> Tuple[int, ...]:
    if isinstance(value, int):
        result = (int(value),) * count
    else:
        result = tuple(int(entry) for entry in value)
        if len(result) != count:
            raise ValueError(f"{name} must have one entry per block")
    lower = 0 if allow_zero else 1
    if any(entry < lower for entry in result):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} entries must be {qualifier}")
    return result


def build_frobenius_certified_adaptive_br(
    diagonal_blocks: Sequence[Tensor],
    lambda_reg: float,
    target_condition_number: float,
    *,
    initial_rank: Union[int, Sequence[int]] = 8,
    rank_increment: Union[int, Sequence[int]] = 8,
    max_local_ranks: Optional[Sequence[int]] = None,
    max_total_rank: Optional[int] = None,
    max_setup_seconds: Optional[float] = None,
    local_gaussian_blocks: Optional[Sequence[Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    qr_tolerance: Optional[float] = None,
) -> tuple[Tensor, FrobeniusAdaptiveBRDiagnostics]:
    r"""Build a no-SVD Frobenius-certified adaptive BR test space.

    Block ``i`` uses the nested range
    ``Q_i(k)=orth(A_i Omega_i[:, :k])`` and the fixed local budget

    ``(target_condition_number-1) lambda ||A_i||_F / sum_j ||A_j||_F``.

    Supplying ``local_gaussian_blocks`` makes those nested draws explicit, so
    Raw, fixed-rank BR, and FC-AdaBR can use elementwise identical ``Omega_i``.
    A rank or time cap returns the best basis with ``certified=False``; callers
    should then fall back to CG.
    """

    start = perf_counter()
    blocks = tuple(diagonal_blocks)
    if not blocks:
        raise ValueError("diagonal_blocks must be nonempty")
    if not math.isfinite(float(lambda_reg)) or lambda_reg <= 0.0:
        raise ValueError("lambda_reg must be finite and strictly positive")
    if (
        not math.isfinite(float(target_condition_number))
        or target_condition_number <= 1.0
    ):
        raise ValueError("target_condition_number must be finite and greater than one")
    if max_setup_seconds is not None and (
        not math.isfinite(float(max_setup_seconds)) or max_setup_seconds <= 0.0
    ):
        raise ValueError("max_setup_seconds must be finite and positive")

    reference = blocks[0]
    _validate_floating_tensor(reference, "diagonal block 0")
    reference_dtype = reference.dtype
    reference_device = reference.device
    sizes: list[int] = []
    block_norms: list[float] = []
    for index, block in enumerate(blocks):
        _validate_floating_tensor(block, f"diagonal block {index}")
        if block.ndim != 2 or block.shape[0] != block.shape[1]:
            raise ValueError(f"diagonal block {index} must be square")
        if block.dtype != reference_dtype or block.device != reference_device:
            raise ValueError("all diagonal blocks must share dtype and device")
        size = int(block.shape[0])
        eps = torch.finfo(block.dtype).eps
        norm = float(torch.linalg.vector_norm(block).item())
        if float(torch.linalg.vector_norm(block - block.T).item()) > (
            100.0 * eps * max(size, 1) * max(norm, 1.0)
        ):
            raise ValueError(f"diagonal block {index} must be symmetric")
        sizes.append(size)
        block_norms.append(norm)

    block_count = len(blocks)
    initial = _rank_parameter_tuple(
        initial_rank, block_count, "initial_rank", allow_zero=True
    )
    increments = _rank_parameter_tuple(
        rank_increment, block_count, "rank_increment", allow_zero=False
    )
    if max_local_ranks is None:
        local_caps = tuple(sizes)
    else:
        local_caps = _rank_parameter_tuple(
            max_local_ranks, block_count, "max_local_ranks", allow_zero=True
        )
        local_caps = tuple(
            min(cap, size) for cap, size in zip(local_caps, sizes)
        )

    supplied_draws: Optional[Tuple[Tensor, ...]]
    if local_gaussian_blocks is None:
        supplied_draws = None
    else:
        supplied_draws = tuple(local_gaussian_blocks)
        if len(supplied_draws) != block_count:
            raise ValueError("local_gaussian_blocks must have one matrix per block")
        adjusted_caps = list(local_caps)
        for index, (omega, size) in enumerate(zip(supplied_draws, sizes)):
            _validate_floating_tensor(omega, f"local Gaussian block {index}")
            if omega.ndim != 2 or omega.shape[0] != size:
                raise ValueError(
                    f"local Gaussian block {index} has incompatible shape"
                )
            if omega.dtype != reference_dtype or omega.device != reference_device:
                raise ValueError(
                    "local Gaussian blocks and diagonal blocks must share dtype and device"
                )
            adjusted_caps[index] = min(adjusted_caps[index], int(omega.shape[1]))
        local_caps = tuple(adjusted_caps)

    total_capacity = sum(local_caps)
    if max_total_rank is None:
        total_rank_cap = total_capacity
    else:
        total_rank_cap = int(max_total_rank)
        if total_rank_cap < 0:
            raise ValueError("max_total_rank must be nonnegative")
        total_rank_cap = min(total_rank_cap, total_capacity)

    total_block_norm = sum(block_norms)
    total_error_budget = (
        (float(target_condition_number) - 1.0) * float(lambda_reg)
    )
    if total_block_norm:
        local_budgets = tuple(
            total_error_budget * norm / total_block_norm
            for norm in block_norms
        )
    else:
        local_budgets = (0.0,) * block_count

    local_bases: list[Tensor] = [
        block.new_zeros((size, 0)) for block, size in zip(blocks, sizes)
    ]
    euclidean_bases: list[Tensor] = [
        block.new_zeros((size, 0)) for block, size in zip(blocks, sizes)
    ]
    local_responses: list[Tensor] = [
        block.new_zeros((size, 0)) for block, size in zip(blocks, sizes)
    ]
    sketch_scales = [0.0] * block_count
    consumed = [0] * block_count
    filtering_seconds = 0.0
    orthogonalization_seconds = 0.0
    initial_certificates = [
        local_nystrom_frobenius_certificate(block, local_basis)
        for block, local_basis in zip(blocks, local_bases)
    ]
    certificate_seconds = sum(
        item.setup_seconds for item in initial_certificates
    )
    residuals = [
        item.frobenius_residual for item in initial_certificates
    ]
    raw_residuals = [
        item.raw_frobenius_residual for item in initial_certificates
    ]
    solve_inflations = [
        item.solve_residual_inflation for item in initial_certificates
    ]
    roundoff_inflations = [
        item.roundoff_inflation for item in initial_certificates
    ]
    inverse_bound_residuals = [
        item.inverse_bound_residual_upper for item in initial_certificates
    ]
    inverse_bound_modes = [
        item.inverse_bound_mode for item in initial_certificates
    ]
    filtered_matmat_count = 0
    certificate_matmat_count = 0
    filtered_multiply_work = 0
    certificate_multiply_work = 0
    stop_reason = "local_rank_cap"
    certificate_verification_failed = False

    while True:
        certificate = sum(residuals)
        if certificate <= total_error_budget:
            stop_reason = "certificate_met"
            break
        current_rank = sum(int(q.shape[1]) for q in local_bases)
        if current_rank >= total_rank_cap:
            stop_reason = "total_rank_cap"
            break
        if (
            max_setup_seconds is not None
            and perf_counter() - start >= float(max_setup_seconds)
        ):
            stop_reason = "setup_time_cap"
            break

        active = [
            index
            for index in range(block_count)
            if residuals[index] > local_budgets[index]
            and consumed[index] < local_caps[index]
            and local_bases[index].shape[1] < sizes[index]
        ]
        if not active:
            stop_reason = (
                "certificate_numerical_limit"
                if certificate_verification_failed
                else "local_rank_cap"
            )
            break

        effective_progress = False
        cap_interrupted = False
        for index in active:
            current_rank = sum(int(q.shape[1]) for q in local_bases)
            remaining_total = total_rank_cap - current_rank
            if remaining_total <= 0:
                stop_reason = "total_rank_cap"
                cap_interrupted = True
                break
            requested = (
                initial[index]
                if consumed[index] == 0 and initial[index] > 0
                else increments[index]
            )
            available = local_caps[index] - consumed[index]
            take = min(requested, available, remaining_total)
            if take <= 0:
                continue

            if supplied_draws is None:
                omega = torch.randn(
                    sizes[index],
                    take,
                    dtype=reference_dtype,
                    device=reference_device,
                    generator=generator,
                )
            else:
                begin = consumed[index]
                omega = supplied_draws[index][:, begin : begin + take]
            consumed[index] += take

            operation_start = perf_counter()
            candidate = blocks[index] @ omega
            filtering_seconds += perf_counter() - operation_start
            filtered_matmat_count += 1
            filtered_multiply_work += sizes[index] * sizes[index] * take

            operation_start = perf_counter()
            batch_scale = float(
                torch.max(
                    torch.linalg.vector_norm(candidate, dim=0)
                ).item()
            )
            sketch_scales[index] = max(
                sketch_scales[index], batch_scale
            )
            candidate_tolerance = (
                float(qr_tolerance)
                if qr_tolerance is not None
                else (
                    torch.finfo(reference_dtype).eps
                    * max(sizes[index], local_caps[index], 1)
                    * max(
                        sketch_scales[index],
                        torch.finfo(reference_dtype).tiny,
                    )
                )
            )
            existing = euclidean_bases[index]
            if existing.shape[1]:
                for _ in range(2):
                    candidate = candidate - existing @ (existing.T @ candidate)
            new_basis = rank_revealing_qr_no_svd(
                candidate, candidate_tolerance
            )
            if new_basis.shape[1] and existing.shape[1]:
                for _ in range(2):
                    new_basis = new_basis - existing @ (existing.T @ new_basis)
                normalized_tolerance = (
                    torch.finfo(reference_dtype).eps
                    * max(sizes[index], int(new_basis.shape[1]), 1)
                )
                new_basis = rank_revealing_qr_no_svd(
                    new_basis, normalized_tolerance
                )
            orthogonalization_seconds += perf_counter() - operation_start
            if new_basis.shape[1] == 0:
                continue

            operation_start = perf_counter()
            candidate_euclidean = torch.cat(
                (existing, new_basis), dim=1
            )
            try:
                try:
                    (
                        candidate_basis,
                        candidate_response,
                        candidate_euclidean,
                    ) = energy_orthonormalize_basis_no_svd(
                        blocks[index],
                        candidate_euclidean,
                    )
                except ValueError:
                    # A singular diagonal block cannot use a whole-block
                    # Cholesky coordinate.  Retain the original Euclidean
                    # path and let unshifted energy-core screening decide
                    # whether a rigorous certificate is possible.
                    candidate_basis = candidate_euclidean
                    candidate_response = (
                        blocks[index] @ candidate_basis
                    )
                certificate_matmat_count += 1
                certificate_multiply_work += (
                    sizes[index]
                    * sizes[index]
                    * int(candidate_basis.shape[1])
                )
                (
                    local_certificate,
                    candidate_basis,
                    candidate_response,
                ) = _energy_screened_local_frobenius_certificate(
                    blocks[index],
                    candidate_basis,
                    candidate_response,
                    desired_upper_bound=local_budgets[index],
                )
                candidate_euclidean = rank_revealing_qr_no_svd(
                    candidate_basis
                )
            except (FloatingPointError, ValueError):
                # The new energy core is too ill-conditioned for the
                # Neumann inverse-norm verification even after unshifted
                # pivoted-Cholesky energy screening.  Keep the last verified
                # nested space and freeze this block.  A caller may then make
                # the declared CG fallback; adding a shift here would change
                # the shorted residual and invalidate the certificate.
                certificate_seconds += perf_counter() - operation_start
                local_caps = tuple(
                    consumed[position]
                    if position == index
                    else local_caps[position]
                    for position in range(block_count)
                )
                certificate_verification_failed = True
                continue
            certificate_seconds += perf_counter() - operation_start
            local_bases[index] = candidate_basis
            euclidean_bases[index] = candidate_euclidean
            local_responses[index] = candidate_response
            effective_progress = True
            residuals[index] = local_certificate.frobenius_residual
            raw_residuals[index] = local_certificate.raw_frobenius_residual
            solve_inflations[index] = (
                local_certificate.solve_residual_inflation
            )
            roundoff_inflations[index] = (
                local_certificate.roundoff_inflation
            )
            inverse_bound_residuals[index] = (
                local_certificate.inverse_bound_residual_upper
            )
            inverse_bound_modes[index] = (
                local_certificate.inverse_bound_mode
            )

            if sum(residuals) <= total_error_budget:
                stop_reason = "certificate_met"
                cap_interrupted = True
                break
            if (
                max_setup_seconds is not None
                and perf_counter() - start >= float(max_setup_seconds)
            ):
                stop_reason = "setup_time_cap"
                cap_interrupted = True
                break
        if cap_interrupted:
            break
        if not effective_progress:
            stop_reason = (
                "certificate_numerical_limit"
                if certificate_verification_failed
                else "numerical_rank_stagnation"
            )
            break

    certificate = sum(residuals)
    certified = certificate <= total_error_budget
    if certified:
        stop_reason = "certificate_met"
    ranks = tuple(int(q.shape[1]) for q in local_bases)
    total_rank = sum(ranks)
    basis = torch.block_diag(*local_bases)
    condition_upper = 1.0 + certificate / float(lambda_reg)
    diagnostics = FrobeniusAdaptiveBRDiagnostics(
        block_sizes=tuple(sizes),
        local_bases=tuple(local_bases),
        local_ranks=ranks,
        consumed_draw_columns=tuple(consumed),
        frobenius_residuals=tuple(float(value) for value in residuals),
        raw_frobenius_residuals=tuple(
            float(value) for value in raw_residuals
        ),
        solve_residual_inflations=tuple(
            float(value) for value in solve_inflations
        ),
        roundoff_inflations=tuple(
            float(value) for value in roundoff_inflations
        ),
        inverse_bound_residuals=tuple(
            float(value) for value in inverse_bound_residuals
        ),
        inverse_bound_modes=tuple(inverse_bound_modes),
        local_budgets=local_budgets,
        certificate=float(certificate),
        certified_condition_upper_bound=float(condition_upper),
        certified=bool(certified),
        stop_reason=stop_reason,
        lambda_reg=float(lambda_reg),
        target_condition_number=float(target_condition_number),
        total_error_budget=float(total_error_budget),
        total_rank=total_rank,
        uniform_rank_upper_bound=block_count * max(ranks, default=0),
        filtered_matmat_count=filtered_matmat_count,
        certificate_matmat_count=certificate_matmat_count,
        filtered_multiply_work=filtered_multiply_work,
        certificate_multiply_work=certificate_multiply_work,
        filtering_seconds=filtering_seconds,
        orthogonalization_seconds=orthogonalization_seconds,
        certificate_seconds=certificate_seconds,
        setup_seconds=perf_counter() - start,
    )
    return basis, diagnostics


def build_alpha_aware_nystrom_sample(
    diagonal_blocks: Sequence[Tensor],
    alpha_bases: Sequence[Tensor],
    coupling_core: Tensor,
    basis: Tensor,
    diagnostics: AlphaAwareBlockRangeDiagnostics,
    *,
    validation_tolerance: Optional[float] = None,
) -> tuple[Tensor, Tensor, AlphaAwareSampleDiagnostics]:
    r"""Lift an alpha-aware basis using the exact structure ``G=D+SKS^T``.

    Here ``D=block_diag(G_ii)``, ``S=block_diag(S_i)``, and the supplied
    symmetric ``coupling_core`` is ``K``.  Its diagonal blocks must vanish, as
    ``SKS^T`` represents ``C=G-D``.  The local columns are parsed as
    ``Q_i=[S_i,T_i]`` according to ``diagnostics``.  Consequently,

    .. math::

       G T_i=D T_i,\qquad G S_i=D S_i+S K(:,i).

    The routine forms ``Y=GQ`` from diagonal-block products and the compressed
    coupling ``S K``.  It forms the equal core ``Q.T Y`` as local diagonal
    cores plus ``K`` in the alpha-alpha coordinates.  No dense ``G`` and no
    spectral factorization are needed.

    For equal block size ``m``, alpha rank ``s``, local total rank ``q``, and
    ``d`` blocks, the sample work is ``O(d m^2 q+d^2 m s^2)`` and the core work
    is ``O(d m q^2+(d s)^2)``.  This should be compared with
    ``O(d N m q+d m q L)`` for the generic structured block lift and
    ``O(N^2 L+N L^2)`` for a dense global lift, where ``N=dm`` and ``L=dq``.

    These counts deliberately exclude construction and certification of the
    model-specific ``S_i`` and ``K``.  The speed claim is therefore conditional
    on those objects being available from the Gram model, not inferred from a
    black-box matrix or from the existing ``*_J.pth`` files.
    """

    start = perf_counter()
    if not isinstance(diagnostics, AlphaAwareBlockRangeDiagnostics):
        raise TypeError("diagnostics must come from build_alpha_aware_block_range_basis")
    blocks = tuple(diagonal_blocks)
    spaces = tuple(alpha_bases)
    if not blocks or len(blocks) != len(spaces):
        raise ValueError("diagonal_blocks and alpha_bases must have the same nonzero length")
    if len(blocks) != len(diagnostics.block_sizes):
        raise ValueError("block inputs are incompatible with alpha-aware diagnostics")
    _validate_floating_tensor(basis, "alpha-aware block basis")
    _validate_floating_tensor(coupling_core, "alpha coupling core")
    if basis.ndim != 2:
        raise ValueError("alpha-aware block basis must be a matrix")

    sizes = diagnostics.block_sizes
    alpha_ranks = diagnostics.alpha_ranks
    total_ranks = diagnostics.effective_ranks
    if not (
        len(sizes) == len(alpha_ranks) == len(total_ranks) == len(blocks)
    ):
        raise ValueError("alpha-aware diagnostics have inconsistent tuple lengths")
    if any(size <= 0 for size in sizes):
        raise ValueError("all block sizes must be positive")
    if any(alpha_rank < 0 for alpha_rank in alpha_ranks) or any(
        total_rank < alpha_rank
        for total_rank, alpha_rank in zip(total_ranks, alpha_ranks)
    ):
        raise ValueError("alpha-aware diagnostics contain invalid ranks")

    n = sum(sizes)
    total_rank = sum(total_ranks)
    total_alpha_rank = sum(alpha_ranks)
    if basis.shape != (n, total_rank):
        raise ValueError(
            f"basis has shape {tuple(basis.shape)}; expected {(n, total_rank)}"
        )
    if coupling_core.shape != (total_alpha_rank, total_alpha_rank):
        raise ValueError(
            "coupling_core has shape "
            f"{tuple(coupling_core.shape)}; expected "
            f"{(total_alpha_rank, total_alpha_rank)}"
        )
    if coupling_core.dtype != basis.dtype or coupling_core.device != basis.device:
        raise ValueError("coupling_core and basis must use the same dtype and device")

    eps = torch.finfo(basis.dtype).eps
    default_tolerance = 500.0 * eps * max(n, total_rank, total_alpha_rank, 1)
    tolerance = (
        default_tolerance
        if validation_tolerance is None
        else float(validation_tolerance)
    )
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("validation_tolerance must be finite and nonnegative")

    row_offsets = [0]
    column_offsets = [0]
    alpha_offsets = [0]
    for size, local_rank, alpha_rank in zip(sizes, total_ranks, alpha_ranks):
        row_offsets.append(row_offsets[-1] + size)
        column_offsets.append(column_offsets[-1] + local_rank)
        alpha_offsets.append(alpha_offsets[-1] + alpha_rank)

    local_qs: list[Tensor] = []
    for index, (block, alpha_basis, size, alpha_rank, local_rank) in enumerate(
        zip(blocks, spaces, sizes, alpha_ranks, total_ranks)
    ):
        _validate_floating_tensor(block, f"diagonal block {index}")
        _validate_floating_tensor(alpha_basis, f"alpha basis {index}")
        if block.shape != (size, size):
            raise ValueError(
                f"diagonal block {index} has shape {tuple(block.shape)}; "
                f"expected {(size, size)}"
            )
        if alpha_basis.shape != (size, alpha_rank):
            raise ValueError(
                f"alpha basis {index} has shape {tuple(alpha_basis.shape)}; "
                f"expected {(size, alpha_rank)}"
            )
        if (
            block.dtype != basis.dtype
            or alpha_basis.dtype != basis.dtype
            or block.device != basis.device
            or alpha_basis.device != basis.device
        ):
            raise ValueError("all alpha-aware lift inputs must use one dtype and device")
        block_scale = max(float(torch.linalg.vector_norm(block).item()), 1.0)
        block_symmetry_error = float(torch.linalg.vector_norm(block - block.T).item())
        if block_symmetry_error > tolerance * block_scale:
            raise ValueError(f"diagonal block {index} is not symmetric within tolerance")

        rb, re = row_offsets[index], row_offsets[index + 1]
        cb, ce = column_offsets[index], column_offsets[index + 1]
        local_q = basis[rb:re, cb:ce]
        local_qs.append(local_q)
        local_identity = torch.eye(
            local_rank, dtype=basis.dtype, device=basis.device
        )
        local_gram_error = float(
            torch.max(torch.abs(local_q.T @ local_q - local_identity)).item()
        )
        if local_gram_error > tolerance:
            raise ValueError(
                f"local basis {index} is not orthonormal; "
                f"max Gram error={local_gram_error:.3e}"
            )
        if alpha_rank:
            alpha_coordinate_error = float(
                torch.max(torch.abs(local_q[:, :alpha_rank] - alpha_basis)).item()
            )
            if alpha_coordinate_error > tolerance:
                raise ValueError(
                    f"local basis {index} does not begin with the supplied S_i coordinates; "
                    f"max error={alpha_coordinate_error:.3e}"
                )
            if local_rank > alpha_rank:
                complement_error = float(
                    torch.max(
                        torch.abs(alpha_basis.T @ local_q[:, alpha_rank:])
                    ).item()
                )
                if complement_error > tolerance:
                    raise ValueError(
                        f"local complement {index} is not orthogonal to S_i; "
                        f"max error={complement_error:.3e}"
                    )

        # The theorem-structured path ignores off-diagonal entries of Q, so
        # reject a matrix that is not block diagonal in the declared layout.
        if cb:
            left_error = float(torch.max(torch.abs(basis[rb:re, :cb])).item())
            if left_error > tolerance:
                raise ValueError("basis is not block diagonal in the declared partition")
        if ce < total_rank:
            right_error = float(torch.max(torch.abs(basis[rb:re, ce:])).item())
            if right_error > tolerance:
                raise ValueError("basis is not block diagonal in the declared partition")

    if total_alpha_rank:
        coupling_scale = max(float(torch.linalg.vector_norm(coupling_core).item()), 1.0)
        coupling_symmetry_error = float(
            torch.linalg.vector_norm(coupling_core - coupling_core.T).item()
        )
        if coupling_symmetry_error > tolerance * coupling_scale:
            raise ValueError("coupling_core must be symmetric")
        for index, alpha_rank in enumerate(alpha_ranks):
            ab, ae = alpha_offsets[index], alpha_offsets[index + 1]
            if alpha_rank:
                diagonal_error = float(
                    torch.linalg.vector_norm(coupling_core[ab:ae, ab:ae]).item()
                )
                if diagonal_error > tolerance * coupling_scale:
                    raise ValueError(
                        "diagonal blocks of coupling_core must vanish because "
                        "C=G-block_diag(G_ii)"
                    )

    sample = basis.new_zeros((n, total_rank))
    core = basis.new_zeros((total_rank, total_rank))
    diagonal_products: list[Tensor] = []
    diagonal_sample_work = 0
    diagonal_start = perf_counter()
    for index, (block, local_q, size, local_rank) in enumerate(
        zip(blocks, local_qs, sizes, total_ranks)
    ):
        rb, re = row_offsets[index], row_offsets[index + 1]
        cb, ce = column_offsets[index], column_offsets[index + 1]
        diagonal_product = block @ local_q
        diagonal_products.append(diagonal_product)
        sample[rb:re, cb:ce] = diagonal_product
        diagonal_sample_work += size * size * local_rank
    diagonal_sample_seconds = perf_counter() - diagonal_start

    compressed_coupling_work = 0
    coupling_matmat_count = 0
    coupling_start = perf_counter()
    if total_alpha_rank:
        for row_index, (alpha_basis, size, alpha_rank) in enumerate(
            zip(spaces, sizes, alpha_ranks)
        ):
            if alpha_rank == 0:
                continue
            rb, re = row_offsets[row_index], row_offsets[row_index + 1]
            ab, ae = alpha_offsets[row_index], alpha_offsets[row_index + 1]
            compressed_row = alpha_basis @ coupling_core[ab:ae, :]
            coupling_matmat_count += 1
            compressed_coupling_work += size * alpha_rank * total_alpha_rank
            for column_index, column_alpha_rank in enumerate(alpha_ranks):
                if column_alpha_rank == 0:
                    continue
                cab, cae = alpha_offsets[column_index], alpha_offsets[column_index + 1]
                cb = column_offsets[column_index]
                sample[
                    rb:re, cb : cb + column_alpha_rank
                ] += compressed_row[:, cab:cae]
    compressed_coupling_seconds = perf_counter() - coupling_start

    structured_core_work = 0
    core_start = perf_counter()
    for index, (local_q, diagonal_product, size, local_rank) in enumerate(
        zip(local_qs, diagonal_products, sizes, total_ranks)
    ):
        cb, ce = column_offsets[index], column_offsets[index + 1]
        core[cb:ce, cb:ce] = local_q.T @ diagonal_product
        structured_core_work += size * local_rank * local_rank
    if total_alpha_rank:
        for row_index, row_alpha_rank in enumerate(alpha_ranks):
            if row_alpha_rank == 0:
                continue
            rab, rae = alpha_offsets[row_index], alpha_offsets[row_index + 1]
            rcb = column_offsets[row_index]
            for column_index, column_alpha_rank in enumerate(alpha_ranks):
                if column_alpha_rank == 0:
                    continue
                cab, cae = alpha_offsets[column_index], alpha_offsets[column_index + 1]
                ccb = column_offsets[column_index]
                core[
                    rcb : rcb + row_alpha_rank,
                    ccb : ccb + column_alpha_rank,
                ] += coupling_core[rab:rae, cab:cae]
        # Copying/adding the compressed alpha-alpha core is small but not free.
        compressed_coupling_work += total_alpha_rank * total_alpha_rank
    core = 0.5 * (core + core.T)
    structured_core_seconds = perf_counter() - core_start

    _validate_floating_tensor(sample, "alpha-aware global sketch")
    _validate_floating_tensor(core, "alpha-aware Nystrom core")
    theorem_structured_work = (
        diagonal_sample_work + compressed_coupling_work + structured_core_work
    )
    generic_block_sample_work = sum(
        n * size * local_rank
        for size, local_rank in zip(sizes, total_ranks)
    )
    generic_block_core_work = sum(
        size * local_rank * total_rank
        for size, local_rank in zip(sizes, total_ranks)
    )
    dense_global_sample_work = n * n * total_rank
    dense_global_core_work = n * total_rank * total_rank
    sample_diagnostics = AlphaAwareSampleDiagnostics(
        diagonal_block_matmat_count=sum(local_rank > 0 for local_rank in total_ranks),
        coupling_matmat_count=coupling_matmat_count,
        sampled_columns=total_rank,
        diagonal_sample_work=diagonal_sample_work,
        compressed_coupling_work=compressed_coupling_work,
        structured_core_work=structured_core_work,
        theorem_structured_work=theorem_structured_work,
        generic_block_sample_work=generic_block_sample_work,
        generic_block_core_work=generic_block_core_work,
        dense_global_sample_work=dense_global_sample_work,
        dense_global_core_work=dense_global_core_work,
        diagonal_sample_seconds=diagonal_sample_seconds,
        compressed_coupling_seconds=compressed_coupling_seconds,
        structured_core_seconds=structured_core_seconds,
        elapsed_seconds=perf_counter() - start,
    )
    return sample, core, sample_diagnostics


def build_block_nystrom_sample(
    block_column_matmat: BlockMatMat,
    basis: Tensor,
    block_sizes: Sequence[int],
    block_ranks: Sequence[int],
) -> tuple[Tensor, Tensor, BlockSampleDiagnostics]:
    """Compute ``Y = G Q`` and ``Q.T Y`` using the block sparsity of Q.

    The callback ``block_column_matmat(j, Q_j)`` must return
    ``G[:, I_j] @ Q_j``.  Both the global lift and core contraction avoid the
    zero entries that a dense multiplication by block-diagonal Q would visit.
    """

    start = perf_counter()
    _validate_floating_tensor(basis, "block range basis")
    if basis.ndim != 2:
        raise ValueError("basis must be a matrix")
    sizes = tuple(int(size) for size in block_sizes)
    ranks = tuple(int(rank) for rank in block_ranks)
    if not sizes or len(sizes) != len(ranks):
        raise ValueError("block_sizes and block_ranks must have the same nonzero length")
    if any(size <= 0 for size in sizes) or any(rank < 0 for rank in ranks):
        raise ValueError("block sizes must be positive and effective ranks nonnegative")
    n = sum(sizes)
    total_rank = sum(ranks)
    if total_rank == 0:
        raise ValueError("at least one block must have positive effective rank")
    if basis.shape != (n, total_rank):
        raise ValueError(f"basis has shape {tuple(basis.shape)}; expected {(n, total_rank)}")

    row_offsets = [0]
    column_offsets = [0]
    for size, rank in zip(sizes, ranks):
        row_offsets.append(row_offsets[-1] + size)
        column_offsets.append(column_offsets[-1] + rank)

    sample_parts: list[Tensor] = []
    structured_work = 0
    block_matmat_seconds = 0.0
    for index, (size, rank) in enumerate(zip(sizes, ranks)):
        rb, re = row_offsets[index], row_offsets[index + 1]
        cb, ce = column_offsets[index], column_offsets[index + 1]
        local_basis = basis[rb:re, cb:ce]
        if rank == 0:
            sample_parts.append(basis.new_zeros((n, 0)))
            continue
        operation_start = perf_counter()
        sample_part = block_column_matmat(index, local_basis)
        block_matmat_seconds += perf_counter() - operation_start
        _validate_floating_tensor(sample_part, f"global block sample {index}")
        if sample_part.shape != (n, rank):
            raise ValueError(
                f"block_column_matmat({index}, Q_i) returned {tuple(sample_part.shape)}; "
                f"expected {(n, rank)}"
            )
        sample_parts.append(sample_part)
        structured_work += n * size * rank
    sample = torch.cat(sample_parts, dim=1)

    operation_start = perf_counter()
    core_rows: list[Tensor] = []
    core_work = 0
    for index, (size, rank) in enumerate(zip(sizes, ranks)):
        rb, re = row_offsets[index], row_offsets[index + 1]
        cb, ce = column_offsets[index], column_offsets[index + 1]
        local_basis = basis[rb:re, cb:ce]
        core_rows.append(local_basis.T @ sample[rb:re, :])
        core_work += size * rank * total_rank
    core = torch.cat(core_rows, dim=0)
    core = 0.5 * (core + core.T)
    core_seconds = perf_counter() - operation_start

    diagnostics = BlockSampleDiagnostics(
        block_matmat_count=sum(rank > 0 for rank in ranks),
        sampled_columns=total_rank,
        structured_multiply_work=structured_work,
        dense_multiply_work=n * n * total_rank,
        core_multiply_work=core_work,
        block_matmat_seconds=block_matmat_seconds,
        core_seconds=core_seconds,
        elapsed_seconds=perf_counter() - start,
    )
    return sample, core, diagnostics


def build_dense_block_nystrom_sample(
    matrix: Tensor,
    basis: Tensor,
    block_sizes: Sequence[int],
    block_ranks: Sequence[int],
) -> tuple[Tensor, Tensor, BlockSampleDiagnostics]:
    """Batched dense-matrix implementation of the structured block lift.

    Equal blocks use two batched matrix multiplications.  This preserves the
    arithmetic saving of :func:`build_block_nystrom_sample` while avoiding a
    Python launch for every block, which matters on accelerators and threaded
    BLAS implementations.  Unequal blocks fall back to the general callback
    implementation.
    """

    if not isinstance(matrix, torch.Tensor) or not matrix.dtype.is_floating_point:
        raise TypeError("Gram matrix must be a floating-point torch.Tensor")
    _validate_floating_tensor(basis, "block range basis")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    sizes = tuple(int(size) for size in block_sizes)
    ranks = tuple(int(rank) for rank in block_ranks)
    if not sizes or len(sizes) != len(ranks):
        raise ValueError("block_sizes and block_ranks must have the same nonzero length")
    n = matrix.shape[0]
    if sum(sizes) != n or basis.shape != (n, sum(ranks)):
        raise ValueError("matrix, basis, and block partition are incompatible")
    if any(size <= 0 for size in sizes) or any(rank < 0 for rank in ranks):
        raise ValueError("block sizes must be positive and effective ranks nonnegative")
    if sum(ranks) == 0:
        raise ValueError("at least one block must have positive effective rank")

    if len(set(sizes)) != 1 or len(set(ranks)) != 1:
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)

        def column_action(index: int, local_basis: Tensor) -> Tensor:
            return matrix[:, offsets[index] : offsets[index + 1]] @ local_basis

        return build_block_nystrom_sample(column_action, basis, sizes, ranks)

    start = perf_counter()
    block_count = len(sizes)
    block_size = sizes[0]
    block_rank = ranks[0]
    total_rank = block_count * block_rank
    local_parts = []
    for index in range(block_count):
        rb = index * block_size
        cb = index * block_rank
        local_parts.append(basis[rb : rb + block_size, cb : cb + block_rank])
    local_basis = torch.stack(local_parts, dim=0)

    column_blocks = matrix.reshape(n, block_count, block_size).permute(1, 0, 2)
    operation_start = perf_counter()
    sample_by_block = torch.bmm(column_blocks, local_basis)
    sample = sample_by_block.permute(1, 0, 2).reshape(n, total_rank)
    block_matmat_seconds = perf_counter() - operation_start

    operation_start = perf_counter()
    sample_by_row = sample.reshape(block_count, block_size, total_rank)
    core_by_row = torch.bmm(local_basis.transpose(1, 2), sample_by_row)
    core = core_by_row.reshape(total_rank, total_rank)
    core = 0.5 * (core + core.T)
    core_seconds = perf_counter() - operation_start

    structured_work = n * sum(size * rank for size, rank in zip(sizes, ranks))
    core_work = sum(size * rank * total_rank for size, rank in zip(sizes, ranks))
    diagnostics = BlockSampleDiagnostics(
        block_matmat_count=1,
        sampled_columns=total_rank,
        structured_multiply_work=structured_work,
        dense_multiply_work=n * n * total_rank,
        core_multiply_work=core_work,
        block_matmat_seconds=block_matmat_seconds,
        core_seconds=core_seconds,
        elapsed_seconds=perf_counter() - start,
    )
    return sample, core, diagnostics


def _cholesky_qr(
    value: Tensor,
    *,
    max_passes: int,
    max_cholesky_attempts: int,
    shift_growth: float,
) -> tuple[Tensor, int, float]:
    """Orthonormalize a full-column-rank matrix by repeated CholeskyQR."""

    if max_passes < 2:
        raise ValueError("CholeskyQR requires at least two passes")
    q = value
    tolerance = 100.0 * torch.finfo(value.dtype).eps * max(value.shape)
    error = float("inf")
    identity = torch.eye(value.shape[1], dtype=value.dtype, device=value.device)
    for pass_index in range(1, max_passes + 1):
        gram = q.T @ q
        gram = 0.5 * (gram + gram.T)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.max().item()) != 0:
            factor, _, _ = _cholesky_with_diagonal_retry(
                gram,
                _floating_spacing(torch.linalg.vector_norm(gram)),
                max_cholesky_attempts,
                shift_growth,
            )
        q = torch.linalg.solve_triangular(factor, q.T, upper=False).T
        orthogonality = q.T @ q - identity
        error = float(torch.max(torch.abs(orthogonality)).item())
        if pass_index >= 2 and error <= tolerance:
            return q, pass_index, error
    if not math.isfinite(error) or error > max(1.0e-7, 10.0 * tolerance):
        raise RuntimeError(f"CholeskyQR failed to produce an orthonormal basis; error={error:.3e}")
    return q, max_passes, error


def _smallest_ritz_interval_cholesky(
    matrix: Tensor,
    *,
    inverse_iterations: int,
    bisection_steps: int,
    generator: Optional[torch.Generator] = None,
) -> tuple[float, float, int]:
    """Bracket the smallest eigenvalue using solves and Cholesky tests only.

    Rayleigh quotients from inverse iteration give valid upper bounds.  At each
    bisection point, ``matrix - t I`` is positive definite exactly when t lies
    below the smallest eigenvalue.  The returned lower endpoint is used by the
    preconditioner, so an unfinished bisection remains conservative.
    """

    if inverse_iterations < 0 or bisection_steps < 0:
        raise ValueError("Ritz iteration counts must be nonnegative")
    rank = matrix.shape[0]
    if rank == 1:
        value = max(float(matrix[0, 0].item()), 0.0)
        return value, value, 0
    identity = torch.eye(rank, dtype=matrix.dtype, device=matrix.device)
    diagonal_upper = max(float(torch.diagonal(matrix).min().item()), 0.0)
    upper = diagonal_upper

    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    if int(info.max().item()) == 0 and inverse_iterations > 0:
        if generator is None:
            indices = torch.arange(1, rank + 1, dtype=matrix.dtype, device=matrix.device)
            starts = torch.stack((torch.ones_like(indices), torch.sin(indices)), dim=1)
        else:
            starts = torch.randn(
                rank, 2, dtype=matrix.dtype, device=matrix.device, generator=generator
            )
        starts = starts / torch.linalg.vector_norm(starts, dim=0, keepdim=True)
        vectors = starts
        for _ in range(inverse_iterations):
            vectors = torch.cholesky_solve(vectors, factor, upper=False)
            vectors = vectors / torch.linalg.vector_norm(vectors, dim=0, keepdim=True)
        products = matrix @ vectors
        quotients = torch.sum(vectors * products, dim=0)
        upper = min(upper, max(float(quotients.min().item()), 0.0))

    lower = 0.0
    completed = 0
    for completed in range(1, bisection_steps + 1):
        midpoint = 0.5 * (lower + upper)
        if midpoint <= lower or midpoint >= upper:
            break
        _, info = torch.linalg.cholesky_ex(matrix - midpoint * identity, check_errors=False)
        if int(info.max().item()) == 0:
            lower = midpoint
        else:
            upper = midpoint
    return lower, upper, completed


def _smallest_ritz_rayleigh_from_cholesky(
    matrix: Tensor,
    factor: Tensor,
    *,
    inverse_iterations: int,
    generator: Optional[torch.Generator] = None,
) -> tuple[float, float, int]:
    """Estimate the smallest Ritz value using an existing Cholesky factor.

    The returned Rayleigh quotient is an upper estimate of the smallest
    eigenvalue.  Reusing ``factor`` keeps the extra work at
    ``O(inverse_iterations * rank**2)`` and avoids another factorization.
    The residual is ``||A v - rho v||_2`` for the selected normalized vector.
    """

    if inverse_iterations < 0:
        raise ValueError("inverse_iterations must be nonnegative")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Rayleigh matrix must be square")
    rank = matrix.shape[0]
    if rank == 0:
        raise ValueError("Rayleigh matrix must be nonempty")
    if rank == 1:
        value = float(matrix[0, 0].item())
        return value, 0.0, 0

    if generator is None:
        indices = torch.arange(1, rank + 1, dtype=matrix.dtype, device=matrix.device)
        vectors = torch.stack((torch.ones_like(indices), torch.sin(indices)), dim=1)
    else:
        vectors = torch.randn(
            rank, 2, dtype=matrix.dtype, device=matrix.device, generator=generator
        )
    vectors = vectors / torch.linalg.vector_norm(vectors, dim=0, keepdim=True)
    for _ in range(inverse_iterations):
        vectors = torch.cholesky_solve(vectors, factor, upper=False)
        norms = torch.linalg.vector_norm(vectors, dim=0, keepdim=True)
        if not bool(torch.isfinite(norms).all()) or bool((norms <= 0.0).any()):
            raise FloatingPointError("inverse iteration produced an invalid vector norm")
        vectors = vectors / norms

    products = matrix @ vectors
    quotients = torch.sum(vectors * products, dim=0)
    selected = int(torch.argmin(quotients).item())
    estimate = quotients[selected]
    residual = torch.linalg.vector_norm(
        products[:, selected] - estimate * vectors[:, selected]
    )
    if not bool(torch.isfinite(estimate)) or float(estimate.item()) <= 0.0:
        raise FloatingPointError("smallest Ritz estimate is non-positive or non-finite")
    return float(estimate.item()), float(residual.item()), inverse_iterations


def build_true_nystrom_factor(
    sample: Tensor,
    core_matrix: Tensor,
    *,
    eigenvalue_tolerance: Optional[float] = None,
    validation_tolerance: Optional[float] = None,
    operator_norm_upper_bound: Optional[float] = None,
) -> TrueNystromFactor:
    r"""Return an unshifted factor of the numerically rank-revealed model.

    ``sample`` is ``Y=GQ`` and ``core_matrix`` is ``W=Q.T Y``.  Cholesky is
    used without a shift when ``W`` is positive definite.  Singular PSD cores
    use a symmetric eigenvalue rank reveal.  In exact arithmetic,
    ``B B.T = Y W^\dagger Y.T`` when all strictly positive eigenvalues are
    retained.  A small core eigenvalue alone is not enough to discard a
    direction: the relevant omitted term is generated by
    ``Y V_drop Lambda_drop^{-1/2}``.  Positive directions whose normalized
    model action is not negligible are retained even below the nominal
    cutoff.  Remaining discarded directions must also have numerically zero
    sample action;
    otherwise this routine raises instead of silently changing the Nyström
    test space.  Near-null Rayleigh quotients receive an additional
    scale-invariant reliability check because ``q.T @ (G @ q)`` can lose all
    relative accuracy even when Cholesky happens to succeed.  With a valid
    ``operator_norm_upper_bound``, numerically ambiguous directions are
    dropped and that upper bound is reported as their conservative omission;
    without one, a significant ambiguous direction is rejected.
    """

    start = perf_counter()
    _validate_floating_tensor(sample, "Nystrom sample")
    _validate_floating_tensor(core_matrix, "Nystrom core")
    if sample.ndim != 2:
        raise ValueError("sample must be a matrix")
    if core_matrix.ndim != 2 or core_matrix.shape[0] != core_matrix.shape[1]:
        raise ValueError("core_matrix must be square")
    test_rank = int(sample.shape[1])
    if core_matrix.shape != (test_rank, test_rank):
        raise ValueError("core_matrix dimension must equal the number of sample columns")
    if core_matrix.dtype != sample.dtype or core_matrix.device != sample.device:
        raise ValueError("sample and core_matrix must use the same dtype and device")
    if operator_norm_upper_bound is not None and (
        not math.isfinite(float(operator_norm_upper_bound))
        or float(operator_norm_upper_bound) < 0.0
    ):
        raise ValueError(
            "operator_norm_upper_bound must be finite and nonnegative"
        )
    if test_rank == 0:
        return TrueNystromFactor(
            factor=sample.new_zeros((sample.shape[0], 0)),
            sample=sample,
            core_matrix=core_matrix,
            sketch_rank=0,
            retained_rank=0,
            factorization="empty",
            eigenvalue_tolerance=0.0,
            discarded_sample_norm=0.0,
            discarded_model_norm=0.0,
            setup_seconds=perf_counter() - start,
        )

    eps = torch.finfo(sample.dtype).eps
    core_scale = max(
        float(torch.linalg.matrix_norm(core_matrix, ord=2).item()),
        torch.finfo(sample.dtype).tiny,
    )
    validation = (
        500.0 * eps * max(test_rank, 1)
        if validation_tolerance is None
        else float(validation_tolerance)
    )
    if not math.isfinite(validation) or validation < 0.0:
        raise ValueError("validation_tolerance must be finite and nonnegative")
    if (
        float(torch.linalg.vector_norm(core_matrix - core_matrix.T).item())
        > validation * core_scale
    ):
        raise ValueError("core_matrix must be symmetric")
    core = 0.5 * (core_matrix + core_matrix.T)
    tolerance = (
        eps * max(test_rank, 1) * core_scale
        if eigenvalue_tolerance is None
        else float(eigenvalue_tolerance)
    )
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("eigenvalue_tolerance must be finite and nonnegative")

    # Cholesky success alone is insufficient near the nullspace: a
    # catastrophically cancelled positive Rayleigh quotient can normalize a
    # tiny sample column into an O(1), but incorrect, model direction.
    cholesky, cholesky_info = torch.linalg.cholesky_ex(
        core, check_errors=False
    )
    eigenvalues, eigenvectors = torch.linalg.eigh(core)
    if float(eigenvalues[0].item()) < -max(
        tolerance, validation * core_scale
    ):
        raise ValueError("core_matrix is not positive semidefinite")

    rotated_sample = sample @ eigenvectors
    directional_sample_norms = torch.linalg.vector_norm(
        rotated_sample, dim=0
    )
    sample_scale = max(
        float(torch.linalg.matrix_norm(sample, ord=2).item()),
        torch.finfo(sample.dtype).tiny,
    )
    positive = eigenvalues > 0.0
    rayleigh_reliability = (
        8.0 * eps * max(sample.shape)
    )
    reliable = positive & (
        eigenvalues
        > rayleigh_reliability * directional_sample_norms
    )
    # A tiny raw action is not a safe reason to ignore a direction: after
    # division by sqrt(mu), it can still contribute O(1).  Only an exactly
    # zero represented action is free.  Every other unreliable direction
    # needs the asserted global operator bound, or must be rejected.
    represented_nonzero = torch.any(rotated_sample != 0.0, dim=0)
    ambiguous_action = (~reliable) & represented_nonzero
    conservative_ambiguity_bound = 0.0
    if bool(ambiguous_action.any()):
        if operator_norm_upper_bound is None:
            raise ValueError(
                "near-null core direction has significant sample action; "
                "supply a valid operator_norm_upper_bound or rebuild the "
                "core more accurately"
            )
        conservative_ambiguity_bound = float(
            operator_norm_upper_bound
        )

    retained = reliable & (eigenvalues > tolerance)
    positive_discarded = reliable & ~retained
    discarded_model_norm = 0.0
    if bool(positive_discarded.any()):
        discarded_factor = rotated_sample[:, positive_discarded] * torch.rsqrt(
            eigenvalues[positive_discarded]
        ).unsqueeze(0)
        discarded_model_norm = float(
            torch.linalg.matrix_norm(discarded_factor, ord=2).item()
        ) ** 2
        model_scale = max(
            sample_scale**2 / core_scale,
            torch.finfo(sample.dtype).tiny,
        )
        if discarded_model_norm > validation * model_scale:
            # A small but reliable eigenvalue can still carry an O(1)
            # Nystrom term, so retain it rather than silently changing Q.
            retained = retained | positive_discarded
            discarded_model_norm = 0.0
    if conservative_ambiguity_bound:
        discarded_model_norm = max(
            discarded_model_norm,
            conservative_ambiguity_bound,
        )

    retained_rank = int(retained.sum().item())
    consistency_failed = False
    if retained_rank and operator_norm_upper_bound is not None:
        retained_sample = rotated_sample[:, retained]
        retained_values = eigenvalues[retained]
        retained_gram = retained_sample.T @ retained_sample
        consistency = (
            float(operator_norm_upper_bound)
            * torch.diag(retained_values)
            - retained_gram
        )
        consistency = 0.5 * (consistency + consistency.T)
        consistency_scale = max(
            float(
                torch.linalg.matrix_norm(retained_gram, ord=2).item()
            ),
            float(operator_norm_upper_bound)
            * float(torch.max(retained_values).item()),
            torch.finfo(sample.dtype).tiny,
        )
        consistency_failed = bool(
            torch.linalg.eigvalsh(consistency)[0]
            < -validation * consistency_scale
        )
        if consistency_failed:
            # The empty model preserves H <= G.  The supplied operator bound
            # accounts conservatively for every omitted direction.
            retained = torch.zeros_like(retained)
            retained_rank = 0
            discarded_model_norm = max(
                discarded_model_norm,
                float(operator_norm_upper_bound),
            )

    use_cholesky = bool(
        int(cholesky_info.max().item()) == 0
        and retained_rank == test_rank
        and not consistency_failed
    )
    if use_cholesky:
        factor = torch.linalg.solve_triangular(
            cholesky, sample.T, upper=False
        ).T
        factorization = "cholesky_screened"
    elif retained_rank:
        factor = rotated_sample[:, retained] * torch.rsqrt(
            eigenvalues[retained]
        ).unsqueeze(0)
        factorization = "eigh_rank_reveal"
    else:
        factor = sample.new_zeros((sample.shape[0], 0))
        factorization = (
            "eigh_consistency_fallback_empty"
            if consistency_failed
            else "eigh_rank_reveal"
        )
    discarded_sample = rotated_sample[:, ~retained]
    discarded_sample_norm = (
        float(torch.linalg.vector_norm(discarded_sample).item())
        if discarded_sample.shape[1]
        else 0.0
    )
    _validate_floating_tensor(factor, "true Nystrom factor")
    return TrueNystromFactor(
        factor=factor,
        sample=sample,
        core_matrix=core,
        sketch_rank=test_rank,
        retained_rank=retained_rank,
        factorization=factorization,
        eigenvalue_tolerance=float(tolerance),
        discarded_sample_norm=discarded_sample_norm,
        discarded_model_norm=discarded_model_norm,
        setup_seconds=perf_counter() - start,
    )


def build_stable_nystrom(
    matmat: Optional[MatMat],
    test_matrix: Tensor,
    lambda_reg: float,
    *,
    sample_matrix: Optional[Tensor] = None,
    core_matrix: Optional[Tensor] = None,
    test_gram_matrix: Optional[Tensor] = None,
    test_matrix_is_orthonormal: bool = False,
    initial_shift: Optional[float] = None,
    max_cholesky_attempts: int = 12,
    shift_growth: float = 10.0,
    max_cholesky_qr_passes: int = 3,
    ritz_inverse_iterations: int = 10,
    ritz_bisection_steps: int = 0,
    exact_capture: bool = False,
    ritz_generator: Optional[torch.Generator] = None,
) -> NystromFactors:
    """Build a Cholesky-only Nystrom PCG preconditioner.

    The ENGD stabilization is used only to obtain a Nystrom factor:

        C C.T = X.T Y_nu,       B = Y_nu C^{-T}.

    CholeskyQR then writes ``B B.T = U S U.T`` without diagonalizing B.  We
    remove the numerical shift in coordinates and implement PCG.pdf (5.3) for
    ``U (S - nu I) U.T``.  By default, its regularized smallest Ritz value is
    estimated by inverse iteration that reuses the final denominator Cholesky
    factor.  Setting ``ritz_bisection_steps`` to a positive value additionally
    computes a certified Cholesky interval for diagnostics.  Precomputed
    sample/core/Gram matrices allow
    the block algorithm to retain its structured arithmetic saving.  Set
    ``test_matrix_is_orthonormal=True`` only for a basis whose supplied (or
    freshly computed) Gram matrix passes the identity check; this skips the
    otherwise mandatory QR coordinate change without changing the operator.
    Set ``exact_capture=True`` only after independently certifying that the
    corrected Nystrom factor equals G (for the block method, this follows from
    certified local range capture).  In that special branch the unknown tail
    is zero and the applied scale is lambda, giving condition number one when
    no inverse jitter is needed.  No spectral decomposition is used.
    Supplying an independent ``ritz_generator`` uses two Gaussian inverse-
    iteration starts; for a fixed core their overlap with its smallest
    eigenspace is nonzero with probability one.  Without it, two deterministic
    starts are retained for backward-compatible reproducibility.
    """

    if lambda_reg <= 0.0:
        raise ValueError("lambda_reg must be strictly positive")
    if max_cholesky_attempts <= 0 or shift_growth <= 1.0:
        raise ValueError("invalid Cholesky retry parameters")
    if ritz_inverse_iterations < 0 or ritz_bisection_steps < 0:
        raise ValueError("Ritz iteration counts must be nonnegative")
    if not isinstance(exact_capture, bool):
        raise TypeError("exact_capture must be a bool")
    start = perf_counter()
    _validate_floating_tensor(test_matrix, "test matrix")
    if test_matrix.ndim != 2 or test_matrix.shape[1] == 0:
        raise ValueError("test matrix must be two-dimensional with at least one column")
    if test_matrix.shape[1] > test_matrix.shape[0]:
        raise ValueError("test matrix cannot have more columns than rows")

    # Work in an orthonormal coordinate system.  If callers have already
    # formed G X and X.T G X using the original full-rank X, transform those
    # quantities with X = Q R rather than repeating the expensive global
    # multiplication.  A separately verified fast path avoids this common
    # O(n L^2) coordinate change when a block-range basis is already
    # orthonormal.
    raw_x = test_matrix
    rank = raw_x.shape[1]
    coordinate_identity = torch.eye(rank, dtype=raw_x.dtype, device=raw_x.device)
    if not isinstance(test_matrix_is_orthonormal, bool):
        raise TypeError("test_matrix_is_orthonormal must be a bool")

    if test_matrix_is_orthonormal:
        if test_gram_matrix is None:
            observed_test_gram = raw_x.T @ raw_x
        else:
            _validate_floating_tensor(test_gram_matrix, "test Gram matrix")
            if test_gram_matrix.shape != (rank, rank):
                raise ValueError(
                    "test Gram matrix has shape "
                    f"{tuple(test_gram_matrix.shape)}; expected {(rank, rank)}"
                )
            observed_test_gram = 0.5 * (test_gram_matrix + test_gram_matrix.T)
        orthogonality_tolerance = (
            100.0 * torch.finfo(raw_x.dtype).eps * max(raw_x.shape)
        )
        if not torch.allclose(
            observed_test_gram,
            coordinate_identity,
            rtol=orthogonality_tolerance,
            atol=orthogonality_tolerance,
        ):
            error = float(
                torch.max(torch.abs(observed_test_gram - coordinate_identity)).item()
            )
            raise ValueError(
                "test_matrix_is_orthonormal=True but the supplied basis failed "
                f"the Gram check; max error={error:.3e}"
            )
        x = raw_x
        triangular_change: Optional[Tensor] = None
    else:
        x, triangular_change = torch.linalg.qr(raw_x, mode="reduced")
        diagonal = torch.abs(torch.diagonal(triangular_change))
        diagonal_scale = float(diagonal.max().item())
        rank_tolerance = (
            torch.finfo(raw_x.dtype).eps
            * max(raw_x.shape)
            * max(diagonal_scale, torch.finfo(raw_x.dtype).tiny)
        )
        if bool((diagonal <= rank_tolerance).any()):
            raise ValueError("test matrix must have numerically full column rank")

    def transform_right_inverse(value: Tensor) -> Tensor:
        # value @ R^{-1}, expressed as a lower-triangular solve on its
        # transpose to avoid forming an inverse.
        if triangular_change is None:
            return value
        return torch.linalg.solve_triangular(
            triangular_change.T, value.T, upper=False
        ).T

    def transform_congruence(value: Tensor) -> Tensor:
        # R^{-T} value R^{-1}, again using triangular solves only.
        if triangular_change is None:
            return value
        left = torch.linalg.solve_triangular(
            triangular_change.T, value, upper=False
        )
        return torch.linalg.solve_triangular(
            triangular_change.T, left.T, upper=False
        ).T

    if sample_matrix is None:
        if matmat is None:
            raise ValueError("matmat is required when sample_matrix is not supplied")
        y = matmat(x)
        matmat_count = 1
    else:
        _validate_floating_tensor(sample_matrix, "global sketch")
        if sample_matrix.shape != raw_x.shape:
            raise ValueError(
                f"sample has shape {tuple(sample_matrix.shape)}; expected {tuple(raw_x.shape)}"
            )
        y = transform_right_inverse(sample_matrix)
        matmat_count = 0
    _validate_floating_tensor(y, "global sketch")
    if y.shape != x.shape:
        raise ValueError(f"sample has shape {tuple(y.shape)}; expected {tuple(x.shape)}")

    if core_matrix is None:
        unshifted_core = x.T @ y
    else:
        _validate_floating_tensor(core_matrix, "Nystrom core")
        if core_matrix.shape != (rank, rank):
            raise ValueError(
                f"core has shape {tuple(core_matrix.shape)}; expected {(rank, rank)}"
            )
        unshifted_core = transform_congruence(core_matrix)
    _validate_floating_tensor(unshifted_core, "Nystrom core")
    if unshifted_core.shape != (rank, rank):
        raise ValueError(f"core has shape {tuple(unshifted_core.shape)}; expected {(rank, rank)}")
    unshifted_core = 0.5 * (unshifted_core + unshifted_core.T)

    if test_gram_matrix is not None and not test_matrix_is_orthonormal:
        _validate_floating_tensor(test_gram_matrix, "test Gram matrix")
        if test_gram_matrix.shape != (rank, rank):
            raise ValueError(
                "test Gram matrix has shape "
                f"{tuple(test_gram_matrix.shape)}; expected {(rank, rank)}"
            )
        # Exercise the same congruence transformation for validation and to
        # catch incompatible devices/dtypes.  In the working QR coordinates
        # the exact Gram matrix is the identity.
        transformed_test_gram = transform_congruence(test_gram_matrix)
        if not bool(torch.isfinite(transformed_test_gram).all()):
            raise ValueError("transformed test Gram matrix contains non-finite values")
    test_gram = coordinate_identity

    shift = _floating_spacing(torch.linalg.vector_norm(y)) if initial_shift is None else float(initial_shift)
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError("initial_shift must be finite and strictly positive")
    cholesky: Optional[Tensor] = None
    shifted_sample: Optional[Tensor] = None
    attempts = 0
    for attempts in range(1, max_cholesky_attempts + 1):
        shifted_sample = y + shift * x
        shifted_core = unshifted_core + shift * test_gram
        shifted_core = 0.5 * (shifted_core + shifted_core.T)
        candidate, info = torch.linalg.cholesky_ex(shifted_core, check_errors=False)
        if int(info.max().item()) == 0:
            cholesky = candidate
            break
        shift *= shift_growth
    if cholesky is None or shifted_sample is None:
        raise RuntimeError(
            "Cholesky of X.T (G + nu I) X failed after "
            f"{max_cholesky_attempts} attempts; X may be rank deficient"
        )

    # Lower-triangular convention: C C.T = X.T Y_nu, so B = Y_nu C^{-T}.
    sample_factor = torch.linalg.solve_triangular(cholesky, shifted_sample.T, upper=False).T

    range_basis, qr_passes, orthogonality_error = _cholesky_qr(
        sample_factor,
        max_passes=max_cholesky_qr_passes,
        max_cholesky_attempts=max_cholesky_attempts,
        shift_growth=shift_growth,
    )
    coordinate_factor = range_basis.T @ sample_factor
    shifted_coordinate = coordinate_factor @ coordinate_factor.T
    shifted_coordinate = 0.5 * (shifted_coordinate + shifted_coordinate.T)
    corrected_coordinate = shifted_coordinate - shift * coordinate_identity
    corrected_coordinate = 0.5 * (corrected_coordinate + corrected_coordinate.T)
    regularized_coordinate = corrected_coordinate + float(lambda_reg) * coordinate_identity
    inverse_cholesky, info = torch.linalg.cholesky_ex(regularized_coordinate, check_errors=False)
    if int(info.max().item()) == 0:
        preconditioner_jitter = 0.0
        inverse_regularization = float(lambda_reg)
        inverse_attempts = 1
    else:
        inverse_cholesky, preconditioner_jitter, retry_attempts = _cholesky_with_diagonal_retry(
            regularized_coordinate,
            _floating_spacing(torch.linalg.vector_norm(regularized_coordinate)),
            max_cholesky_attempts,
            shift_growth,
        )
        inverse_regularization = float(lambda_reg) + preconditioner_jitter
        inverse_attempts = 1 + retry_attempts

    denominator_coordinate = (
        corrected_coordinate + inverse_regularization * coordinate_identity
    )
    if exact_capture:
        if preconditioner_jitter != 0.0:
            raise RuntimeError(
                "exact_capture requires the unjittered denominator Cholesky; "
                "the condition-one certificate is unavailable with zeta > 0"
            )
        scale_estimate = float(lambda_reg)
        scale_rayleigh_residual = 0.0
        completed_inverse_iterations = 0
        preconditioner_scale = float(lambda_reg)
    else:
        scale_estimate, scale_rayleigh_residual, completed_inverse_iterations = (
            _smallest_ritz_rayleigh_from_cholesky(
                denominator_coordinate,
                inverse_cholesky,
                inverse_iterations=ritz_inverse_iterations,
                generator=ritz_generator,
            )
        )
        # PCG.pdf (5.3) uses theta_min + lambda.  This Rayleigh quotient is an
        # upper estimate of precisely that regularized quantity (including any
        # numerical jitter zeta), and it is never capped at lambda_reg.
        preconditioner_scale = scale_estimate

    estimated_corrected_tail = max(scale_estimate - inverse_regularization, 0.0)
    shifted_lower = 0.0
    shifted_upper = estimated_corrected_tail + shift
    corrected_lower = 0.0
    corrected_upper = estimated_corrected_tail
    certified_tail_scale = 0.0
    completed_bisections = 0
    if ritz_bisection_steps > 0 and not exact_capture:
        regularized_lower, regularized_upper, completed_bisections = (
            _smallest_ritz_interval_cholesky(
                denominator_coordinate,
                inverse_iterations=ritz_inverse_iterations,
                bisection_steps=ritz_bisection_steps,
                generator=ritz_generator,
            )
        )
        corrected_lower = max(regularized_lower - inverse_regularization, 0.0)
        corrected_upper = max(regularized_upper - inverse_regularization, 0.0)
        shifted_lower = corrected_lower + shift
        shifted_upper = corrected_upper + shift
        certified_tail_scale = corrected_lower

    return NystromFactors(
        sample_factor=sample_factor,
        range_basis=range_basis,
        shifted_coordinate_matrix=shifted_coordinate,
        corrected_coordinate_matrix=corrected_coordinate,
        core_cholesky=inverse_cholesky,
        lambda_reg=float(lambda_reg),
        inverse_regularization=float(inverse_regularization),
        preconditioner_jitter=float(preconditioner_jitter),
        stabilization_shift=float(shift),
        shifted_ritz_lower=float(shifted_lower),
        shifted_ritz_upper=float(shifted_upper),
        corrected_ritz_lower=float(corrected_lower),
        corrected_ritz_upper=float(corrected_upper),
        certified_tail_scale=float(certified_tail_scale),
        scale_estimate=float(scale_estimate),
        scale_rayleigh_residual=float(scale_rayleigh_residual),
        scale_inverse_iterations=int(completed_inverse_iterations),
        preconditioner_scale=float(preconditioner_scale),
        exact_capture=exact_capture,
        sketch_rank=rank,
        cholesky_attempts=attempts,
        core_cholesky_attempts=inverse_attempts,
        cholesky_qr_passes=qr_passes,
        orthogonality_error=orthogonality_error,
        ritz_bisection_steps=completed_bisections,
        matmat_count=matmat_count,
        setup_seconds=perf_counter() - start,
    )


def build_sample_core_ridge_preconditioner(
    sample: Tensor,
    core_matrix: Tensor,
    lambda_reg: float,
    *,
    core_tolerance: Optional[float] = None,
    max_screening_attempts: int = 12,
    max_refinement_steps: int = 2,
    refinement_trigger: float = 0.75,
) -> SampleCoreRidgePreconditioner:
    r"""Build ``lambda(H+lambda I)^{-1}`` directly from ``Y`` and ``W``.

    ``H=Y W^\dagger Y.T``.  For a positive core this uses

    ``lambda(H+lambda I)^-1
       = I - Y (Y.T Y + lambda W)^-1 Y.T``.

    If ``W`` is numerically singular, diagonal-pivoted Cholesky chooses a
    positive principal subset.  This safely constructs the true Nystr枚m
    model for the retained test columns without an SVD, eigensolver, or
    diagonal shift.  A Cholesky triangular solve energy-normalizes the
    retained coordinates without changing their Nyström model.
    """

    start = perf_counter()
    _validate_floating_tensor(sample, "Nystrom sample")
    _validate_floating_tensor(core_matrix, "Nystrom core")
    if sample.ndim != 2:
        raise ValueError("Nystrom sample must be a matrix")
    input_rank = int(sample.shape[1])
    if core_matrix.shape != (input_rank, input_rank):
        raise ValueError("Nystrom core has incompatible shape")
    if core_matrix.dtype != sample.dtype or core_matrix.device != sample.device:
        raise ValueError("Nystrom sample and core must share dtype and device")
    if not math.isfinite(float(lambda_reg)) or lambda_reg <= 0.0:
        raise ValueError("lambda_reg must be finite and strictly positive")
    if core_tolerance is not None and (
        not math.isfinite(float(core_tolerance)) or core_tolerance < 0.0
    ):
        raise ValueError("core_tolerance must be finite and nonnegative")
    if int(max_refinement_steps) < 0:
        raise ValueError("max_refinement_steps must be nonnegative")
    if int(max_screening_attempts) <= 0:
        raise ValueError("max_screening_attempts must be positive")
    if (
        not math.isfinite(float(refinement_trigger))
        or refinement_trigger <= 0.0
    ):
        raise ValueError("refinement_trigger must be finite and positive")

    if input_rank == 0:
        empty = sample.new_zeros((0, 0))
        return SampleCoreRidgePreconditioner(
            sample=sample,
            core_matrix=empty,
            normal_matrix=empty,
            normal_scaling=sample.new_zeros((0,)),
            balanced_normal_matrix=empty,
            normal_cholesky=empty,
            lambda_reg=float(lambda_reg),
            input_rank=0,
            rank=0,
            retained_indices=(),
            core_tolerance_used=0.0,
            screening_attempts=0,
            max_refinement_steps=int(max_refinement_steps),
            refinement_trigger=float(refinement_trigger),
            refinement_apply_count=0,
            refinement_step_count=0,
            setup_seconds=perf_counter() - start,
        )

    eps = torch.finfo(sample.dtype).eps
    core = 0.5 * (core_matrix + core_matrix.T)
    core_scale = max(
        float(torch.max(torch.abs(torch.diagonal(core))).item()),
        torch.finfo(sample.dtype).tiny,
    )
    symmetry_error = float(torch.linalg.vector_norm(core_matrix - core_matrix.T).item())
    if symmetry_error > 100.0 * eps * max(input_rank, 1) * max(
        float(torch.linalg.vector_norm(core_matrix).item()), core_scale
    ):
        raise ValueError("Nystrom core must be symmetric")
    initial_tolerance = (
        eps * max(input_rank, 1) * core_scale
        if core_tolerance is None
        else float(core_tolerance)
    )

    # Always perform the pivoted screen.  If the normal core is too close to
    # singular for an unshifted Cholesky in working precision, increase only
    # the pivot tolerance and rebuild the true Nyström model on the retained
    # principal subset.  This never adds a diagonal shift or changes the
    # sample-core formula; it merely discards numerically unresolved energy
    # directions and reports the actual applied rank.
    tolerance = float(initial_tolerance)
    screening_attempts = 0
    while True:
        screening_attempts += 1
        retained = _pivoted_cholesky_psd_indices(
            core, diagonal_tolerance=tolerance
        )
        retained_sample = sample[:, retained]
        retained_core = core[retained][:, retained]
        rank = int(retained.numel())
        factorization_succeeded = rank == 0
        if rank:
            retained_cholesky, retained_info = torch.linalg.cholesky_ex(
                retained_core, check_errors=False
            )
            factorization_succeeded = int(retained_info.max().item()) == 0
        if factorization_succeeded and rank:
            # Work in an energy-normalized coordinate:
            # W=L L.T and B=Y L^{-T} give exactly
            # Y W^{-1}Y.T=B B.T.  This is an invertible right-coordinate
            # change after the unshifted principal screen, not a spectral
            # truncation or a ridge shift.  It prevents the raw scale of W
            # from making the Woodbury core and its quadratic-form check
            # artificially ill-conditioned.
            retained_sample = torch.linalg.solve_triangular(
                retained_cholesky,
                retained_sample.T,
                upper=False,
            ).T
            retained_core = torch.eye(
                rank, dtype=sample.dtype, device=sample.device
            )
            normal = retained_sample.T @ retained_sample
            normal = 0.5 * (normal + normal.T)
            normal = normal + float(lambda_reg) * retained_core
            normal = 0.5 * (normal + normal.T)
            normal_diagonal = torch.diagonal(normal)
            factorization_succeeded = bool(
                torch.isfinite(normal_diagonal).all()
            ) and not bool((normal_diagonal <= 0.0).any())
            if factorization_succeeded:
                normal_scaling = torch.rsqrt(normal_diagonal)
                balanced_normal = (
                    normal_scaling[:, None]
                    * normal
                    * normal_scaling[None, :]
                )
                balanced_normal = 0.5 * (
                    balanced_normal + balanced_normal.T
                )
                normal_cholesky, normal_info = torch.linalg.cholesky_ex(
                    balanced_normal, check_errors=False
                )
                factorization_succeeded = (
                    int(normal_info.max().item()) == 0
                )
        if factorization_succeeded:
            if rank == 0:
                retained_sample = sample.new_zeros((sample.shape[0], 0))
                retained_core = sample.new_zeros((0, 0))
                normal = sample.new_zeros((0, 0))
                normal_scaling = sample.new_zeros((0,))
                balanced_normal = normal
                normal_cholesky = normal
            break
        if screening_attempts >= int(max_screening_attempts):
            raise RuntimeError(
                "sample-core pivot screening could not produce a "
                "numerically positive unshifted normal core"
            )
        tolerance = max(
            10.0 * tolerance,
            eps * core_scale,
            torch.finfo(sample.dtype).tiny,
        )
    return SampleCoreRidgePreconditioner(
        sample=retained_sample,
        core_matrix=retained_core,
        normal_matrix=normal,
        normal_scaling=normal_scaling,
        balanced_normal_matrix=balanced_normal,
        normal_cholesky=normal_cholesky,
        lambda_reg=float(lambda_reg),
        input_rank=input_rank,
        rank=rank,
        retained_indices=tuple(int(value) for value in retained.tolist()),
        core_tolerance_used=float(tolerance),
        screening_attempts=screening_attempts,
        max_refinement_steps=int(max_refinement_steps),
        refinement_trigger=float(refinement_trigger),
        refinement_apply_count=0,
        refinement_step_count=0,
        setup_seconds=perf_counter() - start,
    )


def _generalized_effective_dimension_lower_no_svd(
    sample_gram: Tensor,
    core_matrix: Tensor,
    lambda_reg: float,
) -> tuple[float, int]:
    r"""Lower-bound a generalized effective dimension by positive subspaces.

    For each fixed ``theta`` the routine finds a concrete principal subspace
    on which

    ``sample_gram - theta*lambda*core_matrix``

    is positive definite.  By the generalized min--max principle, at least
    that many nonzero eigenvalues of the represented Nystr枚m matrix exceed
    ``theta*lambda``.  Combining several thresholds yields a deterministic
    lower Riemann-type certificate for
    ``sum_j h_j/(h_j+lambda)``.  Only small symmetric products and unshifted
    Cholesky pivots are used.
    """

    rank = int(sample_gram.shape[0])
    if rank == 0:
        return 0.0, 0
    thresholds = (
        2.0**-10,
        2.0**-8,
        2.0**-6,
        2.0**-4,
        2.0**-2,
        0.51,
        1.0,
        2.0,
        4.0,
        16.0,
        64.0,
        256.0,
        1024.0,
        4096.0,
        16384.0,
        65536.0,
    )
    certified_ratios = [0.0] * rank
    successful = 0
    eps = torch.finfo(sample_gram.dtype).eps
    for theta in thresholds:
        pencil = (
            sample_gram
            - float(theta) * float(lambda_reg) * core_matrix
        )
        pencil = 0.5 * (pencil + pencil.T)
        diagonal_scale = max(
            float(
                torch.max(torch.abs(torch.diagonal(pencil))).item()
            ),
            torch.finfo(sample_gram.dtype).tiny,
        )
        tolerance = (
            100.0 * eps * max(rank, 1) * diagonal_scale
        )
        dimension = _positive_principal_subspace_size_no_svd(
            pencil, diagonal_tolerance=tolerance
        )
        if dimension:
            successful += 1
        for index in range(min(dimension, rank)):
            certified_ratios[index] = max(
                certified_ratios[index], float(theta)
            )
    lower = sum(
        value / (1.0 + value) for value in certified_ratios
    )
    scalar = torch.tensor(
        lower, dtype=sample_gram.dtype, device=sample_gram.device
    )
    negative_infinity = torch.full_like(scalar, -float("inf"))
    return (
        max(
            0.0,
            float(torch.nextafter(scalar, negative_infinity).item()),
        ),
        successful,
    )


def certify_nystrom_effective_dimension_no_svd(
    preconditioner: SampleCoreRidgePreconditioner,
    *,
    requested_rank: Optional[int] = None,
    full_diagnostic: bool = False,
) -> NystromEffectiveDimensionCertificate:
    r"""Certify that a block Nystr枚m rank is no larger than Global's rank.

    Let ``H=Y W^{-1}Y.T`` be the true Nystr枚m model represented by
    ``preconditioner`` and let

    ``C=Y.T Y + lambda W``.

    Cyclicity of trace gives the no-square-root identity

    ``d_eff(H,lambda) = tr((Y.T Y) C^{-1})``.

    The cheapest path first tests

    ``Y.T Y - 0.51 lambda W > 0``

    by a small unshifted Cholesky.  If this already proves the requested rank
    inequality, the routine stops immediately.  Otherwise it evaluates the
    trace identity with the balanced Cholesky factor of ``C`` and certifies a
    lower bound by a Neumann test for a computed inverse of the *small* core.
    ``full_diagnostic=True`` forces the latter path even when the spectral
    floor is sufficient.  No path calls ``svd``, ``eigh``, or ``eigvalsh``.

    In exact arithmetic ``0 <= H <= G`` implies
    ``d_eff(H,lambda) <= d_eff(G,lambda)``.  Consequently, if all requested
    columns were retained and

    ``L <= 3 d_eff(H,lambda)``,

    then ``L`` is no larger than

    ``s(G,lambda)=min(rank(G),2 ceil(1.5 d_eff(G,lambda))+1)``.
    More generally, if ``q=requested_rank-retained_rank`` columns were
    discarded, the same test certifies

    ``requested_rank <= s(G,lambda) + q``.

    Thus full retention (``q=0``) gives the exact same-rank statement, while
    discarded test columns are reported as an explicit additive overhead.
    """

    start = perf_counter()
    if not isinstance(preconditioner, SampleCoreRidgePreconditioner):
        raise TypeError(
            "preconditioner must come from "
            "build_sample_core_ridge_preconditioner"
        )
    requested = (
        int(preconditioner.input_rank)
        if requested_rank is None
        else int(requested_rank)
    )
    if requested < 0:
        raise ValueError("requested_rank must be nonnegative")
    if requested < preconditioner.input_rank:
        raise ValueError(
            "requested_rank cannot be smaller than the sample input rank"
        )
    rank = int(preconditioner.rank)
    additive_overhead = max(requested - rank, 0)
    all_retained = (
        requested == preconditioner.input_rank == preconditioner.rank
    )
    if rank == 0:
        return NystromEffectiveDimensionCertificate(
            requested_rank=requested,
            input_rank=int(preconditioner.input_rank),
            retained_rank=0,
            all_requested_columns_retained=all_retained,
            effective_dimension=0.0,
            effective_dimension_lower_bound=0.0,
            certificate_mode="empty",
            solve_residual_norm=0.0,
            inverse_bound_residual_norm=0.0,
            inverse_bound_residual_upper=0.0,
            inverse_norm_upper_bound=0.0,
            trace_error_upper_bound=0.0,
            same_rank_as_global_certified=(requested == 0),
            global_rank_bound_certified=(requested == 0),
            global_rank_additive_overhead=additive_overhead,
            rank_margin=-float(requested),
            setup_seconds=perf_counter() - start,
        )

    sample = preconditioner.sample
    core = preconditioner.core_matrix
    scaling = preconditioner.normal_scaling
    normal = preconditioner.balanced_normal_matrix
    cholesky = preconditioner.normal_cholesky
    eps = torch.finfo(sample.dtype).eps
    identity = torch.eye(rank, dtype=sample.dtype, device=sample.device)
    sample_gram_unbalanced = sample.T @ sample
    sample_gram_unbalanced = 0.5 * (
        sample_gram_unbalanced + sample_gram_unbalanced.T
    )
    # A cheap generalized spectral-floor certificate is a robust fallback:
    # nonzero eigenvalues of H are the generalized eigenvalues of (Y.TY,W).
    # Thus Y.TY >= theta*lambda*W implies
    # d_eff(H,lambda) >= r*theta/(theta+1).  Choosing theta>1/2 gives the
    # strict margin needed for r <= 3*d_eff without computing any eigenvalue.
    floor_ratio = 0.51
    floor_matrix = (
        sample_gram_unbalanced
        - floor_ratio * float(preconditioner.lambda_reg) * core
    )
    floor_matrix = 0.5 * (floor_matrix + floor_matrix.T)
    floor_cholesky, floor_info = torch.linalg.cholesky_ex(
        floor_matrix, check_errors=False
    )
    floor_certified = int(floor_info.max().item()) == 0
    del floor_cholesky
    floor_lower = (
        float(rank) * floor_ratio / (1.0 + floor_ratio)
        if floor_certified
        else 0.0
    )
    if floor_certified and not bool(full_diagnostic):
        lower_scalar = torch.tensor(
            floor_lower, dtype=sample.dtype, device=sample.device
        )
        negative_infinity = torch.full_like(
            lower_scalar, -float("inf")
        )
        effective_lower = max(
            0.0,
            float(torch.nextafter(lower_scalar, negative_infinity).item()),
        )
        rank_margin = 3.0 * effective_lower - float(requested)
        if rank_margin >= 0.0:
            global_rank_bound = True
            same_rank = bool(additive_overhead == 0)
            return NystromEffectiveDimensionCertificate(
                requested_rank=requested,
                input_rank=int(preconditioner.input_rank),
                retained_rank=rank,
                all_requested_columns_retained=all_retained,
                # The fast path deliberately reports its certified lower
                # value as the diagnostic estimate; no unneeded trace solve
                # is performed.
                effective_dimension=effective_lower,
                effective_dimension_lower_bound=effective_lower,
                certificate_mode="generalized_floor_cholesky",
                solve_residual_norm=0.0,
                inverse_bound_residual_norm=0.0,
                inverse_bound_residual_upper=float("inf"),
                inverse_norm_upper_bound=float("inf"),
                trace_error_upper_bound=float("inf"),
                same_rank_as_global_certified=same_rank,
                global_rank_bound_certified=global_rank_bound,
                global_rank_additive_overhead=additive_overhead,
                rank_margin=rank_margin,
                setup_seconds=perf_counter() - start,
            )
    (
        positive_subspace_lower,
        positive_subspace_thresholds,
    ) = _generalized_effective_dimension_lower_no_svd(
        sample_gram_unbalanced,
        core,
        float(preconditioner.lambda_reg),
    )
    sample_gram = sample_gram_unbalanced
    # C^{-1}=S (S C S)^{-1} S, so cyclicity of trace gives
    # tr(N C^{-1})=tr((S N S)(S C S)^{-1}).  Certifying the solve entirely
    # in this unit-diagonal balanced coordinate avoids an artificial inverse
    # norm from the raw sample-core scaling.
    sample_gram = (
        scaling[:, None] * sample_gram * scaling[None, :]
    )

    effective_coordinate = torch.cholesky_solve(
        sample_gram, cholesky, upper=False
    )
    effective_estimate = float(torch.trace(effective_coordinate).item())
    solve_product = normal @ effective_coordinate
    solve_residual = solve_product - sample_gram
    solve_residual_norm = float(
        torch.linalg.vector_norm(solve_residual).item()
    )

    approximate_inverse = torch.cholesky_solve(
        identity, cholesky, upper=False
    )
    inverse_product = normal @ approximate_inverse
    inverse_residual = identity - inverse_product
    inverse_residual_norm = float(
        torch.linalg.vector_norm(inverse_residual).item()
    )
    normal_norm = float(torch.linalg.vector_norm(normal).item())
    inverse_norm = float(
        torch.linalg.vector_norm(approximate_inverse).item()
    )
    inverse_product_norm = float(
        torch.linalg.vector_norm(inverse_product).item()
    )
    coordinate_norm = float(
        torch.linalg.vector_norm(effective_coordinate).item()
    )
    sample_gram_norm = float(
        torch.linalg.vector_norm(sample_gram).item()
    )
    solve_product_norm = float(
        torch.linalg.vector_norm(solve_product).item()
    )

    gamma_rank = _roundoff_gamma(rank, eps)
    gamma_small = _roundoff_gamma(rank * rank, eps)
    inverse_roundoff = (
        gamma_rank * normal_norm * inverse_norm
        + eps * (math.sqrt(float(rank)) + inverse_product_norm)
        + gamma_small * inverse_residual_norm
    )
    inverse_residual_upper = _next_float_up(
        inverse_residual_norm + inverse_roundoff, sample
    )
    if (
        not math.isfinite(inverse_residual_upper)
        or inverse_residual_upper >= 1.0
    ):
        fallback_lower = max(
            floor_lower, positive_subspace_lower
        )
        if fallback_lower > 0.0:
            lower_scalar = torch.tensor(
                fallback_lower,
                dtype=sample.dtype,
                device=sample.device,
            )
            negative_infinity = torch.full_like(
                lower_scalar, -float("inf")
            )
            effective_lower = max(
                0.0,
                float(
                    torch.nextafter(
                        lower_scalar, negative_infinity
                    ).item()
                ),
            )
            effective_estimate = min(
                max(effective_estimate, effective_lower),
                float(rank),
            )
            rank_margin = (
                3.0 * effective_lower - float(requested)
            )
            global_rank_bound = bool(rank_margin >= 0.0)
            same_rank = bool(
                global_rank_bound and additive_overhead == 0
            )
            return NystromEffectiveDimensionCertificate(
                requested_rank=requested,
                input_rank=int(preconditioner.input_rank),
                retained_rank=rank,
                all_requested_columns_retained=all_retained,
                effective_dimension=effective_estimate,
                effective_dimension_lower_bound=effective_lower,
                certificate_mode="generalized_inertia_fallback",
                solve_residual_norm=solve_residual_norm,
                inverse_bound_residual_norm=inverse_residual_norm,
                inverse_bound_residual_upper=inverse_residual_upper,
                inverse_norm_upper_bound=float("inf"),
                trace_error_upper_bound=float("inf"),
                same_rank_as_global_certified=same_rank,
                global_rank_bound_certified=global_rank_bound,
                global_rank_additive_overhead=additive_overhead,
                rank_margin=rank_margin,
                setup_seconds=perf_counter() - start,
            )
        return NystromEffectiveDimensionCertificate(
            requested_rank=requested,
            input_rank=int(preconditioner.input_rank),
            retained_rank=rank,
            all_requested_columns_retained=all_retained,
            effective_dimension=min(
                max(effective_estimate, 0.0), float(rank)
            ),
            effective_dimension_lower_bound=0.0,
            certificate_mode="uncertified",
            solve_residual_norm=solve_residual_norm,
            inverse_bound_residual_norm=inverse_residual_norm,
            inverse_bound_residual_upper=inverse_residual_upper,
            inverse_norm_upper_bound=float("inf"),
            trace_error_upper_bound=float("inf"),
            same_rank_as_global_certified=False,
            global_rank_bound_certified=False,
            global_rank_additive_overhead=additive_overhead,
            rank_margin=-float(requested),
            setup_seconds=perf_counter() - start,
        )
    inverse_norm_upper = _next_float_up(
        inverse_norm
        * (1.0 + gamma_small)
        / (1.0 - inverse_residual_upper),
        sample,
    )
    solve_roundoff = (
        gamma_rank * normal_norm * coordinate_norm
        + eps * (solve_product_norm + sample_gram_norm)
        + gamma_small * solve_residual_norm
    )
    solve_residual_upper = _next_float_up(
        solve_residual_norm + solve_roundoff, sample
    )
    trace_evaluation_roundoff = (
        eps
        * max(rank, 1)
        * max(
            float(
                torch.sum(torch.abs(torch.diagonal(effective_coordinate))).item()
            ),
            1.0,
        )
    )
    trace_error_upper = _next_float_up(
        math.sqrt(float(rank))
        * inverse_norm_upper
        * solve_residual_upper
        + trace_evaluation_roundoff,
        sample,
    )
    lower_scalar = torch.tensor(
        effective_estimate - trace_error_upper,
        dtype=sample.dtype,
        device=sample.device,
    )
    negative_infinity = torch.full_like(lower_scalar, -float("inf"))
    effective_lower = max(
        0.0,
        float(torch.nextafter(lower_scalar, negative_infinity).item()),
    )
    if floor_certified:
        floor_scalar = torch.tensor(
            floor_lower, dtype=sample.dtype, device=sample.device
        )
        floor_outward = float(
            torch.nextafter(floor_scalar, negative_infinity).item()
        )
        effective_lower = max(effective_lower, floor_outward)
    effective_lower = max(
        effective_lower, positive_subspace_lower
    )
    # H is positive semidefinite of rank ``rank``, so its effective dimension
    # cannot exceed ``rank``.  Clipping the estimate is diagnostic only; the
    # outward-rounded lower bound above is what drives the theorem.
    effective_estimate = min(max(effective_estimate, 0.0), float(rank))
    rank_margin = 3.0 * effective_lower - float(requested)
    global_rank_bound = bool(rank_margin >= 0.0)
    same_rank = bool(
        global_rank_bound and additive_overhead == 0
    )
    return NystromEffectiveDimensionCertificate(
        requested_rank=requested,
        input_rank=int(preconditioner.input_rank),
        retained_rank=rank,
        all_requested_columns_retained=all_retained,
        effective_dimension=effective_estimate,
        effective_dimension_lower_bound=effective_lower,
        certificate_mode="neumann_trace",
        solve_residual_norm=solve_residual_norm,
        inverse_bound_residual_norm=inverse_residual_norm,
        inverse_bound_residual_upper=inverse_residual_upper,
        inverse_norm_upper_bound=inverse_norm_upper,
        trace_error_upper_bound=trace_error_upper,
        same_rank_as_global_certified=same_rank,
        global_rank_bound_certified=global_rank_bound,
        global_rank_additive_overhead=additive_overhead,
        rank_margin=rank_margin,
        setup_seconds=perf_counter() - start,
    )


def build_normalized_fusion_core_no_svd(
    diagonal_blocks: Sequence[Tensor],
    carrier_bases: Sequence[Tensor],
    coupling_core: Tensor,
) -> tuple[Tensor, Tuple[int, ...]]:
    r"""Compress ``D^{-1/2} S K S.T D^{-1/2}`` without inverse square roots.

    This routine assumes the exact carrier representation

    ``G = D + S K S.T``,

    with ``D=diag(A_i)`` and ``S=diag(S_i)``.  Each ``A_i`` must be positive
    definite on the supplied carrier.  For the current implementation this is
    certified by an unshifted Cholesky of the whole diagonal block.  If a
    singular block is encountered, callers must first provide a certified
    range-reduced coordinate representation; silently adding a ridge shift
    would change the theorem.

    If ``M_i=S_i.T A_i^{-1}S_i=L_i L_i.T``, then the normalized carrier core
    is

    ``blockdiag(L_i.T) K blockdiag(L_i)``.
    """

    blocks = tuple(diagonal_blocks)
    carriers = tuple(carrier_bases)
    if not blocks or len(blocks) != len(carriers):
        raise ValueError(
            "diagonal_blocks and carrier_bases must have the same nonzero length"
        )
    _validate_floating_tensor(coupling_core, "coupling_core")
    ranks: list[int] = []
    right_factors: list[Tensor] = []
    dtype = blocks[0].dtype
    device = blocks[0].device
    for index, (block, carrier) in enumerate(zip(blocks, carriers)):
        _validate_floating_tensor(block, f"diagonal block {index}")
        _validate_floating_tensor(carrier, f"carrier basis {index}")
        if block.ndim != 2 or block.shape[0] != block.shape[1]:
            raise ValueError("every diagonal block must be square")
        if carrier.ndim != 2 or carrier.shape[0] != block.shape[0]:
            raise ValueError("carrier basis has incompatible shape")
        if (
            block.dtype != dtype
            or carrier.dtype != dtype
            or block.device != device
            or carrier.device != device
        ):
            raise ValueError("all fusion inputs must share dtype and device")
        rank = int(carrier.shape[1])
        ranks.append(rank)
        if rank == 0:
            right_factors.append(block.new_zeros((0, 0)))
            continue
        block = 0.5 * (block + block.T)
        block_cholesky, block_info = torch.linalg.cholesky_ex(
            block, check_errors=False
        )
        if int(block_info.max().item()) != 0:
            raise ValueError(
                "a diagonal block is not positive definite; provide a "
                "certified range-reduced carrier instead of adding a shift"
            )
        inverse_carrier = torch.cholesky_solve(
            carrier, block_cholesky, upper=False
        )
        metric = carrier.T @ inverse_carrier
        metric = 0.5 * (metric + metric.T)
        metric_cholesky, metric_info = torch.linalg.cholesky_ex(
            metric, check_errors=False
        )
        if int(metric_info.max().item()) != 0:
            raise ValueError(
                "the normalized carrier metric is not positive definite"
            )
        right_factors.append(metric_cholesky.T)

    total_rank = sum(ranks)
    if coupling_core.shape != (total_rank, total_rank):
        raise ValueError(
            "coupling_core has incompatible shape for the carrier ranks"
        )
    if coupling_core.dtype != dtype or coupling_core.device != device:
        raise ValueError("coupling_core must share carrier dtype and device")
    if total_rank == 0:
        return coupling_core.new_zeros((0, 0)), tuple(ranks)
    rectangular = torch.block_diag(*right_factors)
    normalized = rectangular @ coupling_core @ rectangular.T
    normalized = 0.5 * (normalized + normalized.T)
    return normalized, tuple(ranks)


def certify_diagonal_fusion_majorant_no_svd(
    normalized_core: Tensor,
    block_carrier_ranks: Sequence[int],
    coefficients: Sequence[float],
    *,
    objective_upper_bound: float = float("nan"),
) -> DiagonalFusionMajorantCertificate:
    r"""Check ``G <= diag(a_i G_ii)`` by one small Cholesky factorization."""

    start = perf_counter()
    _validate_floating_tensor(normalized_core, "normalized coupling core")
    ranks = tuple(int(value) for value in block_carrier_ranks)
    weights = tuple(float(value) for value in coefficients)
    if len(ranks) != len(weights) or any(value < 0 for value in ranks):
        raise ValueError("fusion ranks and coefficients are inconsistent")
    if any(
        not math.isfinite(value) or value <= 1.0 for value in weights
    ):
        raise ValueError("every fusion coefficient must be finite and above one")
    total = sum(ranks)
    if normalized_core.shape != (total, total):
        raise ValueError("normalized_core has incompatible shape")
    diagonal_entries = torch.cat(
        tuple(
            normalized_core.new_full((rank,), weight - 1.0)
            for rank, weight in zip(ranks, weights)
            if rank
        )
    ) if total else normalized_core.new_zeros((0,))
    test_matrix = torch.diag(diagonal_entries) - normalized_core
    test_matrix = 0.5 * (test_matrix + test_matrix.T)
    if total:
        cholesky, info = torch.linalg.cholesky_ex(
            test_matrix, check_errors=False
        )
        certified = int(info.max().item()) == 0
        minimum_diagonal = (
            float(torch.min(torch.diagonal(cholesky)).item())
            if certified
            else 0.0
        )
    else:
        certified = True
        minimum_diagonal = float("inf")
    return DiagonalFusionMajorantCertificate(
        coefficients=weights,
        block_carrier_ranks=ranks,
        normalized_core=normalized_core,
        certified=certified,
        cholesky_minimum_diagonal=minimum_diagonal,
        objective_upper_bound=float(objective_upper_bound),
        bisection_steps=0,
        setup_seconds=perf_counter() - start,
    )


def optimize_fusion_error_bound_no_svd(
    normalized_core: Tensor,
    block_carrier_ranks: Sequence[int],
    local_error_bounds: Sequence[float],
    *,
    bisection_steps: int = 50,
    strict_relative_margin: float = 1.0e-10,
) -> DiagonalFusionMajorantCertificate:
    r"""Minimize ``max_i a_i delta_i`` over a certified diagonal majorant.

    For positive local bounds ``delta_i``, a candidate objective ``t`` fixes
    the best coefficients for that objective to ``a_i=t/delta_i``.  Feasibility
    is exactly the small PSD test

    ``diag((a_i-1)I)-normalized_core >= 0``.

    Bisection uses Cholesky only.  The generic weighted Cauchy majorant with
    objective ``sum_i delta_i`` supplies a feasible upper endpoint, so the
    optimized structural certificate is never worse than the standard
    sum-of-local-errors bound (up to the requested strict floating margin).
    """

    start = perf_counter()
    bounds = tuple(float(value) for value in local_error_bounds)
    ranks = tuple(int(value) for value in block_carrier_ranks)
    if len(bounds) != len(ranks) or not bounds:
        raise ValueError("local_error_bounds must have one entry per block")
    if any(not math.isfinite(value) or value <= 0.0 for value in bounds):
        raise ValueError(
            "fusion optimization currently requires strictly positive "
            "finite local error bounds"
        )
    if int(bisection_steps) < 0:
        raise ValueError("bisection_steps must be nonnegative")
    if (
        not math.isfinite(float(strict_relative_margin))
        or strict_relative_margin <= 0.0
    ):
        raise ValueError("strict_relative_margin must be positive")

    lower = max(bounds)
    upper = sum(bounds) * (1.0 + float(strict_relative_margin))

    def evaluate(value: float) -> DiagonalFusionMajorantCertificate:
        coefficients = tuple(
            (value / bound) * (1.0 + float(strict_relative_margin))
            for bound in bounds
        )
        return certify_diagonal_fusion_majorant_no_svd(
            normalized_core,
            ranks,
            coefficients,
            objective_upper_bound=max(
                coefficient * bound
                for coefficient, bound in zip(coefficients, bounds)
            ),
        )

    upper_certificate = evaluate(upper)
    expansion_count = 0
    while not upper_certificate.certified:
        expansion_count += 1
        if expansion_count > 32:
            raise RuntimeError(
                "could not find a Cholesky-certified fusion upper bound"
            )
        upper *= 2.0
        upper_certificate = evaluate(upper)
    completed = 0
    for _ in range(int(bisection_steps)):
        completed += 1
        midpoint = 0.5 * (lower + upper)
        candidate = evaluate(midpoint)
        if candidate.certified:
            upper = midpoint
            upper_certificate = candidate
        else:
            lower = midpoint
    upper_certificate.bisection_steps = completed + expansion_count
    upper_certificate.setup_seconds = perf_counter() - start
    return upper_certificate


def certify_fusion_br_preconditioner(
    preconditioner: SampleCoreRidgePreconditioner,
    local_certificates: Sequence[LocalFrobeniusCertificate],
    *,
    condition_target: float = 27.0,
    requested_rank: Optional[int] = None,
    fusion_majorant: Optional[DiagonalFusionMajorantCertificate] = None,
    max_global_rank_additive_overhead: int = 2,
) -> FusionCertifiedBRResult:
    r"""Combine the shorted-residual condition bound with the rank theorem.

    For ``Q=diag(Q_i)`` and local shorted residuals ``E_i``, the universal
    Gram-factor argument gives

    ``||G-Nys(G,Q)|| <= sum_i ||E_i||``.

    If a certified diagonal majorant ``G <= diag(a_i G_ii)`` is supplied, the
    shorted-operator variational formula sharpens this to

    ``G-Nys(G,Q) <= diag(a_i E_i)``

    and hence to ``max_i a_i ||E_i||``.  The smaller certified bound is used.
    Together with ``P=H+lambda I`` this yields

    ``kappa(P^-1/2 (G+lambda I) P^-1/2)
       <= 1 + error_bound/lambda``.
    """

    if not isinstance(preconditioner, SampleCoreRidgePreconditioner):
        raise TypeError(
            "preconditioner must come from "
            "build_sample_core_ridge_preconditioner"
        )
    certificates = tuple(local_certificates)
    if not certificates:
        raise ValueError("at least one local certificate is required")
    if (
        not math.isfinite(float(condition_target))
        or condition_target <= 1.0
    ):
        raise ValueError("condition_target must be finite and above one")
    if int(max_global_rank_additive_overhead) < 0:
        raise ValueError(
            "max_global_rank_additive_overhead must be nonnegative"
        )
    bounds = tuple(float(item.frobenius_residual) for item in certificates)
    universal = math.nextafter(sum(bounds), math.inf)
    selected = universal
    kind = "sum_local_frobenius"
    if fusion_majorant is not None:
        if not fusion_majorant.certified:
            raise ValueError("the supplied fusion majorant is not certified")
        if len(fusion_majorant.coefficients) != len(bounds):
            raise ValueError(
                "fusion majorant must have one coefficient per local block"
            )
        structural = math.nextafter(
            max(
                coefficient * bound
                for coefficient, bound in zip(
                    fusion_majorant.coefficients, bounds
                )
            ),
            math.inf,
        )
        if structural < selected:
            selected = structural
            kind = "diagonal_fusion_majorant"
    condition_upper = math.nextafter(
        1.0 + selected / float(preconditioner.lambda_reg),
        math.inf,
    )
    rank_certificate = certify_nystrom_effective_dimension_no_svd(
        preconditioner, requested_rank=requested_rank
    )
    condition_ok = bool(condition_upper <= float(condition_target))
    rank_overhead_accepted = bool(
        rank_certificate.global_rank_bound_certified
        and rank_certificate.global_rank_additive_overhead
        <= int(max_global_rank_additive_overhead)
    )
    return FusionCertifiedBRResult(
        universal_sum_error_bound=universal,
        selected_error_bound=selected,
        selected_error_bound_kind=kind,
        certified_condition_upper_bound=condition_upper,
        condition_target=float(condition_target),
        condition_certified=condition_ok,
        rank_certificate=rank_certificate,
        same_rank_as_global_certified=(
            rank_certificate.same_rank_as_global_certified
        ),
        global_rank_bound_certified=(
            rank_certificate.global_rank_bound_certified
        ),
        global_rank_additive_overhead=(
            rank_certificate.global_rank_additive_overhead
        ),
        rank_overhead_accepted=rank_overhead_accepted,
        fully_certified=bool(
            condition_ok and rank_overhead_accepted
        ),
    )


def apply_sample_core_with_inner(
    preconditioner: SampleCoreRidgePreconditioner,
    value: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Apply a sample-core inverse and return its stable quadratic form.

    With ``C=Y.T Y+lambda W``, the routine solves ``C c=Y.T r`` and forms
    ``z=r-Yc``.  Reusing the solve gives

    ``r.T z=||z||^2+lambda c.T W c-c.T(Cc-Y.T r)``.

    The last term corrects the backward error of the computed small solve.
    """

    if not isinstance(preconditioner, SampleCoreRidgePreconditioner):
        raise TypeError(
            "preconditioner must come from build_sample_core_ridge_preconditioner"
        )
    _validate_floating_tensor(value, "preconditioner input")
    if (
        value.ndim not in (1, 2)
        or value.shape[0] != preconditioner.sample.shape[0]
    ):
        raise ValueError("preconditioner input has incompatible shape")
    is_vector = value.ndim == 1
    rhs = value[:, None] if is_vector else value
    if preconditioner.rank:
        coordinates = preconditioner.sample.T @ rhs

        def balanced_solve(right_hand_side: Tensor) -> Tensor:
            scaled_rhs = (
                preconditioner.normal_scaling[:, None]
                * right_hand_side
            )
            balanced_solution = torch.cholesky_solve(
                scaled_rhs,
                preconditioner.normal_cholesky,
                upper=False,
            )
            return (
                preconditioner.normal_scaling[:, None]
                * balanced_solution
            )

        solved = balanced_solve(coordinates)
        refinement_attempts = 0

        def evaluate_solution(candidate: Tensor) -> tuple[
            Tensor, Tensor, Tensor, Tensor, Tensor
        ]:
            candidate_result = rhs - preconditioner.sample @ candidate
            candidate_residual = (
                preconditioner.normal_matrix @ candidate - coordinates
            )
            candidate_weighted_energy = torch.sum(
                candidate
                * (preconditioner.core_matrix @ candidate),
                dim=0,
            )
            candidate_positive = (
                torch.sum(candidate_result * candidate_result, dim=0)
                + preconditioner.lambda_reg
                * candidate_weighted_energy
            )
            candidate_correction = torch.sum(
                candidate * candidate_residual, dim=0
            )
            candidate_inner = candidate_positive - candidate_correction
            return (
                candidate_result,
                candidate_residual,
                candidate_positive,
                candidate_correction,
                candidate_inner,
            )

        (
            result,
            small_residual,
            positive_part,
            correction,
            inner,
        ) = evaluate_solution(solved)
        while True:
            correction_limit = (
                preconditioner.refinement_trigger
                * torch.clamp(
                    positive_part,
                    min=torch.finfo(rhs.dtype).tiny,
                )
            )
            needs_refinement = (
                (torch.abs(correction) > correction_limit)
                | (inner <= 0.0)
            )
            needs_refinement_any = bool(needs_refinement.any())
            if (
                not needs_refinement_any
                or refinement_attempts
                >= preconditioner.max_refinement_steps
            ):
                break
            direct_inner = torch.sum(rhs * result, dim=0)
            current_consistency = torch.abs(inner - direct_inner)
            refinement_rhs = -small_residual
            if rhs.shape[1] > 1:
                refinement_rhs = refinement_rhs * needs_refinement.unsqueeze(0)
            trial_solved = solved + balanced_solve(refinement_rhs)
            (
                trial_result,
                trial_residual,
                trial_positive,
                trial_correction,
                trial_inner,
            ) = evaluate_solution(trial_solved)
            trial_direct_inner = torch.sum(rhs * trial_result, dim=0)
            trial_consistency = torch.abs(
                trial_inner - trial_direct_inner
            )
            accept = (
                needs_refinement
                & torch.isfinite(trial_inner)
                & torch.isfinite(trial_consistency)
                & (trial_consistency < current_consistency)
            )
            refinement_attempts += 1
            if not bool(accept.any()):
                break
            solved = torch.where(
                accept.unsqueeze(0), trial_solved, solved
            )
            result = torch.where(
                accept.unsqueeze(0), trial_result, result
            )
            small_residual = torch.where(
                accept.unsqueeze(0), trial_residual, small_residual
            )
            positive_part = torch.where(
                accept, trial_positive, positive_part
            )
            correction = torch.where(
                accept, trial_correction, correction
            )
            inner = torch.where(accept, trial_inner, inner)
        if refinement_attempts:
            preconditioner.refinement_apply_count += 1
            preconditioner.refinement_step_count += refinement_attempts
        final_check = needs_refinement
        if needs_refinement_any:
            unresolved_columns = torch.nonzero(
                final_check, as_tuple=False
            ).reshape(-1)
            raise FloatingPointError(
                "sample-core iterative refinement did not certify a stable "
                "positive quadratic form for right-hand-side columns "
                f"{tuple(int(index) for index in unresolved_columns.tolist())}"
            )
    else:
        solved = rhs.new_zeros((0, rhs.shape[1]))
        result = rhs.clone()
        small_residual = solved
        weighted_energy = rhs.new_zeros((rhs.shape[1],))
        inner = torch.sum(result * result, dim=0)
    if not bool(torch.isfinite(result).all()) or not bool(torch.isfinite(inner).all()):
        raise FloatingPointError(
            "sample-core Nystrom inverse application produced non-finite values"
        )
    return (result[:, 0], inner[0]) if is_vector else (result, inner)


def build_nystrom_ridge_preconditioner(
    model: Union[TrueNystromFactor, Tensor],
    lambda_reg: float,
) -> NystromRidgePreconditioner:
    r"""Factor the small core for ``lambda(H+lambda I)^{-1}``."""

    start = perf_counter()
    if not math.isfinite(float(lambda_reg)) or lambda_reg <= 0.0:
        raise ValueError("lambda_reg must be finite and strictly positive")
    factor = model.factor if isinstance(model, TrueNystromFactor) else model
    _validate_floating_tensor(factor, "true Nystrom factor")
    if factor.ndim != 2:
        raise ValueError("true Nystrom factor must be a matrix")
    rank = int(factor.shape[1])
    if rank:
        core = factor.T @ factor
        core = 0.5 * (core + core.T)
        core = core + float(lambda_reg) * torch.eye(
            rank, dtype=factor.dtype, device=factor.device
        )
        cholesky, info = torch.linalg.cholesky_ex(core, check_errors=False)
        if int(info.max().item()) != 0:
            raise RuntimeError("B.T B + lambda I unexpectedly failed Cholesky")
    else:
        cholesky = factor.new_zeros((0, 0))
    return NystromRidgePreconditioner(
        factor=factor,
        core_matrix=core if rank else factor.new_zeros((0, 0)),
        core_cholesky=cholesky,
        lambda_reg=float(lambda_reg),
        rank=rank,
        setup_seconds=perf_counter() - start,
    )


def apply_with_inner(
    preconditioner: NystromRidgePreconditioner,
    value: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Apply the ridge preconditioner and reuse its solve for ``r.T z``.

    With ``A=B.T B+lambda I``, ``c=B.T r``, and the computed small solve
    ``s``, this forms ``z=r-Bs``.  In floating point the small residual
    ``t=A s-c`` need not vanish, so the exact algebraic correction is

    ``r.T z=||z||^2+lambda||s||^2-s.T t``.

    The correction is evaluated with the stored unfactored small core; no
    extra global projection or solve is required.  It is a backward-error
    correction for the computed small solve, not a claim that every outer
    matrix multiplication was rounded exactly.
    """

    if not isinstance(preconditioner, NystromRidgePreconditioner):
        raise TypeError("preconditioner must come from build_nystrom_ridge_preconditioner")
    _validate_floating_tensor(value, "preconditioner input")
    if value.ndim not in (1, 2) or value.shape[0] != preconditioner.factor.shape[0]:
        raise ValueError("preconditioner input has incompatible shape")
    is_vector = value.ndim == 1
    rhs = value[:, None] if is_vector else value
    if preconditioner.rank:
        coordinates = preconditioner.factor.T @ rhs
        solved = torch.cholesky_solve(
            coordinates, preconditioner.core_cholesky, upper=False
        )
        result = rhs - preconditioner.factor @ solved
        normal_product = preconditioner.core_matrix @ solved
        small_residual = normal_product - coordinates
    else:
        solved = rhs.new_zeros((0, rhs.shape[1]))
        result = rhs.clone()
        small_residual = solved
    inner = (
        torch.sum(result * result, dim=0)
        + preconditioner.lambda_reg * torch.sum(solved * solved, dim=0)
        - torch.sum(solved * small_residual, dim=0)
    )
    if not bool(torch.isfinite(result).all()) or not bool(torch.isfinite(inner).all()):
        raise FloatingPointError("ridge Nystrom inverse application produced non-finite values")
    return (result[:, 0], inner[0]) if is_vector else (result, inner)


def apply_nystrom_inverse(factors: NystromFactors, value: Tensor) -> Tensor:
    """Apply the PCG.pdf (5.3) Nystrom preconditioner inverse."""

    _validate_floating_tensor(value, "preconditioner input")
    if value.ndim not in (1, 2):
        raise ValueError("preconditioner input must be a vector or a matrix")
    if value.shape[0] != factors.range_basis.shape[0]:
        raise ValueError("preconditioner input has incompatible leading dimension")
    is_vector = value.ndim == 1
    rhs = value[:, None] if is_vector else value
    projected = factors.range_basis.T @ rhs
    solved = torch.cholesky_solve(projected, factors.core_cholesky, upper=False)
    result = rhs + factors.range_basis @ (
        factors.preconditioner_scale * solved - projected
    )
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Nystrom inverse application produced non-finite values")
    return result[:, 0] if is_vector else result


def apply_nystrom_inverse_fused(
    factors: NystromFactors, value: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply the inverse and its PCG inner through a Cholesky square root."""

    _validate_floating_tensor(value, "preconditioner input")
    if value.ndim not in (1, 2):
        raise ValueError("preconditioner input must be a vector or a matrix")
    if value.shape[0] != factors.range_basis.shape[0]:
        raise ValueError("preconditioner input has incompatible leading dimension")
    is_vector = value.ndim == 1
    rhs = value[:, None] if is_vector else value
    projected = factors.range_basis.T @ rhs
    square_root_scale = torch.sqrt(rhs.new_tensor(factors.preconditioner_scale))
    factored_coordinates = torch.linalg.solve_triangular(
        factors.core_cholesky, projected, upper=False
    )
    factored_coordinates = square_root_scale * factored_coordinates
    half = rhs + factors.range_basis @ (factored_coordinates - projected)
    half_projected = factors.range_basis.T @ half
    adjoint_coordinates = torch.linalg.solve_triangular(
        factors.core_cholesky.T, half_projected, upper=True
    )
    adjoint_coordinates = square_root_scale * adjoint_coordinates
    result = half + factors.range_basis @ (adjoint_coordinates - half_projected)
    inner = torch.sum(half * half, dim=0)
    if not bool(torch.isfinite(result).all()) or not bool(torch.isfinite(inner).all()):
        raise FloatingPointError("Nystrom fused inverse application produced non-finite values")
    return (result[:, 0], inner[0]) if is_vector else (result, inner)


def nystrom_preconditioned_inner(
    factors: NystromFactors,
    residual: Tensor,
    preconditioned_residual: Optional[Tensor] = None,
) -> Tensor:
    """Evaluate ``r.T P^{-1} r`` from the actually applied preconditioner.

    PCG recurrence coefficients must use the same floating-point vector that
    updates the search direction. Recomputing an algebraically equivalent
    nonnegative expression can disagree with that vector after cancellation.
    """

    if residual.ndim != 1 or residual.shape[0] != factors.range_basis.shape[0]:
        raise ValueError("residual has incompatible shape")
    applied = (
        apply_nystrom_inverse(factors, residual)
        if preconditioned_residual is None
        else preconditioned_residual
    )
    if applied.shape != residual.shape:
        raise ValueError("preconditioned residual has incompatible shape")
    return torch.dot(residual, applied)


def build_rayleigh_ritz_preconditioner(
    matmat: Optional[MatMat],
    basis: Tensor,
    lambda_reg: float,
    *,
    core_matrix: Optional[Tensor] = None,
    tail_scale: Optional[float] = None,
    max_cholesky_attempts: int = 12,
    shift_growth: float = 10.0,
) -> RayleighRitzFactors:
    """Build the legacy ``Q(Q.T G Q)Q.T`` preconditioner as a baseline."""

    if lambda_reg <= 0.0:
        raise ValueError("lambda_reg must be strictly positive")
    start = perf_counter()
    _validate_floating_tensor(basis, "Rayleigh--Ritz basis")
    if basis.ndim != 2 or basis.shape[1] == 0:
        raise ValueError("basis must be a nonempty matrix")
    q = basis
    rank = q.shape[1]
    gram = q.T @ q
    identity = torch.eye(rank, dtype=q.dtype, device=q.device)
    tolerance = 100.0 * torch.finfo(q.dtype).eps * max(q.shape)
    if not torch.allclose(gram, identity, rtol=tolerance, atol=tolerance):
        raise ValueError("Rayleigh--Ritz basis must have orthonormal columns")

    if core_matrix is None:
        if matmat is None:
            raise ValueError("matmat is required when core_matrix is not supplied")
        y = matmat(q)
        core = q.T @ y
        matmat_count = 1
    else:
        core = core_matrix
        matmat_count = 0
    _validate_floating_tensor(core, "Rayleigh--Ritz core")
    if core.shape != (rank, rank):
        raise ValueError(f"core has shape {tuple(core.shape)}; expected {(rank, rank)}")
    core = 0.5 * (core + core.T)
    factor, regularization, attempts = _cholesky_with_diagonal_retry(
        core, float(lambda_reg), max_cholesky_attempts, shift_growth
    )
    scale = regularization if tail_scale is None else float(tail_scale)
    if scale <= 0.0:
        raise ValueError("tail_scale must be strictly positive")
    return RayleighRitzFactors(
        basis=q,
        core_cholesky=factor,
        lambda_reg=float(lambda_reg),
        core_regularization=float(regularization),
        tail_scale=scale,
        sketch_rank=rank,
        cholesky_attempts=attempts,
        matmat_count=matmat_count,
        setup_seconds=perf_counter() - start,
    )


def apply_rayleigh_ritz_inverse(factors: RayleighRitzFactors, value: Tensor) -> Tensor:
    """Apply the legacy Rayleigh--Ritz inverse action."""

    _validate_floating_tensor(value, "preconditioner input")
    if value.ndim not in (1, 2):
        raise ValueError("preconditioner input must be a vector or a matrix")
    if value.shape[0] != factors.basis.shape[0]:
        raise ValueError("preconditioner input has incompatible leading dimension")
    is_vector = value.ndim == 1
    rhs = value[:, None] if is_vector else value
    projected = factors.basis.T @ rhs
    solved = torch.cholesky_solve(projected, factors.core_cholesky, upper=False)
    result = rhs - factors.basis @ projected + factors.tail_scale * factors.basis @ solved
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Rayleigh--Ritz inverse application produced non-finite values")
    return result[:, 0] if is_vector else result


def pcg(
    matvec: MatMat,
    b: Tensor,
    lambda_reg: float,
    *,
    preconditioner: Optional[Callable[[Tensor], Tensor]] = None,
    preconditioner_inner: Optional[Callable[[Tensor, Tensor], Tensor]] = None,
    preconditioner_fused: Optional[
        Callable[[Tensor], tuple[Tensor, Tensor]]
    ] = None,
    x0: Optional[Tensor] = None,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    max_iter: int = 1000,
    residual_refresh: int = 10,
    residual_gap_restart: float = 0.1,
) -> PCGResult:
    """Solve ``(G + lambda I)x=b`` with fixed-preconditioner PCG.

    Convergence is declared only from a freshly recomputed true residual.
    ``matvec`` applies G alone; this routine adds the regularization term.
    """

    _validate_floating_tensor(b, "right-hand side")
    if b.ndim != 1 or lambda_reg <= 0.0:
        raise ValueError("b must be a vector and lambda_reg must be positive")
    if rtol < 0.0 or atol < 0.0 or max_iter <= 0 or residual_refresh <= 0:
        raise ValueError("invalid PCG tolerance or iteration parameter")
    if preconditioner_fused is not None and (
        preconditioner is not None or preconditioner_inner is not None
    ):
        raise ValueError(
            "preconditioner_fused cannot be combined with preconditioner or "
            "preconditioner_inner"
        )
    apply_preconditioner = (lambda value: value.clone()) if preconditioner is None else preconditioner
    evaluate_inner = (
        (lambda residual, value: torch.dot(residual, value))
        if preconditioner_inner is None
        else preconditioner_inner
    )
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    b_norm = float(torch.linalg.vector_norm(b).item())
    normalization = max(b_norm, torch.finfo(b.dtype).tiny)
    target = max(float(atol), float(rtol) * normalization)
    matvec_count = 0
    start = perf_counter()

    if x0 is None or bool(torch.count_nonzero(x) == 0):
        r = b.clone()
    else:
        r = b - (matvec(x) + lambda_reg * x)
        matvec_count += 1
    recursive_history = [float(torch.linalg.vector_norm(r).item()) / normalization]
    true_iterations = [0]
    true_matvec_counts = [matvec_count]
    true_history = [recursive_history[0]]
    best_x = x.clone()
    best_iteration = 0
    best_true_relative = true_history[0]
    best_true_matvec_count = matvec_count

    preconditioner_seconds = 0.0
    preconditioner_count = 0
    apply_start = perf_counter()
    if preconditioner_fused is None:
        z = apply_preconditioner(r)
        rz = evaluate_inner(r, z)
    else:
        z, rz = preconditioner_fused(r)
    preconditioner_seconds += perf_counter() - apply_start
    preconditioner_count += 1
    if z.shape != r.shape or not isinstance(rz, torch.Tensor) or rz.numel() != 1:
        raise ValueError("preconditioner callback returned incompatible values")
    p = z.clone()
    converged = true_history[-1] * normalization <= target
    breakdown: Optional[str] = None
    breakdown_pap: Optional[float] = None
    breakdown_p_norm_l2: Optional[float] = None
    breakdown_ap_norm_l2: Optional[float] = None
    breakdown_relative_curvature: Optional[float] = None
    iterations = 0

    if not converged and (not bool(torch.isfinite(rz)) or float(rz.item()) <= 0.0):
        breakdown = "non-positive or non-finite initial r.T M^{-1} r"

    for iteration in range(1, max_iter + 1):
        if converged or breakdown is not None:
            break
        ap = matvec(p) + lambda_reg * p
        matvec_count += 1
        denominator = torch.dot(p, ap)
        denominator_is_finite = bool(torch.isfinite(denominator))
        denominator_value = float(denominator.item())
        if not denominator_is_finite or denominator_value <= 0.0:
            p_norm = float(torch.linalg.vector_norm(p).item())
            ap_norm = float(torch.linalg.vector_norm(ap).item())
            curvature_scale = p_norm * ap_norm
            relative_curvature = (
                denominator_value / curvature_scale
                if math.isfinite(denominator_value)
                and math.isfinite(curvature_scale)
                and curvature_scale > 0.0
                else float("nan")
            )
            breakdown_pap = denominator_value
            breakdown_p_norm_l2 = p_norm
            breakdown_ap_norm_l2 = ap_norm
            breakdown_relative_curvature = relative_curvature
            breakdown = "non-positive or non-finite p.T (G+lambda I) p"
            break
        alpha = rz / denominator
        if not bool(torch.isfinite(alpha)):
            breakdown = "non-finite PCG step length"
            break
        x = x + alpha * p
        r = r - alpha * ap
        iterations = iteration
        recursive_relative = float(torch.linalg.vector_norm(r).item()) / normalization
        recursive_history.append(recursive_relative)

        refresh_now = iteration % residual_refresh == 0 or recursive_relative * normalization <= target
        restart = False
        if refresh_now:
            true_r = b - (matvec(x) + lambda_reg * x)
            matvec_count += 1
            true_relative = float(torch.linalg.vector_norm(true_r).item()) / normalization
            true_iterations.append(iteration)
            true_matvec_counts.append(matvec_count)
            true_history.append(true_relative)
            if math.isfinite(true_relative) and (
                not math.isfinite(best_true_relative)
                or true_relative < best_true_relative
            ):
                best_x = x.clone()
                best_iteration = iteration
                best_true_relative = true_relative
                best_true_matvec_count = matvec_count
            if true_relative * normalization <= target:
                r = true_r
                converged = True
                break
            gap = float(torch.linalg.vector_norm(true_r - r).item()) / max(
                float(torch.linalg.vector_norm(true_r).item()), torch.finfo(b.dtype).tiny
            )
            if gap > residual_gap_restart:
                r = true_r
                restart = True

        # The residual after the final permitted update is returned as-is.
        # Applying the preconditioner here would only construct a search
        # direction that the loop can never consume, and would bias timing
        # and application-count diagnostics for max-iteration exits.
        if iteration == max_iter:
            break

        apply_start = perf_counter()
        if preconditioner_fused is None:
            z = apply_preconditioner(r)
            rz_new = evaluate_inner(r, z)
        else:
            z, rz_new = preconditioner_fused(r)
        preconditioner_seconds += perf_counter() - apply_start
        preconditioner_count += 1
        if z.shape != r.shape or not isinstance(rz_new, torch.Tensor) or rz_new.numel() != 1:
            raise ValueError("preconditioner callback returned incompatible values")
        if not bool(torch.isfinite(rz_new)) or float(rz_new.item()) <= 0.0:
            breakdown = "non-positive or non-finite updated r.T M^{-1} r"
            break
        if restart:
            p = z.clone()
        else:
            beta = rz_new / rz
            if not bool(torch.isfinite(beta)):
                breakdown = "non-finite PCG recurrence coefficient"
                break
            p = z + beta * p
        rz = rz_new

    if true_iterations[-1] != iterations:
        true_r = b - (matvec(x) + lambda_reg * x)
        matvec_count += 1
        true_iterations.append(iterations)
        true_matvec_counts.append(matvec_count)
        final_true_relative = (
            float(torch.linalg.vector_norm(true_r).item()) / normalization
        )
        true_history.append(final_true_relative)
        if math.isfinite(final_true_relative) and (
            not math.isfinite(best_true_relative)
            or final_true_relative < best_true_relative
        ):
            best_x = x.clone()
            best_iteration = iterations
            best_true_relative = final_true_relative
            best_true_matvec_count = matvec_count
        converged = true_history[-1] * normalization <= target

    return PCGResult(
        x=x,
        recursive_residual_history=recursive_history,
        true_residual_iterations=true_iterations,
        true_residual_matvec_counts=true_matvec_counts,
        true_residual_history=true_history,
        converged=converged,
        iterations=iterations,
        matvec_count=matvec_count,
        preconditioner_apply_count=preconditioner_count,
        preconditioner_seconds=preconditioner_seconds,
        elapsed_seconds=perf_counter() - start,
        final_true_relative_residual=true_history[-1],
        breakdown=breakdown,
        best_x=best_x,
        best_iteration=best_iteration,
        best_true_relative_residual=best_true_relative,
        best_true_residual_matvec_count=best_true_matvec_count,
        breakdown_pap=breakdown_pap,
        breakdown_p_norm_l2=breakdown_p_norm_l2,
        breakdown_ap_norm_l2=breakdown_ap_norm_l2,
        breakdown_relative_curvature=breakdown_relative_curvature,
    )


# ---------------------------------------------------------------------------
# Backward-compatible names for older scripts in this directory.


def Solve_CG(
    A: Tensor,
    lambda_reg: float,
    b: Tensor,
    x0: Optional[Tensor] = None,
    max_iter: int = 1000,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
    tol: float = 1.0e-8,
    if_save: bool = True,
):
    del device, dtype
    result = pcg(lambda value: A @ value, b, lambda_reg, x0=x0, rtol=max(tol, 0.0), max_iter=max_iter)
    if not if_save:
        return result.x
    b_norm = max(float(torch.linalg.vector_norm(b).item()), 1.0)
    residuals = [value * b_norm for value in result.recursive_residual_history]
    return result.x, residuals


def nystrom_inverse_apply(*args, **kwargs):
    del args, kwargs
    raise RuntimeError(
        "The legacy spectral-factor interface is disabled. "
        "Use build_stable_nystrom() and apply_nystrom_inverse()."
    )


def Solve_PCG_Nystrom(*args, **kwargs):
    del args, kwargs
    raise RuntimeError(
        "The legacy spectral-factor solver is disabled. "
        "Use build_stable_nystrom() together with pcg()."
    )


def _block_diagonal_basis(q: Tensor) -> Tensor:
    if q.ndim == 2:
        return q
    if q.ndim != 3:
        raise ValueError("legacy Q must have shape (blocks, block_size, rank)")
    return torch.block_diag(*[block for block in q.unbind(0)])


def nystrom_inverse_apply_block(
    Q: Tensor,
    L: Tensor,
    r: Tensor,
    J_proj: Tensor,
    lambda_reg: float,
    nu: float,
    num_update: int,
    dim: int,
    pd: int,
) -> Tensor:
    """Compatibility wrapper for the legacy Rayleigh--Ritz action."""

    del J_proj, num_update, dim, pd
    warnings.warn(
        "nystrom_inverse_apply_block is a legacy Rayleigh--Ritz baseline; "
        "use the Cholesky-only Nystrom API for new code.",
        DeprecationWarning,
        stacklevel=2,
    )
    basis = _block_diagonal_basis(Q)
    factors = RayleighRitzFactors(
        basis=basis,
        core_cholesky=L,
        lambda_reg=float(lambda_reg),
        core_regularization=float(lambda_reg),
        tail_scale=float(lambda_reg + nu),
        sketch_rank=basis.shape[1],
        cholesky_attempts=1,
        matmat_count=0,
        setup_seconds=0.0,
    )
    return apply_rayleigh_ritz_inverse(factors, r)


def Solve_PCG_Nystrom_block(
    A: Tensor,
    lambda_reg: float,
    nu: float,
    b: Tensor,
    Q: Tensor,
    L: Tensor,
    J_proj: Tensor,
    num_update: int,
    dim: int,
    pd: int,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
    x0: Optional[Tensor] = None,
    max_iter: int = 1000,
    tol: float = 1.0e-8,
    if_save: bool = True,
):
    del device, dtype
    basis = _block_diagonal_basis(Q)
    factors = RayleighRitzFactors(
        basis=basis,
        core_cholesky=L,
        lambda_reg=float(lambda_reg),
        core_regularization=float(lambda_reg),
        tail_scale=float(lambda_reg + nu),
        sketch_rank=basis.shape[1],
        cholesky_attempts=1,
        matmat_count=0,
        setup_seconds=0.0,
    )
    result = pcg(
        lambda value: A @ value,
        b,
        lambda_reg,
        preconditioner=lambda value: apply_rayleigh_ritz_inverse(factors, value),
        x0=x0,
        rtol=max(tol, 0.0),
        max_iter=max_iter,
    )
    if not if_save:
        return result.x
    b_norm = max(float(torch.linalg.vector_norm(b).item()), 1.0)
    residuals = [value * b_norm for value in result.recursive_residual_history]
    return result.x, residuals
