from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ModalTerm:
    """One real separable Fourier product term in the right-hand side.

    The represented function is
        coefficient * product_i basis_i(2*pi*frequency_i*x_i/L),
    where basis_i is ``one``, ``sin`` or ``cos``.
    """

    coefficient: float
    frequencies: tuple[int, ...]
    kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.frequencies) != len(self.kinds):
            raise ValueError("frequencies and kinds must have the same length")
        if any(k < 0 for k in self.frequencies):
            raise ValueError("frequencies must be nonnegative")
        valid = {"one", "sin", "cos"}
        if any(kind not in valid for kind in self.kinds):
            raise ValueError(f"kinds must lie in {sorted(valid)}")
        for frequency, kind in zip(self.frequencies, self.kinds):
            if kind == "one" and frequency != 0:
                raise ValueError("a constant factor must have frequency zero")
            if kind != "one" and frequency == 0:
                raise ValueError("a trigonometric factor must have positive frequency")

    @property
    def dimension(self) -> int:
        return len(self.frequencies)

    @property
    def normalized_eigenvalue(self) -> int:
        return sum(k * k for k in self.frequencies)

    @property
    def normalized_l2_squared(self) -> float:
        nonconstant = sum(kind != "one" for kind in self.kinds)
        return 0.5**nonconstant


@dataclass
class CPFunction:
    """Canonical-product function sampled on a shared one-dimensional grid."""

    coefficients: np.ndarray  # (rank,)
    factors: np.ndarray  # (dimension, rank, n)
    nodes: np.ndarray  # (n,)
    weights: np.ndarray  # (n,)
    length: float

    def __post_init__(self) -> None:
        self.coefficients = np.asarray(self.coefficients, dtype=np.float64)
        self.factors = np.asarray(self.factors, dtype=np.float64)
        self.nodes = np.asarray(self.nodes, dtype=np.float64)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        if self.factors.ndim != 3:
            raise ValueError("factors must have shape (dimension, rank, n)")
        if self.coefficients.shape != (self.factors.shape[1],):
            raise ValueError("coefficient count must equal CP rank")
        if self.nodes.shape != (self.factors.shape[2],):
            raise ValueError("node count does not match factor samples")
        if self.weights.shape != self.nodes.shape:
            raise ValueError("weights and nodes must have the same shape")

    @property
    def dimension(self) -> int:
        return self.factors.shape[0]

    @property
    def rank(self) -> int:
        return self.factors.shape[1]

    @property
    def n(self) -> int:
        return self.factors.shape[2]

    @property
    def mean(self) -> float:
        one_dimensional_means = np.einsum(
            "n,drn->dr", self.weights / self.length, self.factors, optimize=True
        )
        return float(np.sum(self.coefficients * np.prod(one_dimensional_means, axis=0)))

    @property
    def storage_bytes(self) -> int:
        return int(
            self.coefficients.nbytes
            + self.factors.nbytes
            + self.nodes.nbytes
            + self.weights.nbytes
        )

    def project_zero_mean(self, tolerance: float = 1e-13) -> tuple["CPFunction", float]:
        removed = self.mean
        if abs(removed) <= tolerance:
            return self, removed

        # Reuse an existing constant CP column when possible. This preserves
        # the rank of the projected right-hand side instead of appending a
        # redundant constant column whose q heat-kernel images add no value.
        constant_columns = np.all(
            self.factors == self.factors[:, :, :1], axis=(0, 2)
        )
        for rank_index in np.flatnonzero(constant_columns):
            constant_value = float(np.prod(self.factors[:, rank_index, 0]))
            if constant_value != 0.0:
                coefficients = self.coefficients.copy()
                coefficients[rank_index] -= removed / constant_value
                projected = CPFunction(
                    coefficients=coefficients,
                    factors=self.factors.copy(),
                    nodes=self.nodes,
                    weights=self.weights,
                    length=self.length,
                )
                return projected, removed

        constant = np.ones((self.dimension, 1, self.n), dtype=np.float64)
        projected = CPFunction(
            coefficients=np.concatenate((self.coefficients, np.array([-removed]))),
            factors=np.concatenate((self.factors, constant), axis=1),
            nodes=self.nodes,
            weights=self.weights,
            length=self.length,
        )
        return projected, removed


@dataclass
class SeparatedSolution:
    """Compact potential and electric field with shared CP factors.

    For electric-field component j, all potential factors are reused except
    dimension j, where ``electric_factors[j]`` is substituted.
    """

    coefficients: np.ndarray  # (rank,)
    potential_factors: np.ndarray  # (dimension, rank, n)
    electric_factors: np.ndarray  # (dimension, rank, n), already includes minus sign
    nodes: np.ndarray
    weights: np.ndarray
    length: float
    setup_seconds: float = 0.0
    solve_seconds: float = 0.0
    removed_mean: float = 0.0
    method: str = ""

    @property
    def dimension(self) -> int:
        return self.potential_factors.shape[0]

    @property
    def rank(self) -> int:
        return self.potential_factors.shape[1]

    @property
    def storage_bytes(self) -> int:
        return int(
            self.coefficients.nbytes
            + self.potential_factors.nbytes
            + self.electric_factors.nbytes
            + self.nodes.nbytes
            + self.weights.nbytes
        )

    def potential_mean(self) -> float:
        one_dimensional_means = np.einsum(
            "n,drn->dr",
            self.weights / self.length,
            self.potential_factors,
            optimize=True,
        )
        return float(np.sum(self.coefficients * np.prod(one_dimensional_means, axis=0)))

    def dense_potential(self, max_points: int = 2_000_000) -> np.ndarray:
        points = self.potential_factors.shape[-1] ** self.dimension
        if points > max_points:
            raise MemoryError(f"dense materialization would require {points:,} points")
        shape = (self.potential_factors.shape[-1],) * self.dimension
        result = np.zeros(shape, dtype=np.float64)
        for rank_index, coefficient in enumerate(self.coefficients):
            term: np.ndarray | float = float(coefficient)
            for dim in range(self.dimension):
                reshape = [1] * self.dimension
                reshape[dim] = shape[dim]
                term = term * self.potential_factors[dim, rank_index].reshape(reshape)
            result += term
        return result

    def dense_electric_field(self, max_points: int = 2_000_000) -> np.ndarray:
        """Materialize every component of ``E=-grad(u)`` on the tensor grid."""

        points = self.potential_factors.shape[-1] ** self.dimension
        if points > max_points:
            raise MemoryError(f"dense materialization would require {points:,} points")
        n = self.potential_factors.shape[-1]
        shape = (n,) * self.dimension
        result = np.zeros((self.dimension,) + shape, dtype=np.float64)
        for component in range(self.dimension):
            for rank_index, coefficient in enumerate(self.coefficients):
                term: np.ndarray | float = float(coefficient)
                for dim in range(self.dimension):
                    reshape = [1] * self.dimension
                    reshape[dim] = n
                    factor = (
                        self.electric_factors[dim, rank_index]
                        if dim == component
                        else self.potential_factors[dim, rank_index]
                    )
                    term = term * factor.reshape(reshape)
                result[component] += term
        return result


@dataclass
class DenseSolution:
    potential: np.ndarray
    electric_field: np.ndarray
    length: float
    setup_seconds: float = 0.0
    solve_seconds: float = 0.0
    removed_mean: float = 0.0
    method: str = "fft_full_grid"

    @property
    def dimension(self) -> int:
        return self.potential.ndim

    @property
    def rank(self) -> int:
        return -1

    @property
    def storage_bytes(self) -> int:
        return int(self.potential.nbytes + self.electric_field.nbytes)


def evaluate_modal_factors(
    terms: Sequence[ModalTerm], nodes: np.ndarray, length: float
) -> np.ndarray:
    if not terms:
        raise ValueError("at least one modal term is required")
    dimension = terms[0].dimension
    factors = np.empty((dimension, len(terms), len(nodes)), dtype=np.float64)
    base = 2.0 * np.pi * nodes / length
    for rank_index, term in enumerate(terms):
        if term.dimension != dimension:
            raise ValueError("all modal terms must have one common dimension")
        for dim, (frequency, kind) in enumerate(zip(term.frequencies, term.kinds)):
            if kind == "one":
                factors[dim, rank_index] = 1.0
            elif kind == "sin":
                factors[dim, rank_index] = np.sin(frequency * base)
            else:
                factors[dim, rank_index] = np.cos(frequency * base)
    return factors
