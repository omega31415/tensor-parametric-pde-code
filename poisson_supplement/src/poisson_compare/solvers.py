from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .models import (
    CPFunction,
    DenseSolution,
    ModalTerm,
    SeparatedSolution,
    evaluate_modal_factors,
)
from .weights import parse_yarvin_weights, scaled_yarvin_weights


def estimate_fft_peak_bytes(dimension: int, n: int, return_field: bool = True) -> int:
    """Conservative peak-memory model for the NumPy full-grid implementation."""

    points = n**dimension
    bytes_per_point = 8 + 16 + 16 + 8 + 8 + 16
    if return_field:
        bytes_per_point += 8 * dimension
    return int(points * bytes_per_point)


def available_memory_bytes(default: int = 4 * 1024**3) -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:
        return default


class YarvinPoissonSolver:
    """Separated periodic Poisson solver using Yarvin--Rokhlin exponentials."""

    def __init__(
        self,
        dimension: int,
        nodes: np.ndarray,
        weights: np.ndarray,
        length: float,
        quadrature_order: int,
        weights_file: str,
        k_max: int | None = None,
    ) -> None:
        self.dimension = int(dimension)
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.length = float(length)
        self.quadrature_order = int(quadrature_order)
        self.k_max = (
            int(k_max)
            if k_max is not None
            else int((len(self.nodes) - 1) // 2)
        )
        if self.k_max < 1:
            raise ValueError("at least three periodic nodes are required")
        start = time.perf_counter()
        table = parse_yarvin_weights(weights_file)
        self.time_nodes, self.exp_weights = scaled_yarvin_weights(
            table, self.quadrature_order, self.length
        )
        self.heat_kernel, self.derivative_kernel = self._build_kernels()
        self.setup_seconds = time.perf_counter() - start

    @property
    def normalized_band_limit(self) -> int:
        return self.dimension * self.k_max * self.k_max

    @property
    def has_uniform_quadrature_guarantee(self) -> bool:
        """Whether every retained tensor mode lies in the wts500 interval."""

        return self.normalized_band_limit <= 501

    @property
    def kernel_storage_bytes(self) -> int:
        return int(
            self.time_nodes.nbytes
            + self.exp_weights.nbytes
            + self.heat_kernel.nbytes
            + self.derivative_kernel.nbytes
        )

    def _build_kernels(self) -> tuple[np.ndarray, np.ndarray]:
        difference = self.nodes[:, None] - self.nodes[None, :]
        modes = np.arange(1, self.k_max + 1, dtype=np.float64)
        angular = 2.0 * np.pi * modes / self.length
        eigenvalues = angular * angular
        damping = np.exp(-np.outer(self.time_nodes, eigenvalues))  # (q, k)
        phase = angular[:, None, None] * difference[None, :, :]
        cosine = np.cos(phase)
        sine = np.sin(phase)
        theta = 1.0 + 2.0 * np.einsum("tk,knm->tnm", damping, cosine, optimize=True)
        derivative = -2.0 * np.einsum(
            "tk,k,knm->tnm", damping, angular, sine, optimize=True
        )
        integration_weights = self.weights[None, None, :]
        scale = 1.0 / self.length
        return scale * theta * integration_weights, scale * derivative * integration_weights

    def solve(self, source: CPFunction, mean_tolerance: float = 1e-13) -> SeparatedSolution:
        if source.dimension != self.dimension:
            raise ValueError("source dimension does not match solver")
        if source.n != len(self.nodes) or not np.allclose(source.nodes, self.nodes):
            raise ValueError("source grid does not match solver grid")
        projected, removed_mean = source.project_zero_mean(mean_tolerance)
        start = time.perf_counter()
        heat = np.einsum(
            "tnm,drm->drtn", self.heat_kernel, projected.factors, optimize=True
        )
        derivative = np.einsum(
            "tnm,drm->drtn", self.derivative_kernel, projected.factors, optimize=True
        )
        d, rank, order, n = heat.shape
        potential_factors = heat.transpose(0, 1, 2, 3).reshape(d, rank * order, n)
        electric_factors = -derivative.reshape(d, rank * order, n)
        coefficients = (projected.coefficients[:, None] * self.exp_weights[None, :]).reshape(-1)
        solve_seconds = time.perf_counter() - start
        return SeparatedSolution(
            coefficients=coefficients,
            potential_factors=potential_factors,
            electric_factors=electric_factors,
            nodes=self.nodes,
            weights=self.weights,
            length=self.length,
            setup_seconds=self.setup_seconds,
            solve_seconds=solve_seconds,
            removed_mean=removed_mean,
            method="yarvin_separated",
        )


class CPModalPoissonSolver:
    """Exact separated spectral solver for explicit real Fourier product modes."""

    def __init__(self, nodes: np.ndarray, weights: np.ndarray, length: float) -> None:
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.length = float(length)

    def solve(self, terms: Sequence[ModalTerm]) -> SeparatedSolution:
        if not terms:
            raise ValueError("at least one term is required")
        start = time.perf_counter()
        source_factors = evaluate_modal_factors(terms, self.nodes, self.length)
        dimension, rank, n = source_factors.shape
        lambda_min = (2.0 * np.pi / self.length) ** 2
        eigenvalues = np.asarray(
            [lambda_min * term.normalized_eigenvalue for term in terms], dtype=np.float64
        )
        if np.any(eigenvalues == 0.0):
            raise ValueError("the zero Fourier mode is not invertible")
        coefficients = np.asarray([term.coefficient for term in terms]) / eigenvalues
        electric_factors = np.empty_like(source_factors)
        base = 2.0 * np.pi * self.nodes / self.length
        for rank_index, term in enumerate(terms):
            for dim, (frequency, kind) in enumerate(zip(term.frequencies, term.kinds)):
                angular = 2.0 * np.pi * frequency / self.length
                if kind == "one":
                    electric_factors[dim, rank_index] = 0.0
                elif kind == "sin":
                    electric_factors[dim, rank_index] = -angular * np.cos(frequency * base)
                else:
                    electric_factors[dim, rank_index] = angular * np.sin(frequency * base)
        solve_seconds = time.perf_counter() - start
        return SeparatedSolution(
            coefficients=coefficients,
            potential_factors=source_factors,
            electric_factors=electric_factors,
            nodes=self.nodes,
            weights=self.weights,
            length=self.length,
            solve_seconds=solve_seconds,
            method="cp_modal_exact",
        )


class FFTPoissonSolver:
    """Full tensor-product Fourier pseudospectral Poisson solver."""

    def __init__(self, dimension: int, n: int, length: float) -> None:
        self.dimension = int(dimension)
        self.n = int(n)
        self.length = float(length)
        start = time.perf_counter()
        angular = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.length / self.n)
        shape = (self.n,) * self.dimension
        denominator = np.zeros(shape, dtype=np.float64)
        for dim in range(self.dimension):
            reshape = [1] * self.dimension
            reshape[dim] = self.n
            denominator += angular.reshape(reshape) ** 2
        self.angular = angular
        self.denominator = denominator
        self.setup_seconds = time.perf_counter() - start

    def solve(self, source: np.ndarray) -> DenseSolution:
        source = np.asarray(source, dtype=np.float64)
        expected_shape = (self.n,) * self.dimension
        if source.shape != expected_shape:
            raise ValueError(f"source shape must be {expected_shape}")
        removed_mean = float(np.mean(source))
        projected = source - removed_mean
        start = time.perf_counter()
        source_hat = np.fft.fftn(projected)
        potential_hat = np.zeros_like(source_hat)
        mask = self.denominator > 0.0
        potential_hat[mask] = source_hat[mask] / self.denominator[mask]
        potential = np.fft.ifftn(potential_hat).real
        electric = np.empty((self.dimension,) + expected_shape, dtype=np.float64)
        for dim in range(self.dimension):
            reshape = [1] * self.dimension
            reshape[dim] = self.n
            electric_hat = -1j * self.angular.reshape(reshape) * potential_hat
            electric[dim] = np.fft.ifftn(electric_hat).real
        solve_seconds = time.perf_counter() - start
        return DenseSolution(
            potential=potential,
            electric_field=electric,
            length=self.length,
            setup_seconds=self.setup_seconds,
            solve_seconds=solve_seconds,
            removed_mean=removed_mean,
        )
