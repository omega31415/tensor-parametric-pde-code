from __future__ import annotations

import os

# Thread limits must be in place before importing NumPy or a linked BLAS runtime.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import gc
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from poisson_compare.cases import BenchmarkCase, make_case
from poisson_compare.complex_cases import ComplexPeriodicCase, make_complex_case
from poisson_compare.direct_cases import DirectProductSourceCase, make_direct_case
from poisson_compare.direct_spectral_metrics import (
    direct_spectral_truncation_errors,
    direct_yarvin_error_components,
    select_direct_kmax,
)
from poisson_compare.grids import composite_gauss_legendre_grid, uniform_periodic_grid
from poisson_compare.metrics import ErrorMetrics, exact_metrics, yarvin_metrics
from poisson_compare.rank import (
    effective_unfolding_rank,
    minus_laplacian_spectral,
    spectral_coefficient_rank,
)
from poisson_compare.solvers import (
    CPModalPoissonSolver,
    FFTPoissonSolver,
    YarvinPoissonSolver,
    available_memory_bytes,
    estimate_fft_peak_bytes,
)
from poisson_compare.weights import (
    parse_yarvin_weights,
    reciprocal_approximation,
    scaled_yarvin_weights,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "rank_study.json"
DEFAULT_WEIGHTS = ROOT / "inputs" / "weights_nodes.txt"
RESULT_COLUMNS = [
    "experiment",
    "case",
    "case_display",
    "method",
    "grid",
    "dimension",
    "n",
    "yarvin_order",
    "k_eff",
    "k_policy",
    "k_tolerance_achieved",
    "uniform_quadrature_guarantee",
    "input_cp_rank",
    "projected_cp_rank",
    "modal_rank",
    "output_rank",
    "rank_budget",
    "error_evaluation",
    "spectral_full_coefficients",
    "spectral_truncated_coefficients",
    "spectral_truncation_relative_l2",
    "effective_rank",
    "rank_tolerance",
    "setup_seconds",
    "solve_median_seconds",
    "solve_q1_seconds",
    "solve_q3_seconds",
    "timings_seconds",
    "storage_bytes",
    "dense_equivalent_bytes",
    "potential_relative_l2",
    "electric_relative_l2",
    "potential_quadrature_relative_l2",
    "electric_quadrature_relative_l2",
    "potential_truncation_relative_l2",
    "electric_truncation_relative_l2",
    "residual_relative_l2",
    "mean_absolute",
    "removed_mean",
    "status",
    "skip_reason",
]


def percentile(values: list[float], fraction: float) -> float:
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = fraction * (len(values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def timing_summary(values: list[float]) -> tuple[float, float, float]:
    return statistics.median(values), percentile(values, 0.25), percentile(values, 0.75)


def empty_row(
    experiment: str,
    case: Any,
    method: str,
    grid: str,
    n: int,
    yarvin_order: int = 0,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "case": case.name,
        "case_display": case.display_name,
        "method": method,
        "grid": grid,
        "dimension": case.dimension,
        "n": n,
        "yarvin_order": yarvin_order,
        "k_eff": "",
        "k_policy": "",
        "k_tolerance_achieved": "",
        "uniform_quadrature_guarantee": "",
        "input_cp_rank": case.cp_rank,
        "projected_cp_rank": "",
        "modal_rank": case.modal_rank,
        "output_rank": "",
        "rank_budget": "",
        "error_evaluation": "",
        "spectral_full_coefficients": "",
        "spectral_truncated_coefficients": "",
        "spectral_truncation_relative_l2": "",
        "effective_rank": "",
        "rank_tolerance": "",
        "setup_seconds": "",
        "solve_median_seconds": "",
        "solve_q1_seconds": "",
        "solve_q3_seconds": "",
        "timings_seconds": "[]",
        "storage_bytes": "",
        "dense_equivalent_bytes": int((case.dimension + 1) * (n**case.dimension) * 8),
        "potential_relative_l2": "",
        "electric_relative_l2": "",
        "potential_quadrature_relative_l2": "",
        "electric_quadrature_relative_l2": "",
        "potential_truncation_relative_l2": "",
        "electric_truncation_relative_l2": "",
        "residual_relative_l2": "",
        "mean_absolute": "",
        "removed_mean": "",
        "status": "ok",
        "skip_reason": "",
    }


def mark_skipped(row: dict[str, Any], reason: str, storage_bytes: int = 0) -> dict[str, Any]:
    row["status"] = "skipped"
    row["skip_reason"] = reason
    if storage_bytes:
        row["storage_bytes"] = storage_bytes
    return row


def add_metrics(row: dict[str, Any], metrics: ErrorMetrics) -> None:
    row.update(
        {
            "error_evaluation": "dense_grid_reference",
            "potential_relative_l2": metrics.potential_relative_l2,
            "electric_relative_l2": metrics.electric_relative_l2,
            "residual_relative_l2": metrics.residual_relative_l2,
            "mean_absolute": metrics.mean_absolute,
        }
    )


def add_direct_error_components(row: dict[str, Any], components: Any) -> None:
    row.update(
        {
            "error_evaluation": "continuous_fourier_parseval_model",
            "potential_relative_l2": components.potential_relative_l2,
            "electric_relative_l2": components.electric_relative_l2,
            "potential_quadrature_relative_l2": (
                components.potential_quadrature_relative_l2
            ),
            "electric_quadrature_relative_l2": (
                components.electric_quadrature_relative_l2
            ),
            "potential_truncation_relative_l2": (
                components.potential_truncation_relative_l2
            ),
            "electric_truncation_relative_l2": (
                components.electric_truncation_relative_l2
            ),
        }
    )


def run_repeated(solve: Callable[[], Any], warmups: int, repeats: int) -> tuple[Any, list[float]]:
    for _ in range(warmups):
        solve()
    gc.collect()
    timings: list[float] = []
    result = None
    for _ in range(repeats):
        result = solve()
        timings.append(float(result.solve_seconds))
    assert result is not None
    return result, timings


class BenchmarkRunner:
    def __init__(self, config: dict[str, Any], mode: str, weights_file: Path) -> None:
        self.config = config
        self.mode = mode
        self.length = float(config["length"])
        self.weights_file = weights_file
        self.weight_table = parse_yarvin_weights(weights_file)
        self.warmups = 1 if mode == "quick" else int(config["warmups"])
        self.repeats = 2 if mode == "quick" else int(config["repeats"])
        configured_cap = int(float(config["memory_cap_gib"]) * 1024**3)
        fractional_cap = int(float(config["memory_fraction"]) * available_memory_bytes())
        self.memory_cap = min(configured_cap, fractional_cap)
        self.modal_rank_cap = int(config["modal_rank_cap"])
        self.rank_tolerance = float(config.get("rank_tolerance", 1.0e-10))
        self.spectral_rank_tolerance = float(
            config.get("spectral_rank_tolerance", 1.0e-10)
        )
        self.rows: list[dict[str, Any]] = []
        self._direct_reference_cache: dict[tuple[str, int], Any] = {}

    def _dense_metrics(
        self,
        potential: np.ndarray,
        electric: np.ndarray,
        source: np.ndarray,
        exact_potential: np.ndarray,
        exact_electric: np.ndarray,
    ) -> ErrorMetrics:
        potential = np.asarray(potential, dtype=np.float64) - float(np.mean(potential))
        source_projected = np.asarray(source, dtype=np.float64) - float(np.mean(source))
        potential_error = float(
            np.linalg.norm(potential - exact_potential) / np.linalg.norm(exact_potential)
        )
        electric_error = float(
            np.linalg.norm(electric - exact_electric) / np.linalg.norm(exact_electric)
        )
        residual = minus_laplacian_spectral(potential, self.length) - source_projected
        residual_error = float(np.linalg.norm(residual) / np.linalg.norm(source_projected))
        return ErrorMetrics(
            potential_relative_l2=potential_error,
            electric_relative_l2=electric_error,
            residual_relative_l2=residual_error,
            mean_absolute=abs(float(np.mean(potential))),
        )

    def _run_yarvin(
        self,
        experiment: str,
        case: BenchmarkCase,
        n: int,
        order: int,
        grid_name: str = "uniform",
        gauss_order: int = 8,
        gauss_subintervals: int = 8,
    ) -> None:
        row = empty_row(experiment, case, "yarvin_separated", grid_name, n, order)
        if grid_name == "uniform":
            nodes, weights = uniform_periodic_grid(n, self.length)
        else:
            nodes, weights = composite_gauss_legendre_grid(
                gauss_order, gauss_subintervals, self.length
            )
            n = len(nodes)
            row["n"] = n
            row["dense_equivalent_bytes"] = int(
                (case.dimension + 1) * (n**case.dimension) * 8
            )
        source = case.cp_source(nodes, weights)
        solver = YarvinPoissonSolver(
            case.dimension,
            nodes,
            weights,
            self.length,
            order,
            str(self.weights_file),
        )
        result, timings = run_repeated(
            lambda: solver.solve(source), self.warmups, self.repeats
        )
        median, q1, q3 = timing_summary(timings)
        metrics = yarvin_metrics(
            case, solver.time_nodes, solver.exp_weights, solver.k_max
        )
        row.update(
            {
                "k_eff": solver.k_max,
                "output_rank": result.rank,
                "setup_seconds": solver.setup_seconds,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": source.storage_bytes
                + solver.kernel_storage_bytes
                + result.storage_bytes,
                "removed_mean": result.removed_mean,
                "mean_absolute": abs(result.potential_mean()),
            }
        )
        add_metrics(row, metrics)
        # Preserve the measured gauge diagnostic after analytic metrics are attached.
        row["mean_absolute"] = abs(result.potential_mean())
        self.rows.append(row)

    def _run_cp_modal(
        self, experiment: str, case: BenchmarkCase, n: int, grid_name: str = "uniform"
    ) -> None:
        row = empty_row(experiment, case, "cp_modal_exact", grid_name, n)
        estimated_rank = case.modal_rank
        estimated_storage = int(2 * case.dimension * estimated_rank * n * 8)
        if estimated_rank > self.modal_rank_cap or estimated_storage > self.memory_cap:
            self.rows.append(
                mark_skipped(
                    row,
                    f"modal expansion rank {estimated_rank:,} exceeds safe cap",
                    estimated_storage,
                )
            )
            return
        nodes, weights = uniform_periodic_grid(n, self.length)
        terms = case.expanded_modal_terms(self.modal_rank_cap)
        solver = CPModalPoissonSolver(nodes, weights, self.length)
        result, timings = run_repeated(
            lambda: solver.solve(terms), self.warmups, self.repeats
        )
        median, q1, q3 = timing_summary(timings)
        row.update(
            {
                "output_rank": result.rank,
                "setup_seconds": 0.0,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": result.storage_bytes,
                "removed_mean": 0.0,
                "mean_absolute": abs(result.potential_mean()),
            }
        )
        add_metrics(row, exact_metrics(case))
        row["mean_absolute"] = abs(result.potential_mean())
        self.rows.append(row)

    def _run_fft(self, experiment: str, case: BenchmarkCase, n: int) -> None:
        row = empty_row(experiment, case, "fft_full_grid", "uniform", n)
        estimated = estimate_fft_peak_bytes(case.dimension, n, True)
        if estimated > self.memory_cap:
            self.rows.append(
                mark_skipped(
                    row,
                    f"estimated peak {estimated / 1024**3:.2f} GiB exceeds safe cap "
                    f"{self.memory_cap / 1024**3:.2f} GiB",
                    estimated,
                )
            )
            return
        max_frequency = 2 if case.name in {"thesis_coupled", "multiscale_rank1"} else int(
            case.metadata.get("frequency", 1)
        )
        if max_frequency >= n // 2:
            self.rows.append(
                mark_skipped(row, f"N={n} does not resolve frequency {max_frequency}", estimated)
            )
            return
        source = case.dense_source(n)
        solver = FFTPoissonSolver(case.dimension, n, self.length)
        result, timings = run_repeated(
            lambda: solver.solve(source), self.warmups, self.repeats
        )
        median, q1, q3 = timing_summary(timings)
        row.update(
            {
                "output_rank": n**case.dimension,
                "setup_seconds": solver.setup_seconds,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": estimated,
                "removed_mean": result.removed_mean,
                "mean_absolute": abs(float(np.mean(result.potential))),
            }
        )
        add_metrics(row, exact_metrics(case))
        row["mean_absolute"] = abs(float(np.mean(result.potential)))
        self.rows.append(row)

    def _run_all_methods(self, experiment: str, case: BenchmarkCase, n: int) -> None:
        order = int(self.config["default_yarvin_order"])
        self._run_yarvin(experiment, case, n, order)
        self._run_cp_modal(experiment, case, n)
        self._run_fft(experiment, case, n)

    def _run_complex_yarvin(self, case: ComplexPeriodicCase, n: int) -> None:
        experiment = "complex_rhs_resolution"
        order = int(self.config["default_yarvin_order"])
        row = empty_row(experiment, case, "yarvin_separated", "uniform", n, order)
        nodes, weights = uniform_periodic_grid(n, self.length)
        source_cp = case.cp_source(nodes, weights)
        projected_cp, _ = source_cp.project_zero_mean()
        exact_potential, exact_electric, dense_source = case.dense_reference(nodes)
        solver = YarvinPoissonSolver(
            case.dimension,
            nodes,
            weights,
            self.length,
            order,
            str(self.weights_file),
        )
        result, timings = run_repeated(
            lambda: solver.solve(source_cp), self.warmups, self.repeats
        )
        potential = result.dense_potential()
        potential -= float(np.mean(potential))
        electric = result.dense_electric_field()
        effective_rank, _ = effective_unfolding_rank(potential, self.rank_tolerance)
        metrics = self._dense_metrics(
            potential, electric, dense_source, exact_potential, exact_electric
        )
        median, q1, q3 = timing_summary(timings)
        row.update(
            {
                "k_eff": solver.k_max,
                "projected_cp_rank": projected_cp.rank,
                "output_rank": result.rank,
                "effective_rank": effective_rank,
                "rank_tolerance": self.rank_tolerance,
                "setup_seconds": solver.setup_seconds,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": source_cp.storage_bytes
                + solver.kernel_storage_bytes
                + result.storage_bytes,
                "removed_mean": result.removed_mean,
            }
        )
        add_metrics(row, metrics)
        self.rows.append(row)

    def _run_complex_fft(self, case: ComplexPeriodicCase, n: int) -> None:
        experiment = "complex_rhs_resolution"
        row = empty_row(experiment, case, "fft_full_grid", "uniform", n)
        estimated = estimate_fft_peak_bytes(case.dimension, n, True)
        if estimated > self.memory_cap:
            self.rows.append(
                mark_skipped(
                    row,
                    f"estimated peak {estimated / 1024**3:.2f} GiB exceeds safe cap "
                    f"{self.memory_cap / 1024**3:.2f} GiB",
                    estimated,
                )
            )
            return
        nodes, _ = uniform_periodic_grid(n, self.length)
        exact_potential, exact_electric, dense_source = case.dense_reference(nodes)
        solver = FFTPoissonSolver(case.dimension, n, self.length)
        result, timings = run_repeated(
            lambda: solver.solve(dense_source), self.warmups, self.repeats
        )
        potential = result.potential - float(np.mean(result.potential))
        effective_rank, _ = effective_unfolding_rank(potential, self.rank_tolerance)
        metrics = self._dense_metrics(
            potential,
            result.electric_field,
            dense_source,
            exact_potential,
            exact_electric,
        )
        median, q1, q3 = timing_summary(timings)
        row.update(
            {
                "output_rank": n**case.dimension,
                "spectral_full_coefficients": n**case.dimension,
                "effective_rank": effective_rank,
                "rank_tolerance": self.rank_tolerance,
                "setup_seconds": solver.setup_seconds,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": estimated,
                "removed_mean": result.removed_mean,
            }
        )
        add_metrics(row, metrics)
        self.rows.append(row)

    def reciprocal_convergence(self) -> None:
        eigenvalues = np.geomspace(1.0, 501.0, 20_001)
        for order in self.config["yarvin_orders"]:
            nodes, weights = self.weight_table[int(order)]
            approximation = reciprocal_approximation(eigenvalues, nodes, weights)
            absolute = np.abs(approximation - 1.0 / eigenvalues)
            relative = absolute * eigenvalues
            dummy = make_case("vlasov_fundamental", 1, self.length)
            row = empty_row("reciprocal_convergence", dummy, "yarvin_scalar", "none", 0, int(order))
            row.update(
                {
                    "dimension": 0,
                    "input_cp_rank": 0,
                    "modal_rank": 0,
                    "output_rank": int(order),
                    "potential_relative_l2": float(np.max(relative)),
                    "residual_relative_l2": float(np.max(absolute)),
                    "electric_relative_l2": "",
                    "mean_absolute": "",
                    "storage_bytes": int(nodes.nbytes + weights.nbytes),
                    "dense_equivalent_bytes": 0,
                }
            )
            self.rows.append(row)

    def convergence_suite(self) -> None:
        dimensions = self.config["convergence_dimensions"]
        if self.mode == "quick":
            dimensions = [2, 10, 50]
        for dimension in dimensions:
            case = make_case("multiscale_rank1", int(dimension), self.length)
            for order in self.config["yarvin_orders"]:
                self._run_yarvin("yarvin_order_convergence", case, 32, int(order))
            if int(dimension) <= 20:
                thesis = make_case("thesis_coupled", int(dimension), self.length)
                for order in self.config["yarvin_orders"]:
                    self._run_yarvin("yarvin_order_convergence_rank_d", thesis, 32, int(order))

    def dimension_suite(self) -> None:
        dimensions = self.config["dimension_scaling"]
        if self.mode == "quick":
            dimensions = [2, 5, 20, 100]
        n = int(self.config["dimension_grid_n"])
        for dimension in dimensions:
            for name in ("vlasov_fundamental", "multiscale_rank1"):
                case = make_case(name, int(dimension), self.length)
                self._run_all_methods("dimension_scaling", case, n)

    def resolution_suite(self) -> None:
        schedule = self.config["resolution_scaling"]
        if self.mode == "quick":
            schedule = {"2": [16, 64, 256], "3": [16, 64], "4": [8, 32]}
        for dimension_text, resolutions in schedule.items():
            dimension = int(dimension_text)
            case = make_case("thesis_coupled", dimension, self.length)
            for n in resolutions:
                self._run_all_methods("resolution_scaling", case, int(n))

    def band_suite(self) -> None:
        dimensions = self.config["band_dimensions"]
        if self.mode == "quick":
            dimensions = [2, 5, 20]
        for dimension in dimensions:
            for inside in (True, False):
                case = make_case(
                    "band_inside" if inside else "band_outside", int(dimension), self.length
                )
                frequency = int(case.metadata["frequency"])
                n = 2 ** int(math.ceil(math.log2(2 * frequency + 1)))
                self._run_all_methods("band_limit", case, n)

    def gauss_regression_suite(self) -> None:
        dimensions = self.config["gauss_regression_dimensions"]
        for dimension in dimensions:
            case = make_case("thesis_coupled", int(dimension), self.length)
            self._run_yarvin(
                "gauss_grid_regression",
                case,
                int(self.config["gauss_order"]) * int(self.config["gauss_subintervals"]),
                int(self.config["default_yarvin_order"]),
                grid_name="composite_gauss_legendre",
                gauss_order=int(self.config["gauss_order"]),
                gauss_subintervals=int(self.config["gauss_subintervals"]),
            )

    def complex_rhs_suite(self) -> None:
        schedule = self.config["complex_rhs_resolution"]
        if self.mode == "quick":
            schedule = {"2": [16, 32, 64], "3": [16, 24]}
        names = (
            "von_mises_mixture",
            "rational_layer_mixture",
            "asymmetric_exponential_mixture",
        )
        for dimension_text, resolutions in schedule.items():
            dimension = int(dimension_text)
            for name in names:
                case = make_complex_case(name, dimension, self.length)
                for n in resolutions:
                    self._run_complex_yarvin(case, int(n))
                    self._run_complex_fft(case, int(n))

    def _direct_reference(
        self, case: DirectProductSourceCase
    ) -> tuple[int, np.ndarray, np.ndarray]:
        key = (case.name, case.dimension)
        if key not in self._direct_reference_cache:
            reference_n = int(self.config["direct_reference_n"][str(case.dimension)])
            estimated = estimate_fft_peak_bytes(case.dimension, reference_n, True)
            if estimated > self.memory_cap:
                raise MemoryError(
                    f"reference grid requires {estimated / 1024**3:.2f} GiB, "
                    f"above cap {self.memory_cap / 1024**3:.2f} GiB"
                )
            solver = FFTPoissonSolver(case.dimension, reference_n, self.length)
            result = solver.solve(case.dense_source(reference_n))
            self._direct_reference_cache[key] = (
                reference_n,
                result.potential - float(np.mean(result.potential)),
                result.electric_field,
            )
        return self._direct_reference_cache[key]

    def _reference_at_n(
        self, case: DirectProductSourceCase, n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        reference_n, potential, electric = self._direct_reference(case)
        if reference_n % n != 0:
            raise ValueError(f"reference N={reference_n} is not divisible by N={n}")
        stride = reference_n // n
        slices = (slice(None, None, stride),) * case.dimension
        return potential[slices], electric[(slice(None),) + slices]

    def _run_direct_yarvin(
        self,
        experiment: str,
        case: DirectProductSourceCase,
        n: int,
        order: int,
        k_max: int | None = None,
        with_reference: bool = True,
        k_policy: str | None = None,
    ) -> dict[str, Any]:
        row = empty_row(experiment, case, "yarvin_separated", "uniform", n, order)
        nodes, weights = uniform_periodic_grid(n, self.length)
        source_cp = case.cp_source(nodes, weights)
        projected_cp, _ = source_cp.project_zero_mean()
        time_nodes, exp_weights = scaled_yarvin_weights(
            self.weight_table, order, self.length
        )
        selected_components = None
        tolerance_achieved: bool | str = ""
        if k_max is None:
            k_max, selected_components, tolerance_achieved = select_direct_kmax(
                case,
                (n - 1) // 2,
                time_nodes,
                exp_weights,
                float(self.config["direct_kmax_relative_tolerance"]),
            )
            k_policy = "source_adaptive"
        elif k_policy is None:
            k_policy = "fixed"
        solver = YarvinPoissonSolver(
            case.dimension,
            nodes,
            weights,
            self.length,
            order,
            str(self.weights_file),
            k_max=int(k_max),
        )
        result, timings = run_repeated(
            lambda: solver.solve(source_cp), self.warmups, self.repeats
        )
        median, q1, q3 = timing_summary(timings)
        row.update(
            {
                "k_eff": solver.k_max,
                "k_policy": k_policy,
                "k_tolerance_achieved": tolerance_achieved,
                "uniform_quadrature_guarantee": (
                    solver.has_uniform_quadrature_guarantee
                ),
                "projected_cp_rank": projected_cp.rank,
                "output_rank": result.rank,
                "setup_seconds": solver.setup_seconds,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": source_cp.storage_bytes
                + solver.kernel_storage_bytes
                + result.storage_bytes,
                "removed_mean": result.removed_mean,
                "rank_tolerance": self.rank_tolerance,
                "mean_absolute": abs(result.potential_mean()),
            }
        )
        if selected_components is None:
            selected_components = direct_yarvin_error_components(
                case, solver.k_max, time_nodes, exp_weights
            )
        add_direct_error_components(row, selected_components)
        if with_reference or n**case.dimension <= 2_000_000:
            potential = result.dense_potential()
            potential -= float(np.mean(potential))
            rank, _ = effective_unfolding_rank(potential, self.rank_tolerance)
            row["effective_rank"] = rank
            if with_reference:
                exact_potential, exact_electric = self._reference_at_n(case, n)
                electric = result.dense_electric_field()
                source = case.dense_source(n)
                add_metrics(
                    row,
                    self._dense_metrics(
                        potential,
                        electric,
                        source,
                        exact_potential,
                        exact_electric,
                    ),
                )
        self.rows.append(row)
        return row

    def _run_direct_fft(
        self,
        experiment: str,
        case: DirectProductSourceCase,
        n: int,
        with_reference: bool = True,
    ) -> None:
        row = empty_row(experiment, case, "fft_full_grid", "uniform", n)
        row["output_rank"] = n**case.dimension
        row["spectral_full_coefficients"] = n**case.dimension
        estimated = estimate_fft_peak_bytes(case.dimension, n, True)
        if estimated > self.memory_cap:
            self.rows.append(
                mark_skipped(
                    row,
                    f"estimated peak {estimated / 1024**3:.2f} GiB exceeds safe cap "
                    f"{self.memory_cap / 1024**3:.2f} GiB",
                    estimated,
                )
            )
            return
        source = case.dense_source(n)
        solver = FFTPoissonSolver(case.dimension, n, self.length)
        result, timings = run_repeated(
            lambda: solver.solve(source), self.warmups, self.repeats
        )
        median, q1, q3 = timing_summary(timings)
        row.update(
            {
                "output_rank": n**case.dimension,
                "spectral_full_coefficients": n**case.dimension,
                "setup_seconds": solver.setup_seconds,
                "solve_median_seconds": median,
                "solve_q1_seconds": q1,
                "solve_q3_seconds": q3,
                "timings_seconds": json.dumps(timings),
                "storage_bytes": estimated,
                "removed_mean": result.removed_mean,
                "rank_tolerance": self.rank_tolerance,
                "mean_absolute": abs(float(np.mean(result.potential))),
            }
        )
        if with_reference or n**case.dimension <= 2_000_000:
            potential = result.potential - float(np.mean(result.potential))
            rank, _ = effective_unfolding_rank(potential, self.rank_tolerance)
            row["effective_rank"] = rank
            spectral_rank, spectral_tail = spectral_coefficient_rank(
                potential, self.spectral_rank_tolerance
            )
            row["spectral_truncated_coefficients"] = spectral_rank
            row["spectral_truncation_relative_l2"] = spectral_tail
            if with_reference:
                exact_potential, exact_electric = self._reference_at_n(case, n)
                add_metrics(
                    row,
                    self._dense_metrics(
                        potential,
                        result.electric_field,
                        source,
                        exact_potential,
                        exact_electric,
                    ),
                )
        self.rows.append(row)

    def _append_direct_error_diagnostic(
        self,
        experiment: str,
        case: DirectProductSourceCase,
        n: int,
        order: int,
        k_max: int,
        k_policy: str,
    ) -> dict[str, Any]:
        """Record a deterministic Parseval diagnosis without a timed solve."""

        row = empty_row(
            experiment, case, "yarvin_error_model", "fourier_parseval", n, order
        )
        time_nodes, exp_weights = scaled_yarvin_weights(
            self.weight_table, order, self.length
        )
        components = direct_yarvin_error_components(
            case, int(k_max), time_nodes, exp_weights
        )
        row.update(
            {
                "k_eff": int(k_max),
                "k_policy": k_policy,
                "output_rank": case.cp_rank * order,
                "uniform_quadrature_guarantee": (
                    case.dimension * int(k_max) * int(k_max) <= 501
                ),
            }
        )
        add_direct_error_components(row, components)
        self.rows.append(row)
        return row

    def direct_resolution_suite(self) -> None:
        schedule = self.config["direct_resolution"]
        if self.mode == "quick":
            schedule = {"2": [16, 64, 256], "3": [16, 64], "5": [4, 8]}
        order = int(self.config["default_yarvin_order"])
        for dimension_text, resolutions in schedule.items():
            dimension = int(dimension_text)
            for name in self.config["direct_cases"]:
                case = make_direct_case(name, dimension, self.length)
                try:
                    for n in resolutions:
                        self._run_direct_yarvin(
                            "direct_rhs_resolution",
                            case,
                            int(n),
                            order,
                            k_max=(int(n) - 1) // 2,
                            k_policy="full_nonaliased_resolution",
                        )
                        self._run_direct_fft("direct_rhs_resolution", case, int(n))
                finally:
                    # The five-dimensional N=24 reference stores u and all five
                    # electric components. It is reused only within this case.
                    self._direct_reference_cache.pop((case.name, dimension), None)

    def direct_dimension_suite(self) -> None:
        dimensions = self.config["direct_dimension_scaling"]
        if self.mode == "quick":
            dimensions = [2, 4, 10, 100]
        n = int(self.config["direct_dimension_n"])
        order = int(self.config["default_yarvin_order"])
        for dimension in dimensions:
            for name in self.config["direct_cases"]:
                case = make_direct_case(name, int(dimension), self.length)
                row = self._run_direct_yarvin(
                    "direct_dimension_scaling",
                    case,
                    n,
                    order,
                    with_reference=False,
                )
                legacy_kmax = min(
                    int(math.floor(math.sqrt(501.0 / int(dimension)))),
                    (n - 1) // 2,
                )
                self._append_direct_error_diagnostic(
                    "direct_dimension_legacy_kmax",
                    case,
                    n,
                    order,
                    legacy_kmax,
                    "legacy_corner_safe",
                )
            fft_case = make_direct_case(
                "neutral_dipole", int(dimension), self.length
            )
            self._run_direct_fft(
                "direct_dimension_scaling", fft_case, n, with_reference=False
            )

        diagnosis_dimension = max(int(value) for value in dimensions)
        legacy_kmax = min(
            int(math.floor(math.sqrt(501.0 / diagnosis_dimension))),
            (n - 1) // 2,
        )
        for name in self.config["direct_cases"]:
            case = make_direct_case(name, diagnosis_dimension, self.length)
            for diagnostic_order in self.config["direct_q_diagnostic_orders"]:
                self._append_direct_error_diagnostic(
                    "direct_high_dimension_q_diagnosis",
                    case,
                    n,
                    int(diagnostic_order),
                    legacy_kmax,
                    "legacy_corner_safe",
                )

    def direct_order_suite(self) -> None:
        case = make_direct_case("neutral_dipole", 2, self.length)
        for order in self.config["yarvin_orders"]:
            self._run_direct_yarvin(
                "direct_order_convergence",
                case,
                128,
                int(order),
                k_max=15,
                k_policy="fixed_order_study",
            )

    def _append_direct_spectral_rank_error(
        self, case: DirectProductSourceCase, k_max: int, rank_budget: int
    ) -> tuple[float, float]:
        row = empty_row(
            "direct_rank_error",
            case,
            "fourier_truncation_parseval_model",
            "continuous_fourier_parseval",
            2 * int(k_max) + 1,
        )
        coefficient_count = (2 * int(k_max) + 1) ** case.dimension - 1
        errors = direct_spectral_truncation_errors(case, int(k_max))
        error_floor = float(self.config["rank_error_floor"])
        row.update(
            {
                "k_eff": int(k_max),
                "k_policy": "analytic_tensor_fourier_band_fixed_cutoff",
                "error_evaluation": "analytic_fourier_parseval_tail_not_executed",
                "output_rank": coefficient_count,
                "rank_budget": int(rank_budget),
                "spectral_truncated_coefficients": coefficient_count,
                "spectral_truncation_relative_l2": errors.potential_relative_l2,
                "potential_truncation_relative_l2": errors.potential_relative_l2,
                "electric_truncation_relative_l2": errors.electric_relative_l2,
                "potential_relative_l2": max(
                    errors.potential_relative_l2, error_floor
                ),
                "electric_relative_l2": max(
                    errors.electric_relative_l2, error_floor
                ),
            }
        )
        self.rows.append(row)
        return errors.potential_relative_l2, errors.electric_relative_l2

    def direct_rank_suite(self) -> None:
        order_values = [int(value) for value in self.config["rank_study_yarvin_orders"]]
        studies = self.config["rank_study"]
        spectral_limits = self.config["rank_study_spectral_k_max"]
        for dimension_text, settings in studies.items():
            dimension = int(dimension_text)
            n = int(settings["n"])
            k_max = int(settings["k_max"])
            spectral_k_max = min(k_max, int(spectral_limits[dimension_text]))
            cases = [
                make_direct_case(name, dimension, self.length)
                for name in self.config["direct_cases"]
            ]
            shared_rank_budget = max(case.cp_rank for case in cases) * max(
                order_values
            )
            for case in cases:
                for order in order_values:
                    row = self._run_direct_yarvin(
                        "direct_rank_error",
                        case,
                        n,
                        order,
                        k_max=k_max,
                        with_reference=False,
                        k_policy="fixed_band_rank_study",
                    )
                    row["rank_budget"] = shared_rank_budget
                for spectral_kmax in range(1, spectral_k_max + 1):
                    self._append_direct_spectral_rank_error(
                        case, spectral_kmax, shared_rank_budget
                    )

    def direct_bandwidth_suite(self) -> None:
        for name in ("neutral_dipole", "multiscale_neutral_dipole"):
            case = make_direct_case(name, 2, self.length)
            for k_max in self.config["direct_kmax_values"]:
                self._run_direct_yarvin(
                    "direct_bandwidth_convergence",
                    case,
                    256,
                    int(self.config["default_yarvin_order"]),
                    k_max=int(k_max),
                    k_policy="fixed_bandwidth_sweep",
                )

    def run(self) -> list[dict[str, Any]]:
        self.reciprocal_convergence()
        self.direct_resolution_suite()
        self.direct_order_suite()
        self.direct_rank_suite()
        self.direct_bandwidth_suite()
        self.direct_dimension_suite()
        return self.rows


def collect_metadata(config: dict[str, Any], mode: str, memory_cap: int) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "mode": mode,
        "platform": platform.platform(),
        "processor": platform.processor() or "not reported by operating system",
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "byte_order": sys.byteorder,
        "float_dtype": "float64",
        "complex_dtype": "complex128",
        "memory_cap_bytes": memory_cap,
        "available_memory_bytes_at_start": available_memory_bytes(),
        "thread_environment": {
            key: os.environ.get(key, "")
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "config": config,
    }
    try:
        import psutil  # type: ignore

        metadata["psutil"] = psutil.__version__
        metadata["physical_cpu_count"] = psutil.cpu_count(logical=False)
        metadata["total_memory_bytes"] = int(psutil.virtual_memory().total)
    except Exception:
        metadata["psutil"] = "unavailable"
    return metadata


def write_results(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "benchmark_results.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--weights-file", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "results")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    thread_count = str(config.get("thread_count", 1))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = thread_count
    runner = BenchmarkRunner(config, args.mode, args.weights_file.resolve())
    rows = runner.run()
    write_results(rows, args.output_dir)
    metadata = collect_metadata(config, args.mode, runner.memory_cap)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ok = sum(row["status"] == "ok" for row in rows)
    skipped = len(rows) - ok
    print(f"wrote {len(rows)} rows ({ok} ok, {skipped} skipped) to {args.output_dir}")


if __name__ == "__main__":
    main()
