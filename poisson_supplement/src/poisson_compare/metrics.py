from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .cases import BenchmarkCase
from .models import ModalTerm


@dataclass(frozen=True)
class ErrorMetrics:
    potential_relative_l2: float
    electric_relative_l2: float
    residual_relative_l2: float
    mean_absolute: float = 0.0


def _modal_metrics(
    terms: Iterable[ModalTerm], length: float, response: Callable[[int, tuple[int, ...]], float]
) -> ErrorMetrics:
    lambda_min = (2.0 * np.pi / length) ** 2
    u_num = u_den = e_num = e_den = r_num = r_den = 0.0
    for term in terms:
        normalized_lambda = term.normalized_eigenvalue
        eigenvalue = lambda_min * normalized_lambda
        if eigenvalue == 0.0:
            continue
        ratio = response(normalized_lambda, term.frequencies)
        norm_squared = term.normalized_l2_squared
        source_squared = term.coefficient**2 * norm_squared
        potential_squared = source_squared / eigenvalue**2
        electric_squared = potential_squared * eigenvalue
        error_factor = (ratio - 1.0) ** 2
        u_num += potential_squared * error_factor
        u_den += potential_squared
        e_num += electric_squared * error_factor
        e_den += electric_squared
        r_num += source_squared * error_factor
        r_den += source_squared
    return ErrorMetrics(
        math.sqrt(u_num / u_den) if u_den else 0.0,
        math.sqrt(e_num / e_den) if e_den else 0.0,
        math.sqrt(r_num / r_den) if r_den else 0.0,
    )


def exact_metrics(case: BenchmarkCase) -> ErrorMetrics:
    return ErrorMetrics(0.0, 0.0, 0.0, 0.0)


def yarvin_metrics(
    case: BenchmarkCase,
    scaled_nodes: np.ndarray,
    scaled_weights: np.ndarray,
    k_max: int,
) -> ErrorMetrics:
    lambda_min = (2.0 * np.pi / case.length) ** 2

    def response(normalized_lambda: int, frequencies: tuple[int, ...]) -> float:
        if any(frequency > k_max for frequency in frequencies):
            return 0.0
        eigenvalue = lambda_min * normalized_lambda
        return float(eigenvalue * np.dot(scaled_weights, np.exp(-eigenvalue * scaled_nodes)))

    if case.name != "multiscale_rank1":
        assert case.source_terms is not None
        return _modal_metrics(case.source_terms, case.length, response)

    # Aggregate the 2^d orthogonal modes by the number of second harmonics.
    d = case.dimension
    amplitude = float(case.metadata["amplitude_2"])
    u_num = u_den = e_num = e_den = r_num = r_den = 0.0
    common_norm = 0.5**d
    for count_two in range(d + 1):
        multiplicity = math.comb(d, count_two)
        normalized_lambda = d + 3 * count_two
        eigenvalue = lambda_min * normalized_lambda
        source_squared = (
            multiplicity * amplitude ** (2 * count_two) * common_norm
        )
        if k_max < 2:
            ratio = 0.0 if count_two else response(normalized_lambda, (1,) * d)
        else:
            ratio = float(
                eigenvalue * np.dot(scaled_weights, np.exp(-eigenvalue * scaled_nodes))
            )
        potential_squared = source_squared / eigenvalue**2
        electric_squared = potential_squared * eigenvalue
        error_factor = (ratio - 1.0) ** 2
        u_num += potential_squared * error_factor
        u_den += potential_squared
        e_num += electric_squared * error_factor
        e_den += electric_squared
        r_num += source_squared * error_factor
        r_den += source_squared
    return ErrorMetrics(
        math.sqrt(u_num / u_den),
        math.sqrt(e_num / e_den),
        math.sqrt(r_num / r_den),
    )
