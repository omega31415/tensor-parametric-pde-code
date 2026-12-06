from __future__ import annotations

import numpy as np


def uniform_periodic_grid(n: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError("n must be at least two")
    nodes = np.arange(n, dtype=np.float64) * (length / n)
    weights = np.full(n, length / n, dtype=np.float64)
    return nodes, weights


def composite_gauss_legendre_grid(
    order: int, subintervals: int, length: float
) -> tuple[np.ndarray, np.ndarray]:
    if order < 1 or subintervals < 1:
        raise ValueError("order and subinterval count must be positive")
    local_nodes, local_weights = np.polynomial.legendre.leggauss(order)
    width = length / subintervals
    left = np.arange(subintervals, dtype=np.float64) * width
    nodes = (0.5 * (local_nodes + 1.0)[None, :] * width + left[:, None]).reshape(-1)
    weights = np.tile(0.5 * width * local_weights, subintervals)
    return nodes, weights
