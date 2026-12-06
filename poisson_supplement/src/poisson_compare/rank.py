from __future__ import annotations

import math

import numpy as np


def effective_unfolding_rank(
    tensor: np.ndarray, tolerance: float = 1.0e-10
) -> tuple[int, np.ndarray]:
    """Return the balanced-unfolding rank at a relative Frobenius tolerance.

    A d-dimensional tensor is reshaped into a matrix whose row modes are the
    first floor(d/2) dimensions.  The reported rank is the smallest r for which
    the discarded singular-value energy is at most ``tolerance`` times the
    tensor Frobenius norm.  This gives dense FFT and separated results one common
    numerical-rank definition.
    """

    values = np.asarray(tensor, dtype=np.float64)
    if values.ndim < 2:
        raise ValueError("effective unfolding rank requires at least two dimensions")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie strictly between zero and one")
    split = values.ndim // 2
    rows = int(np.prod(values.shape[:split], dtype=np.int64))
    matrix = values.reshape(rows, -1)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    energy = singular_values * singular_values
    total = float(np.sum(energy))
    if total == 0.0:
        return 0, singular_values
    retained = np.cumsum(energy)
    target = (1.0 - tolerance * tolerance) * total
    rank = int(np.searchsorted(retained, target, side="left") + 1)
    return min(rank, len(singular_values)), singular_values


def spectral_coefficient_rank(
    tensor: np.ndarray, tolerance: float = 1.0e-10
) -> tuple[int, float]:
    """Return an energy-truncated Fourier coefficient count.

    The full tensor FFT stores ``M**d`` complex coefficients on an ``M`` point
    grid.  This routine sorts coefficient energies and returns the smallest
    number whose discarded l2 energy is at most ``tolerance`` times the full
    coefficient norm.  This is a spectral storage count, not a CP/Tucker rank.
    """

    values = np.asarray(tensor, dtype=np.float64)
    if values.ndim < 1 or any(size != values.shape[0] for size in values.shape):
        raise ValueError("tensor must be an equal-size tensor-product grid")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie strictly between zero and one")
    energies = np.abs(np.fft.fftn(values).reshape(-1)) ** 2
    total = float(np.sum(energies))
    if total == 0.0:
        return 0, 0.0
    # Accumulating the retained energy loses the tiny tail when tolerance**2
    # falls below machine epsilon.  Sum from the smallest coefficients instead.
    energies.sort()
    discarded_cumulative = np.cumsum(energies)
    threshold = tolerance * tolerance * total
    removable = int(np.searchsorted(discarded_cumulative, threshold, side="right"))
    removable = min(removable, energies.size - 1)
    discarded = 0.0 if removable == 0 else float(discarded_cumulative[removable - 1])
    return energies.size - removable, math.sqrt(discarded / total)


def minus_laplacian_spectral(values: np.ndarray, length: float) -> np.ndarray:
    """Apply the periodic pseudospectral ``-Laplacian`` to a dense tensor."""

    array = np.asarray(values, dtype=np.float64)
    n = array.shape[0]
    if array.ndim < 1 or any(size != n for size in array.shape):
        raise ValueError("values must be an equal-size tensor-product grid")
    angular = 2.0 * np.pi * np.fft.fftfreq(n, d=length / n)
    denominator = np.zeros(array.shape, dtype=np.float64)
    for dim in range(array.ndim):
        reshape = [1] * array.ndim
        reshape[dim] = n
        denominator += angular.reshape(reshape) ** 2
    return np.fft.ifftn(denominator * np.fft.fftn(array)).real
