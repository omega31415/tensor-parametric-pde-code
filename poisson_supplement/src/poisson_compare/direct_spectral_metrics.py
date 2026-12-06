from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .direct_cases import DirectProductSourceCase


FOURIER_MODE_CAP = 40


@dataclass(frozen=True)
class DirectYarvinErrorComponents:
    """Parseval error split into quadrature and spatial-band contributions."""

    potential_relative_l2: float
    electric_relative_l2: float
    potential_quadrature_relative_l2: float
    electric_quadrature_relative_l2: float
    potential_truncation_relative_l2: float
    electric_truncation_relative_l2: float


@dataclass(frozen=True)
class DirectSpectralTruncationErrors:
    """Continuous errors after retaining a tensor Fourier band."""

    potential_relative_l2: float
    electric_relative_l2: float


@lru_cache(maxsize=None)
def _cylindrical_coefficient(order: int, argument: float, alternating: bool) -> float:
    """Evaluate I_n(x) or J_n(x) by its rapidly convergent power series."""

    term = (0.5 * argument) ** order / math.factorial(order)
    total = term
    sign = -1.0 if alternating else 1.0
    for index in range(1, 256):
        term *= sign * (0.25 * argument * argument) / (index * (order + index))
        updated = total + term
        if updated == total:
            break
        total = updated
    return float(total)


@lru_cache(maxsize=None)
def _factor_coefficients(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Return analytic one-dimensional Fourier coefficients for one factor.

    Both the positive Gibbs factor and the neutral dipole factor use modified
    Bessel coefficients. Computing them analytically avoids an FFT roundoff
    floor exactly where the rank study verifies its fixed spatial band.
    """

    modes = np.arange(-FOURIER_MODE_CAP, FOURIER_MODE_CAP + 1, dtype=np.int64)
    coefficients = np.zeros(len(modes), dtype=np.complex128)
    if kind in ("g1", "g2"):
        harmonic = 1 if kind == "g1" else 2
        kappa = 1.0 if kind == "g1" else 1.5
        normalization = _cylindrical_coefficient(0, kappa, alternating=False)
        for index, mode in enumerate(modes):
            absolute_mode = abs(int(mode))
            if absolute_mode % harmonic == 0:
                order = absolute_mode // harmonic
                coefficients[index] = (
                    _cylindrical_coefficient(order, kappa, alternating=False)
                    / normalization
                )
    elif kind in ("h1", "h2"):
        harmonic = 1 if kind == "h1" else 2
        kappa = 1.0 if kind == "h1" else 1.5
        normalization = _cylindrical_coefficient(0, kappa, alternating=False)
        for index, mode in enumerate(modes):
            if mode == 0 or abs(int(mode)) % harmonic != 0:
                continue
            order = abs(int(mode)) // harmonic
            if order % 2 == 0:
                continue
            amplitude = (
                _cylindrical_coefficient(order, kappa, alternating=False)
                / normalization
            )
            parity_sign = 1.0 if order % 4 == 1 else -1.0
            coefficients[index] = (
                -1j * math.copysign(parity_sign * amplitude, float(mode))
            )
    else:
        raise KeyError(f"unknown factor kind {kind!r}")
    return modes, coefficients


def _energy_polynomial(kind: str, retained_kmax: int | None = None) -> np.ndarray:
    modes, coefficients = _factor_coefficients(kind)
    if retained_kmax is not None:
        coefficients = coefficients.copy()
        coefficients[np.abs(modes) > retained_kmax] = 0.0
    degree = int(np.max(modes * modes))
    energy = np.zeros(degree + 1, dtype=np.float64)
    for mode, coefficient in zip(modes, coefficients):
        energy[int(mode * mode)] += float(abs(coefficient) ** 2)
    return energy


def _sparse_convolve(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    indices = np.flatnonzero(right)
    if len(indices) == 0:
        return np.zeros(1, dtype=np.float64)
    output = np.zeros(len(left) + int(indices[-1]), dtype=np.float64)
    for shift in indices:
        output[shift : shift + len(left)] += right[shift] * left
    return output


def _polynomial_power(base: np.ndarray, exponent: int) -> np.ndarray:
    result = np.ones(1, dtype=np.float64)
    for _ in range(exponent):
        result = _sparse_convolve(result, base)
    return result


@lru_cache(maxsize=None)
def _case_energy(
    name: str, dimension: int, retained_kmax: int | None
) -> np.ndarray:
    """Sum |f_hat(k)|^2 by normalized eigenvalue s=sum_j k_j^2.

    The shifted factors share a common Fourier phase, which cancels in energy.
    Distinct active dimensions are orthogonal after summing the +/- Fourier
    pairs: dipole coefficients are imaginary and odd, while equilibrium
    coefficients are real and even. The two scale families are also orthogonal
    because the coarse dipole has odd modes and all fine factors have even modes.
    """

    if dimension < 2:
        raise ValueError("direct coupled metrics require dimension at least two")
    g1 = _energy_polynomial("g1", retained_kmax)
    if name == "gibbs_cloud":
        energy = _polynomial_power(g1, dimension)
        energy[0] = 0.0  # the explicit -1 removes the product zero mode
        return energy

    h1 = _energy_polynomial("h1", retained_kmax)
    family1 = _sparse_convolve(h1, _polynomial_power(g1, dimension - 1))
    if name == "neutral_dipole":
        return family1 / dimension
    if name != "multiscale_neutral_dipole":
        raise KeyError(f"unknown direct case {name!r}")

    coarse_fraction = 0.65
    fine_fraction = 0.35
    energy = (coarse_fraction**2 / dimension) * family1
    g2 = _energy_polynomial("g2", retained_kmax)
    h2 = _energy_polynomial("h2", retained_kmax)
    family2 = _sparse_convolve(h2, _polynomial_power(g2, dimension - 1))
    if len(family2) > len(energy):
        energy = np.pad(energy, (0, len(family2) - len(energy)))
    energy[: len(family2)] += (fine_fraction**2 / dimension) * family2
    return energy


def direct_yarvin_error_components(
    case: DirectProductSourceCase,
    k_max: int,
    time_nodes: np.ndarray,
    exp_weights: np.ndarray,
) -> DirectYarvinErrorComponents:
    """Continuous Parseval errors for u and the full vector E.

    Frequencies inside the tensor heat-kernel band use the exponential-sum
    inverse eigenvalue.  Frequencies outside the band are assigned zero by the
    Yarvin heat-kernel truncation and contribute their full exact response to
    the error. The analytic Fourier cap 40 is far beyond the significant coefficients
    of all factors used here.
    """

    full = _case_energy(case.name, case.dimension, None)
    retained = _case_energy(case.name, case.dimension, int(k_max))
    if len(retained) < len(full):
        retained = np.pad(retained, (0, len(full) - len(retained)))
    elif len(full) < len(retained):
        full = np.pad(full, (0, len(retained) - len(full)))
    retained = np.minimum(retained, full)
    omitted = np.maximum(0.0, full - retained)

    normalized = np.arange(len(full), dtype=np.float64)
    nonzero = normalized > 0.0
    eigenvalues = 0.25 * normalized[nonzero]  # L=4*pi
    exact_inverse = 1.0 / eigenvalues
    approximation = (
        np.exp(-np.outer(eigenvalues, np.asarray(time_nodes, dtype=np.float64)))
        @ np.asarray(exp_weights, dtype=np.float64)
    )
    multiplier_error = approximation - exact_inverse
    full_energy = full[nonzero]
    retained_energy = retained[nonzero]
    omitted_energy = omitted[nonzero]

    potential_norm = float(np.sum(full_energy * exact_inverse**2))
    potential_quadrature_error = float(
        np.sum(retained_energy * multiplier_error**2)
    )
    potential_truncation_error = float(
        np.sum(omitted_energy * exact_inverse**2)
    )
    electric_norm = float(np.sum(full_energy * exact_inverse))
    electric_quadrature_error = float(
        np.sum(retained_energy * eigenvalues * multiplier_error**2)
    )
    electric_truncation_error = float(
        np.sum(omitted_energy * exact_inverse)
    )
    return DirectYarvinErrorComponents(
        potential_relative_l2=float(
            np.sqrt(
                (potential_quadrature_error + potential_truncation_error)
                / potential_norm
            )
        ),
        electric_relative_l2=float(
            np.sqrt(
                (electric_quadrature_error + electric_truncation_error)
                / electric_norm
            )
        ),
        potential_quadrature_relative_l2=float(
            np.sqrt(potential_quadrature_error / potential_norm)
        ),
        electric_quadrature_relative_l2=float(
            np.sqrt(electric_quadrature_error / electric_norm)
        ),
        potential_truncation_relative_l2=float(
            np.sqrt(potential_truncation_error / potential_norm)
        ),
        electric_truncation_relative_l2=float(
            np.sqrt(electric_truncation_error / electric_norm)
        ),
    )


def direct_spectral_truncation_errors(
    case: DirectProductSourceCase, k_max: int
) -> DirectSpectralTruncationErrors:
    """Parseval errors for the ideal tensor-band spectral approximation.

    The retained final potential contains every nonzero complex Fourier slot
    with ``|k_j| <= k_max``. No physical-grid aliasing is included, so the
    corresponding representation size is exactly ``(2*k_max+1)**d - 1``.
    """

    if k_max < 1:
        raise ValueError("k_max must be positive")
    full = _case_energy(case.name, case.dimension, None)
    retained = _case_energy(case.name, case.dimension, int(k_max))
    if len(retained) < len(full):
        retained = np.pad(retained, (0, len(full) - len(retained)))
    elif len(full) < len(retained):
        full = np.pad(full, (0, len(retained) - len(full)))
    omitted = np.maximum(0.0, full - np.minimum(retained, full))

    normalized = np.arange(len(full), dtype=np.float64)
    nonzero = normalized > 0.0
    eigenvalues = 0.25 * normalized[nonzero]
    full_energy = full[nonzero]
    omitted_energy = omitted[nonzero]
    potential_norm = float(np.sum(full_energy / eigenvalues**2))
    electric_norm = float(np.sum(full_energy / eigenvalues))
    return DirectSpectralTruncationErrors(
        potential_relative_l2=float(
            np.sqrt(np.sum(omitted_energy / eigenvalues**2) / potential_norm)
        ),
        electric_relative_l2=float(
            np.sqrt(np.sum(omitted_energy / eigenvalues) / electric_norm)
        ),
    )


def direct_yarvin_relative_errors(
    case: DirectProductSourceCase,
    k_max: int,
    time_nodes: np.ndarray,
    exp_weights: np.ndarray,
) -> tuple[float, float]:
    components = direct_yarvin_error_components(
        case, k_max, time_nodes, exp_weights
    )
    return components.potential_relative_l2, components.electric_relative_l2


def select_direct_kmax(
    case: DirectProductSourceCase,
    nyquist_kmax: int,
    time_nodes: np.ndarray,
    exp_weights: np.ndarray,
    relative_tolerance: float,
) -> tuple[int, DirectYarvinErrorComponents, bool]:
    """Choose the smallest spatial band meeting both u and E tolerances.

    This source-aware policy is used only for the analytic benchmark families,
    whose Fourier energies can be evaluated without materializing an ``M^d``
    tensor.  The returned boolean records whether the requested tolerance is
    attainable on the supplied one-dimensional grid.
    """

    if nyquist_kmax < 1:
        raise ValueError("nyquist_kmax must be positive")
    if relative_tolerance <= 0.0:
        raise ValueError("relative_tolerance must be positive")
    last: DirectYarvinErrorComponents | None = None
    for k_max in range(1, int(nyquist_kmax) + 1):
        last = direct_yarvin_error_components(
            case, k_max, time_nodes, exp_weights
        )
        if max(last.potential_relative_l2, last.electric_relative_l2) <= relative_tolerance:
            return k_max, last, True
    assert last is not None
    return int(nyquist_kmax), last, False
