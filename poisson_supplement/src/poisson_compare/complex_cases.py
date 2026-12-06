from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .models import CPFunction


@lru_cache(maxsize=None)
def _asymmetric_normalization(kappa: float, beta: float) -> float:
    theta = 2.0 * np.pi * np.arange(65_536, dtype=np.float64) / 65_536
    return float(np.mean(np.exp(kappa * np.cos(theta) + beta * np.sin(2.0 * theta))))


@dataclass(frozen=True)
class ComplexPeriodicCase:
    """A non-bandlimited periodic test case defined through an exact CP potential.

    Every one-dimensional factor has infinitely many nonzero Fourier
    coefficients.  The source is generated analytically as ``f=-Laplacian u``;
    it has physical-space CP rank ``number_of_packets * dimension``.
    """

    name: str
    display_name: str
    family: str
    dimension: int
    length: float
    amplitudes: tuple[float, ...]
    parameters: tuple[tuple[float, ...], ...]

    @property
    def packet_rank(self) -> int:
        return len(self.amplitudes)

    @property
    def cp_rank(self) -> int:
        return self.packet_rank * self.dimension

    @property
    def modal_rank(self) -> int:
        # The Fourier expansion is infinite; -1 is the CSV sentinel.
        return -1

    @property
    def metadata(self) -> dict[str, Any]:
        return {"family": self.family, "infinite_fourier_spectrum": True}

    def _center(self, packet: int, dim: int) -> float:
        return float((0.47 + 0.73 * packet + 0.61 * dim + 0.19 * packet * dim) % (2.0 * np.pi))

    def _factor_data(
        self, packet: int, dim: int, nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        omega = 2.0 * np.pi / self.length
        phi = omega * np.asarray(nodes, dtype=np.float64) - self._center(packet, dim)
        params = self.parameters[packet]
        if self.family == "von_mises":
            (kappa,) = params
            factor = np.exp(kappa * np.cos(phi)) / np.i0(kappa)
            first_phi = -kappa * np.sin(phi)
            second_phi = -kappa * np.cos(phi)
        elif self.family == "rational_layer":
            (a,) = params
            normalizer = np.sqrt(a * a - 1.0)
            denominator = a - np.cos(phi)
            factor = normalizer / denominator
            first_phi = -np.sin(phi) / denominator
            # h'' for h=log(g); g''/g=h''+(h')^2 below.
            second_phi = -np.cos(phi) / denominator + np.sin(phi) ** 2 / denominator**2
        elif self.family == "asymmetric_exponential":
            kappa, beta = params
            normalizer = _asymmetric_normalization(kappa, beta)
            factor = np.exp(kappa * np.cos(phi) + beta * np.sin(2.0 * phi)) / normalizer
            first_phi = -kappa * np.sin(phi) + 2.0 * beta * np.cos(2.0 * phi)
            second_phi = -kappa * np.cos(phi) - 4.0 * beta * np.sin(2.0 * phi)
        else:
            raise ValueError(f"unknown factor family: {self.family}")
        first = omega * first_phi * factor
        second = omega * omega * (second_phi + first_phi * first_phi) * factor
        return factor, first, second

    def sampled_factors(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(nodes)
        shape = (self.packet_rank, self.dimension, n)
        factors = np.empty(shape, dtype=np.float64)
        first = np.empty(shape, dtype=np.float64)
        second = np.empty(shape, dtype=np.float64)
        for packet in range(self.packet_rank):
            for dim in range(self.dimension):
                factors[packet, dim], first[packet, dim], second[packet, dim] = (
                    self._factor_data(packet, dim, nodes)
                )
        return factors, first, second

    def cp_source(self, nodes: np.ndarray, weights: np.ndarray) -> CPFunction:
        factors, _, second = self.sampled_factors(nodes)
        rank = self.cp_rank
        source_factors = np.empty((self.dimension, rank, len(nodes)), dtype=np.float64)
        coefficients = np.empty(rank, dtype=np.float64)
        column = 0
        for packet, amplitude in enumerate(self.amplitudes):
            for active in range(self.dimension):
                coefficients[column] = amplitude
                for dim in range(self.dimension):
                    source_factors[dim, column] = (
                        -second[packet, dim] if dim == active else factors[packet, dim]
                    )
                column += 1
        return CPFunction(
            coefficients=coefficients,
            factors=source_factors,
            nodes=nodes,
            weights=weights,
            length=self.length,
        )

    def dense_reference(
        self, nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        factors, first, second = self.sampled_factors(nodes)
        n = len(nodes)
        shape = (n,) * self.dimension
        potential = np.zeros(shape, dtype=np.float64)
        electric = np.zeros((self.dimension,) + shape, dtype=np.float64)
        source = np.zeros(shape, dtype=np.float64)
        for packet, amplitude in enumerate(self.amplitudes):
            product: np.ndarray | float = float(amplitude)
            for dim in range(self.dimension):
                reshape = [1] * self.dimension
                reshape[dim] = n
                product = product * factors[packet, dim].reshape(reshape)
            potential += product
            for active in range(self.dimension):
                e_term: np.ndarray | float = float(-amplitude)
                f_term: np.ndarray | float = float(-amplitude)
                for dim in range(self.dimension):
                    reshape = [1] * self.dimension
                    reshape[dim] = n
                    e_factor = first[packet, dim] if dim == active else factors[packet, dim]
                    f_factor = second[packet, dim] if dim == active else factors[packet, dim]
                    e_term = e_term * e_factor.reshape(reshape)
                    f_term = f_term * f_factor.reshape(reshape)
                electric[active] += e_term
                source += f_term
        # The analytic factors have unit continuous mean, so subtracting the
        # amplitude sum fixes the requested continuous zero gauge.  A discrete
        # mean correction below removes the tiny sampling mismatch as well.
        potential -= sum(self.amplitudes)
        potential -= float(np.mean(potential))
        source -= float(np.mean(source))
        return potential, electric, source


def make_complex_case(name: str, dimension: int, length: float) -> ComplexPeriodicCase:
    if dimension < 2:
        raise ValueError("complex comparison cases require dimension >= 2")
    definitions = {
        "von_mises_mixture": dict(
            display_name="多峰 von Mises 混合源",
            family="von_mises",
            amplitudes=(1.0, -0.62, 0.37),
            parameters=((2.0,), (3.5,), (5.0,)),
        ),
        "rational_layer_mixture": dict(
            display_name="尖锐周期有理层源",
            family="rational_layer",
            amplitudes=(1.0, -0.55),
            parameters=((1.12,), (1.30,)),
        ),
        "asymmetric_exponential_mixture": dict(
            display_name="非对称指数混合源",
            family="asymmetric_exponential",
            amplitudes=(0.80, -0.60, 0.32),
            parameters=((2.4, 0.70), (3.4, -0.55), (4.2, 0.40)),
        ),
    }
    if name not in definitions:
        raise KeyError(f"unknown complex case {name!r}")
    return ComplexPeriodicCase(name=name, dimension=dimension, length=length, **definitions[name])
