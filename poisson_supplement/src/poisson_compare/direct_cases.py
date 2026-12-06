from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import CPFunction


@dataclass(frozen=True)
class DirectProductSourceCase:
    """Neutral, non-bandlimited periodic charge source in CP form.

    Every charged species used below is a nonnegative normalized Gibbs/von
    Mises density. Their signed combination has exactly zero total charge.
    """

    name: str
    display_name: str
    dimension: int
    length: float
    kappa: float = 1.0
    fine_kappa: float = 1.5
    amplitude: float = 1.0e-2
    fine_fraction: float = 0.35

    @property
    def cp_rank(self) -> int:
        if self.name == "gibbs_cloud":
            return 2
        if self.name == "neutral_dipole":
            return self.dimension
        if self.name == "multiscale_neutral_dipole":
            return 2 * self.dimension
        raise ValueError(f"unknown direct-source structure: {self.name}")

    @property
    def modal_rank(self) -> int:
        return -1

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "direct_rhs": True,
            "infinite_fourier_spectrum": True,
            "exact_input_cp_rank": self.cp_rank,
            "kappa": self.kappa,
            "fine_kappa": self.fine_kappa,
            "amplitude": self.amplitude,
            "fine_fraction": self.fine_fraction,
            "neutral_charge": True,
            "positive_species_densities": True,
            "physical_model": self.display_name,
        }

    def _center(self, dim: int) -> float:
        return float((0.31 + 0.67 * dim) % (2.0 * np.pi))

    def _phase(self, nodes: np.ndarray, dim: int) -> np.ndarray:
        theta = 2.0 * np.pi * np.asarray(nodes, dtype=np.float64) / self.length
        return theta - self._center(dim)

    @staticmethod
    def _gibbs(phase: np.ndarray, kappa: float, harmonic: int) -> np.ndarray:
        return np.exp(kappa * np.cos(harmonic * phase)) / np.i0(kappa)

    @staticmethod
    def _dipole(phase: np.ndarray, kappa: float, harmonic: int) -> np.ndarray:
        return np.sinh(kappa * np.sin(harmonic * phase)) / np.i0(kappa)

    def positive_dipole_species(
        self, nodes: np.ndarray, dim: int, *, fine: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return two positive unit-mass species and the inactive equilibrium."""

        phase = self._phase(nodes, dim)
        kappa = self.fine_kappa if fine else self.kappa
        harmonic = 2 if fine else 1
        normalization = np.i0(kappa)
        plus = np.exp(kappa * np.sin(harmonic * phase)) / normalization
        minus = np.exp(-kappa * np.sin(harmonic * phase)) / normalization
        equilibrium = self._gibbs(phase, kappa, harmonic)
        return plus, minus, equilibrium

    def one_dimensional_factors(self, nodes: np.ndarray) -> np.ndarray:
        factors = np.empty((self.dimension, len(nodes)), dtype=np.float64)
        for dim in range(self.dimension):
            factors[dim] = self._gibbs(self._phase(nodes, dim), self.kappa, 1)
        return factors

    def cp_source(self, nodes: np.ndarray, weights: np.ndarray) -> CPFunction:
        if self.name == "gibbs_cloud":
            product_factors = self.one_dimensional_factors(nodes)
            factors = np.empty((self.dimension, 2, len(nodes)), dtype=np.float64)
            factors[:, 0, :] = product_factors
            factors[:, 1, :] = 1.0
            coefficients = self.amplitude * np.array([1.0, -1.0])
        else:
            rank = self.cp_rank
            factors = np.empty((self.dimension, rank, len(nodes)), dtype=np.float64)
            coefficients = np.empty(rank, dtype=np.float64)
            coarse_weight = (
                1.0
                if self.name == "neutral_dipole"
                else 1.0 - self.fine_fraction
            )
            for active in range(self.dimension):
                coefficients[active] = (
                    self.amplitude * coarse_weight / self.dimension
                )
                for dim in range(self.dimension):
                    phase = self._phase(nodes, dim)
                    factors[dim, active] = (
                        self._dipole(phase, self.kappa, 1)
                        if dim == active
                        else self._gibbs(phase, self.kappa, 1)
                    )

            if self.name == "multiscale_neutral_dipole":
                for active in range(self.dimension):
                    column = self.dimension + active
                    coefficients[column] = (
                        self.amplitude * self.fine_fraction / self.dimension
                    )
                    for dim in range(self.dimension):
                        phase = self._phase(nodes, dim)
                        factors[dim, column] = (
                            self._dipole(phase, self.fine_kappa, 2)
                            if dim == active
                            else self._gibbs(phase, self.fine_kappa, 2)
                        )

        return CPFunction(
            coefficients=coefficients,
            factors=factors,
            nodes=nodes,
            weights=weights,
            length=self.length,
        )

    def dense_source(self, n: int) -> np.ndarray:
        nodes = self.length * np.arange(n, dtype=np.float64) / n
        weights = np.full(n, self.length / n, dtype=np.float64)
        source_cp = self.cp_source(nodes, weights)
        shape = (n,) * self.dimension
        source = np.zeros(shape, dtype=np.float64)
        for rank_index, coefficient in enumerate(source_cp.coefficients):
            term: np.ndarray | float = float(coefficient)
            for dim in range(self.dimension):
                reshape = [1] * self.dimension
                reshape[dim] = n
                term = term * source_cp.factors[dim, rank_index].reshape(reshape)
            source += term
        return source


def make_direct_case(name: str, dimension: int, length: float) -> DirectProductSourceCase:
    definitions = {
        "gibbs_cloud": "周期 Gibbs 电荷云",
        "neutral_dipole": "单尺度中性偶极混合物",
        "multiscale_neutral_dipole": "双尺度中性偶极混合物",
    }
    if name not in definitions:
        raise KeyError(f"unknown direct source case {name!r}")
    return DirectProductSourceCase(
        name=name,
        display_name=definitions[name],
        dimension=dimension,
        length=length,
    )
