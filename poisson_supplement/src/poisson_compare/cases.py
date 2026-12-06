from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .models import CPFunction, ModalTerm, evaluate_modal_factors


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    display_name: str
    dimension: int
    length: float
    source_terms: tuple[ModalTerm, ...] | None
    cp_rank: int
    modal_rank: int
    metadata: dict[str, float | int | str]

    def cp_source(self, nodes: np.ndarray, weights: np.ndarray) -> CPFunction:
        d = self.dimension
        base = 2.0 * np.pi * nodes / self.length
        lambda_min = (2.0 * np.pi / self.length) ** 2
        if self.name == "vlasov_fundamental":
            factors = np.ones((d, d, len(nodes)), dtype=np.float64)
            for rank_index in range(d):
                factors[rank_index, rank_index] = np.cos(base)
            coefficients = np.full(d, 1e-2, dtype=np.float64)
        elif self.name == "thesis_coupled":
            factors = np.empty((d, d, len(nodes)), dtype=np.float64)
            for rank_index in range(d):
                for dim in range(d):
                    factors[dim, rank_index] = np.sin((2 if dim == rank_index else 1) * base)
            coefficients = np.full(d, (d + 3) * lambda_min, dtype=np.float64)
        elif self.name == "multiscale_rank1":
            one_factor = np.cos(base) + 0.25 * np.sin(2.0 * base)
            factors = np.broadcast_to(one_factor, (d, 1, len(nodes))).copy()
            coefficients = np.ones(1, dtype=np.float64)
        elif self.name.startswith("band_"):
            frequency = int(self.metadata["frequency"])
            factors = np.broadcast_to(
                np.cos(frequency * base), (d, 1, len(nodes))
            ).copy()
            eigenvalue = lambda_min * d * frequency * frequency
            coefficients = np.array([eigenvalue], dtype=np.float64)
        else:
            raise ValueError(f"unsupported case {self.name}")
        return CPFunction(coefficients, factors, nodes, weights, self.length)

    def dense_source(self, n: int) -> np.ndarray:
        nodes = np.arange(n, dtype=np.float64) * self.length / n
        base = 2.0 * np.pi * nodes / self.length
        d = self.dimension
        shape = (n,) * d
        source = np.zeros(shape, dtype=np.float64)
        if self.name == "multiscale_rank1":
            source[...] = 1.0
            factor = np.cos(base) + 0.25 * np.sin(2.0 * base)
            for dim in range(d):
                reshape = [1] * d
                reshape[dim] = n
                source *= factor.reshape(reshape)
            return source
        if self.source_terms is None:
            raise ValueError("dense construction requires explicit modal terms")
        for term in self.source_terms:
            value: np.ndarray | float = float(term.coefficient)
            for dim, (frequency, kind) in enumerate(zip(term.frequencies, term.kinds)):
                reshape = [1] * d
                reshape[dim] = n
                if kind == "one":
                    factor = np.ones(n)
                elif kind == "sin":
                    factor = np.sin(frequency * base)
                else:
                    factor = np.cos(frequency * base)
                value = value * factor.reshape(reshape)
            source += value
        return source

    def expanded_modal_terms(self, rank_limit: int = 100_000) -> tuple[ModalTerm, ...]:
        if self.source_terms is not None:
            return self.source_terms
        if self.name != "multiscale_rank1":
            raise ValueError("only the multiscale case has an implicit expansion")
        rank = 2**self.dimension
        if rank > rank_limit:
            raise MemoryError(f"modal rank {rank:,} exceeds configured cap {rank_limit:,}")
        terms: list[ModalTerm] = []
        for choices in itertools.product((1, 2), repeat=self.dimension):
            count_two = sum(choice == 2 for choice in choices)
            terms.append(
                ModalTerm(
                    coefficient=0.25**count_two,
                    frequencies=tuple(choices),
                    kinds=tuple("cos" if choice == 1 else "sin" for choice in choices),
                )
            )
        return tuple(terms)


def vlasov_case(dimension: int, length: float) -> BenchmarkCase:
    terms = []
    for active in range(dimension):
        frequencies = [0] * dimension
        kinds = ["one"] * dimension
        frequencies[active] = 1
        kinds[active] = "cos"
        terms.append(ModalTerm(1e-2, tuple(frequencies), tuple(kinds)))
    return BenchmarkCase(
        "vlasov_fundamental",
        "Vlasov 基频型",
        dimension,
        length,
        tuple(terms),
        cp_rank=dimension,
        modal_rank=dimension,
        metadata={},
    )


def thesis_case(dimension: int, length: float) -> BenchmarkCase:
    lambda_min = (2.0 * np.pi / length) ** 2
    coefficient = (dimension + 3) * lambda_min
    terms = []
    for active in range(dimension):
        frequencies = [1] * dimension
        frequencies[active] = 2
        terms.append(
            ModalTerm(coefficient, tuple(frequencies), ("sin",) * dimension)
        )
    return BenchmarkCase(
        "thesis_coupled",
        "论文耦合型",
        dimension,
        length,
        tuple(terms),
        cp_rank=dimension,
        modal_rank=dimension,
        metadata={},
    )


def multiscale_case(dimension: int, length: float) -> BenchmarkCase:
    return BenchmarkCase(
        "multiscale_rank1",
        "多尺度低秩型",
        dimension,
        length,
        None,
        cp_rank=1,
        modal_rank=2**dimension,
        metadata={"amplitude_2": 0.25},
    )


def band_case(dimension: int, length: float, inside: bool) -> BenchmarkCase:
    k_eff = int(math.floor(math.sqrt(501.0 / dimension)))
    frequency = k_eff if inside else k_eff + 1
    lambda_min = (2.0 * np.pi / length) ** 2
    eigenvalue = lambda_min * dimension * frequency * frequency
    term = ModalTerm(
        eigenvalue,
        (frequency,) * dimension,
        ("cos",) * dimension,
    )
    return BenchmarkCase(
        "band_inside" if inside else "band_outside",
        "频带内边缘" if inside else "频带外失效",
        dimension,
        length,
        (term,),
        cp_rank=1,
        modal_rank=1,
        metadata={"frequency": frequency, "k_eff": k_eff},
    )


def make_case(name: str, dimension: int, length: float) -> BenchmarkCase:
    factories = {
        "vlasov_fundamental": vlasov_case,
        "thesis_coupled": thesis_case,
        "multiscale_rank1": multiscale_case,
    }
    if name in factories:
        return factories[name](dimension, length)
    if name == "band_inside":
        return band_case(dimension, length, True)
    if name == "band_outside":
        return band_case(dimension, length, False)
    raise ValueError(f"unknown benchmark case {name}")
