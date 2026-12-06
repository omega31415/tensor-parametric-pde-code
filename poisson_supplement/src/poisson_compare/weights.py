from __future__ import annotations

import re
from pathlib import Path

import numpy as np


_BLOCK_PATTERN = re.compile(
    r"if\s*\(\s*n\s*\.\s*eq\s*\.\s*(\d+)\s*\)\s*then(.*?)endif",
    re.IGNORECASE | re.DOTALL,
)
_VALUE_PATTERN = re.compile(
    r"([xw])\s*\(\s*(\d+)\s*\)\s*=\s*([\d.D+\-Ee]+)", re.IGNORECASE
)


def parse_yarvin_weights(path: str | Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Parse the original Netlib-style ``wts500`` Fortran data file."""

    text = Path(path).read_text(encoding="utf-8")
    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for match in _BLOCK_PATTERN.finditer(text):
        order = int(match.group(1))
        nodes: dict[int, float] = {}
        weights: dict[int, float] = {}
        for value_match in _VALUE_PATTERN.finditer(match.group(2)):
            name = value_match.group(1).lower()
            index = int(value_match.group(2))
            value = float(value_match.group(3).replace("D", "E").replace("d", "e"))
            (nodes if name == "x" else weights)[index] = value
        if nodes and weights:
            indices = sorted(nodes)
            if indices != sorted(weights):
                raise ValueError(f"node/weight indices differ for order {order}")
            result[order] = (
                np.asarray([nodes[index] for index in indices], dtype=np.float64),
                np.asarray([weights[index] for index in indices], dtype=np.float64),
            )
    if not result:
        raise ValueError(f"no Yarvin weights found in {path}")
    return result


def scaled_yarvin_weights(
    table: dict[int, tuple[np.ndarray, np.ndarray]], order: int, length: float
) -> tuple[np.ndarray, np.ndarray]:
    if order not in table:
        raise ValueError(f"order {order} unavailable; valid range is {min(table)}..{max(table)}")
    lambda_min = (2.0 * np.pi / length) ** 2
    nodes, weights = table[order]
    return nodes / lambda_min, weights / lambda_min


def reciprocal_approximation(
    eigenvalues: np.ndarray, nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    return np.exp(-np.outer(eigenvalues, nodes)) @ weights
