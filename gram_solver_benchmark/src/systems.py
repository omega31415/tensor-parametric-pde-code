"""The paper's Gram systems and their matrix inputs."""
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Problem:
    key: str
    matrix_path: Path
    rhs_path: Path
    block_count: int
    block_size: int

    @property
    def order(self) -> int:
        return self.block_count * self.block_size


PROBLEMS = (
    Problem("hyp7950", Path("hyp_2015_795_J.pth"), Path("hyp_2015_795_b.pth"), 10, 795),
    Problem("ns3030", Path("ns_3030_1950_J.pth"), Path("ns_3030_1950_b.pth"), 2, 1950),
)


def load_system(problem: Problem) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = torch.load(
        problem.matrix_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    rhs = torch.load(problem.rhs_path, map_location="cpu", weights_only=True).reshape(-1)
    if matrix.dtype != torch.float64:
        matrix = matrix.to(dtype=torch.float64)
    if rhs.dtype != torch.float64:
        rhs = rhs.to(dtype=torch.float64)
    if matrix.shape != (problem.order, problem.order):
        raise ValueError(f"{problem.key}: matrix has shape {tuple(matrix.shape)}")
    if rhs.shape != (problem.order,):
        raise ValueError(f"{problem.key}: rhs has shape {tuple(rhs.shape)}")
    if not bool(torch.isfinite(rhs).all()):
        raise ValueError(f"{problem.key}: rhs contains non-finite values")

    # Full comparison of the 7.2 GB case would double the memory traffic.  A
    # deterministic collection of diagonal and cross-block strips verifies the
    # storage contract without allocating another full matrix.
    indices = sorted(
        {
            0,
            max(0, problem.order // 3),
            max(0, 2 * problem.order // 3),
            max(0, problem.order - 64),
        }
    )
    for begin in indices:
        end = min(problem.order, begin + 64)
        strip = matrix[begin:end]
        if not bool(torch.isfinite(strip).all()):
            raise ValueError(f"{problem.key}: matrix contains non-finite sampled entries")
        if not torch.allclose(strip, matrix[:, begin:end].T, rtol=1.0e-11, atol=1.0e-12):
            raise ValueError(f"{problem.key}: sampled symmetry check failed")
    return matrix, rhs


def block_views(matrix: torch.Tensor, problem: Problem) -> list[torch.Tensor]:
    return [
        matrix[
            index * problem.block_size : (index + 1) * problem.block_size,
            index * problem.block_size : (index + 1) * problem.block_size,
        ]
        for index in range(problem.block_count)
    ]
