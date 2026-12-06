"""Random sketches and block sample assembly for the Gram comparison."""
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch

import solver
from systems import Problem


@dataclass
class BlockSample:
    basis: torch.Tensor
    sample: torch.Tensor
    core: torch.Tensor
    setup_seconds: float
    timings: dict[str, float]


def generate_nested_omega_parents(
    problem: Problem,
    max_ell: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw parents whose smaller-rank prefixes survive a larger max ell.

    The rank dimension is generated first.  In contrast with drawing an array
    shaped ``[..., max_ell]``, this makes the first ell columns bitwise stable
    if a later run increases only ``max_ell``.
    """

    def draw_stable_columns(
        row_count: int, column_count: int, draw_seed: int
    ) -> torch.Tensor:
        chunk_width = 32
        generator = torch.Generator(device=device).manual_seed(draw_seed)
        result = torch.empty(
            row_count, column_count, dtype=dtype, device=device
        )
        for start in range(0, column_count, chunk_width):
            stop = min(start + chunk_width, column_count)
            chunk = torch.randn(
                row_count,
                chunk_width,
                dtype=dtype,
                device=device,
                generator=generator,
            )
            result[:, start:stop] = chunk[:, : stop - start]
        return result

    local = draw_stable_columns(
        problem.order, max_ell, seed + 2017
    ).reshape(problem.block_count, problem.block_size, max_ell)
    total_rank = problem.block_count * max_ell
    global_omega = draw_stable_columns(
        problem.order, total_rank, seed + 1009
    )
    return local, global_omega


def build_block_sample(
    matrix: torch.Tensor,
    problem: Problem,
    ell: int,
    local_basis: torch.Tensor,
    *,
    local_setup_seconds: float,
) -> BlockSample:
    device = matrix.device
    basis, assembly_seconds = timed(
        device, lambda: block_diagonal(local_basis)
    )
    sizes = (problem.block_size,) * problem.block_count
    ranks = (ell,) * problem.block_count
    lifted, lift_seconds = timed(
        device,
        lambda: solver.build_dense_block_nystrom_sample(
            matrix, basis, sizes, ranks
        ),
    )
    sample, core, _ = lifted
    total = float(local_setup_seconds + assembly_seconds + lift_seconds)
    return BlockSample(
        basis=basis,
        sample=sample,
        core=symmetric(core),
        setup_seconds=total,
        timings={
            "local_setup": float(local_setup_seconds),
            "block_diagonal_assembly": float(assembly_seconds),
            "global_lift": float(lift_seconds),
        },
    )


def symmetric(value: torch.Tensor) -> torch.Tensor:
    return 0.5 * (value + value.T)


def block_diagonal(local_matrices: torch.Tensor) -> torch.Tensor:
    block_count, block_size, ell = local_matrices.shape
    result = torch.zeros(
        block_count * block_size,
        block_count * ell,
        dtype=local_matrices.dtype,
        device=local_matrices.device,
    )
    for block in range(block_count):
        rows = slice(block * block_size, (block + 1) * block_size)
        columns = slice(block * ell, (block + 1) * ell)
        result[rows, columns] = local_matrices[block]
    return result


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, function: Any) -> tuple[Any, float]:
    synchronize(device)
    start = perf_counter()
    value = function()
    synchronize(device)
    return value, float(perf_counter() - start)
