#!/usr/bin/env python3
"""Run the q3 RK4 Burgers short-time grid with a selectable Gram solver."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.nn.utils import parameters_to_vector

from make_initial_checkpoint import (
    MODEL_SPEC,
    Q3_DIR,
    atomic_torch_save,
    build_model,
    extract_model_state_dict,
    file_sha256,
    resolve_device,
    seed_everything,
    state_dict_sha256,
    write_json,
)
from provenance import (
    canonical_sha256,
    runtime_provenance,
    validate_completed_source_run,
    validate_completed_source_run_semantic,
)
from gram_solvers import (
    BR_RELEASE_SOLVER_SHA256,
    BurgersGramOperator,
    GramSystemSolver,
    LinearSolveFailure,
    LinearSolverConfig,
)

if str(Q3_DIR) not in sys.path:
    sys.path.insert(0, str(Q3_DIR))

from compute_J import getb_Burgers  # noqa: E402
from integration import Int2TNN, Int3TNN, Int4TNN  # noqa: E402
from quadrature import composite_quadrature_1d  # noqa: E402


METHOD_IDS = (
    "adam_lbfgs",
    "engd_naive",
    "engd_l2_only",
    "engd_defect_only",
    "engd_l2_defect",
)
DIAGNOSTIC_INDEX_SCAN_LIMIT = 65_536


class NumericalFailure(RuntimeError):
    """A finite-input evolution solve that cannot produce a finite RK state."""

    def __init__(
        self,
        component: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        raw_nonfinite_strings: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.component = str(component)
        self.details = dict(details or {})
        self.raw_nonfinite_strings = [str(value) for value in raw_nonfinite_strings]
        self.step: int | None = None
        self.rk_stage: int | None = None
        self.last_finite_metrics: dict[str, Any] | None = None

    def add_context(
        self,
        *,
        step: int,
        rk_stage: int | None,
        last_finite_metrics: Mapping[str, Any] | None,
    ) -> "NumericalFailure":
        self.step = int(step)
        self.rk_stage = None if rk_stage is None else int(rk_stage)
        self.last_finite_metrics = (
            None if last_finite_metrics is None else dict(last_finite_metrics)
        )
        return self

HISTORY_FIELDS = [
    "stage",
    "step",
    "wall_seconds",
    "log_objective",
    "fit_sq_l2",
    "fit_l2",
    "fit_rel_l2",
    "para_norm",
    "pure_defect",
    "reg_objective",
    "l2_penalty",
    "qq",
    "rcond",
    "time",
    "dt",
    "mean_update_norm",
    "max_update_norm",
    "mean_unregularized_residual",
    "mean_regularized_residual",
    "max_relative_regularized_residual",
    "all_stage_residuals_within_tol",
    "linear_solver",
    "mean_solver_iterations",
    "max_solver_iterations",
    "max_solver_true_relative_residual",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def linear_solver_seed(base_seed: int, step: int, rk_stage: int) -> int:
    """Return a deterministic stage-local seed that is stable across resume."""

    modulus = 2**63 - 1
    return int((int(base_seed) + 1_000_003 * int(step) + 97 * int(rk_stage)) % modulus)


def effective_evolution_seed(args: argparse.Namespace) -> int:
    """Separate source-checkpoint identity from evolution sampling randomness."""

    value = getattr(args, "evolution_seed", None)
    return int(args.seed if value is None else value)


def linear_solver_config(
    args: argparse.Namespace,
    *,
    seed: int,
) -> LinearSolverConfig:
    """Translate the grid CLI into the shared Gram-solver contract."""

    return LinearSolverConfig(
        backend=args.linear_solver,
        br_local_rank=int(args.br_local_rank),
        br_preconditioner=args.br_preconditioner,
        br_initial_shift=args.br_initial_shift,
        br_preconditioner_scale=args.br_preconditioner_scale,
        rtol=float(args.linear_rtol),
        atol=float(args.linear_atol),
        max_iter=int(args.linear_max_iter),
        residual_refresh=int(args.linear_residual_refresh),
        residual_gap_restart=float(args.linear_gap_restart),
        inverse_iterations=int(args.br_inverse_iterations),
        accept_inexact=bool(args.linear_accept_inexact),
        seed=int(seed),
    )


def linear_solver_contract(args: argparse.Namespace) -> dict[str, Any]:
    """Return immutable solver settings and pinned implementation provenance."""

    base_seed = (
        effective_evolution_seed(args) if args.br_seed is None else int(args.br_seed)
    )
    payload = linear_solver_config(args, seed=base_seed).manifest()
    if bool(getattr(args, "skip_hash_validation", False)):
        payload = {
            key: value for key, value in payload.items() if not key.endswith("_sha256")
        }
    payload.update(
        {
            "base_seed": int(base_seed),
            "stage_seed_policy": "base_seed + 1000003*step + 97*rk_stage mod (2^63-1)",
            "gram_solvers_source": "src/gram_solvers.py",
            "diagnostics": "stage_metrics.jsonl:solver_diagnostics",
            "hash_validation": not bool(
                getattr(args, "skip_hash_validation", False)
            ),
        }
    )
    if not bool(getattr(args, "skip_hash_validation", False)):
        payload.update(
            {
                "br_release_solver_sha256": BR_RELEASE_SOLVER_SHA256,
                "gram_solvers_sha256": file_sha256(
                    Path(__file__).resolve().with_name("gram_solvers.py")
                ),
            }
        )
    return payload


def grid_contract(
    args: argparse.Namespace, initial_sha256: str | None
) -> dict[str, Any]:
    """Return the immutable values that must match for an exact resume."""
    skip_hash_validation = bool(getattr(args, "skip_hash_validation", False))
    payload = {
        "method": args.method,
        "seed": args.seed,
        "source_seed": args.seed,
        "evolution_seed": effective_evolution_seed(args),
        "initial_checkpoint": str(args.initial_checkpoint.resolve()),
        "model_spec": dict(MODEL_SPEC),
        "solver": "BR-PCG" if args.linear_solver == "br_pcg" else "Direct",
        "linear_solver": linear_solver_contract(args),
        "scheme": "RK4",
        "lambda_evo": args.lambda_evo,
        "dt": args.dt,
        "t_final": args.t_final,
        "num_update": args.num_update,
        "tol": args.tol,
        "quadrature_order": args.quadrature_order,
        "quadrature_partitions": args.quadrature_partitions,
        "snapshot_every": args.snapshot_every,
        "hash_validation": not skip_hash_validation,
    }
    if skip_hash_validation:
        payload["entrypoint"] = str(Path(__file__).resolve())
    else:
        if initial_sha256 is None:
            raise ValueError("initial checkpoint digest is required when hashing is enabled")
        payload["initial_checkpoint_sha256"] = initial_sha256
        # A resume created by a different evolution implementation is not exact,
        # even when every numerical CLI option is unchanged.
        payload["entrypoint_sha256"] = file_sha256(Path(__file__).resolve())
    return payload


def prepare_contract_identity(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], str | None, str | None]:
    """Build exact-resume identity, bypassing every digest in no-hash mode."""

    if not args.initial_checkpoint.is_file():
        raise FileNotFoundError(args.initial_checkpoint)
    initial_sha = (
        None if args.skip_hash_validation else file_sha256(args.initial_checkpoint)
    )
    contract = grid_contract(args, initial_sha)
    semantic_contract = json.loads(
        json.dumps(contract, sort_keys=True, allow_nan=False)
    )
    contract_sha = (
        None if args.skip_hash_validation else canonical_sha256(contract)
    )
    return contract, semantic_contract, initial_sha, contract_sha


def final_hash_metadata(
    final_path: Path,
    final_state: Mapping[str, torch.Tensor],
    stage_metrics_path: Path,
    *,
    skip_hash_validation: bool,
) -> dict[str, str]:
    if skip_hash_validation:
        return {}
    return {
        "final_checkpoint_sha256": file_sha256(final_path),
        "final_model_state_sha256": state_dict_sha256(final_state),
        "stage_metrics_sha256": file_sha256(stage_metrics_path),
    }


def capture_rng_state(rng: random.Random) -> dict[str, Any]:
    state: dict[str, Any] = {
        "local_python": rng.getstate(),
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(payload: Mapping[str, Any], rng: random.Random) -> None:
    rng.setstate(payload["local_python"])
    random.setstate(payload["python"])
    torch.set_rng_state(payload["torch"])
    if "torch_cuda" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["torch_cuda"])


def save_resume_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    step_completed: int,
    wall_seconds: float,
    contract_sha256: str | None,
    contract: Mapping[str, Any] | None,
    run_id: str,
    rng: random.Random,
) -> None:
    payload = {
        "format_version": 1,
        "kind": "burgers_grid_resume",
        "run_id": run_id,
        "step_completed": int(step_completed),
        "wall_seconds": float(wall_seconds),
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "rng_state": capture_rng_state(rng),
        "saved_at": utc_now(),
    }
    if contract_sha256 is not None:
        payload["contract_sha256"] = contract_sha256
    elif contract is not None:
        payload["contract"] = dict(contract)
    else:
        raise ValueError("resume checkpoint requires a digest or semantic contract")
    atomic_torch_save(payload, path)


def truncate_grid_artifacts(
    history_path: Path, stage_metrics_path: Path, step_completed: int
) -> None:
    """Remove rows written after the latest durable time-step checkpoint."""
    if history_path.is_file():
        with history_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != HISTORY_FIELDS:
                raise ValueError("history.csv schema does not match this grid driver")
            rows = [row for row in reader if int(row["step"]) <= step_completed]
        temporary = history_path.with_name(history_path.name + f".tmp-{os.getpid()}")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, history_path)
    if stage_metrics_path.is_file():
        kept: list[str] = []
        for raw in stage_metrics_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            if int(row["step"]) <= step_completed:
                kept.append(json.dumps(row, sort_keys=True))
        temporary = stage_metrics_path.with_name(
            stage_metrics_path.name + f".tmp-{os.getpid()}"
        )
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            if kept:
                stream.write("\n".join(kept) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, stage_metrics_path)


def validate_source_manifest(
    path: Path | None,
    method: str,
    seed: int,
    checkpoint_path: Path,
    checkpoint_sha256: str | None,
    *,
    skip_hash_validation: bool,
) -> dict[str, Any] | None:
    if path is None:
        return None
    if skip_hash_validation:
        _source, evidence = validate_completed_source_run_semantic(
            path,
            method=method,
            seed=seed,
            checkpoint_path=checkpoint_path,
        )
        return evidence
    if checkpoint_sha256 is None:
        raise ValueError("checkpoint digest is required when hashing is enabled")
    _source, evidence = validate_completed_source_run(
        path,
        method=method,
        seed=seed,
        checkpoint_sha256=checkpoint_sha256,
    )
    return evidence


def local_parameter_count(size: Sequence[int]) -> int:
    return sum(size[index - 1] * size[index] + size[index] for index in range(1, len(size)))


def validate_model_parameter_layout(
    model: torch.nn.Module,
    *,
    size: Sequence[int],
    dim: int,
    rank: int,
) -> dict[str, int]:
    """Lock q3's local-gradient ids to the model's flattened parameter order."""

    expected: list[tuple[str, tuple[int, ...]]] = []
    for layer_index in range(1, len(size)):
        in_features = abs(int(size[layer_index - 1]))
        out_features = abs(int(size[layer_index]))
        expected.append(
            (
                f"layers.{layer_index - 1}.weight",
                (int(dim), out_features, in_features),
            )
        )
        if int(size[layer_index]) > 0:
            expected.append(
                (
                    f"layers.{layer_index - 1}.bias",
                    (int(dim), out_features, 1),
                )
            )
    expected.append(("scaling_layer.alpha", (int(rank),)))
    actual = [(name, tuple(parameter.shape)) for name, parameter in model.named_parameters()]
    if actual != expected:
        raise ValueError(
            "q3 model parameter layout differs from the contracted "
            f"weight/bias/scaling order: expected={expected!r}, actual={actual!r}"
        )

    local_count = local_parameter_count(size)
    network_count = int(dim) * local_count
    total_count = sum(parameter.numel() for parameter in model.parameters())
    if total_count != network_count + int(rank):
        raise ValueError(
            "q3 model parameter count does not equal dim*local_count+rank: "
            f"{total_count} != {network_count}+{rank}"
        )
    return {
        "local_count": local_count,
        "network_count": network_count,
        "total_count": total_count,
        "scaling_count": int(rank),
    }


def local_to_flat_parameter_index(local_index: int, dimension: int, size: Sequence[int], dim: int) -> int:
    """Map q3's per-subnetwork parameter id to parameters_to_vector order."""
    offset = 0
    remaining = local_index
    for index in range(1, len(size)):
        weight_count = size[index - 1] * size[index]
        if remaining < weight_count:
            return offset + dimension * weight_count + remaining
        offset += dim * weight_count
        remaining -= weight_count
        bias_count = size[index]
        if remaining < bias_count:
            return offset + dimension * bias_count + remaining
        offset += dim * bias_count
        remaining -= bias_count
    raise IndexError(f"local parameter index {local_index} is out of range")


def sample_parameter_indices(
    size: Sequence[int], dim: int, num_update: int, rng: random.Random
) -> tuple[list[int], list[int]]:
    available = local_parameter_count(size)
    if not 1 <= num_update <= available:
        raise ValueError(f"num_update must be in [1, {available}], got {num_update}")
    local_indices = rng.sample(range(available), num_update)
    rng.shuffle(local_indices)
    flat_indices = [
        local_to_flat_parameter_index(local_index, dimension, size, dim)
        for dimension in range(dim)
        for local_index in local_indices
    ]
    if len(flat_indices) != dim * num_update or len(set(flat_indices)) != len(flat_indices):
        raise RuntimeError("q3 parameter sampling produced duplicate or missing flat indices")
    return local_indices, flat_indices


def parameter_index_tensors(
    local_indices: Sequence[int],
    flat_indices: Sequence[int],
    *,
    device: torch.device,
    dim: int,
    local_count: int,
    network_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create validated device-long gather/scatter indices for one q3 step."""

    if len(local_indices) == 0:
        raise ValueError("at least one local parameter index is required")
    if len(flat_indices) != int(dim) * len(local_indices):
        raise ValueError("flat parameter index count must be dim times the local count")
    local = torch.as_tensor(local_indices, dtype=torch.long, device=device)
    flat = torch.as_tensor(flat_indices, dtype=torch.long, device=device)
    if local.ndim != 1 or flat.ndim != 1:
        raise ValueError("parameter indices must be one-dimensional")
    if int(local.min().item()) < 0 or int(local.max().item()) >= int(local_count):
        raise IndexError("local q3 parameter index is outside the model-gradient axis")
    if int(flat.min().item()) < 0 or int(flat.max().item()) >= int(network_count):
        raise IndexError("flat q3 parameter index is outside the non-scaling parameter vector")
    if int(torch.unique(local).numel()) != int(local.numel()):
        raise ValueError("local q3 parameter indices contain duplicates")
    if int(torch.unique(flat).numel()) != int(flat.numel()):
        raise ValueError("flat q3 parameter indices contain duplicates")
    return local, flat


def copy_vector_to_parameters(vector: torch.Tensor, parameters: Sequence[torch.nn.Parameter]) -> None:
    """Copy a flat vector without rebinding ``Parameter.data`` storage."""

    parameter_list = list(parameters)
    expected = sum(parameter.numel() for parameter in parameter_list)
    if vector.ndim != 1 or vector.numel() != expected:
        raise ValueError(
            f"parameter vector must be one-dimensional with {expected} entries, "
            f"got shape={tuple(vector.shape)}"
        )
    offset = 0
    with torch.no_grad():
        for parameter in parameter_list:
            if parameter.device != vector.device or parameter.dtype != vector.dtype:
                raise ValueError("parameter vector device/dtype differs from the model")
            count = parameter.numel()
            parameter.copy_(vector.narrow(0, offset, count).view_as(parameter))
            offset += count


def _nonfinite_string(value: Any) -> str:
    number = float(value)
    if math.isnan(number):
        return "nan"
    if number == math.inf:
        return "inf"
    if number == -math.inf:
        return "-inf"
    return format(number, ".17g")


def tensor_nonfinite_diagnostic(
    tensor: torch.Tensor, finite_mask: torch.Tensor | None = None
) -> tuple[dict[str, Any], list[str]]:
    detached = tensor.detach()
    mask = torch.isfinite(detached) if finite_mask is None else finite_mask
    flat_mask = mask.reshape(-1)
    bad_count = int(detached.numel() - int(flat_mask.sum().item()))
    scan_count = min(int(detached.numel()), DIAGNOSTIC_INDEX_SCAN_LIMIT)
    # Never call nonzero on an enormous all-NaN metric: that diagnostic can
    # otherwise allocate an index for every one of the ~2.2e8 entries.
    prefix_bad = ~flat_mask.narrow(0, 0, scan_count)
    bad_positions = torch.nonzero(prefix_bad, as_tuple=False).reshape(-1)[:8]
    flat = detached.reshape(-1)
    bad_values = (
        flat.index_select(0, bad_positions).cpu().tolist() if bad_positions.numel() else []
    )
    raw = [_nonfinite_string(value) for value in bad_values]
    return (
        {
            "shape": list(detached.shape),
            "dtype": str(detached.dtype),
            "device": str(detached.device),
            "numel": int(detached.numel()),
            "nonfinite_count": bad_count,
            "nonfinite_index_scan_entries": scan_count,
            "nonfinite_index_scan_truncated": scan_count < int(detached.numel()),
            "first_nonfinite_flat_indices": [
                int(value) for value in bad_positions.cpu().tolist()
            ],
        },
        raw,
    )


def require_finite_tensor(tensor: torch.Tensor, component: str) -> None:
    finite_mask = torch.isfinite(tensor)
    if bool(finite_mask.all().item()):
        return
    details, raw = tensor_nonfinite_diagnostic(tensor, finite_mask)
    raise NumericalFailure(
        component,
        f"{component} contains {details['nonfinite_count']} non-finite values",
        details=details,
        raw_nonfinite_strings=raw,
    )


def require_finite_metric(value: Any, component: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise NumericalFailure(
            component,
            f"{component} is non-finite: {_nonfinite_string(number)}",
            details={"value": _nonfinite_string(number)},
            raw_nonfinite_strings=[_nonfinite_string(number)],
        )
    return number


def build_product_caches(
    int_products: torch.Tensor, dim: int, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    phi_else_i = torch.zeros((dim, rank, rank), dtype=int_products.dtype, device=int_products.device)
    phi_else_ij = torch.zeros((dim, dim, rank, rank), dtype=int_products.dtype, device=int_products.device)
    for i in range(dim):
        mask_i = torch.ones(dim, dtype=torch.bool, device=int_products.device)
        mask_i[i] = False
        phi_else_i[i] = torch.prod(int_products[mask_i], dim=0)
        for j in range(i):
            mask_ij = mask_i.clone()
            mask_ij[j] = False
            phi_else_ij[i, j] = torch.prod(int_products[mask_ij], dim=0)
            phi_else_ij[j, i] = phi_else_ij[i, j]
    return phi_else_i, phi_else_ij


def burgers_pure_defect(
    *,
    weights: torch.Tensor,
    alpha: torch.Tensor,
    phi: torch.Tensor,
    grad_model: torch.Tensor,
    grad2_model: torch.Tensor,
    selected_model_grad: torch.Tensor,
    selected_velocity: torch.Tensor,
) -> torch.Tensor:
    """Evaluate q3's exact squared PDE defect expression for a tangent velocity."""
    dim, rank, _ = phi.shape
    velocity_by_dim = selected_velocity.reshape(dim, -1)
    phi_prod_cache = torch.einsum("dpkm,dm->dpk", selected_model_grad, velocity_by_dim)
    phi_b = phi.repeat(1, dim, 1)
    alpha_b = alpha.repeat(dim)
    for dimension in range(dim):
        start = dimension * rank
        phi_b[dimension, start : start + rank, :] = phi_prod_cache[dimension]

    phi_x12 = phi.clone()
    phi_x22 = phi.clone()
    phi_x11 = phi.clone()
    phi_x21 = phi.clone()
    phi_x12[0] = grad2_model[0]
    phi_x22[1] = grad2_model[1]
    phi_x11[0] = grad_model[0]
    phi_x21[1] = grad_model[1]

    part0 = (
        Int2TNN(weights, alpha_b, phi_b, alpha_b, phi_b)
        + 1e-4
        * (
            Int2TNN(weights, alpha, phi_x12, alpha, phi_x12)
            + Int2TNN(weights, alpha, phi_x22, alpha, phi_x22)
        )
        + Int4TNN(weights, alpha, phi, alpha, phi, alpha, phi_x11, alpha, phi_x11)
        + Int4TNN(weights, alpha, phi, alpha, phi, alpha, phi_x21, alpha, phi_x21)
    )
    part1 = -1e-2 * (
        Int2TNN(weights, alpha_b, phi_b, alpha, phi_x12)
        + Int2TNN(weights, alpha_b, phi_b, alpha, phi_x22)
    ) + Int3TNN(weights, alpha_b, phi_b, alpha, phi_x11, alpha, phi) + Int3TNN(
        weights, alpha_b, phi_b, alpha, phi_x21, alpha, phi
    )
    part2 = -1e-2 * (
        Int3TNN(weights, alpha, phi_x12, alpha, phi_x11, alpha, phi)
        + Int3TNN(weights, alpha, phi_x12, alpha, phi_x21, alpha, phi)
        + Int3TNN(weights, alpha, phi_x22, alpha, phi_x11, alpha, phi)
        + Int3TNN(weights, alpha, phi_x22, alpha, phi_x21, alpha, phi)
    )
    part3 = 1e-4 * Int2TNN(weights, alpha, phi_x12, alpha, phi_x22) + Int4TNN(
        weights, alpha, phi, alpha, phi, alpha, phi_x11, alpha, phi_x21
    )
    return part0 + 2.0 * (part1 + part2 + part3)


def linear_solver_velocity(
    *,
    model: torch.nn.Module,
    weights: torch.Tensor,
    points: torch.Tensor,
    local_indices: torch.Tensor,
    flat_indices: torch.Tensor,
    lambda_evo: float,
    tol: float,
    solver_config: LinearSolverConfig,
    solver_role: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve one q3 normal equation through the shared Direct/BR-PCG wrapper."""
    with torch.no_grad():
        dim = int(MODEL_SPEC["dim"])
        rank = int(MODEL_SPEC["rank"])
        parameter_vector = parameters_to_vector(model.parameters())
        layout = validate_model_parameter_layout(
            model,
            size=MODEL_SPEC["size"],
            dim=dim,
            rank=rank,
        )
        if local_indices.device != parameter_vector.device or flat_indices.device != parameter_vector.device:
            raise ValueError("q3 parameter indices must be on the model device")
        if local_indices.dtype != torch.long or flat_indices.dtype != torch.long:
            raise ValueError("q3 parameter indices must have torch.long dtype")
        if local_indices.ndim != 1 or flat_indices.ndim != 1:
            raise ValueError("q3 parameter indices must be one-dimensional")
        num_update = int(local_indices.numel())
        if flat_indices.numel() != dim * num_update:
            raise ValueError("flat q3 parameter index count differs from dim*num_update")
        if int(local_indices.min().item()) < 0 or int(local_indices.max().item()) >= layout["local_count"]:
            raise IndexError("local q3 parameter index is outside phi_grad")
        if int(flat_indices.min().item()) < 0 or int(flat_indices.max().item()) >= layout["network_count"]:
            raise IndexError("flat q3 parameter index is outside non-scaling parameters")
        alpha = model.scaling_par()
        phi, grad_model, grad2_model, phi_grad = model.forward_with_grad(weights, points)
        if phi_grad.shape[-1] != layout["local_count"]:
            raise ValueError(
                "q3 model-gradient width differs from the contracted per-subnetwork parameter count"
            )
        for component, tensor in (
            ("scaling", alpha),
            ("phi", phi),
            ("spatial_gradient", grad_model),
            ("spatial_hessian", grad2_model),
            ("parameter_gradient", phi_grad),
        ):
            require_finite_tensor(tensor, component)
        selected_grad = torch.index_select(phi_grad, -1, local_indices)
        require_finite_tensor(selected_grad, "selected_parameter_gradient")
        int_outer, int_products = Int2TNN(weights, alpha, phi, alpha, phi, if_sum=False)
        phi_else_i, phi_else_ij = build_product_caches(int_products, dim, rank)
        right_hand_side = getb_Burgers(
            weights,
            int_outer,
            alpha,
            phi,
            selected_grad,
            grad_model,
            grad2_model,
            phi_else_i,
            phi_else_ij,
        ).reshape(dim * num_update)
        require_finite_tensor(right_hand_side, "right_hand_side")
        gram_operator = BurgersGramOperator(
            weights=weights,
            int_outer=int_outer,
            phi=phi,
            phi_grad=selected_grad,
            phi_else_i=phi_else_i,
            phi_else_ij=phi_else_ij,
        )
        gram_solver = GramSystemSolver(gram_operator, solver_config)
        try:
            selected_velocity, solver_diagnostics = gram_solver.solve(
                right_hand_side,
                lambda_evo,
                role=solver_role,
            )
        except LinearSolveFailure as error:
            details = dict(error.diagnostics)
            setup = gram_solver.setup_diagnostics()
            if setup:
                details["setup"] = setup
            raise NumericalFailure(
                "linear_solver",
                str(error),
                details=details,
            ) from error
        except (FloatingPointError, RuntimeError) as error:
            details = {
                "backend": solver_config.backend,
                "role": solver_role,
                "lambda_reg": float(lambda_evo),
                "error_type": type(error).__name__,
                "error": str(error),
                "setup": gram_solver.setup_diagnostics(),
            }
            raise NumericalFailure(
                "linear_solver",
                f"{solver_config.backend} raised {type(error).__name__}: {error}",
                details=details,
            ) from error
        require_finite_tensor(selected_velocity, "selected_velocity")
        metric_velocity = gram_operator.matvec(selected_velocity)
        regularized_velocity = metric_velocity + float(lambda_evo) * selected_velocity
        unregularized_residual = torch.linalg.vector_norm(
            metric_velocity - right_hand_side
        )
        regularized_residual = torch.linalg.vector_norm(
            regularized_velocity - right_hand_side
        )
        rhs_norm = torch.linalg.vector_norm(right_hand_side)
        relative_regularized = regularized_residual / torch.clamp(
            rhs_norm, min=torch.finfo(rhs_norm.dtype).tiny
        )
        defect = burgers_pure_defect(
            weights=weights,
            alpha=alpha,
            phi=phi,
            grad_model=grad_model,
            grad2_model=grad2_model,
            selected_model_grad=selected_grad,
            selected_velocity=selected_velocity,
        )
        require_finite_tensor(defect.reshape(1), "pure_defect")
        full_velocity = torch.zeros_like(parameter_vector)
        full_velocity.index_copy_(0, flat_indices, selected_velocity)
        require_finite_tensor(full_velocity, "full_velocity")
        solver_true_relative = require_finite_metric(
            solver_diagnostics["final_true_relative_residual"],
            "solver_final_true_relative_residual",
        )
        metrics: dict[str, Any] = {
            "update_norm": require_finite_metric(
                torch.linalg.vector_norm(selected_velocity).item(), "update_norm"
            ),
            "rhs_norm": require_finite_metric(rhs_norm.item(), "rhs_norm"),
            "unregularized_residual": require_finite_metric(
                unregularized_residual.item(), "unregularized_residual"
            ),
            "regularized_residual": require_finite_metric(
                regularized_residual.item(), "regularized_residual"
            ),
            "relative_regularized_residual": require_finite_metric(
                relative_regularized.item(), "relative_regularized_residual"
            ),
            "pure_defect": require_finite_metric(defect.item(), "pure_defect"),
            "residual_within_tol": bool(relative_regularized.item() <= tol),
            "linear_solver": solver_config.backend,
            "solver_seed": int(solver_config.seed),
            "solver_converged": bool(solver_diagnostics["converged"]),
            "solver_iterations": int(solver_diagnostics["iterations"]),
            "solver_final_true_relative_residual": solver_true_relative,
            "solver_breakdown": solver_diagnostics.get("breakdown"),
            "solver_diagnostics": dict(solver_diagnostics),
            "solver_setup_diagnostics": gram_solver.setup_diagnostics(),
        }
    return full_velocity, metrics


def rk4_step_transaction(
    *,
    model: torch.nn.Module,
    base: torch.Tensor,
    dt: float,
    step: int,
    lambda_evo: float,
    num_update: int,
    velocity_function: Callable[[int], tuple[torch.Tensor, Mapping[str, Any]]],
    previous_last_finite_metrics: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Compute one RK4 step and publish no model state unless all stages are finite."""

    parameters = list(model.parameters())
    require_finite_tensor(base, "rk_base_state")
    stage_rows: list[dict[str, Any]] = []
    velocities: list[torch.Tensor] = []
    stage_factors = (0.0, 0.5, 0.5, 1.0)
    current_stage: int | None = None
    try:
        for stage_index, factor in enumerate(stage_factors, start=1):
            current_stage = stage_index
            candidate = base if stage_index == 1 else base + factor * dt * velocities[-1]
            require_finite_tensor(candidate, "rk_candidate")
            copy_vector_to_parameters(candidate, parameters)
            velocity, raw_metrics = velocity_function(stage_index)
            if velocity.shape != base.shape:
                raise ValueError(
                    f"RK velocity shape {tuple(velocity.shape)} differs from base {tuple(base.shape)}"
                )
            require_finite_tensor(velocity, "rk_velocity")
            metrics = dict(raw_metrics)
            for key in (
                "update_norm",
                "rhs_norm",
                "unregularized_residual",
                "regularized_residual",
                "relative_regularized_residual",
                "pure_defect",
            ):
                if key not in metrics:
                    raise ValueError(f"linear-solver stage metrics are missing {key}")
                metrics[key] = require_finite_metric(metrics[key], key)
            for key in (
                "linear_solver",
                "solver_seed",
                "solver_converged",
                "solver_iterations",
                "solver_final_true_relative_residual",
                "solver_diagnostics",
                "solver_setup_diagnostics",
            ):
                if key not in metrics:
                    raise ValueError(f"linear-solver stage metrics are missing {key}")
            if metrics["linear_solver"] not in {"br_pcg", "direct"}:
                raise ValueError("stage metrics contain an unknown linear solver")
            if not bool(metrics["solver_converged"]):
                raise NumericalFailure(
                    "linear_solver",
                    "linear solver returned without convergence",
                    details=dict(metrics["solver_diagnostics"]),
                )
            metrics["solver_iterations"] = int(metrics["solver_iterations"])
            metrics["solver_final_true_relative_residual"] = require_finite_metric(
                metrics["solver_final_true_relative_residual"],
                "solver_final_true_relative_residual",
            )
            metrics["residual_within_tol"] = bool(metrics.get("residual_within_tol", False))
            velocities.append(velocity)
            stage_rows.append(
                {
                    "step": int(step),
                    "rk_stage": stage_index,
                    "stage_time": (
                        step - 1
                        + (0.0 if stage_index == 1 else 0.5 if stage_index in {2, 3} else 1.0)
                    )
                    * dt,
                    "lambda_evo": lambda_evo,
                    "num_update": int(num_update),
                    **metrics,
                }
            )

        final_vector = base + dt * (
            velocities[0] + 2.0 * velocities[1] + 2.0 * velocities[2] + velocities[3]
        ) / 6.0
        require_finite_tensor(final_vector, "rk_final_state")
        copy_vector_to_parameters(final_vector, parameters)
        return final_vector, stage_rows
    except NumericalFailure as error:
        copy_vector_to_parameters(base, parameters)
        last_finite = stage_rows[-1] if stage_rows else previous_last_finite_metrics
        if error.step is None:
            error.add_context(
                step=step,
                rk_stage=current_stage,
                last_finite_metrics=last_finite,
            )
        raise
    except BaseException:
        copy_vector_to_parameters(base, parameters)
        raise


def append_stage_metric(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_numerical_failure_artifacts(
    *,
    output_dir: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    history_path: Path,
    stage_metrics_path: Path,
    resume_path: Path,
    error: NumericalFailure,
    traceback_text: str,
    run_id: str,
    method: str,
    seed: int,
    lambda_evo: float,
    skip_hash_validation: bool,
) -> dict[str, Any]:
    """Atomically classify a terminal numerical failure; sentinel is written last."""

    if error.step is None:
        raise ValueError("numerical failure is missing its evolution step")
    if not resume_path.is_file():
        raise FileNotFoundError("last-good grid resume checkpoint is missing")
    finished_at = utc_now()
    last_good_sha = None if skip_hash_validation else file_sha256(resume_path)
    stage_token = "none" if error.rk_stage is None else f"{error.rk_stage:02d}"
    diagnostic_path = (
        output_dir
        / "diagnostics"
        / f"numerical_failure_step_{error.step:06d}_stage_{stage_token}.json"
    )
    diagnostic = {
        "format_version": 1,
        "status": "numerical_failure",
        "run_id": run_id,
        "method": method,
        "seed": int(seed),
        "lambda_evo": float(lambda_evo),
        "failure": {
            "type": type(error).__name__,
            "message": str(error),
            "step": int(error.step),
            "rk_stage": error.rk_stage,
            "component": error.component,
            "details": error.details,
            "raw_nonfinite_strings": list(error.raw_nonfinite_strings),
        },
        "last_finite_metrics": error.last_finite_metrics,
        "last_finite_metrics_scope": (
            "most recent finite RK stage; an entry from the failing step is uncommitted"
        ),
        "traceback": traceback_text,
        "last_good_checkpoint": "checkpoints/resume_latest.pt",
        "finished_at": finished_at,
    }
    if last_good_sha is not None:
        diagnostic["last_good_checkpoint_sha256"] = last_good_sha
    write_json(diagnostic_path, diagnostic)
    history_rows = (
        max(sum(1 for _ in history_path.open("r", encoding="utf-8")) - 1, 0)
        if history_path.is_file()
        else 0
    )
    stage_metric_rows = (
        sum(1 for line in stage_metrics_path.open("r", encoding="utf-8") if line.strip())
        if stage_metrics_path.is_file()
        else 0
    )
    marker = {
        "format_version": 1,
        "artifact_kind": "evolution_numerical_failure",
        "status": "numerical_failure",
        "run_id": run_id,
        "method": method,
        "seed": int(seed),
        "lambda_evo": float(lambda_evo),
        "failure_step": int(error.step),
        "failure_stage": error.rk_stage,
        "failure_component": error.component,
        "last_finite_metrics": error.last_finite_metrics,
        "raw_nonfinite_strings": list(error.raw_nonfinite_strings),
        "traceback": traceback_text,
        "diagnostic_json": str(diagnostic_path.relative_to(output_dir)),
        "last_good_checkpoint": "checkpoints/resume_latest.pt",
        "history": "history.csv",
        "history_rows": history_rows,
        "stage_metrics": "stage_metrics.jsonl",
        "stage_metric_rows": stage_metric_rows,
        "finished_at": finished_at,
    }
    if not skip_hash_validation:
        marker["diagnostic_json_sha256"] = file_sha256(diagnostic_path)
        marker["last_good_checkpoint_sha256"] = last_good_sha
    manifest.update(
        {
            "status": "numerical_failure",
            "updated_at": finished_at,
            "finished_at": finished_at,
            "history_rows": history_rows,
            "stage_metric_rows": stage_metric_rows,
            "numerical_failure": dict(marker),
        }
    )
    write_json(manifest_path, manifest)
    write_json(output_dir / "numerical_failure.json", marker)
    return marker


def save_state_dict(model: torch.nn.Module, path: Path) -> dict[str, torch.Tensor]:
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    atomic_torch_save(state, path)
    return state


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_IDS, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--source-run-manifest", type=Path)
    parser.add_argument(
        "--linear-solver",
        choices=("br_pcg", "direct"),
        default="direct",
        help="backend for each evolution Gram system",
    )
    parser.add_argument("--lambda-evo", type=float, required=True)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--t-final", type=float, default=5e-3)
    parser.add_argument("--num-update", type=int, default=7450)
    parser.add_argument("--tol", type=float, default=1e-14)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--evolution-seed",
        type=int,
        default=None,
        help="sampling/RNG seed; defaults to --seed while source validation always uses --seed",
    )
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-hash-validation",
        action="store_true",
        help=(
            "use semantic source/resume contracts and omit all SHA computation, "
            "comparison, and output fields"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quadrature-order", type=int, default=16)
    parser.add_argument("--quadrature-partitions", type=int, default=60)
    parser.add_argument("--snapshot-every", type=int, default=1)
    parser.add_argument("--br-local-rank", type=int, default=2500)
    parser.add_argument(
        "--br-preconditioner",
        choices=("stable_nystrom", "sample_core_ridge"),
        default="stable_nystrom",
    )
    parser.add_argument("--br-initial-shift", type=float, default=None)
    parser.add_argument("--br-preconditioner-scale", type=float, default=None)
    parser.add_argument("--br-inverse-iterations", type=int, default=12)
    parser.add_argument("--br-seed", type=int)
    parser.add_argument(
        "--linear-rtol", "--linear-solver-rtol", dest="linear_rtol", type=float, default=1e-10
    )
    parser.add_argument(
        "--linear-atol", "--linear-solver-atol", dest="linear_atol", type=float, default=0.0
    )
    parser.add_argument(
        "--linear-max-iter",
        "--linear-solver-max-iter",
        dest="linear_max_iter",
        type=int,
        default=1200,
    )
    parser.add_argument(
        "--linear-residual-refresh",
        "--linear-solver-residual-refresh",
        dest="linear_residual_refresh",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--linear-gap-restart",
        "--linear-solver-gap-restart",
        dest="linear_gap_restart",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--linear-accept-inexact",
        action="store_true",
        help="accept finite Direct results and finite BR-PCG iterates at the iteration cap",
    )
    return parser


def validate_args(args: argparse.Namespace) -> int:
    if args.lambda_evo <= 0 or not math.isfinite(args.lambda_evo):
        raise ValueError("lambda_evo must be finite and positive")
    if args.dt <= 0 or args.t_final <= 0 or args.tol <= 0:
        raise ValueError("dt, t_final and tol must be positive")
    if args.snapshot_every <= 0 or args.quadrature_order <= 0 or args.quadrature_partitions <= 0:
        raise ValueError("snapshot and quadrature counts must be positive")
    if args.br_local_rank <= 0:
        raise ValueError("br_local_rank must be positive")
    if args.linear_solver == "br_pcg" and args.br_local_rank > args.num_update:
        raise ValueError("br_local_rank cannot exceed num_update for BR-PCG")
    if args.br_inverse_iterations < 0:
        raise ValueError("br_inverse_iterations must be nonnegative")
    if args.br_initial_shift is not None and (
        not math.isfinite(args.br_initial_shift) or args.br_initial_shift <= 0.0
    ):
        raise ValueError("br_initial_shift must be finite and positive")
    if args.br_preconditioner_scale is not None and (
        not math.isfinite(args.br_preconditioner_scale)
        or args.br_preconditioner_scale <= 0.0
    ):
        raise ValueError("br_preconditioner_scale must be finite and positive")
    if args.linear_rtol < 0.0 or args.linear_atol < 0.0:
        raise ValueError("linear solver tolerances must be nonnegative")
    if args.linear_max_iter <= 0 or args.linear_residual_refresh <= 0:
        raise ValueError("linear solver iteration controls must be positive")
    if not 0.0 < args.linear_gap_restart <= 1.0:
        raise ValueError("linear_gap_restart must be in (0, 1]")
    ratio = args.t_final / args.dt
    steps = int(round(ratio))
    if steps <= 0 or not math.isclose(ratio, steps, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("t_final must be an integer multiple of dt")
    available = local_parameter_count(MODEL_SPEC["size"])
    if not 1 <= args.num_update <= available:
        raise ValueError(f"num_update must be in [1, {available}]")
    return steps


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    num_steps = validate_args(args)
    device = resolve_device(args.device)
    evolution_seed = effective_evolution_seed(args)
    seed_everything(evolution_seed)
    rng = random.Random(evolution_seed)
    lambda_label = f"{args.lambda_evo:.0e}".replace("+", "")
    run_id = args.run_id or (
        f"{args.method}_{args.linear_solver}_lambda{lambda_label}_seed{args.seed}"
    )
    output_dir = args.output_dir.resolve()
    complete_path = output_dir / "complete.json"
    history_path = output_dir / "history.csv"
    stage_metrics_path = output_dir / "stage_metrics.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    numerical_failure_path = output_dir / "numerical_failure.json"
    if complete_path.exists():
        raise FileExistsError(f"completed output already exists: {complete_path}")
    if numerical_failure_path.exists():
        raise FileExistsError(
            f"terminal numerical-failure output already exists: {numerical_failure_path}"
        )

    contract, semantic_contract, initial_sha, contract_sha = prepare_contract_identity(
        args
    )
    source_training = validate_source_manifest(
        args.source_run_manifest,
        args.method,
        args.seed,
        args.initial_checkpoint,
        initial_sha,
        skip_hash_validation=args.skip_hash_validation,
    )
    checkpoints = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    model = build_model(device)
    parameter_layout = validate_model_parameter_layout(
        model,
        size=MODEL_SPEC["size"],
        dim=int(MODEL_SPEC["dim"]),
        rank=int(MODEL_SPEC["rank"]),
    )
    start_step = 0
    wall_offset = 0.0
    if args.resume:
        if not manifest_path.is_file():
            raise FileNotFoundError("resume requested but run_manifest.json is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if args.skip_hash_validation:
            if manifest.get("contract") != semantic_contract:
                raise ValueError(
                    "grid resume semantic contract differs from the original run"
                )
        elif manifest.get("contract_sha256") != contract_sha:
            raise ValueError("grid resume contract differs from the original run")
        resume_path = checkpoints / "resume_latest.pt"
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_payload.get("kind") != "burgers_grid_resume":
            raise ValueError("resume checkpoint has the wrong kind")
        if resume_payload.get("run_id") != run_id:
            raise ValueError("resume checkpoint run_id mismatch")
        if args.skip_hash_validation:
            if resume_payload.get("contract") != semantic_contract:
                raise ValueError("resume checkpoint semantic contract mismatch")
        elif resume_payload.get("contract_sha256") != contract_sha:
            raise ValueError("resume checkpoint contract mismatch")
        start_step = int(resume_payload["step_completed"])
        if not 0 <= start_step <= num_steps:
            raise ValueError("resume checkpoint step is outside the contracted grid")
        wall_offset = float(resume_payload.get("wall_seconds", 0.0))
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        restore_rng_state(resume_payload["rng_state"], rng)
        truncate_grid_artifacts(history_path, stage_metrics_path, start_step)
        manifest.update(
            {
                "status": "running",
                "updated_at": utc_now(),
                "resume_count": int(manifest.get("resume_count", 0)) + 1,
                "resume_checkpoint": str(resume_path.resolve()),
            }
        )
    else:
        occupied = [
            path
            for path in (manifest_path, history_path, stage_metrics_path)
            if path.exists()
        ]
        if occupied or any(checkpoints.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite a partial run; use --resume: {output_dir}"
            )
        payload = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(extract_model_state_dict(payload), strict=True)
        initial_state = {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        }
        atomic_torch_save(initial_state, checkpoints / "initial_state_dict.pt")
        manifest = {
            "format_version": 1,
            "artifact_kind": "evolution",
            "run_id": run_id,
            "method": args.method,
            "status": "running",
            "started_at": utc_now(),
            "updated_at": utc_now(),
            "model_spec": dict(MODEL_SPEC),
            "initial_checkpoint": str(args.initial_checkpoint.resolve()),
            "initial_state_checkpoint": "checkpoints/initial_state_dict.pt",
            "source_training": source_training,
            "solver": contract["solver"],
            "linear_solver": contract["linear_solver"],
            "solver_diagnostics": "stage_metrics.jsonl:solver_diagnostics",
            "scheme": "RK4",
            "lambda_evo": args.lambda_evo,
            "dt": args.dt,
            "t_final": args.t_final,
            "num_steps": num_steps,
            "num_update": args.num_update,
            "tol": args.tol,
            "seed": args.seed,
            "source_seed": args.seed,
            "evolution_seed": evolution_seed,
            "quadrature": {
                "order": args.quadrature_order,
                "partitions": args.quadrature_partitions,
            },
            "history": "history.csv",
            "stage_metrics": "stage_metrics.jsonl",
            "device": str(device),
            "regularization_scope": "evolution normal equations only",
            "contract": semantic_contract,
            "resume_count": 0,
            "provenance": runtime_provenance(
                entrypoint=Path(__file__),
                argv=[str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
                include_hashes=not args.skip_hash_validation,
            ),
            "hash_validation": not args.skip_hash_validation,
        }
        if not args.skip_hash_validation:
            manifest.update(
                {
                    "initial_checkpoint_sha256": initial_sha,
                    "initial_state_checkpoint_sha256": file_sha256(
                        checkpoints / "initial_state_dict.pt"
                    ),
                    "contract_sha256": contract_sha,
                    "entrypoint_sha256": contract["entrypoint_sha256"],
                }
            )
        save_resume_checkpoint(
            path=checkpoints / "resume_latest.pt",
            model=model,
            step_completed=0,
            wall_seconds=0.0,
            contract_sha256=contract_sha,
            contract=(semantic_contract if args.skip_hash_validation else None),
            run_id=run_id,
            rng=rng,
        )

    x, w = composite_quadrature_1d(
        args.quadrature_order,
        0.0,
        2.0 * torch.pi,
        args.quadrature_partitions,
        dtype=torch.float64,
        device=device,
    )
    write_json(manifest_path, manifest)
    history_exists = history_path.is_file() and history_path.stat().st_size > 0
    history_handle = history_path.open("a" if args.resume else "w", newline="", encoding="utf-8")
    history_writer = csv.DictWriter(history_handle, fieldnames=HISTORY_FIELDS)
    if not history_exists or not args.resume:
        history_writer.writeheader()
    history_handle.flush()
    os.fsync(history_handle.fileno())
    if not args.resume:
        stage_metrics_path.write_text("", encoding="utf-8")
    started = time.monotonic()
    last_finite_metrics: dict[str, Any] | None = None
    transaction_base: torch.Tensor | None = None
    stage_rows: list[dict[str, Any]] = []
    try:
        for step in range(start_step + 1, num_steps + 1):
            stage_rows = []
            local_index_values, flat_index_values = sample_parameter_indices(
                MODEL_SPEC["size"], MODEL_SPEC["dim"], args.num_update, rng
            )
            local_indices, flat_indices = parameter_index_tensors(
                local_index_values,
                flat_index_values,
                device=device,
                dim=int(MODEL_SPEC["dim"]),
                local_count=parameter_layout["local_count"],
                network_count=parameter_layout["network_count"],
            )
            transaction_base = parameters_to_vector(model.parameters()).detach().clone()

            solver_base_seed = (
                evolution_seed if args.br_seed is None else int(args.br_seed)
            )

            def velocity_for_stage(stage_index: int) -> tuple[torch.Tensor, Mapping[str, Any]]:
                stage_seed = linear_solver_seed(solver_base_seed, step, stage_index)
                return linear_solver_velocity(
                    model=model,
                    weights=w,
                    points=x,
                    local_indices=local_indices,
                    flat_indices=flat_indices,
                    lambda_evo=args.lambda_evo,
                    tol=args.tol,
                    solver_config=linear_solver_config(args, seed=stage_seed),
                    solver_role=f"grid_step_{step}_rk_stage_{stage_index}",
                )

            final_vector, stage_rows = rk4_step_transaction(
                model=model,
                base=transaction_base,
                dt=args.dt,
                step=step,
                lambda_evo=args.lambda_evo,
                num_update=args.num_update,
                velocity_function=velocity_for_stage,
                previous_last_finite_metrics=last_finite_metrics,
            )
            current_time = step * args.dt
            parameter_norm = require_finite_metric(
                torch.linalg.vector_norm(
                    final_vector[: -int(MODEL_SPEC["rank"])]
                ).item(),
                "parameter_norm",
            )
            defects = [float(row["pure_defect"]) for row in stage_rows]
            update_norms = [float(row["update_norm"]) for row in stage_rows]
            unreg_residuals = [float(row["unregularized_residual"]) for row in stage_rows]
            reg_residuals = [float(row["regularized_residual"]) for row in stage_rows]
            rel_reg = [float(row["relative_regularized_residual"]) for row in stage_rows]
            solver_iterations = [int(row["solver_iterations"]) for row in stage_rows]
            solver_true_residuals = [
                float(row["solver_final_true_relative_residual"]) for row in stage_rows
            ]
            mean_defect = require_finite_metric(
                sum(defects) / len(defects), "mean_pure_defect"
            )
            mean_update_norm = require_finite_metric(
                sum(update_norms) / len(update_norms), "mean_update_norm"
            )
            max_update_norm = require_finite_metric(max(update_norms), "max_update_norm")
            mean_unregularized_residual = require_finite_metric(
                sum(unreg_residuals) / len(unreg_residuals),
                "mean_unregularized_residual",
            )
            mean_regularized_residual = require_finite_metric(
                sum(reg_residuals) / len(reg_residuals),
                "mean_regularized_residual",
            )
            max_relative_regularized_residual = require_finite_metric(
                max(rel_reg), "max_relative_regularized_residual"
            )
            history_row = {
                "stage": "grid",
                "step": step,
                "wall_seconds": wall_offset + time.monotonic() - started,
                "log_objective": "",
                "fit_sq_l2": "",
                "fit_l2": "",
                "fit_rel_l2": "",
                "para_norm": parameter_norm,
                "pure_defect": mean_defect,
                "reg_objective": "",
                "l2_penalty": "",
                "qq": "",
                "rcond": args.lambda_evo,
                "time": current_time,
                "dt": args.dt,
                "mean_update_norm": mean_update_norm,
                "max_update_norm": max_update_norm,
                "mean_unregularized_residual": mean_unregularized_residual,
                "mean_regularized_residual": mean_regularized_residual,
                "max_relative_regularized_residual": max_relative_regularized_residual,
                "all_stage_residuals_within_tol": all(
                    bool(row["residual_within_tol"]) for row in stage_rows
                ),
                "linear_solver": args.linear_solver,
                "mean_solver_iterations": sum(solver_iterations) / len(solver_iterations),
                "max_solver_iterations": max(solver_iterations),
                "max_solver_true_relative_residual": max(solver_true_residuals),
            }
            # A time step becomes visible only after all four stages, the final
            # RK state, and all published summary values are finite.
            for row in stage_rows:
                append_stage_metric(stage_metrics_path, row)
            history_writer.writerow(history_row)
            history_handle.flush()
            os.fsync(history_handle.fileno())
            if step % args.snapshot_every == 0 or step == num_steps:
                save_state_dict(model, checkpoints / f"step_{step:06d}_state_dict.pt")
            wall_now = wall_offset + time.monotonic() - started
            save_resume_checkpoint(
                path=checkpoints / "resume_latest.pt",
                model=model,
                step_completed=step,
                wall_seconds=wall_now,
                contract_sha256=contract_sha,
                contract=(semantic_contract if args.skip_hash_validation else None),
                run_id=run_id,
                rng=rng,
            )
            print(
                f"grid step {step}/{num_steps} t={current_time:.6e} "
                f"solver={args.linear_solver} "
                f"defect={mean_defect:.6e} "
                f"relres={max_relative_regularized_residual:.3e}",
                flush=True,
            )
            last_finite_metrics = dict(stage_rows[-1])
            transaction_base = None

        final_path = checkpoints / "final_state_dict.pt"
        final_state = save_state_dict(model, final_path)
        history_handle.close()
        history_rows = max(sum(1 for _ in history_path.open("r", encoding="utf-8")) - 1, 0)
        final_hashes = final_hash_metadata(
            final_path,
            final_state,
            stage_metrics_path,
            skip_hash_validation=args.skip_hash_validation,
        )
        final_sha = final_hashes.get("final_checkpoint_sha256")
        finished_at = utc_now()
        stage_metric_rows = sum(
            1 for line in stage_metrics_path.open("r", encoding="utf-8") if line.strip()
        )
        if history_rows != num_steps or stage_metric_rows != 4 * num_steps:
            raise RuntimeError(
                f"grid artifact cardinality mismatch: history={history_rows}, "
                f"stages={stage_metric_rows}, expected={num_steps}/{4 * num_steps}"
            )
        manifest.update(
            {
                "status": "complete",
                "updated_at": finished_at,
                "finished_at": finished_at,
                "history_rows": history_rows,
                "final_checkpoint": "checkpoints/final_state_dict.pt",
                "stage_metric_rows": stage_metric_rows,
            }
        )
        manifest.update(final_hashes)
        write_json(manifest_path, manifest)
        completion_payload = {
            "status": "complete",
            "run_id": run_id,
            "linear_solver": args.linear_solver,
            "history": "history.csv",
            "history_rows": history_rows,
            "final_checkpoint": "checkpoints/final_state_dict.pt",
            "finished_at": finished_at,
            "hash_validation": not args.skip_hash_validation,
        }
        if not args.skip_hash_validation:
            completion_payload["final_checkpoint_sha256"] = final_sha
        write_json(
            complete_path,
            completion_payload,
        )
        print(json.dumps({"status": "complete", "run_id": run_id, "history_rows": history_rows}, indent=2))
        return 0
    except NumericalFailure as exc:
        failure_traceback = traceback.format_exc()
        if exc.step is None:
            exc.add_context(
                step=step,
                rk_stage=(int(stage_rows[-1]["rk_stage"]) if stage_rows else None),
                last_finite_metrics=(stage_rows[-1] if stage_rows else last_finite_metrics),
            )
        if transaction_base is not None:
            copy_vector_to_parameters(transaction_base, list(model.parameters()))
        if not history_handle.closed:
            history_handle.close()
        marker = write_numerical_failure_artifacts(
            output_dir=output_dir,
            manifest_path=manifest_path,
            manifest=manifest,
            history_path=history_path,
            stage_metrics_path=stage_metrics_path,
            resume_path=checkpoints / "resume_latest.pt",
            error=exc,
            traceback_text=failure_traceback,
            run_id=run_id,
            method=args.method,
            seed=args.seed,
            lambda_evo=args.lambda_evo,
            skip_hash_validation=args.skip_hash_validation,
        )
        print(
            json.dumps(
                {
                    "status": "numerical_failure",
                    "run_id": run_id,
                    "failure_step": marker["failure_step"],
                    "failure_stage": marker["failure_stage"],
                    "failure_component": marker["failure_component"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    except BaseException as exc:
        if not history_handle.closed:
            history_handle.close()
        manifest.update(
            {
                "status": "failed",
                "updated_at": utc_now(),
                "failure": {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
            }
        )
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
