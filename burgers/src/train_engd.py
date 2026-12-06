#!/usr/bin/env python3
"""Train the four Burgers ENGD ablations with recoverable artifacts.

The numerical kernels are the immutable historical implementation in
the shared modules in ``src``. This driver makes the ablation contract explicit, uses the
q3 Burgers architecture, and adds transactional checkpoints and metadata.

History rows with ``stage=engd`` describe the parameter state immediately
before that row's update.  The sole ``stage=final`` row describes the exact
state in ``checkpoints/final_state_dict.pt`` and is therefore used for selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = SOURCE_DIR
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from provenance import runtime_provenance  # noqa: E402
from gram_solvers import (  # noqa: E402
    BR_RELEASE_SOLVER_SHA256,
    BurgersGramOperator,
    GramSystemSolver,
    LinearSolveFailure,
    LinearSolverConfig,
)

DIM = 2
RANK = 50
MODEL_SIZE = [12, 40, 40, 40, 40, RANK]
DTYPE = torch.float64
FINAL_DEFECT_DIAGNOSTIC_SEED = 0
BEST_CHECKPOINT_SCOPE = {
    "states": "periodic resume checkpoints, including the final stage boundary",
    "metric": "abs(fit_sq_l2)",
    "excludes": "non-checkpoint parameter states",
    "artifact": "checkpoints/best_state_dict.pt",
}
HISTORY_COLUMNS = [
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
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-l2", action="store_true")
    parser.add_argument("--use-defect", action="store_true")
    parser.add_argument("--qq1", type=float, required=True)
    parser.add_argument("--qq2", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)

    # The experiment contract fixes these defaults.  Keeping them visible in
    # the CLI makes every manifest self-contained and permits small contract
    # tests without editing source.
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--pd", type=int, default=2500)
    parser.add_argument(
        "--br-local-rank",
        type=int,
        default=None,
        help="local rank per BR block; defaults to the legacy --pd value",
    )
    parser.add_argument("--n-opt", type=int, default=300)
    parser.add_argument("--num-update", type=int, default=7200)
    parser.add_argument("--solver-iter", type=int, default=10)
    parser.add_argument(
        "--linear-solver", choices=["br_pcg", "direct"], default="br_pcg"
    )
    parser.add_argument(
        "--br-preconditioner",
        choices=["stable_nystrom", "sample_core_ridge"],
        default="stable_nystrom",
    )
    parser.add_argument("--br-initial-shift", type=float, default=None)
    parser.add_argument("--br-preconditioner-scale", type=float, default=None)
    parser.add_argument("--linear-rtol", type=float, default=1e-10)
    parser.add_argument("--linear-atol", type=float, default=0.0)
    parser.add_argument("--linear-max-iter", type=int, default=1200)
    parser.add_argument("--linear-residual-refresh", type=int, default=10)
    parser.add_argument("--linear-gap-restart", type=float, default=0.1)
    parser.add_argument(
        "--linear-accept-inexact",
        action="store_true",
        help="accept a finite Direct result or a finite BR-PCG iterate at the iteration cap",
    )
    parser.add_argument("--br-inverse-iterations", type=int, default=12)
    parser.add_argument("--num-search", type=int, default=96)
    parser.add_argument("--n-wd", type=int, default=100)
    parser.add_argument("--wd", type=float, default=1e-9)
    parser.add_argument("--rcond", type=float, default=1e-11)
    parser.add_argument("--rcond2", type=float, default=5e-14)
    parser.add_argument("--rcond3", type=float, default=1e-11)
    parser.add_argument("--rcond4", type=float, default=5e-14)
    parser.add_argument("--tol", type=float, default=1e-13)
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument("--rho", type=float, default=10.0)
    parser.add_argument("--scheme", choices=["Nys"], default="Nys")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.resume and args.init_checkpoint is None:
        parser.error("--init-checkpoint is required for a fresh run")
    if args.dim != DIM:
        parser.error("this Burgers implementation requires --dim=2")
    for name in (
        "pd",
        "n_opt",
        "num_update",
        "solver_iter",
        "linear_max_iter",
        "linear_residual_refresh",
        "num_search",
        "checkpoint_every",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.n_wd < 0:
        parser.error("--n-wd must be non-negative")
    if args.wd < 0 or min(args.rcond, args.rcond2, args.rcond3, args.rcond4) < 0:
        parser.error("regularization constants must be non-negative")
    if args.linear_rtol < 0 or args.linear_atol < 0:
        parser.error("linear solver tolerances must be non-negative")
    if not 0.0 < args.linear_gap_restart <= 1.0:
        parser.error("--linear-gap-restart must be in (0, 1]")
    if args.br_inverse_iterations < 0:
        parser.error("--br-inverse-iterations must be non-negative")
    if args.br_initial_shift is not None and (
        not math.isfinite(args.br_initial_shift) or args.br_initial_shift <= 0.0
    ):
        parser.error("--br-initial-shift must be finite and positive")
    if args.br_preconditioner_scale is not None and (
        not math.isfinite(args.br_preconditioner_scale)
        or args.br_preconditioner_scale <= 0.0
    ):
        parser.error("--br-preconditioner-scale must be finite and positive")
    if args.num_update > parameters_per_subnetwork(MODEL_SIZE):
        parser.error("--num-update exceeds the non-scaling parameters in one subnetwork")
    if args.br_local_rank is None:
        args.br_local_rank = args.pd
    if args.br_local_rank <= 0:
        parser.error("--br-local-rank must be positive")
    if args.linear_solver == "br_pcg" and args.br_local_rank > args.num_update:
        parser.error("--br-local-rank must not exceed --num-update for BR-PCG")
    return args


def parameters_per_subnetwork(size: Sequence[int]) -> int:
    return sum(size[i - 1] * size[i] + size[i] for i in range(1, len(size)))


def ablation_name(use_l2: bool, use_defect: bool) -> str:
    return {
        (False, False): "engd_naive",
        (True, False): "engd_l2_only",
        (False, True): "engd_defect_only",
        (True, True): "engd_l2_defect",
    }[(use_l2, use_defect)]


def qq_for_iteration(iteration: int, n_opt: int, qq1: float, qq2: float) -> float:
    """Historical early/middle/last-30 ENGD direction schedule."""
    if iteration + 150 < n_opt or iteration * 2 < n_opt:
        return qq1
    if iteration + 30 < n_opt:
        return qq2
    return 0.0


def rcond_for_iteration(base: float, iteration: int, n_opt: int, rho: float) -> float:
    """Apply the historical tenfold conditioning change for the last 100 steps."""
    return base * rho if iteration >= n_opt - 100 else base


def l2_weight_for_iteration(use_l2: bool, iteration: int, n_wd: int, wd: float) -> float:
    # ``<=`` intentionally matches vendor/i2/main.py lines 535-537.
    return wd if use_l2 and iteration <= n_wd else 0.0


def regularization_plan(
    use_l2: bool,
    use_defect: bool,
    iteration: int,
    n_wd: int,
    wd: float,
    qq: float,
) -> dict[str, Any]:
    l2_weight = l2_weight_for_iteration(use_l2, iteration, n_wd, wd)
    has_objective = use_defect or l2_weight > 0.0
    return {
        "compute_defect": use_defect,
        "l2_weight": l2_weight,
        "solve_reg_system": has_objective and qq != 0.0,
    }


def combine_directions(
    fit_direction: torch.Tensor,
    reg_direction: torch.Tensor | None,
    weight: float,
    eps: float = 1e-30,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalize fit for every ablation and safely add an orthogonal reg direction."""
    fit = fit_direction.reshape(-1)
    fit_norm = torch.linalg.vector_norm(fit)
    if not bool(torch.isfinite(fit_norm)):
        raise FloatingPointError("fit ENGD direction is non-finite")
    metrics = {
        "fit_direction_norm": float(fit_norm),
        "fit_direction_zero": 0.0,
        "reg_direction_norm": math.nan,
        "reg_orthogonal_norm": math.nan,
    }
    if float(fit_norm) <= eps:
        # At a double-precision fitting floor the right-hand side can become
        # exactly zero.  This is a stationary update, not a failed linear solve.
        metrics["fit_direction_zero"] = 1.0
        return torch.zeros_like(fit), metrics
    fit_unit = fit / fit_norm
    if reg_direction is None or weight == 0.0:
        return fit_unit, metrics

    reg = reg_direction.reshape(-1).to(dtype=fit.dtype, device=fit.device)
    reg_norm = torch.linalg.vector_norm(reg)
    metrics["reg_direction_norm"] = float(reg_norm)
    if not bool(torch.isfinite(reg_norm)):
        raise FloatingPointError("regularization ENGD direction is non-finite")
    reg_orthogonal = reg - torch.dot(reg, fit) * fit / torch.dot(fit, fit)
    orthogonal_norm = torch.linalg.vector_norm(reg_orthogonal)
    metrics["reg_orthogonal_norm"] = float(orthogonal_norm)
    if not bool(torch.isfinite(orthogonal_norm)):
        raise FloatingPointError("orthogonal regularization direction is non-finite")
    if float(orthogonal_norm) <= eps:
        return fit_unit, metrics
    return fit_unit + weight * reg_orthogonal / orthogonal_norm, metrics


def _vendor() -> SimpleNamespace:
    """Import the immutable historical kernels lazily.

    Lazy loading keeps contract tests independent of optional cluster-only
    dependencies until numerical training actually starts.
    """
    vendor_path = str(VENDOR_DIR)
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
    from quadrature import composite_quadrature_1d
    from integration import Int2TNN, Int3TNN, Int4TNN
    from newtnn import NEWTNN, TNN_Sin
    from compute_J import getb_Burgers

    return SimpleNamespace(
        composite_quadrature_1d=composite_quadrature_1d,
        Int2TNN=Int2TNN,
        Int3TNN=Int3TNN,
        Int4TNN=Int4TNN,
        NEWTNN=NEWTNN,
        TNN_Sin=TNN_Sin,
        getb_Burgers=getb_Burgers,
    )


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True


def _torch_load(path: Path, map_location: str | torch.device) -> Any:
    # ``weights_only`` is not available in the old cluster PyTorch release.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_raw_initial_checkpoint(model: torch.nn.Module, path: Path, device: str | torch.device) -> None:
    payload = _torch_load(path, device)
    if not isinstance(payload, Mapping) or "model_state_dict" not in payload:
        raise ValueError(
            f"initial checkpoint {path} must be a mapping with a 'model_state_dict' key"
        )
    state = payload["model_state_dict"]
    if not isinstance(state, Mapping):
        raise ValueError("'model_state_dict' must itself be a state-dict mapping")
    model.load_state_dict(state, strict=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pure_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a portable model-only state dict, detached on CPU."""
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def invocation_provenance(argv: Sequence[str] | None = None) -> dict[str, Any]:
    provenance = runtime_provenance(entrypoint=Path(__file__).resolve(), argv=argv)
    # Keep an explicit trainer spelling in addition to the generic entrypoint
    # key used by the other experiment drivers.
    provenance["trainer_sha256"] = provenance["entrypoint_sha256"]
    return provenance


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_json_dump(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch_save(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def completion_payload(
    run_id: str,
    contract_digest: str,
    n_opt: int,
    finished_at: str,
    history_rows: int,
    final_checkpoint_sha256: str,
    final_metrics_value: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "status": "complete",
        "run_id": run_id,
        "contract_sha256": contract_digest,
        "step_completed": n_opt,
        "finished_at": finished_at,
        "history": "history.csv",
        "history_rows": history_rows,
        "final_checkpoint": "checkpoints/final_state_dict.pt",
        "final_checkpoint_sha256": final_checkpoint_sha256,
        "final_metrics": dict(final_metrics_value),
    }


def training_contract(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "run_id": args.run_id or args.output_dir.resolve().name,
        "method": ablation_name(args.use_l2, args.use_defect),
        "use_l2": args.use_l2,
        "use_defect": args.use_defect,
        "qq1": args.qq1,
        "qq2": args.qq2,
        "seed": args.seed,
        "dim": args.dim,
        "rank": RANK,
        "model_size": MODEL_SIZE,
        "activation": "TNN_Sin",
        "dtype": "float64",
        "pd": args.pd,
        "n_opt": args.n_opt,
        "num_update": args.num_update,
        "legacy_solver_iter_unused": args.solver_iter,
        "linear_solver": args.linear_solver,
        "linear_solver_contract": {
            "equation": "(G + lambda I) x = b",
            "direct_implementation": "torch.linalg.solve",
            "br_release_solver_sha256": BR_RELEASE_SOLVER_SHA256,
            "br_local_rank": args.br_local_rank,
            "br_preconditioner": args.br_preconditioner,
            "br_initial_shift": args.br_initial_shift,
            "br_preconditioner_scale": args.br_preconditioner_scale,
            "rtol": args.linear_rtol,
            "atol": args.linear_atol,
            "max_iter": args.linear_max_iter,
            "residual_refresh": args.linear_residual_refresh,
            "residual_gap_restart": args.linear_gap_restart,
            "inverse_iterations": args.br_inverse_iterations,
            "automatic_beta_estimator": (
                "cholesky_inverse_iteration_with_scaled_triangular_direction_solves"
            ),
            "nystrom_shift_policy": (
                "eps(frobenius_norm(GQ))_with_full_factor_geometric_retry"
                if args.br_initial_shift is None
                else "fixed_initial_shift_with_full_factor_geometric_retry"
            ),
            "nystrom_shift_removal": (
                "tail_beta_only_max(beta_shifted-nu,lambda_plus_jitter);"
                "shift_retained_in_small_denominator;no_eigendecomposition"
            ),
            "accept_inexact": args.linear_accept_inexact,
            "seed_policy": "sha256(run_seed, train_step_or_diagnostic_role)",
            "failure_policy": (
                "accept_finite_at_configured_cap_no_fallback"
                if args.linear_accept_inexact
                else "abort_on_nonconvergence_or_breakdown_no_fallback"
            ),
        },
        "num_search": args.num_search,
        "n_wd": args.n_wd,
        "wd": args.wd,
        "rcond": args.rcond,
        "rcond2": args.rcond2,
        "rcond3": args.rcond3,
        "rcond4": args.rcond4,
        "tol": args.tol,
        "mu": args.mu,
        "rho": args.rho,
        "legacy_scheme_cli_unused": args.scheme,
        "device": args.device,
        "checkpoint_every": args.checkpoint_every,
        "direction_contract": "normalized_fit_plus_orthogonal_normalized_reg",
        "final_defect_diagnostic_seed": FINAL_DEFECT_DIAGNOSTIC_SEED,
    }


def contract_hash(contract: Mapping[str, Any]) -> str:
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if not torch.is_tensor(torch_state):
        raise TypeError("saved torch RNG state is not a tensor")
    torch.set_rng_state(torch_state.detach().to(device="cpu", dtype=torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = state["torch_cuda"]
        if not isinstance(cuda_states, (list, tuple)) or not all(
            torch.is_tensor(item) for item in cuda_states
        ):
            raise TypeError("saved CUDA RNG states are not a tensor sequence")
        torch.cuda.set_rng_state_all(
            [item.detach().to(device="cpu", dtype=torch.uint8) for item in cuda_states]
        )


def checkpoint_payload(
    model: torch.nn.Module,
    step_completed: int,
    contract_digest: str,
    elapsed_sec: float,
    best_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "kind": "burgers_engd_checkpoint",
        "model_state_dict": model.state_dict(),
        "step_completed": step_completed,
        "contract_sha256": contract_digest,
        "rng_state": capture_rng_state(),
        "elapsed_sec": elapsed_sec,
        "best_checkpoint": None if best_metadata is None else dict(best_metadata),
        "saved_at_utc": utc_timestamp(),
    }


def save_checkpoint(
    output_dir: Path,
    model: torch.nn.Module,
    step_completed: int,
    contract_digest: str,
    elapsed_sec: float,
    best_metadata: Mapping[str, Any] | None = None,
    numbered: bool = True,
) -> Path:
    payload = checkpoint_payload(
        model, step_completed, contract_digest, elapsed_sec, best_metadata=best_metadata
    )
    latest = output_dir / "checkpoints" / "resume_latest.pt"
    if numbered:
        numbered_path = output_dir / "checkpoints" / f"resume_step_{step_completed:06d}.pt"
        atomic_torch_save(numbered_path, payload)
    # latest is the commit record and is therefore replaced only after the
    # numbered source checkpoint exists.
    atomic_torch_save(latest, payload)
    return latest


def load_resume_checkpoint(
    model: torch.nn.Module,
    output_dir: Path,
    expected_contract_digest: str,
    device: str | torch.device,
) -> tuple[int, float, dict[str, Any] | None]:
    path = output_dir / "checkpoints" / "resume_latest.pt"
    if not path.is_file():
        raise FileNotFoundError(f"resume requested but {path} does not exist")
    payload = _torch_load(path, device)
    if payload.get("kind") != "burgers_engd_checkpoint":
        raise ValueError(f"{path} is not an ENGD resume checkpoint")
    if payload.get("contract_sha256") != expected_contract_digest:
        raise ValueError("resume checkpoint contract does not match the requested run")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    restore_rng_state(payload["rng_state"])
    best = payload.get("best_checkpoint")
    if best is not None and not isinstance(best, Mapping):
        raise ValueError("resume checkpoint has invalid best metadata")
    return (
        int(payload["step_completed"]),
        float(payload.get("elapsed_sec", 0.0)),
        None if best is None else dict(best),
    )


def truncate_history_for_resume(path: Path, step_completed: int) -> None:
    if not path.exists():
        if step_completed == 0:
            return
        raise FileNotFoundError(
            f"history is missing for checkpoint step_completed={step_completed}"
        )
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HISTORY_COLUMNS:
            raise ValueError("history.csv schema does not match this trainer")
        rows: list[dict[str, str]] = []
        observed: set[int] = set()
        for row in reader:
            if row["stage"] == "final":
                continue
            if row["stage"] != "engd":
                raise ValueError(f"unexpected ENGD history stage {row['stage']!r}")
            try:
                step = int(row["step"])
            except (TypeError, ValueError) as exc:
                raise ValueError("ENGD history row has an invalid step") from exc
            if step < step_completed:
                if step in observed:
                    raise ValueError(f"ENGD history has duplicate committed step {step}")
                observed.add(step)
                rows.append(row)
        if observed != set(range(step_completed)):
            raise ValueError("ENGD history does not contain the exact checkpoint prefix")
        rows.sort(key=lambda row: int(row["step"]))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class HistoryWriter:
    def __init__(self, path: Path, resume: bool) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        self.stream = path.open("a", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=HISTORY_COLUMNS)
        self.rows = 0
        if exists and resume and path.stat().st_size:
            with path.open("r", encoding="utf-8", newline="") as existing:
                self.rows = sum(1 for _ in csv.DictReader(existing))
        if not resume or not exists or path.stat().st_size == 0:
            self.writer.writeheader()
            self._sync()

    def append(self, row: Mapping[str, Any]) -> None:
        self.writer.writerow({name: row.get(name, "") for name in HISTORY_COLUMNS})
        self.rows += 1
        self._sync()

    def _sync(self) -> None:
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self) -> None:
        self.stream.close()


class LinearDiagnosticsWriter:
    """Durable JSONL stream for every main Gram-system solve."""

    def __init__(self, path: Path, *, resume: bool, step_completed: int) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume and path.exists():
            retained: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid solver diagnostic at line {line_number}"
                        ) from exc
                    step = row.get("training_step")
                    if isinstance(step, int) and step < step_completed:
                        retained.append(row)
            temporary = path.with_name(path.name + ".tmp")
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                for row in retained:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        elif not resume and path.exists():
            raise FileExistsError(f"refusing to overwrite solver diagnostics at {path}")
        self.stream = path.open("a", encoding="utf-8", newline="\n")
        self.rows = 0

    def append(self, row: Mapping[str, Any]) -> None:
        self.stream.write(json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n")
        self.rows += 1
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def extend(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for row in rows:
            self.append(row)

    def close(self) -> None:
        self.stream.close()


def checkpoint_best_candidate(
    current: Mapping[str, Any] | None,
    *,
    stage: str,
    step_completed: int,
    wall_seconds: float,
    metrics: Mapping[str, float],
) -> tuple[dict[str, Any], bool]:
    """Compare only states that are about to receive a durable checkpoint."""
    fit_sq = finite_scalar("checkpoint fit squared L2", metrics["fit_sq_l2"])
    score = abs(fit_sq)
    if current is not None and score >= float(current["score"]):
        return dict(current), False
    source = f"checkpoints/resume_step_{step_completed:06d}.pt"
    return (
        {
            "stage": stage,
            "step_completed": int(step_completed),
            "wall_seconds": float(wall_seconds),
            "score": score,
            "metric": "abs(fit_sq_l2)",
            "fit_sq_l2": fit_sq,
            "fit_l2": finite_scalar("checkpoint fit L2", metrics["fit_l2"]),
            "fit_rel_l2": finite_scalar("checkpoint relative fit L2", metrics["fit_rel_l2"]),
            "para_norm": finite_scalar("checkpoint parameter norm", metrics["para_norm"]),
            "source_checkpoint": source,
            "artifact": "checkpoints/best_state_dict.pt",
        },
        True,
    )


def ensure_best_state_dict(
    output_dir: Path,
    best_metadata: Mapping[str, Any] | None,
    *,
    model: torch.nn.Module | None = None,
) -> None:
    if best_metadata is None:
        return
    destination = output_dir / "checkpoints" / "best_state_dict.pt"
    if model is not None:
        atomic_torch_save(destination, pure_state_dict(model))
        return
    source = output_dir / str(best_metadata["source_checkpoint"])
    if not source.is_file():
        raise FileNotFoundError(f"best source checkpoint is missing: {source}")
    payload = _torch_load(source, "cpu")
    if not isinstance(payload, Mapping) or "model_state_dict" not in payload:
        raise ValueError(f"best source checkpoint is invalid: {source}")
    atomic_torch_save(destination, pure_state_dict_from_mapping(payload["model_state_dict"]))


def pure_state_dict_from_mapping(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state or not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise ValueError("model state dict must map string keys to tensors")
    return {key: value.detach().cpu() for key, value in state.items()}


def target_factors(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    factors = torch.zeros((2, 4, len(x)), dtype=x.dtype, device=x.device)
    factors[0, 0], factors[1, 0] = torch.exp(3 * torch.sin(x)), torch.exp(torch.sin(x))
    factors[0, 1], factors[1, 1] = torch.exp(-3 * torch.sin(x)), torch.exp(torch.sin(x))
    factors[0, 2], factors[1, 2] = torch.exp(3 * torch.sin(x)), torch.exp(-torch.sin(x))
    factors[0, 3], factors[1, 3] = torch.exp(-3 * torch.sin(x)), torch.exp(-torch.sin(x))
    alpha = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=x.dtype, device=x.device) * 0.01
    return factors, alpha


def fitting_loss(
    model: torch.nn.Module,
    weights: torch.Tensor,
    points: torch.Tensor,
    factors: torch.Tensor,
    alpha_factors: torch.Tensor,
    vendor: SimpleNamespace,
) -> torch.Tensor:
    phi = model(weights, points)
    alpha = model.scaling_par()
    part0 = vendor.Int2TNN(weights, alpha, phi, alpha, phi)
    part1 = vendor.Int2TNN(weights, alpha_factors, factors, alpha, phi)
    part2 = vendor.Int2TNN(weights, alpha_factors, factors, alpha_factors, factors)
    return torch.abs(part0 - 2 * part1 + part2)


def parameter_indices(
    size: Sequence[int], dim: int, num_update: int
) -> tuple[list[int], list[int]]:
    """Sample matching local coordinates in each dimension, as vendor/i2."""
    candidates: list[int] = []
    local_offset = 0
    for layer in range(1, len(size)):
        weight_count = size[layer - 1] * size[layer]
        candidates.extend(range(local_offset, local_offset + weight_count))
        local_offset += weight_count
        candidates.extend(range(local_offset, local_offset + size[layer]))
        local_offset += size[layer]
    each_list = random.sample(candidates, num_update)
    random.shuffle(each_list)

    def global_index(local_index: int, dimension: int) -> int:
        global_offset = 0
        remaining = local_index
        for layer in range(1, len(size)):
            weight_count = size[layer - 1] * size[layer]
            if remaining < weight_count:
                return global_offset + remaining + weight_count * dimension
            global_offset += dim * weight_count
            remaining -= weight_count
            bias_count = size[layer]
            if remaining < bias_count:
                return global_offset + remaining + bias_count * dimension
            global_offset += dim * bias_count
            remaining -= bias_count
        raise IndexError(local_index)

    para_list = [global_index(local, dimension) for dimension in range(dim) for local in each_list]
    return each_list, para_list


def geometry(
    model: torch.nn.Module,
    weights: torch.Tensor,
    points: torch.Tensor,
    each_list: Sequence[int],
    vendor: SimpleNamespace,
) -> dict[str, torch.Tensor]:
    alpha = model.scaling_par()
    phi, grad_model, grad2_model, phi_grad = model.forward_with_grad(weights, points)
    phi_grad = phi_grad[:, :, :, each_list]
    int_outer, int_prod = vendor.Int2TNN(weights, alpha, phi, alpha, phi, if_sum=False)
    dim, rank = phi.shape[0], phi.shape[1]
    phi_else_i = torch.zeros(dim, rank, rank, dtype=phi.dtype, device=phi.device)
    phi_else_ij = torch.zeros(dim, dim, rank, rank, dtype=phi.dtype, device=phi.device)
    for i in range(dim):
        mask_i = torch.ones(dim, dtype=torch.bool, device=phi.device)
        mask_i[i] = False
        phi_else_i[i] = torch.prod(int_prod[mask_i], dim=0)
        for j in range(i):
            mask_ij = mask_i.clone()
            mask_ij[j] = False
            phi_else_ij[i, j] = torch.prod(int_prod[mask_ij], dim=0)
            phi_else_ij[j, i] = phi_else_ij[i, j]
    return {
        "alpha": alpha,
        "phi": phi,
        "grad_model": grad_model,
        "grad2_model": grad2_model,
        "phi_grad": phi_grad,
        "int_outer": int_outer,
        "phi_else_i": phi_else_i,
        "phi_else_ij": phi_else_ij,
    }


def _solver_seed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def linear_solver_config(
    args: argparse.Namespace, *, tag: str, seed: int | None = None
) -> LinearSolverConfig:
    return LinearSolverConfig(
        backend=args.linear_solver,
        br_local_rank=args.br_local_rank,
        br_preconditioner=args.br_preconditioner,
        br_initial_shift=args.br_initial_shift,
        br_preconditioner_scale=args.br_preconditioner_scale,
        rtol=args.linear_rtol,
        atol=args.linear_atol,
        max_iter=args.linear_max_iter,
        residual_refresh=args.linear_residual_refresh,
        residual_gap_restart=args.linear_gap_restart,
        inverse_iterations=args.br_inverse_iterations,
        accept_inexact=args.linear_accept_inexact,
        seed=_solver_seed(args.seed if seed is None else seed, tag),
    )


def gram_operator(
    geom: Mapping[str, torch.Tensor], weights: torch.Tensor
) -> BurgersGramOperator:
    return BurgersGramOperator(
        weights=weights,
        int_outer=geom["int_outer"],
        phi=geom["phi"],
        phi_grad=geom["phi_grad"],
        phi_else_i=geom["phi_else_i"],
        phi_else_ij=geom["phi_else_ij"],
    )


def solve_gram_system(
    solver: GramSystemSolver,
    right_hand_side: torch.Tensor,
    solver_rcond: float,
    *,
    role: str,
    diagnostics: list[dict[str, Any]],
) -> torch.Tensor:
    rhs = right_hand_side.reshape(-1)
    try:
        solution, row = solver.solve(rhs, solver_rcond, role=role)
    except LinearSolveFailure as exc:
        row = dict(exc.diagnostics)
        row.setdefault("role", role)
        row["status"] = "failed"
        diagnostics.append(row)
        exc.diagnostics["all_step_diagnostics"] = [
            dict(value) for value in diagnostics
        ]
        exc.diagnostics["solver_setup"] = solver.setup_diagnostics()
        raise
    row["status"] = "complete"
    diagnostics.append(row)
    return solution.reshape_as(right_hand_side)


def solve_gram_system_many(
    solver: GramSystemSolver,
    right_hand_sides: Sequence[torch.Tensor],
    solver_rcond: float,
    *,
    roles: Sequence[str],
    diagnostics: list[dict[str, Any]],
) -> list[torch.Tensor]:
    if len(right_hand_sides) != len(roles) or not right_hand_sides:
        raise ValueError("right_hand_sides and roles must have the same nonzero length")
    shapes = [value.shape for value in right_hand_sides]
    matrix = torch.stack([value.reshape(-1) for value in right_hand_sides], dim=1)
    try:
        solutions, rows = solver.solve_many(matrix, solver_rcond, roles=roles)
    except LinearSolveFailure as exc:
        rows = list(exc.diagnostics.get("rhs_diagnostics", []))
        for row in rows:
            row.setdefault("status", "failed")
            diagnostics.append(dict(row))
        if not rows:
            fallback = dict(exc.diagnostics)
            fallback["status"] = "failed"
            diagnostics.append(fallback)
        exc.diagnostics["all_step_diagnostics"] = [
            dict(value) for value in diagnostics
        ]
        exc.diagnostics["solver_setup"] = solver.setup_diagnostics()
        raise
    for row in rows:
        complete = dict(row)
        complete["status"] = "complete"
        diagnostics.append(complete)
    return [solutions[:, index].reshape(shapes[index]) for index in range(len(shapes))]


def defect_objective(
    geom: Mapping[str, torch.Tensor],
    weights: torch.Tensor,
    rcond2: float,
    rcond4: float,
    solver: GramSystemSolver,
    diagnostics: list[dict[str, Any]],
    vendor: SimpleNamespace,
    *,
    tangent_rhs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return pure defect, stabilized defect objective, and tangent velocity."""
    phi = geom["phi"]
    alpha = geom["alpha"]
    phi_grad = geom["phi_grad"]
    grad_model = geom["grad_model"]
    grad2_model = geom["grad2_model"]
    if not math.isclose(rcond2, rcond4, rel_tol=0.0, abs_tol=0.0):
        raise ValueError(
            "the detached defect tangent uses the envelope theorem and therefore "
            "requires rcond2 == rcond4"
        )
    # The tangent minimizes the stabilized inner defect objective.  Solving it
    # without autograd and holding the optimizer fixed in the outer derivative
    # is the envelope-theorem gradient.  Both backends therefore differentiate
    # the same mathematical objective, rather than the steps of a linear solver.
    with torch.no_grad():
        if tangent_rhs is None:
            b = vendor.getb_Burgers(
                weights,
                geom["int_outer"],
                alpha,
                phi,
                phi_grad,
                grad_model,
                grad2_model,
                geom["phi_else_i"],
                geom["phi_else_ij"],
            )
        else:
            b = tangent_rhs.detach().reshape(phi_grad.shape[0], phi_grad.shape[-1])
        tangent = solve_gram_system(
            solver,
            b,
            rcond2,
            role="defect_tangent",
            diagnostics=diagnostics,
        ).detach()
        del b
    dim, rank = phi.shape[0], phi.shape[1]
    phi_prod_cache = torch.einsum("dpkm,dm->dpk", phi_grad, tangent)
    phi_b = phi.repeat(1, dim, 1)
    alpha_b = alpha.repeat(dim)
    for k in range(dim):
        for j in range(rank):
            phi_b[k, k * rank + j] = phi_prod_cache[k, j].clone()
    phi_x12, phi_x22 = phi.clone(), phi.clone()
    phi_x11, phi_x21 = phi.clone(), phi.clone()
    phi_x12[0], phi_x22[1] = grad2_model[0].clone(), grad2_model[1].clone()
    phi_x11[0], phi_x21[1] = grad_model[0].clone(), grad_model[1].clone()
    i2, i3, i4 = vendor.Int2TNN, vendor.Int3TNN, vendor.Int4TNN
    part0 = (
        i2(weights, alpha_b, phi_b, alpha_b, phi_b)
        + 1e-4
        * (
            i2(weights, alpha, phi_x12, alpha, phi_x12)
            + i2(weights, alpha, phi_x22, alpha, phi_x22)
        )
        + i4(weights, alpha, phi, alpha, phi, alpha, phi_x11, alpha, phi_x11)
        + i4(weights, alpha, phi, alpha, phi, alpha, phi_x21, alpha, phi_x21)
    )
    part1 = (
        -1e-2
        * (
            i2(weights, alpha_b, phi_b, alpha, phi_x12)
            + i2(weights, alpha_b, phi_b, alpha, phi_x22)
        )
        + i3(weights, alpha_b, phi_b, alpha, phi_x11, alpha, phi)
        + i3(weights, alpha_b, phi_b, alpha, phi_x21, alpha, phi)
    )
    part2 = -1e-2 * (
        i3(weights, alpha, phi_x12, alpha, phi_x11, alpha, phi)
        + i3(weights, alpha, phi_x12, alpha, phi_x21, alpha, phi)
        + i3(weights, alpha, phi_x22, alpha, phi_x11, alpha, phi)
        + i3(weights, alpha, phi_x22, alpha, phi_x21, alpha, phi)
    )
    part3 = i2(weights, alpha, phi_x12, alpha, phi_x22) * 1e-4 + i4(
        weights, alpha, phi, alpha, phi, alpha, phi_x11, alpha, phi_x21
    )
    pure_defect = part0 + 2 * (part1 + part2 + part3)
    tangent_flat = tangent.reshape(-1)
    stabilized = pure_defect + rcond4 * torch.dot(tangent_flat, tangent_flat)
    return pure_defect, stabilized, tangent_flat


def finite_scalar(name: str, value: torch.Tensor | float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError(f"{name} is non-finite: {result}")
    return result


def final_pure_defect_diagnostic(
    model: torch.nn.Module,
    *,
    device: str | torch.device,
    diagnostic_seed: int = FINAL_DEFECT_DIAGNOSTIC_SEED,
    pd: int = 2500,
    br_local_rank: int | None = None,
    br_preconditioner: str = "stable_nystrom",
    br_initial_shift: float | None = None,
    br_preconditioner_scale: float | None = None,
    num_update: int = 7200,
    rcond: float = 1e-11,
    rcond2: float = 5e-14,
    rcond4: float = 5e-14,
    tol: float = 1e-13,
    mu: float = 1.0,
    rho: float = 10.0,
    linear_solver: str = "br_pcg",
    linear_rtol: float = 1e-10,
    linear_atol: float = 0.0,
    linear_max_iter: int = 1200,
    linear_residual_refresh: int = 10,
    linear_gap_restart: float = 0.1,
    br_inverse_iterations: int = 12,
    linear_accept_inexact: bool = False,
    linear_diagnostics: list[dict[str, Any]] | None = None,
) -> float:
    """Compute the shared final-only defect diagnostic for every optimizer.

    Both Adam/LBFGS and ENGD enter this function only after their final update.
    Resetting all geometry RNGs here makes the sampled coordinates and Nystrom
    basis identical across methods without changing any training update.
    """
    ambient_rng = capture_rng_state()
    try:
        setup_seed(int(diagnostic_seed))
        vendor = _vendor()
        resolved_device = torch.device(device)
        x, weights = vendor.composite_quadrature_1d(
            16,
            0.0,
            2.0 * torch.pi,
            40,
            device=resolved_device,
            dtype=DTYPE,
        )
        each_list, _ = parameter_indices(MODEL_SIZE, DIM, num_update)
        geom = geometry(model, weights, x, each_list, vendor)
        resolved_br_local_rank = pd if br_local_rank is None else br_local_rank
        config = LinearSolverConfig(
            backend=linear_solver,
            br_local_rank=resolved_br_local_rank,
            br_preconditioner=br_preconditioner,
            br_initial_shift=br_initial_shift,
            br_preconditioner_scale=br_preconditioner_scale,
            rtol=linear_rtol,
            atol=linear_atol,
            max_iter=linear_max_iter,
            residual_refresh=linear_residual_refresh,
            residual_gap_restart=linear_gap_restart,
            inverse_iterations=br_inverse_iterations,
            accept_inexact=linear_accept_inexact,
            seed=_solver_seed(int(diagnostic_seed), "final-defect-diagnostic"),
        )
        solver = GramSystemSolver(gram_operator(geom, weights), config)
        rows: list[dict[str, Any]] = []
        pure, _stabilized, _tangent = defect_objective(
            geom,
            weights,
            rcond2,
            rcond4,
            solver,
            rows,
            vendor,
        )
        setup = solver.setup_diagnostics()
        for row in rows:
            row["phase"] = "final_defect_diagnostic"
            row["setup"] = setup
        if linear_diagnostics is not None:
            linear_diagnostics.extend(rows)
        return finite_scalar("final pure defect", pure)
    finally:
        restore_rng_state(ambient_rng)


def line_search(
    model: torch.nn.Module,
    direction: torch.Tensor,
    para_list: Sequence[int],
    num_search: int,
    loss_closure: Any,
) -> tuple[float, float]:
    full_direction = torch.zeros_like(parameters_to_vector(model.parameters()))
    full_direction[list(para_list)] = direction
    vector0 = parameters_to_vector(model.parameters()).detach().clone()
    steps = np.power(0.5, np.linspace(0.0, num_search / 1.5, num_search))
    losses: list[float] = []
    try:
        with torch.no_grad():
            for step in steps:
                vector_to_parameters(vector0 - float(step) * full_direction, model.parameters())
                losses.append(finite_scalar("line-search loss", loss_closure()))
            best = int(np.argmin(losses))
            vector_to_parameters(vector0 - float(steps[best]) * full_direction, model.parameters())
    except BaseException:
        vector_to_parameters(vector0, model.parameters())
        raise
    return float(steps[best]), losses[best]


def _base_metrics(
    model: torch.nn.Module,
    coarse: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    fine: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    vendor: SimpleNamespace,
) -> tuple[torch.Tensor, float, float, float, float]:
    w, x, factors, alpha = coarse
    w_fine, x_fine, factors_fine, alpha_fine = fine
    obloss = fitting_loss(model, w, x, factors, alpha, vendor)
    with torch.no_grad():
        fitloss = fitting_loss(model, w_fine, x_fine, factors_fine, alpha_fine, vendor)
        target_sq = vendor.Int2TNN(
            w_fine, alpha_fine, factors_fine, alpha_fine, factors_fine
        )
        para_norm = torch.linalg.vector_norm(parameters_to_vector(model.parameters())[:-RANK])
    fit_sq = finite_scalar("fit squared L2", fitloss)
    fit_l2 = math.sqrt(max(fit_sq, 0.0))
    relative = math.sqrt(max(fit_sq / finite_scalar("target squared L2", target_sq), 0.0))
    return obloss, fit_sq, fit_l2, relative, finite_scalar("para_norm", para_norm)


def train_iteration(
    model: torch.nn.Module,
    args: argparse.Namespace,
    iteration: int,
    coarse: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    fine: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    vendor: SimpleNamespace,
) -> dict[str, Any]:
    qq = qq_for_iteration(iteration, args.n_opt, args.qq1, args.qq2)
    rcond_fit = rcond_for_iteration(args.rcond, iteration, args.n_opt, args.rho)
    rcond_reg = rcond_for_iteration(args.rcond3, iteration, args.n_opt, args.rho)
    plan = regularization_plan(
        args.use_l2, args.use_defect, iteration, args.n_wd, args.wd, qq
    )
    obloss, fit_sq_l2, fit_l2, fit_rel_l2, para_norm = _base_metrics(
        model, coarse, fine, vendor
    )
    each_list, para_list = parameter_indices(MODEL_SIZE, DIM, args.num_update)
    w, x, factors, alpha_factors = coarse
    geom = geometry(model, w, x, each_list, vendor)
    solver = GramSystemSolver(
        gram_operator(geom, w), linear_solver_config(args, tag=f"train-step:{iteration}")
    )
    linear_diagnostics: list[dict[str, Any]] = []

    pure_defect: torch.Tensor | None = None
    stabilized_defect: torch.Tensor | None = None
    if plan["compute_defect"]:
        pure_defect, stabilized_defect, _ = defect_objective(
            geom,
            w,
            args.rcond2,
            args.rcond4,
            solver,
            linear_diagnostics,
            vendor,
        )

    l2_penalty: torch.Tensor | None = None
    if plan["l2_weight"] > 0.0:
        theta = parameters_to_vector(model.parameters())[:-RANK]
        l2_penalty = 0.5 * plan["l2_weight"] * torch.dot(theta, theta)

    reg_objective: torch.Tensor | None = None
    if stabilized_defect is not None:
        reg_objective = stabilized_defect
    if l2_penalty is not None:
        reg_objective = l2_penalty if reg_objective is None else reg_objective + l2_penalty

    reg_gradient: torch.Tensor | None = None
    if plan["solve_reg_system"]:
        if reg_objective is None:
            raise AssertionError("regularization solve requested without an objective")
        reg_grads = torch.autograd.grad(reg_objective, model.parameters())
        reg_gradient = parameters_to_vector(reg_grads)[list(para_list)]
    fit_grads = torch.autograd.grad(obloss, model.parameters())
    fit_gradient = parameters_to_vector(fit_grads)[list(para_list)]

    with torch.no_grad():
        if reg_gradient is not None and rcond_fit == rcond_reg:
            fit_value, reg_value = solve_gram_system_many(
                solver,
                [
                    fit_gradient.reshape(DIM, args.num_update),
                    reg_gradient.reshape(DIM, args.num_update),
                ],
                rcond_fit,
                roles=["fit_direction", "regularization_direction"],
                diagnostics=linear_diagnostics,
            )
            fit_direction = fit_value.reshape(-1)
            reg_direction = reg_value.reshape(-1)
        else:
            fit_direction = solve_gram_system(
                solver,
                fit_gradient.reshape(DIM, args.num_update),
                rcond_fit,
                role="fit_direction",
                diagnostics=linear_diagnostics,
            ).reshape(-1)
            reg_direction = None
        if reg_gradient is not None and reg_direction is None:
            reg_direction = solve_gram_system(
                solver,
                reg_gradient.reshape(DIM, args.num_update),
                rcond_reg,
                role="regularization_direction",
                diagnostics=linear_diagnostics,
            ).reshape(-1)
        direction, _direction_metrics = combine_directions(fit_direction, reg_direction, qq)
        finite_scalar("combined direction norm", torch.linalg.vector_norm(direction))

    stationary_fit_direction = bool(_direction_metrics["fit_direction_zero"])
    if stationary_fit_direction:
        linear_diagnostics.append(
            {
                "backend": args.linear_solver,
                "role": "combined_direction",
                "status": "stationary_zero_fit_direction",
                "fit_direction_norm": _direction_metrics["fit_direction_norm"],
                "qq": qq,
                "lambda_reg": rcond_fit,
            }
        )

    def loss_closure() -> torch.Tensor:
        return fitting_loss(model, w, x, factors, alpha_factors, vendor)

    if stationary_fit_direction:
        _step_size = 0.0
        _line_loss = finite_scalar("stationary line-search loss", obloss)
    else:
        _step_size, _line_loss = line_search(
            model, direction, para_list, args.num_search, loss_closure
        )
    defect_value = "" if pure_defect is None else finite_scalar("pure defect", pure_defect)
    if stabilized_defect is not None:
        finite_scalar("stabilized defect", stabilized_defect)
    l2_value = "" if l2_penalty is None else finite_scalar("l2 penalty", l2_penalty)
    reg_value = "" if reg_objective is None else finite_scalar("reg objective", reg_objective)
    obloss_value = finite_scalar("obloss", obloss)
    result = {
        "stage": "engd",
        "step": iteration,
        "log_objective": math.log(max(obloss_value, torch.finfo(DTYPE).tiny)),
        "fit_sq_l2": fit_sq_l2,
        "fit_l2": fit_l2,
        "fit_rel_l2": fit_rel_l2,
        "para_norm": para_norm,
        "pure_defect": defect_value,
        "reg_objective": reg_value,
        "l2_penalty": l2_value,
        "qq": qq,
        "rcond": rcond_fit,
    }
    setup = solver.setup_diagnostics()
    for row in linear_diagnostics:
        row["phase"] = "training"
        row["training_step"] = iteration
        row["setup"] = setup
    result["_linear_diagnostics"] = linear_diagnostics
    return result


def final_metrics(
    model: torch.nn.Module,
    args: argparse.Namespace,
    coarse: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    fine: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    vendor: SimpleNamespace,
) -> dict[str, Any]:
    obloss, fit_sq_l2, fit_l2, fit_rel_l2, para_norm = _base_metrics(
        model, coarse, fine, vendor
    )
    linear_diagnostics: list[dict[str, Any]] = []
    pure = final_pure_defect_diagnostic(
        model,
        device=args.device,
        diagnostic_seed=FINAL_DEFECT_DIAGNOSTIC_SEED,
        pd=args.pd,
        br_local_rank=args.br_local_rank,
        br_preconditioner=args.br_preconditioner,
        br_initial_shift=args.br_initial_shift,
        br_preconditioner_scale=args.br_preconditioner_scale,
        num_update=args.num_update,
        rcond=args.rcond,
        rcond2=args.rcond2,
        rcond4=args.rcond4,
        tol=args.tol,
        mu=args.mu,
        rho=args.rho,
        linear_solver=args.linear_solver,
        linear_rtol=args.linear_rtol,
        linear_atol=args.linear_atol,
        linear_max_iter=args.linear_max_iter,
        linear_residual_refresh=args.linear_residual_refresh,
        linear_gap_restart=args.linear_gap_restart,
        br_inverse_iterations=args.br_inverse_iterations,
        linear_accept_inexact=args.linear_accept_inexact,
        linear_diagnostics=linear_diagnostics,
    )
    obloss_value = finite_scalar("final obloss", obloss)
    return {
        "stage": "final",
        "step": args.n_opt,
        "log_objective": math.log(max(obloss_value, torch.finfo(DTYPE).tiny)),
        "fit_sq_l2": fit_sq_l2,
        "fit_l2": fit_l2,
        "fit_rel_l2": fit_rel_l2,
        "para_norm": para_norm,
        "pure_defect": pure,
        "reg_objective": "",
        "l2_penalty": "",
        "qq": 0.0,
        "rcond": rcond_for_iteration(args.rcond, args.n_opt, args.n_opt, args.rho),
        "_linear_diagnostics": linear_diagnostics,
    }


def prepare_run(
    args: argparse.Namespace,
    model: torch.nn.Module,
    contract: Mapping[str, Any],
    digest: str,
) -> tuple[int, float, dict[str, Any], dict[str, Any] | None]:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    complete_path = output_dir / "complete.json"
    if complete_path.exists():
        raise FileExistsError(f"completed run already exists at {output_dir}")

    if args.resume:
        if not manifest_path.is_file():
            raise FileNotFoundError("resume requested but run_manifest.json is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("contract_sha256") != digest:
            raise ValueError("manifest contract does not match resume arguments")
        start_step, elapsed, best_metadata = load_resume_checkpoint(
            model, output_dir, digest, args.device
        )
        if not 0 <= start_step <= args.n_opt:
            raise ValueError(f"invalid resume step {start_step}")
        truncate_history_for_resume(output_dir / "history.csv", start_step)
        ensure_best_state_dict(output_dir, best_metadata)
        provenance = invocation_provenance(getattr(args, "_provenance_argv", None))
        manifest["status"] = "running"
        manifest["resume_count"] = int(manifest.get("resume_count", 0)) + 1
        manifest["resumed_at_utc"] = utc_timestamp()
        manifest["best_checkpoint"] = best_metadata
        manifest.setdefault("best_checkpoint_scope", dict(BEST_CHECKPOINT_SCOPE))
        manifest.setdefault("invocations", []).append(provenance)
        manifest.update(provenance)
        atomic_json_dump(manifest_path, manifest)
        return start_step, elapsed, manifest, best_metadata

    if manifest_path.exists() or (output_dir / "history.csv").exists():
        raise FileExistsError(
            f"refusing to overwrite an existing partial run at {output_dir}; use --resume"
        )
    init_path = args.init_checkpoint.resolve()
    if not init_path.is_file():
        raise FileNotFoundError(init_path)
    load_raw_initial_checkpoint(model, init_path, args.device)
    initial_state_path = output_dir / "checkpoints" / "initial_state_dict.pt"
    atomic_torch_save(initial_state_path, pure_state_dict(model))
    provenance = invocation_provenance(getattr(args, "_provenance_argv", None))
    manifest = {
        "format_version": 1,
        "kind": "burgers_engd_run",
        "artifact_kind": "training",
        "run_id": contract["run_id"],
        "method": contract["method"],
        "seed": contract["seed"],
        "status": "running",
        "created_at_utc": utc_timestamp(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "contract": contract,
        "contract_sha256": digest,
        "initial_checkpoint": str(init_path),
        "initial_checkpoint_sha256": file_sha256(init_path),
        "initial_state_dict": "checkpoints/initial_state_dict.pt",
        "initial_state_dict_sha256": file_sha256(initial_state_path),
        "vendor_source": str(VENDOR_DIR),
        "linear_solver_diagnostics": "linear_solves.jsonl",
        "linear_solver_provenance": linear_solver_config(
            args, tag="manifest"
        ).manifest(),
        "trainer": str(Path(__file__).resolve()),
        "best_checkpoint_scope": dict(BEST_CHECKPOINT_SCOPE),
        "best_checkpoint": None,
        "invocations": [provenance],
        "resume_count": 0,
        **provenance,
    }
    atomic_json_dump(manifest_path, manifest)
    save_checkpoint(output_dir, model, 0, digest, 0.0, numbered=True)
    return 0, 0.0, manifest, None


def run(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    setup_seed(args.seed)
    vendor = _vendor()
    model = vendor.NEWTNN(DIM, MODEL_SIZE, vendor.TNN_Sin, scaling=True).to(
        dtype=DTYPE, device=args.device
    )
    contract = training_contract(args)
    digest = contract_hash(contract)
    start_step, elapsed_before, manifest, best_metadata = prepare_run(
        args, model, contract, digest
    )
    output_dir = args.output_dir.resolve()
    history = HistoryWriter(output_dir / "history.csv", resume=args.resume)
    linear_history = LinearDiagnosticsWriter(
        output_dir / "linear_solves.jsonl",
        resume=args.resume,
        step_completed=start_step,
    )
    started = time.monotonic()
    try:
        a, b = 0.0, 2 * torch.pi
        x, w = vendor.composite_quadrature_1d(
            16, a, b, 40, device=args.device, dtype=DTYPE
        )
        x_fine, w_fine = vendor.composite_quadrature_1d(
            16, a, b, 200, device=args.device, dtype=DTYPE
        )
        factors, alpha_factors = target_factors(x)
        factors_fine, alpha_factors_fine = target_factors(x_fine)
        coarse = (w, x, factors, alpha_factors)
        fine = (w_fine, x_fine, factors_fine, alpha_factors_fine)

        committed_state = pure_state_dict(model)
        committed_rng = capture_rng_state()
        committed_step = start_step
        committed_elapsed = elapsed_before

        for iteration in range(start_step, args.n_opt):
            row = train_iteration(model, args, iteration, coarse, fine, vendor)
            linear_history.extend(row.pop("_linear_diagnostics", []))
            row["wall_seconds"] = elapsed_before + time.monotonic() - started
            history.append(row)
            completed = iteration + 1
            committed_state = pure_state_dict(model)
            committed_rng = capture_rng_state()
            committed_step = completed
            committed_elapsed = float(row["wall_seconds"])
            if completed % args.checkpoint_every == 0 or completed == args.n_opt:
                _post_objective, post_fit_sq, post_fit_l2, post_fit_rel, post_para_norm = (
                    _base_metrics(model, coarse, fine, vendor)
                )
                best_metadata, is_new_best = checkpoint_best_candidate(
                    best_metadata,
                    stage="engd",
                    step_completed=completed,
                    wall_seconds=float(row["wall_seconds"]),
                    metrics={
                        "fit_sq_l2": post_fit_sq,
                        "fit_l2": post_fit_l2,
                        "fit_rel_l2": post_fit_rel,
                        "para_norm": post_para_norm,
                    },
                )
                save_checkpoint(
                    output_dir,
                    model,
                    completed,
                    digest,
                    float(row["wall_seconds"]),
                    best_metadata=best_metadata,
                    numbered=True,
                )
                if is_new_best:
                    ensure_best_state_dict(output_dir, best_metadata, model=model)
                manifest["best_checkpoint"] = best_metadata
                manifest["updated_at"] = utc_timestamp()
                atomic_json_dump(output_dir / "run_manifest.json", manifest)
            print(
                f"step={iteration} fit_sq_l2={row['fit_sq_l2']:.6e} "
                f"para_norm={row['para_norm']:.6e} defect={row['pure_defect'] or 'NA'}",
                flush=True,
            )

        final = final_metrics(model, args, coarse, fine, vendor)
        linear_history.extend(final.pop("_linear_diagnostics", []))
        final["wall_seconds"] = elapsed_before + time.monotonic() - started
        history.append(final)
        final_state_path = output_dir / "checkpoints" / "final_state_dict.pt"
        atomic_torch_save(final_state_path, pure_state_dict(model))
        final_payload = checkpoint_payload(
            model,
            args.n_opt,
            digest,
            float(final["wall_seconds"]),
            best_metadata=best_metadata,
        )
        atomic_torch_save(output_dir / "checkpoints" / "resume_latest.pt", final_payload)
        final_checkpoint_sha256 = file_sha256(final_state_path)
        manifest.update(
            {
                "status": "complete",
                "finished_at": utc_timestamp(),
                "final_checkpoint": "checkpoints/final_state_dict.pt",
                "final_checkpoint_sha256": final_checkpoint_sha256,
                "best_checkpoint": best_metadata,
                "best_state_dict": "checkpoints/best_state_dict.pt",
                "best_state_dict_sha256": file_sha256(
                    output_dir / "checkpoints" / "best_state_dict.pt"
                ),
                "final_metrics": {
                    key: final[key]
                    for key in (
                        "log_objective",
                        "fit_sq_l2",
                        "fit_l2",
                        "fit_rel_l2",
                        "para_norm",
                        "pure_defect",
                    )
                },
            }
        )
        atomic_json_dump(output_dir / "run_manifest.json", manifest)
        # This sentinel is written last.  Its existence is the only completion
        # criterion used by selectors and plotting code.
        atomic_json_dump(
            output_dir / "complete.json",
            completion_payload(
                run_id=contract["run_id"],
                contract_digest=digest,
                n_opt=args.n_opt,
                finished_at=manifest["finished_at"],
                history_rows=history.rows,
                final_checkpoint_sha256=final_checkpoint_sha256,
                final_metrics_value=manifest["final_metrics"],
            ),
        )
    except BaseException as exc:
        if isinstance(exc, LinearSolveFailure):
            diagnostic = dict(exc.diagnostics)
            diagnostic.setdefault("status", "failed")
            if "iteration" in locals():
                diagnostic.setdefault("training_step", int(iteration))
            diagnostic.setdefault("phase", "training_or_final_diagnostic")
            linear_history.append(diagnostic)
        if "committed_state" in locals():
            model.load_state_dict(committed_state, strict=True)
            restore_rng_state(committed_rng)
            emergency = checkpoint_payload(
                model,
                int(committed_step),
                digest,
                float(committed_elapsed),
                best_metadata=best_metadata,
            )
            atomic_torch_save(
                output_dir / "checkpoints" / "resume_emergency.pt", emergency
            )
            atomic_torch_save(
                output_dir / "checkpoints" / "resume_latest.pt", emergency
            )
            atomic_torch_save(
                output_dir / "checkpoints" / "emergency_state_dict.pt",
                pure_state_dict(model),
            )
            manifest["emergency_checkpoint"] = "checkpoints/resume_emergency.pt"
            manifest["emergency_step_completed"] = int(committed_step)
        manifest["status"] = "failed"
        manifest["failed_at_utc"] = utc_timestamp()
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json_dump(output_dir / "run_manifest.json", manifest)
        raise
    finally:
        history.close()
        linear_history.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if argv is not None:
        args._provenance_argv = [str(Path(__file__).resolve()), *map(str, argv)]
    print("===> Config:")
    print(json.dumps(training_contract(args), indent=2, sort_keys=True))
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
