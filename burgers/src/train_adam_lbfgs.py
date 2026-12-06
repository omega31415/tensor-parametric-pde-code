#!/usr/bin/env python3
"""Retrain a q3 Burgers initial condition with Adam and two LBFGS stages."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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

if str(Q3_DIR) not in sys.path:
    sys.path.insert(0, str(Q3_DIR))

from integration import Int2TNN  # noqa: E402
from quadrature import composite_quadrature_1d  # noqa: E402
from provenance import canonical_sha256, runtime_provenance  # noqa: E402
from train_engd import (  # noqa: E402
    FINAL_DEFECT_DIAGNOSTIC_SEED,
    capture_rng_state,
    final_pure_defect_diagnostic,
    restore_rng_state,
)


BEST_CHECKPOINT_SCOPE = {
    "states": "periodic resume checkpoints and all stage boundaries",
    "metric": "abs(fit_sq_l2)",
    "excludes": "non-checkpoint optimizer states",
    "artifact": "checkpoints/best_state_dict.pt",
}
FINAL_DEFECT_CONTRACT = {
    "diagnostic_seed": FINAL_DEFECT_DIAGNOSTIC_SEED,
    "quadrature_order": 16,
    "quadrature_partitions": 40,
    "pd": 2500,
    "num_update": 7200,
    "rcond": 1e-11,
    "rcond2": 5e-14,
    "rcond4": 5e-14,
    "tol": 1e-13,
    "mu": 1.0,
    "rho": 10.0,
}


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
    "global_step",
    "grad_norm",
    "lr",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pure_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def optimizer_contract(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "adam": {
            "class": "torch.optim.Adam",
            "steps": args.adam_steps,
            "lr": args.adam_lr,
            "betas": [0.9, 0.999],
        },
        "lbfgs_1": {
            "class": "torch.optim.LBFGS",
            "steps": args.lbfgs_stage_steps,
            "lr": args.lbfgs_lr_1,
            "max_iter": args.lbfgs_max_iter,
        },
        "lbfgs_2": {
            "class": "torch.optim.LBFGS",
            "steps": args.lbfgs_stage_steps,
            "lr": args.lbfgs_lr_2,
            "max_iter": args.lbfgs_max_iter,
        },
        "lbfgs_tolerance_grad": args.lbfgs_tolerance_grad,
        "lbfgs_tolerance_change": args.lbfgs_tolerance_change,
        "loss": "log(clamp(raw_squared_l2, min=log_epsilon))",
        "log_epsilon": args.log_epsilon,
        "quadrature": {
            "order": args.quadrature_order,
            "partitions": args.quadrature_partitions,
        },
        "checkpoint_intervals": {
            "adam": args.adam_checkpoint_every,
            "lbfgs_outer": args.lbfgs_checkpoint_every,
        },
        "device": args.device,
        "final_defect_linear_solver": {
            "backend": args.linear_solver,
            "br_local_rank": FINAL_DEFECT_CONTRACT["pd"],
            "rtol": args.linear_rtol,
            "atol": args.linear_atol,
            "max_iter": args.linear_max_iter,
            "residual_refresh": args.linear_residual_refresh,
            "residual_gap_restart": args.linear_gap_restart,
            "inverse_iterations": args.br_inverse_iterations,
            "direct_implementation": "torch.linalg.solve",
        },
    }


def invocation_provenance(argv: Sequence[str] | None = None) -> dict[str, Any]:
    provenance = runtime_provenance(entrypoint=Path(__file__).resolve(), argv=argv)
    provenance["trainer_sha256"] = provenance["entrypoint_sha256"]
    return provenance


def build_target(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the four-term separable representation used by q3/bic_ab."""
    target = torch.zeros((2, 4, x.numel()), dtype=x.dtype, device=x.device)
    target[0, 0], target[1, 0] = torch.exp(3 * torch.sin(x)), torch.exp(torch.sin(x))
    target[0, 1], target[1, 1] = torch.exp(-3 * torch.sin(x)), torch.exp(torch.sin(x))
    target[0, 2], target[1, 2] = torch.exp(3 * torch.sin(x)), torch.exp(-torch.sin(x))
    target[0, 3], target[1, 3] = torch.exp(-3 * torch.sin(x)), torch.exp(-torch.sin(x))
    alpha = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=x.dtype, device=x.device) * 0.01
    return target.detach(), alpha


def raw_squared_l2(
    model: torch.nn.Module,
    weights: torch.Tensor,
    points: torch.Tensor,
    target: torch.Tensor,
    target_alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic squared L2 error and target norm; no absolute-value rewrite."""
    phi = model(weights, points)
    alpha = model.scaling_par()
    model_norm_sq = Int2TNN(weights, alpha, phi, alpha, phi)
    cross = Int2TNN(weights, target_alpha, target, alpha, phi)
    target_norm_sq = Int2TNN(weights, target_alpha, target, target_alpha, target)
    return model_norm_sq - 2.0 * cross + target_norm_sq, target_norm_sq


def log_clamped_squared_l2(raw_sq_l2: torch.Tensor, epsilon: float) -> torch.Tensor:
    """The contracted training objective: log(clamp(raw squared L2))."""
    return torch.log(torch.clamp(raw_sq_l2, min=epsilon))


def tensor_metrics(
    model: torch.nn.Module,
    weights: torch.Tensor,
    points: torch.Tensor,
    target: torch.Tensor,
    target_alpha: torch.Tensor,
    epsilon: float,
) -> dict[str, float]:
    with torch.no_grad():
        raw, target_sq = raw_squared_l2(model, weights, points, target, target_alpha)
        clamped_nonnegative = torch.clamp(raw, min=0.0)
        l2 = torch.sqrt(clamped_nonnegative)
        relative = l2 / torch.sqrt(torch.clamp(target_sq, min=epsilon))
        objective = log_clamped_squared_l2(raw, epsilon)
        # ENGD's historical para_norm excludes the final rank scaling vector;
        # use the same definition so cross-optimizer selection is meaningful.
        parameter_vector = parameters_to_vector(model.parameters())
        parameter_norm = torch.linalg.vector_norm(parameter_vector[: -int(MODEL_SPEC["rank"])])
    return {
        "log_objective": float(objective.item()),
        "fit_sq_l2": float(raw.item()),
        "fit_l2": float(l2.item()),
        "fit_rel_l2": float(relative.item()),
        "para_norm": float(parameter_norm.item()),
    }


def gradient_norm(model: torch.nn.Module) -> float:
    pieces = [parameter.grad.detach().reshape(-1) for parameter in model.parameters() if parameter.grad is not None]
    if not pieces:
        return math.nan
    return float(torch.linalg.vector_norm(torch.cat(pieces)).item())


class HistoryWriter:
    def __init__(self, path: Path, append: bool) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists() and path.stat().st_size > 0
        self.handle = path.open("a" if append else "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        if not (append and existed):
            self.writer.writeheader()
            self.handle.flush()

    def write(self, row: Mapping[str, Any]) -> None:
        complete = {field: row.get(field, "") for field in HISTORY_FIELDS}
        self.writer.writerow(complete)
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def truncate_history_for_resume(path: Path, global_step: int) -> None:
    """Atomically roll history back to the resume checkpoint commit."""
    if global_step < 0:
        raise ValueError("resume global_step must be non-negative")
    if not path.is_file():
        if global_step == 0:
            return
        raise FileNotFoundError(f"history is missing for checkpoint global_step={global_step}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HISTORY_FIELDS:
            raise ValueError("history.csv schema does not match the Adam/LBFGS trainer")
        retained: list[dict[str, str]] = []
        observed: set[int] = set()
        for row in reader:
            if row.get("stage") == "final":
                continue
            try:
                row_global_step = int(row["global_step"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("history row has an invalid global_step") from exc
            if row_global_step <= global_step:
                if row_global_step in observed:
                    raise ValueError(f"history has duplicate committed global_step {row_global_step}")
                observed.add(row_global_step)
                retained.append(row)
    if observed != set(range(1, global_step + 1)):
        raise ValueError(
            f"history does not contain the exact prefix through global_step {global_step}"
        )
    retained.sort(key=lambda row: int(row["global_step"]))
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(retained)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def best_checkpoint_candidate(
    current: Mapping[str, Any] | None,
    *,
    model: torch.nn.Module,
    stage: str,
    step: int,
    global_step: int,
    wall_seconds: float,
    metrics: Mapping[str, float],
) -> tuple[dict[str, Any], bool]:
    fit_sq = float(metrics["fit_sq_l2"])
    score = abs(fit_sq)
    if not math.isfinite(score):
        raise FloatingPointError(f"checkpoint fit_sq_l2 is non-finite: {fit_sq}")
    if current is not None and score >= float(current["score"]):
        return dict(current), False
    return (
        {
            "stage": stage,
            "step": int(step),
            "global_step": int(global_step),
            "wall_seconds": float(wall_seconds),
            "score": score,
            "metric": "abs(fit_sq_l2)",
            "fit_sq_l2": fit_sq,
            "fit_l2": float(metrics["fit_l2"]),
            "fit_rel_l2": float(metrics["fit_rel_l2"]),
            "para_norm": float(metrics["para_norm"]),
            "source_checkpoint": f"checkpoints/resume_{stage}_step_{step:06d}.pt",
            "artifact": "checkpoints/best_state_dict.pt",
            "model_state_sha256": state_dict_sha256(pure_state_dict(model)),
        },
        True,
    )


def ensure_best_state_dict(
    checkpoints: Path,
    best_metadata: Mapping[str, Any] | None,
    *,
    model: torch.nn.Module | None = None,
) -> None:
    if best_metadata is None:
        return
    destination = checkpoints / "best_state_dict.pt"
    if model is not None:
        state = pure_state_dict(model)
    else:
        state = load_best_source_state(checkpoints, best_metadata)
    if state_dict_sha256(state) != best_metadata["model_state_sha256"]:
        raise ValueError("best checkpoint state hash does not match best metadata")
    atomic_torch_save(state, destination)


def load_best_source_state(
    checkpoints: Path, best_metadata: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    source = checkpoints.parent / str(best_metadata["source_checkpoint"])
    if not source.is_file():
        raise FileNotFoundError(f"best source checkpoint is missing: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    state = dict(extract_model_state_dict(payload))
    if state_dict_sha256(state) != best_metadata.get("model_state_sha256"):
        raise ValueError("best source checkpoint state hash does not match best metadata")
    return state


def save_stage_boundary(model: torch.nn.Module, checkpoints: Path, stage: str) -> Path:
    path = checkpoints / f"{stage}_final_state_dict.pt"
    atomic_torch_save(pure_state_dict(model), path)
    return path


def ensure_stage_boundary(checkpoints: Path, stage: str, total_steps: int) -> Path:
    destination = checkpoints / f"{stage}_final_state_dict.pt"
    if destination.is_file():
        return destination
    source = checkpoints / f"resume_{stage}_step_{total_steps:06d}.pt"
    if not source.is_file():
        raise FileNotFoundError(f"stage boundary source checkpoint is missing: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    atomic_torch_save(dict(extract_model_state_dict(payload)), destination)
    return destination


def checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stage: str,
    step: int,
    global_step: int,
    run_id: str,
    seed: int,
    wall_seconds: float,
    args: argparse.Namespace,
    initial_checkpoint_sha256: str,
    optimizer_contract_sha256: str,
    best_metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "artifact_kind": "training",
        "run_id": run_id,
        "method": "adam_lbfgs",
        "seed": int(seed),
        "stage": stage,
        "step": int(step),
        "global_step": int(global_step),
        "wall_seconds": float(wall_seconds),
        "model_spec": dict(MODEL_SPEC),
        "model_state_dict": pure_state_dict(model),
        "optimizer_class": type(optimizer).__name__,
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": capture_rng_state(),
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "optimizer_contract_sha256": optimizer_contract_sha256,
        "best_checkpoint": None if best_metadata is None else dict(best_metadata),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "saved_at": utc_now(),
    }


def save_resume_checkpoint(
    checkpoints: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stage: str,
    step: int,
    global_step: int,
    run_id: str,
    seed: int,
    wall_seconds: float,
    args: argparse.Namespace,
    initial_checkpoint_sha256: str,
    optimizer_contract_sha256: str,
    best_metadata: Mapping[str, Any] | None,
) -> Path:
    path = checkpoints / f"resume_{stage}_step_{step:06d}.pt"
    payload = checkpoint_payload(
        model,
        optimizer,
        stage,
        step,
        global_step,
        run_id,
        seed,
        wall_seconds,
        args,
        initial_checkpoint_sha256,
        optimizer_contract_sha256,
        best_metadata,
    )
    # The numbered checkpoint is the durable source referenced by best
    # metadata. latest_resume is replaced only after that source exists.
    atomic_torch_save(payload, path)
    atomic_torch_save(payload, checkpoints / "latest_resume.pt")
    return path


def optimizer_objective(
    model: torch.nn.Module,
    weights: torch.Tensor,
    points: torch.Tensor,
    target: torch.Tensor,
    target_alpha: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    raw, _ = raw_squared_l2(model, weights, points, target, target_alpha)
    return log_clamped_squared_l2(raw, epsilon)


def run_adam_stage(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Adam,
    start_step: int,
    global_step: int,
    args: argparse.Namespace,
    quadrature: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    history: HistoryWriter,
    checkpoints: Path,
    run_id: str,
    seed: int,
    initial_checkpoint_sha256: str,
    optimizer_contract_sha256: str,
    best_metadata: Mapping[str, Any] | None,
    start_clock: float,
    wall_offset: float,
) -> tuple[int, dict[str, Any] | None]:
    points, weights, target, target_alpha = quadrature
    for step in range(start_step + 1, args.adam_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        objective = optimizer_objective(model, weights, points, target, target_alpha, args.log_epsilon)
        objective.backward()
        pre_step_grad_norm = gradient_norm(model)
        optimizer.step()
        global_step += 1
        post = tensor_metrics(model, weights, points, target, target_alpha, args.log_epsilon)
        wall = wall_offset + time.monotonic() - start_clock
        history.write(
            {
                **post,
                "stage": "adam",
                "step": step,
                "global_step": global_step,
                "wall_seconds": wall,
                "pure_defect": "",
                "reg_objective": "",
                "l2_penalty": "",
                "qq": "",
                "rcond": "",
                "grad_norm": pre_step_grad_norm,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if step % args.adam_checkpoint_every == 0 or step == args.adam_steps:
            best_metadata, is_new_best = best_checkpoint_candidate(
                best_metadata,
                model=model,
                stage="adam",
                step=step,
                global_step=global_step,
                wall_seconds=wall,
                metrics=post,
            )
            save_resume_checkpoint(
                checkpoints,
                model,
                optimizer,
                "adam",
                step,
                global_step,
                run_id,
                seed,
                wall,
                args,
                initial_checkpoint_sha256,
                optimizer_contract_sha256,
                best_metadata,
            )
            if is_new_best:
                ensure_best_state_dict(checkpoints, best_metadata, model=model)
        if step == 1 or step % args.print_every == 0 or step == args.adam_steps:
            print(f"adam {step}/{args.adam_steps} log={post['log_objective']:.6e} fit={post['fit_sq_l2']:.6e}", flush=True)
    return global_step, best_metadata


def run_lbfgs_stage(
    *,
    stage: str,
    total_steps: int,
    lr: float,
    model: torch.nn.Module,
    optimizer: torch.optim.LBFGS,
    start_step: int,
    global_step: int,
    args: argparse.Namespace,
    quadrature: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    history: HistoryWriter,
    checkpoints: Path,
    run_id: str,
    seed: int,
    initial_checkpoint_sha256: str,
    optimizer_contract_sha256: str,
    best_metadata: Mapping[str, Any] | None,
    start_clock: float,
    wall_offset: float,
) -> tuple[int, dict[str, Any] | None]:
    points, weights, target, target_alpha = quadrature
    for group in optimizer.param_groups:
        group["lr"] = lr
    for step in range(start_step + 1, total_steps + 1):
        closure_grad_norm = math.nan

        def closure() -> torch.Tensor:
            nonlocal closure_grad_norm
            optimizer.zero_grad(set_to_none=True)
            value = optimizer_objective(model, weights, points, target, target_alpha, args.log_epsilon)
            value.backward()
            closure_grad_norm = gradient_norm(model)
            return value

        optimizer.step(closure)
        global_step += 1
        post = tensor_metrics(model, weights, points, target, target_alpha, args.log_epsilon)
        wall = wall_offset + time.monotonic() - start_clock
        history.write(
            {
                **post,
                "stage": stage,
                "step": step,
                "global_step": global_step,
                "wall_seconds": wall,
                "pure_defect": "",
                "reg_objective": "",
                "l2_penalty": "",
                "qq": "",
                "rcond": "",
                "grad_norm": closure_grad_norm,
                "lr": lr,
            }
        )
        if step % args.lbfgs_checkpoint_every == 0 or step == total_steps:
            best_metadata, is_new_best = best_checkpoint_candidate(
                best_metadata,
                model=model,
                stage=stage,
                step=step,
                global_step=global_step,
                wall_seconds=wall,
                metrics=post,
            )
            save_resume_checkpoint(
                checkpoints,
                model,
                optimizer,
                stage,
                step,
                global_step,
                run_id,
                seed,
                wall,
                args,
                initial_checkpoint_sha256,
                optimizer_contract_sha256,
                best_metadata,
            )
            if is_new_best:
                ensure_best_state_dict(checkpoints, best_metadata, model=model)
        if step == 1 or step % args.print_every == 0 or step == total_steps:
            print(f"{stage} {step}/{total_steps} log={post['log_objective']:.6e} fit={post['fit_sq_l2']:.6e}", flush=True)
    return global_step, best_metadata


def validate_resume(
    checkpoint: Mapping[str, Any],
    *,
    expected_run_id: str,
    expected_seed: int,
    expected_initial_checkpoint_sha256: str,
    expected_optimizer_contract_sha256: str,
    args: argparse.Namespace,
) -> None:
    if checkpoint.get("format_version") != 1:
        raise ValueError("resume checkpoint has an unsupported format_version")
    if checkpoint.get("method") != "adam_lbfgs":
        raise ValueError("resume checkpoint is not an adam_lbfgs run")
    stage = checkpoint.get("stage")
    if stage not in {"adam", "lbfgs_1", "lbfgs_2"}:
        raise ValueError(f"unsupported resume stage: {stage!r}")
    expected_values = {
        "run_id": expected_run_id,
        "seed": int(expected_seed),
        "model_spec": dict(MODEL_SPEC),
        "initial_checkpoint_sha256": expected_initial_checkpoint_sha256,
        "optimizer_contract_sha256": expected_optimizer_contract_sha256,
    }
    for key, expected in expected_values.items():
        if checkpoint.get(key) != expected:
            raise ValueError(f"resume checkpoint {key} does not match the requested run")
    step = int(checkpoint.get("step", -1))
    global_step = int(checkpoint.get("global_step", -1))
    if stage == "adam":
        total = args.adam_steps
        expected_global_step = step
        expected_optimizer = "Adam"
    elif stage == "lbfgs_1":
        total = args.lbfgs_stage_steps
        expected_global_step = args.adam_steps + step
        expected_optimizer = "LBFGS"
    else:
        total = args.lbfgs_stage_steps
        expected_global_step = args.adam_steps + args.lbfgs_stage_steps + step
        expected_optimizer = "LBFGS"
    if not 1 <= step <= total:
        raise ValueError(f"resume checkpoint step {step} is outside stage {stage}")
    if global_step != expected_global_step:
        raise ValueError("resume checkpoint global_step is inconsistent with stage and step")
    if checkpoint.get("optimizer_class") != expected_optimizer:
        raise ValueError("resume checkpoint optimizer class is inconsistent with its stage")
    if not isinstance(checkpoint.get("rng_state"), Mapping):
        raise ValueError("resume checkpoint is missing RNG state")
    best = checkpoint.get("best_checkpoint")
    if best is not None and not isinstance(best, Mapping):
        raise ValueError("resume checkpoint has invalid best metadata")


def validate_resume_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_run_id: str,
    expected_seed: int,
    expected_initial_checkpoint_sha256: str,
    expected_optimizer_contract_sha256: str,
) -> None:
    expected_values = {
        "format_version": 1,
        "run_id": expected_run_id,
        "method": "adam_lbfgs",
        "seed": int(expected_seed),
        "model_spec": dict(MODEL_SPEC),
        "initial_checkpoint_sha256": expected_initial_checkpoint_sha256,
        "optimizer_contract_sha256": expected_optimizer_contract_sha256,
    }
    for key, expected in expected_values.items():
        if manifest.get(key) != expected:
            raise ValueError(f"run manifest {key} does not match the requested resume")
    if manifest.get("status") == "complete":
        raise FileExistsError("a manifest marked complete cannot be resumed")
    if not isinstance(manifest.get("invocations"), list):
        raise ValueError("run manifest is missing its invocation provenance list")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quadrature-order", type=int, default=16)
    parser.add_argument("--quadrature-partitions", type=int, default=40)
    parser.add_argument("--adam-steps", type=int, default=50_000)
    parser.add_argument("--adam-lr", type=float, default=5e-3)
    parser.add_argument("--adam-checkpoint-every", type=int, default=1_000)
    parser.add_argument("--lbfgs-stage-steps", type=int, default=10_000)
    parser.add_argument("--lbfgs-lr-1", type=float, default=1e-1)
    parser.add_argument("--lbfgs-lr-2", type=float, default=1e-2)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--lbfgs-checkpoint-every", type=int, default=100)
    parser.add_argument("--lbfgs-tolerance-grad", type=float, default=1e-18)
    parser.add_argument("--lbfgs-tolerance-change", type=float, default=1e-18)
    parser.add_argument("--log-epsilon", type=float, default=torch.finfo(torch.float64).tiny)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument(
        "--linear-solver", choices=["br_pcg", "direct"], default="br_pcg"
    )
    parser.add_argument("--linear-rtol", type=float, default=1e-10)
    parser.add_argument("--linear-atol", type=float, default=0.0)
    parser.add_argument("--linear-max-iter", type=int, default=1200)
    parser.add_argument("--linear-residual-refresh", type=int, default=10)
    parser.add_argument("--linear-gap-restart", type=float, default=0.1)
    parser.add_argument("--br-inverse-iterations", type=int, default=12)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive_ints = {
        "adam_steps": args.adam_steps,
        "adam_checkpoint_every": args.adam_checkpoint_every,
        "lbfgs_stage_steps": args.lbfgs_stage_steps,
        "lbfgs_max_iter": args.lbfgs_max_iter,
        "lbfgs_checkpoint_every": args.lbfgs_checkpoint_every,
        "print_every": args.print_every,
        "quadrature_order": args.quadrature_order,
        "quadrature_partitions": args.quadrature_partitions,
        "linear_max_iter": args.linear_max_iter,
        "linear_residual_refresh": args.linear_residual_refresh,
    }
    for name, value in positive_ints.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if args.adam_lr != 5e-3:
        raise ValueError("contract requires torch.optim.Adam lr=5e-3")
    if args.log_epsilon <= 0:
        raise ValueError("log_epsilon must be positive")
    if args.linear_rtol < 0 or args.linear_atol < 0:
        raise ValueError("linear solver tolerances must be non-negative")
    if not 0.0 < args.linear_gap_restart <= 1.0:
        raise ValueError("linear_gap_restart must be in (0, 1]")
    if args.br_inverse_iterations < 0:
        raise ValueError("br_inverse_iterations must be non-negative")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)
    output_dir = args.output_dir.resolve()
    checkpoints = output_dir / "checkpoints"
    history_path = output_dir / "history.csv"
    complete_path = output_dir / "complete.json"
    manifest_path = output_dir / "run_manifest.json"
    initial_state_path = checkpoints / "initial_state_dict.pt"
    if complete_path.exists():
        raise FileExistsError(f"completed output already exists: {complete_path}")

    device = resolve_device(args.device)
    initial_payload = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
    seed = int(args.seed if args.seed is not None else (initial_payload.get("seed", 0) if isinstance(initial_payload, Mapping) else 0))
    seed_everything(seed)
    run_id = args.run_id or f"adam_lbfgs_seed{seed}"
    initial_checkpoint_sha = file_sha256(args.initial_checkpoint)
    optimizer_contract_value = optimizer_contract(args)
    optimizer_contract_sha = canonical_sha256(optimizer_contract_value)
    effective_argv = (
        None if argv is None else [str(Path(__file__).resolve()), *map(str, argv)]
    )
    provenance = invocation_provenance(effective_argv)

    model = build_model(device)
    resume_payload: Mapping[str, Any] | None = None
    prior_manifest: dict[str, Any] = {}
    best_metadata: dict[str, Any] | None = None
    if args.resume is not None:
        if not manifest_path.is_file():
            raise FileNotFoundError("resume requested but run_manifest.json is missing")
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not isinstance(loaded, Mapping):
            raise ValueError("resume checkpoint must be a mapping")
        validate_resume(
            loaded,
            expected_run_id=run_id,
            expected_seed=seed,
            expected_initial_checkpoint_sha256=initial_checkpoint_sha,
            expected_optimizer_contract_sha256=optimizer_contract_sha,
            args=args,
        )
        validate_resume_manifest(
            prior_manifest,
            expected_run_id=run_id,
            expected_seed=seed,
            expected_initial_checkpoint_sha256=initial_checkpoint_sha,
            expected_optimizer_contract_sha256=optimizer_contract_sha,
        )
        resume_payload = loaded
        best_value = loaded.get("best_checkpoint")
        best_metadata = None if best_value is None else dict(best_value)
        if best_metadata is not None:
            # Validate the source before the first resume-side write.
            load_best_source_state(checkpoints, best_metadata)
        if not initial_state_path.is_file():
            raise FileNotFoundError("pure initial_state_dict.pt is missing")
        initial_state_sha = file_sha256(initial_state_path)
        if prior_manifest.get("initial_state_dict_sha256") != initial_state_sha:
            raise ValueError("pure initial state hash does not match the run manifest")
        model.load_state_dict(extract_model_state_dict(loaded), strict=True)
        truncate_history_for_resume(history_path, int(loaded["global_step"]))
        restore_rng_state(loaded["rng_state"])
        ensure_best_state_dict(checkpoints, best_metadata)
    else:
        if manifest_path.exists() or history_path.exists() or (
            checkpoints.exists() and any(checkpoints.iterdir())
        ):
            raise FileExistsError(
                f"refusing to overwrite a partial run at {output_dir}; use --resume"
            )
        model.load_state_dict(extract_model_state_dict(initial_payload), strict=True)
        checkpoints.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(pure_state_dict(model), initial_state_path)
        initial_state_sha = file_sha256(initial_state_path)

    checkpoints.mkdir(parents=True, exist_ok=True)

    invocations = list(prior_manifest.get("invocations", []))
    invocations.append(provenance)
    resume_events = list(prior_manifest.get("resume_events", []))
    if args.resume is not None:
        resume_events.append(
            {
                "checkpoint": str(args.resume.resolve()),
                "checkpoint_sha256": file_sha256(args.resume),
                "resumed_at": utc_now(),
                "global_step": int(resume_payload["global_step"]),
            }
        )

    x, w = composite_quadrature_1d(
        args.quadrature_order,
        0.0,
        2.0 * torch.pi,
        args.quadrature_partitions,
        dtype=torch.float64,
        device=device,
    )
    target, target_alpha = build_target(x)
    quadrature = (x, w, target, target_alpha)
    manifest: dict[str, Any] = {
        **prior_manifest,
        "format_version": 1,
        "run_id": run_id,
        "method": "adam_lbfgs",
        "status": "running",
        "started_at": prior_manifest.get("started_at", utc_now()),
        "updated_at": utc_now(),
        "seed": seed,
        "model_spec": dict(MODEL_SPEC),
        "initial_checkpoint": str(args.initial_checkpoint.resolve()),
        "initial_checkpoint_sha256": initial_checkpoint_sha,
        "initial_state_dict": "checkpoints/initial_state_dict.pt",
        "initial_state_dict_sha256": initial_state_sha,
        "resume_checkpoint": str(args.resume.resolve()) if args.resume else None,
        "optimizer_contract": optimizer_contract_value,
        "optimizer_contract_sha256": optimizer_contract_sha,
        "checkpoint_intervals": {
            "adam": args.adam_checkpoint_every,
            "lbfgs_outer": args.lbfgs_checkpoint_every,
        },
        "quadrature": {"order": args.quadrature_order, "partitions": args.quadrature_partitions},
        "device": str(device),
        "history": "history.csv",
        "best_checkpoint_scope": dict(BEST_CHECKPOINT_SCOPE),
        "best_checkpoint": best_metadata,
        "final_defect_diagnostic": {
            **FINAL_DEFECT_CONTRACT,
            "linear_solver": optimizer_contract_value["final_defect_linear_solver"],
            "diagnostics": "linear_solves.jsonl",
        },
        "stage_boundaries": dict(prior_manifest.get("stage_boundaries", {})),
        "invocations": invocations,
        "resume_events": resume_events,
        **provenance,
    }
    write_json(manifest_path, manifest)

    start_clock = time.monotonic()
    wall_offset = float(resume_payload.get("wall_seconds", 0.0)) if resume_payload else 0.0
    global_step = int(resume_payload.get("global_step", 0)) if resume_payload else 0
    resume_stage = str(resume_payload.get("stage")) if resume_payload else None
    resume_step = int(resume_payload.get("step", 0)) if resume_payload else 0
    history = HistoryWriter(history_path, append=args.resume is not None)
    try:
        if resume_stage in {None, "adam"}:
            adam = torch.optim.Adam(model.parameters(), lr=args.adam_lr, betas=(0.9, 0.999))
            if resume_stage == "adam":
                if resume_payload.get("optimizer_class") != "Adam":
                    raise ValueError("Adam resume checkpoint has incompatible optimizer class")
                adam.load_state_dict(resume_payload["optimizer_state_dict"])
            global_step, best_metadata = run_adam_stage(
                model=model,
                optimizer=adam,
                start_step=resume_step if resume_stage == "adam" else 0,
                global_step=global_step,
                args=args,
                quadrature=quadrature,
                history=history,
                checkpoints=checkpoints,
                run_id=run_id,
                seed=seed,
                initial_checkpoint_sha256=initial_checkpoint_sha,
                optimizer_contract_sha256=optimizer_contract_sha,
                best_metadata=best_metadata,
                start_clock=start_clock,
                wall_offset=wall_offset,
            )
            adam_boundary = save_stage_boundary(model, checkpoints, "adam")
        else:
            adam_boundary = ensure_stage_boundary(checkpoints, "adam", args.adam_steps)
        manifest["stage_boundaries"]["adam"] = str(adam_boundary.relative_to(output_dir))
        manifest["best_checkpoint"] = best_metadata
        manifest["updated_at"] = utc_now()
        write_json(manifest_path, manifest)

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=args.lbfgs_lr_1,
            max_iter=args.lbfgs_max_iter,
            tolerance_grad=args.lbfgs_tolerance_grad,
            tolerance_change=args.lbfgs_tolerance_change,
        )
        if resume_stage in {"lbfgs_1", "lbfgs_2"}:
            if resume_payload.get("optimizer_class") != "LBFGS":
                raise ValueError("LBFGS resume checkpoint has incompatible optimizer class")
            lbfgs.load_state_dict(resume_payload["optimizer_state_dict"])

        if resume_stage != "lbfgs_2":
            global_step, best_metadata = run_lbfgs_stage(
                stage="lbfgs_1",
                total_steps=args.lbfgs_stage_steps,
                lr=args.lbfgs_lr_1,
                model=model,
                optimizer=lbfgs,
                start_step=resume_step if resume_stage == "lbfgs_1" else 0,
                global_step=global_step,
                args=args,
                quadrature=quadrature,
                history=history,
                checkpoints=checkpoints,
                run_id=run_id,
                seed=seed,
                initial_checkpoint_sha256=initial_checkpoint_sha,
                optimizer_contract_sha256=optimizer_contract_sha,
                best_metadata=best_metadata,
                start_clock=start_clock,
                wall_offset=wall_offset,
            )
            lbfgs_1_boundary = save_stage_boundary(model, checkpoints, "lbfgs_1")
        else:
            lbfgs_1_boundary = ensure_stage_boundary(
                checkpoints, "lbfgs_1", args.lbfgs_stage_steps
            )
        manifest["stage_boundaries"]["lbfgs_1"] = str(
            lbfgs_1_boundary.relative_to(output_dir)
        )
        manifest["best_checkpoint"] = best_metadata
        manifest["updated_at"] = utc_now()
        write_json(manifest_path, manifest)

        global_step, best_metadata = run_lbfgs_stage(
            stage="lbfgs_2",
            total_steps=args.lbfgs_stage_steps,
            lr=args.lbfgs_lr_2,
            model=model,
            optimizer=lbfgs,
            start_step=resume_step if resume_stage == "lbfgs_2" else 0,
            global_step=global_step,
            args=args,
            quadrature=quadrature,
            history=history,
            checkpoints=checkpoints,
            run_id=run_id,
            seed=seed,
            initial_checkpoint_sha256=initial_checkpoint_sha,
            optimizer_contract_sha256=optimizer_contract_sha,
            best_metadata=best_metadata,
            start_clock=start_clock,
            wall_offset=wall_offset,
        )
        lbfgs_2_boundary = save_stage_boundary(model, checkpoints, "lbfgs_2")
        manifest["stage_boundaries"]["lbfgs_2"] = str(
            lbfgs_2_boundary.relative_to(output_dir)
        )

        final_metrics = tensor_metrics(model, w, x, target, target_alpha, args.log_epsilon)
        linear_diagnostics: list[dict[str, Any]] = []
        pure_defect = final_pure_defect_diagnostic(
            model,
            device=device,
            diagnostic_seed=FINAL_DEFECT_DIAGNOSTIC_SEED,
            pd=FINAL_DEFECT_CONTRACT["pd"],
            num_update=FINAL_DEFECT_CONTRACT["num_update"],
            rcond=FINAL_DEFECT_CONTRACT["rcond"],
            rcond2=FINAL_DEFECT_CONTRACT["rcond2"],
            rcond4=FINAL_DEFECT_CONTRACT["rcond4"],
            tol=FINAL_DEFECT_CONTRACT["tol"],
            mu=FINAL_DEFECT_CONTRACT["mu"],
            rho=FINAL_DEFECT_CONTRACT["rho"],
            linear_solver=args.linear_solver,
            linear_rtol=args.linear_rtol,
            linear_atol=args.linear_atol,
            linear_max_iter=args.linear_max_iter,
            linear_residual_refresh=args.linear_residual_refresh,
            linear_gap_restart=args.linear_gap_restart,
            br_inverse_iterations=args.br_inverse_iterations,
            linear_diagnostics=linear_diagnostics,
        )
        diagnostics_path = output_dir / "linear_solves.jsonl"
        diagnostics_tmp = diagnostics_path.with_name(diagnostics_path.name + ".tmp")
        with diagnostics_tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for row in linear_diagnostics:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(diagnostics_tmp, diagnostics_path)
        final_wall = wall_offset + time.monotonic() - start_clock
        history.write(
            {
                **final_metrics,
                "stage": "final",
                "step": global_step,
                "global_step": global_step,
                "wall_seconds": final_wall,
                "pure_defect": pure_defect,
                "reg_objective": "",
                "l2_penalty": "",
                "qq": "",
                "rcond": FINAL_DEFECT_CONTRACT["rcond"] * FINAL_DEFECT_CONTRACT["rho"],
                "grad_norm": "",
                "lr": "",
            }
        )
        final_path = checkpoints / "final_state_dict.pt"
        final_state = pure_state_dict(model)
        atomic_torch_save(final_state, final_path)
        finished_at = utc_now()
        history.close()
        history_rows = max(sum(1 for _ in history_path.open("r", encoding="utf-8")) - 1, 0)
        final_sha = file_sha256(final_path)
        manifest.update(
            {
                "status": "complete",
                "updated_at": finished_at,
                "finished_at": finished_at,
                "history_rows": history_rows,
                "final_checkpoint": "checkpoints/final_state_dict.pt",
                "final_checkpoint_sha256": final_sha,
                "final_model_state_sha256": state_dict_sha256(final_state),
                "best_checkpoint": best_metadata,
                "best_state_dict": "checkpoints/best_state_dict.pt",
                "best_state_dict_sha256": file_sha256(checkpoints / "best_state_dict.pt"),
                "final_metrics": {**final_metrics, "pure_defect": pure_defect},
            }
        )
        write_json(manifest_path, manifest)
        write_json(
            complete_path,
            {
                "status": "complete",
                "run_id": run_id,
                "history": "history.csv",
                "history_rows": history_rows,
                "final_checkpoint": "checkpoints/final_state_dict.pt",
                "final_checkpoint_sha256": final_sha,
                "finished_at": finished_at,
            },
        )
        print(json.dumps({"status": "complete", "run_id": run_id, "history_rows": history_rows}, indent=2))
        return 0
    except BaseException as exc:
        if not history.handle.closed:
            history.close()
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
