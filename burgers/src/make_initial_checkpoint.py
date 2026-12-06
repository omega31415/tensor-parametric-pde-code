#!/usr/bin/env python3
"""Create a deterministic, q3-compatible raw Burgers TNN checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import types
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
Q3_DIR = ROOT / "src"
if str(Q3_DIR) not in sys.path:
    sys.path.insert(0, str(Q3_DIR))

# The cluster environment has opt_einsum.  Keeping this narrow torch.einsum
# fallback makes checkpoint creation and contract tests usable on a clean CPU
# workstation without changing the immutable q3 snapshot.
try:
    import opt_einsum as _opt_einsum  # noqa: F401
except ModuleNotFoundError:
    fallback = types.ModuleType("opt_einsum")

    def _contract(equation: str, *operands: torch.Tensor, backend: str | None = None, **_: Any) -> torch.Tensor:
        if backend not in {None, "torch"}:
            raise RuntimeError(f"the bundled fallback supports only the torch backend, got {backend!r}")
        return torch.einsum(equation, *operands)

    def _contract_path(equation: str, *operands: torch.Tensor, **_: Any) -> tuple[list[tuple[int, int]], None]:
        del equation
        # A valid left-to-right path.  PyTorch asks opt_einsum only for the
        # path and executes the contractions in its optimized C++ kernel.
        return [(0, 1) for _ in range(max(len(operands) - 1, 0))], None

    fallback.contract = _contract  # type: ignore[attr-defined]
    fallback.contract_path = _contract_path  # type: ignore[attr-defined]
    sys.modules["opt_einsum"] = fallback

from newtnn import NEWTNN, TNN_Sin  # noqa: E402


MODEL_SPEC: dict[str, Any] = {
    "dim": 2,
    "rank": 50,
    "size": [12, 40, 40, 40, 40, 50],
    "activation": "TNN_Sin",
    "scaling": True,
    "dtype": "float64",
    "domain": [0.0, 2.0 * np.pi],
}


def seed_everything(seed: int) -> None:
    """Seed every RNG used by the initialization and evolution scripts."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device: str) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return resolved


def build_model(device: str | torch.device = "cpu") -> NEWTNN:
    """Build the exact q3 Burgers architecture in float64."""
    model = NEWTNN(
        MODEL_SPEC["dim"],
        list(MODEL_SPEC["size"]),
        TNN_Sin,
        scaling=MODEL_SPEC["scaling"],
    )
    return model.to(device=torch.device(device), dtype=torch.float64)


def extract_model_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    """Accept a pure state_dict or a wrapped training/raw checkpoint."""
    if isinstance(checkpoint, Mapping) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, Mapping) or not state:
        raise ValueError("checkpoint does not contain a non-empty model state_dict")
    if not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise ValueError("model state_dict must map string keys to tensors")
    return state


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash keys, dtype, shape and exact CPU tensor bytes deterministically."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(payload: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def make_initial_checkpoint(seed: int, output: Path, device: str = "cpu") -> dict[str, Any]:
    seed_everything(seed)
    resolved_device = resolve_device(device)
    model = build_model(resolved_device)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload: dict[str, Any] = {
        "format_version": 1,
        "seed": int(seed),
        "model_spec": dict(MODEL_SPEC),
        "model_state_dict": state,
        "model_state_sha256": state_dict_sha256(state),
    }
    atomic_torch_save(payload, output)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reused = False
    if args.output.exists():
        loaded = torch.load(args.output, map_location="cpu", weights_only=False)
        if not isinstance(loaded, Mapping):
            raise ValueError("existing raw checkpoint is not a mapping")
        if int(loaded.get("seed", -1)) != args.seed:
            raise ValueError("existing raw checkpoint has a different seed")
        if loaded.get("model_spec") != MODEL_SPEC:
            raise ValueError("existing raw checkpoint has a different model specification")
        state = extract_model_state_dict(loaded)
        actual_state_hash = state_dict_sha256(state)
        if loaded.get("model_state_sha256") != actual_state_hash:
            raise ValueError("existing raw checkpoint state hash is invalid")
        payload = dict(loaded)
        reused = True
    else:
        payload = make_initial_checkpoint(args.seed, args.output, args.device)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "seed": payload["seed"],
                "model_state_sha256": payload["model_state_sha256"],
                "checkpoint_sha256": file_sha256(args.output),
                "reused_existing_immutable_checkpoint": reused,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
