"""Small, dependency-free provenance helpers shared by experiment drivers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import socket
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CONTRACT = PROJECT_ROOT / "configs" / "experiment_contract.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def validate_completed_source_run(
    manifest_path: Path,
    *,
    method: str,
    seed: int,
    checkpoint_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a completed source run without mutating legacy manifests.

    Adam runs declare their final checkpoint hash in both ``run_manifest.json``
    and ``complete.json``.  The original ENGD writer declared it only in the
    completion sentinel.  Both representations are accepted, but when both
    declarations exist they must agree with each other and with the checkpoint
    supplied by the caller.
    """

    manifest_path = manifest_path.resolve()
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("source run manifest must contain an object")
    if source.get("status") != "complete":
        raise ValueError("source run manifest is not complete")
    if source.get("method") != method or int(source.get("seed")) != int(seed):
        raise ValueError("source run manifest method/seed mismatch")

    declared_manifest = source.get("final_checkpoint_sha256")
    declared_manifest = (
        str(declared_manifest).lower() if declared_manifest not in (None, "") else None
    )
    complete_path = manifest_path.parent / "complete.json"
    completion: dict[str, Any] | None = None
    declared_complete: str | None = None
    if complete_path.is_file():
        loaded = json.loads(complete_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("source completion sentinel must contain an object")
        completion = loaded
        if completion.get("status") != "complete":
            raise ValueError("source completion sentinel is not complete")
        if completion.get("run_id") != source.get("run_id"):
            raise ValueError("source completion sentinel run_id mismatch")
        value = completion.get("final_checkpoint_sha256")
        if value not in (None, ""):
            declared_complete = str(value).lower()

    if declared_manifest and declared_complete and declared_manifest != declared_complete:
        raise ValueError("source run manifest and completion sentinel checkpoint hashes disagree")
    declared = declared_manifest or declared_complete
    if declared is None:
        raise ValueError("source run does not declare a final checkpoint hash")
    actual = str(checkpoint_sha256).lower()
    if declared != actual:
        raise ValueError("source run final checkpoint hash mismatch")

    evidence: dict[str, Any] = {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "run_id": source.get("run_id"),
        "final_checkpoint_sha256": declared,
        "hash_declaration": (
            "run_manifest+complete"
            if declared_manifest and declared_complete
            else "run_manifest"
            if declared_manifest
            else "complete"
        ),
    }
    if completion is not None:
        evidence.update(
            {
                "completion_sentinel": str(complete_path.resolve()),
                "completion_sentinel_sha256": sha256_file(complete_path),
            }
        )
    return source, evidence


def validate_completed_source_run_semantic(
    manifest_path: Path,
    *,
    method: str,
    seed: int,
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate source identity/completeness without computing file hashes."""

    manifest_path = manifest_path.resolve()
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("source run manifest must contain an object")
    if source.get("status") != "complete":
        raise ValueError("source run manifest is not complete")
    contract = source.get("contract")
    contract = contract if isinstance(contract, Mapping) else {}
    source_method = source.get("method", contract.get("method"))
    source_seed = source.get("seed", contract.get("seed"))
    source_run_id = source.get("run_id", contract.get("run_id"))
    if source_method != method or int(source_seed) != int(seed):
        raise ValueError("source run manifest method/seed mismatch")

    complete_path = manifest_path.parent / "complete.json"
    if not complete_path.is_file():
        raise FileNotFoundError("source completion sentinel is missing")
    completion = json.loads(complete_path.read_text(encoding="utf-8"))
    if not isinstance(completion, dict):
        raise ValueError("source completion sentinel must contain an object")
    if completion.get("status") != "complete":
        raise ValueError("source completion sentinel is not complete")
    if completion.get("run_id") != source_run_id:
        raise ValueError("source completion sentinel run_id mismatch")

    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"source checkpoint is missing: {checkpoint_path}")
    declared_paths: list[Path] = []
    for payload in (source, completion):
        declared = payload.get("final_checkpoint")
        if declared in (None, ""):
            continue
        candidate = Path(str(declared))
        if not candidate.is_absolute():
            candidate = manifest_path.parent / candidate
        declared_paths.append(candidate.resolve())
    if not declared_paths:
        raise ValueError("source run does not declare its final checkpoint path")
    if any(path != checkpoint_path for path in declared_paths):
        raise ValueError("source run final checkpoint path mismatch")

    return source, {
        "path": str(manifest_path),
        "run_id": source_run_id,
        "completion_sentinel": str(complete_path.resolve()),
        "checkpoint": str(checkpoint_path),
        "validation": "semantic identity, completion, and checkpoint path",
    }


def runtime_provenance(
    *,
    entrypoint: Path,
    argv: Sequence[str] | None = None,
    include_hashes: bool = True,
) -> dict[str, Any]:
    arguments = list(sys.argv if argv is None else argv)
    command = shlex.join(arguments)
    result: dict[str, Any] = {
        "argv": arguments,
        "command": command,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "entrypoint": str(entrypoint.resolve()),
    }
    if include_hashes:
        result["entrypoint_sha256"] = sha256_file(entrypoint)
    if EXPERIMENT_CONTRACT.is_file():
        result["experiment_contract"] = str(EXPERIMENT_CONTRACT.resolve())
        if include_hashes:
            result["experiment_contract_sha256"] = sha256_file(EXPERIMENT_CONTRACT)
    return result
