"""Launch a clean trajectory with the archived initial weights and a new sketch rank."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1],
                        help="VP experiment directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=768)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source / "src"))

    import optimized_launch as production
    import fork_initial
    from launch_archived import launch
    from optimized_backend import advance
    import run

    production.verify_bundle()
    config = json.loads((args.source / "configs/production_base.json").read_text(encoding="utf-8"))
    solver = config["linear_solver"]
    assert solver["ridge"] == 1e-7 and solver["rtol"] == 1e-8
    assert config["time"] == dict(dt=0.0025, final=30, integrator="rk4")
    solver.update(paper_br_rank=args.rank, max_iter=6000)
    initial_source = args.source / "inputs/compatible_initial"
    initial_path = initial_source / "initial.pt"
    initial = torch.load(initial_path, map_location="cpu", weights_only=False)
    assert initial["step"] == 0 and len(initial["rows"]) == 1 and not initial["linear_history"]
    assert initial["rows"][0]["time"] == 0

    def source_hashes():
        return dict(production.source_hashes(), **{"launch_ranked.py": digest(Path(__file__))})

    def advance_with_rank(model, theta, nodes, weights, poisson, cfg):
        value, infos = advance(model, theta, nodes, weights, poisson, cfg, backend="cached", chunk=256)
        if len(infos) != 4 or any(info["local_rank"] != args.rank or
                                  info["matmat_chunk_size"] != 256 or not info["converged"]
                                  for info in infos):
            raise RuntimeError("RK4 stage rank, batch size, or residual acceptance differs")
        for info in infos:
            info["preconditioner_rebuilt_this_stage"] = True
        return value, infos

    run.source_hashes = fork_initial.source_hashes = source_hashes
    run.advance = advance_with_rank
    if not args.out.exists():
        fork_initial.fork(initial_source, config, args.out)
        state = torch.load(args.out / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert state["step"] == 0 and torch.equal(state["theta"], initial["theta"])
        run.atomic_json(args.out / "initial_verification.json", dict(
            time=0, step=0, weights_bitwise_equal=True, initial_sha256=digest(initial_path),
            source_sha256=source_hashes(), config=config))
    state = torch.load(args.out / "checkpoint.pt", map_location="cpu", weights_only=False)
    if state["config"] != config or state["source_sha256"] != source_hashes():
        raise RuntimeError("resume configuration or code differs")
    if args.prepare_only:
        print(json.dumps(dict(status="prepared", output=str(args.out), step=state["step"],
                              ridge=solver["ridge"], rank=solver["paper_br_rank"])), flush=True)
        return
    device_info = dict(device=args.device, gpu=torch.cuda.get_device_name(0)
                       if args.device.startswith("cuda") else None, torch=torch.__version__,
                       starting_step=state["step"], config=config, source_sha256=source_hashes(),
                       batch_columns=256, preconditioner_rebuild_interval_rk_stages=1)
    run.atomic_json(args.out / f"execution_start_{state['step']:08d}.json", device_info)
    print(json.dumps(device_info), flush=True)
    launch(config, args.out, device=args.device, steps=args.steps, resume=True, interval=1.)


if __name__ == "__main__":
    main()
