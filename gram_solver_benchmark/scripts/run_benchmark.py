"""Run the paper's CG and Nyström-PCG comparison on two CPU Gram systems."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
sys.path.insert(0, str(SOURCE))

from benchmark import GRID, MAX_ITER, METHODS, REFRESH, RTOL, VERSION, digest, run_case, solve, write_summary
import sketches
import systems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "inputs" / "gram-inputs")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output" / "cg_alg32_transport_ns")
    parser.add_argument("--systems", nargs="+", choices=list(GRID), default=list(GRID))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--inverse-iterations", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args(argv)
    if min(args.repeats, args.threads, args.inverse_iterations) < 1:
        parser.error("repeat, thread and inverse-iteration counts must be positive")
    problems = [replace(p, matrix_path=args.data_dir / p.matrix_path.name,
                        rhs_path=args.data_dir / p.rhs_path.name)
                for p in systems.PROBLEMS if p.key in args.systems]
    missing = [str(f) for p in problems for f in (p.matrix_path, p.rhs_path)
               if not f.is_file()]
    if missing:
        parser.error("Original inputs missing; no benchmark was run:\n" + "\n".join(missing))
    if args.check_inputs:
        print("All required input paths exist. Tensor validation occurs on load.")
        return
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seed_config = ROOT / "configs" / "sketch_seeds.json"
    seed_entries = json.loads(seed_config.read_text(encoding="utf-8"))
    seeds = {(row["system"], row["local_rank"], row["ridge"]): row["seed"]
             for row in seed_entries if row["system"] in args.systems}
    signature = dict(version=VERSION, systems=args.systems, repeats=args.repeats,
                     threads=args.threads, inverse_iterations=args.inverse_iterations,
                     max_iter=MAX_ITER, rtol=RTOL, residual_refresh=REFRESH,
                     device="cpu", dtype="float64", python=platform.python_version(),
                     torch=torch.__version__, platform=platform.platform(),
                     processor=platform.processor(),
                     input_sha256={str(f.resolve()): digest(f) for p in problems
                                   for f in (p.matrix_path, p.rhs_path)},
                     source_sha256={p.name: digest(p) for p in (
                         Path(__file__), SOURCE / "solver.py", SOURCE / "systems.py",
                         SOURCE / "sketches.py", SOURCE / "benchmark.py", seed_config)},
                     seeds={str(k): v for k, v in seeds.items()},
                     timing_notes="3 repeated runs by default, fixed sketch per case; "
                     "not independent random seeds. Setup includes QR/filter, lift, "
                     "thin QR of the shifted sketch, Cholesky factorizations and "
                     "scale estimate; excludes Gaussian generation, "
                     "file I/O and original Gram assembly. Total is setup+solve. "
                     "CG timed once per system/lambda/repeat, reused across ell panels.",
                     residual_notes="PCG recurrence and true-residual refresh/restart "
                     "rules match the published runner. No per-iteration time interpolation.")
    path = args.output / "records.jsonl"
    manifest_path = args.output / "manifest.json"
    if path.exists() and not args.resume:
        parser.error("Output records already exist; use --resume or a fresh output directory")
    if args.resume and manifest_path.exists():
        if json.loads(manifest_path.read_text()) != signature:
            parser.error("Resume rejected: input/source/environment/configuration changed")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    completed = {(r["system"], r["lambda"], r["ell"], r["method"], r["repeat"])
                 for r in records}
    # Untimed small warm-up; never a replacement for the real benchmark.
    warm = torch.eye(64)
    torch.linalg.cholesky(warm)
    torch.linalg.qr(warm[:, :8], mode="reduced")
    solve(warm, torch.ones(64), 0.1)
    with path.open("a", encoding="utf-8") as stream:
        def save(row):
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            records.append(row)
            if row.get("error"):
                print(f"{row['system']} {row['method']}: {row['error']}", flush=True)
            else:
                print(f"{row['system']} lambda={row['lambda']:g} ell={row['ell']} "
                      f"{row['method']} repeat={row['repeat']} k={row['iterations']} "
                      f"converged={row['converged']} total={row['total_seconds']:.4f}s", flush=True)

        for problem in problems:
            print(f"Loading {problem.key}", flush=True)
            matrix, rhs = systems.load_system(problem)
            ells, lambdas = GRID[problem.key]
            for ridge in lambdas:
                for rep in range(args.repeats):
                    key = (problem.key, ridge, 0, "CG", rep)
                    if key not in completed:
                        save(run_case(matrix, rhs, problem, 0, ridge, "CG", -1, rep))
                for ell in ells:
                    seed = seeds[(problem.key, ell, ridge)]
                    local, dense = sketches.generate_nested_omega_parents(
                        problem, ell, dtype=matrix.dtype, device=matrix.device, seed=seed)
                    for rep in range(args.repeats):
                        # Rotate method order to reduce consistent warm-cache ordering bias.
                        order = METHODS[rep % 3:] + METHODS[:rep % 3]
                        for method in order:
                            key = (problem.key, ridge, ell, method, rep)
                            if key not in completed:
                                save(run_case(matrix, rhs, problem, ell, ridge, method,
                                              seed, rep, local, dense, args.inverse_iterations))
            del matrix, rhs
    write_summary(args.output, records)
    print(f"Saved {len(records)} measured records to {args.output}")


if __name__ == "__main__":
    main()
