"""Run the fixed Burgers initializations and short/long RK4 experiments."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from provenance import sha256_file

FINAL = Path("checkpoints/final_state_dict.pt")
METHODS = ("adam_lbfgs", "engd_naive", "engd_l2_only", "engd_defect_only", "engd_l2_defect")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_matching_input(directory, path, recorded_hash):
    if sha256_file(path) != recorded_hash:
        raise ValueError(
            f"Cannot reuse {directory}: the recorded checksum does not match {path}. "
            "Use the original input or a fresh --output directory."
        )


def call(script, **options):
    argv = [sys.executable, "-u", str(ROOT / "src" / script)]
    for name, value in options.items():
        if value is None or value is False:
            continue
        argv.append("--" + name.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    subprocess.run(argv, check=True)


def train(settings, output, seed, device, methods, initial):
    if initial is None and seed == 91110008:
        initial = ROOT / "inputs/raw_initial.pt"
    if initial is None:
        initial = output / "initial/raw_initial.pt"
        if not initial.is_file():
            call("make_initial_checkpoint.py", output=initial, seed=seed, device="cpu")
    if not initial.is_file():
        raise FileNotFoundError(f"Initial checkpoint is missing: {initial}")
    runs = {method: output / "training" / method for method in methods}
    for directory in runs.values():
        manifest = directory / "run_manifest.json"
        if manifest.is_file() or (directory / "complete.json").is_file():
            require_matching_input(directory, initial,
                                   read_json(manifest).get("initial_checkpoint_sha256"))
    for method, directory in runs.items():
        if (directory / "complete.json").is_file():
            continue
        options = dict(seed=seed, device=device, output_dir=directory,
                       run_id=f"{method}_seed_{seed}")
        resuming = (directory / "run_manifest.json").is_file()
        if method == "adam_lbfgs":
            resume = directory / "checkpoints/latest_resume.pt" if resuming else None
            if resume is not None and not resume.is_file():
                raise FileNotFoundError(f"Adam+L-BFGS resume checkpoint is missing: {resume}")
            call("train_adam_lbfgs.py", initial_checkpoint=initial, resume=resume,
                 **options, **settings["adam_lbfgs"])
        else:
            call("train_engd.py", init_checkpoint=initial, resume=resuming,
                 **options, **settings["gn"],
                 use_l2=method in ("engd_l2_only", "engd_l2_defect"),
                 use_defect=method in ("engd_defect_only", "engd_l2_defect"))
        if not (directory / "complete.json").is_file():
            raise RuntimeError(f"training incomplete: {directory}")


def evaluate(method, seed, device, references, trajectory, output, time,
             ridge=None, step=None):
    snapshot = FINAL if step is None else Path(f"checkpoints/step_{step:06d}_state_dict.pt")
    checkpoint = trajectory / snapshot
    reference = references / f"T_{time:g}.npy"
    if (output / "complete.json").is_file():
        metrics = read_json(output / "field_metrics.json")
        if step is None:
            checkpoint_hash = metrics.get("checkpoint_sha256")
            reference_hash = metrics.get("reference_coefficients_sha256")
        else:
            checkpoint_hash = metrics.get("source_run_evidence", {}).get("snapshot_sha256")
            reference_hash = metrics.get("reference_sha256")
        require_matching_input(output, reference, reference_hash)
        require_matching_input(output, checkpoint, checkpoint_hash)
        return metrics
    call("evaluate_fields.py" if step is None else "evaluate_snapshot.py", method=method, seed=seed, device=device,
         time=time, lambda_evo=ridge, checkpoint=checkpoint,
         source_run_manifest=trajectory / "run_manifest.json", source_step=step,
         output_dir=output, reference=reference, grid_size=512)
    return read_json(output / "field_metrics.json")


def evolve(training, method, seed, device, directory, ridge, dt, final, settings,
           snapshot_every, accept_inexact=False):
    if not (training / "complete.json").is_file():
        raise ValueError(f"run the initialization first: {training}")
    checkpoint = training / FINAL
    complete = (directory / "complete.json").is_file()
    failure = directory / "numerical_failure.json"
    if complete or failure.is_file():
        manifest = read_json(directory / "run_manifest.json")
        require_matching_input(directory, checkpoint, manifest.get("initial_checkpoint_sha256"))
        return complete
    call("run_grid.py", initial_checkpoint=checkpoint,
         source_run_manifest=training / "run_manifest.json", method=method,
         seed=seed, device=device, output_dir=directory, lambda_evo=ridge,
         dt=dt, t_final=final, snapshot_every=snapshot_every,
         linear_accept_inexact=accept_inexact,
         resume=(directory / "checkpoints/resume_latest.pt").is_file(),
         **settings)
    if failure.is_file():
        return False
    if not (directory / "complete.json").is_file():
        raise RuntimeError(f"evolution incomplete: {directory}")
    return True


def short_grid(config, output, seed, device, methods, references):
    settings = config["short"]
    for method in methods:
        training = output / "training" / method
        evaluate(method, seed, device, references, training,
                 output / "short" / method / "initial_field", 0)
        for ridge in settings["lambda_evo"]:
            case = output / "short" / method / f"{ridge:.0e}"
            for variant in ("strict", "finite_direct_retry"):
                trajectory = case / variant
                completed = evolve(
                    training, method, seed, device, trajectory, ridge, settings["dt"],
                    settings["final"], config["evolution"], 1,
                    accept_inexact=variant == "finite_direct_retry",
                )
                if completed:
                    evaluate(method, seed, device, references, trajectory,
                             trajectory / "field", settings["final"], ridge)
                    break
                failure = read_json(trajectory / "numerical_failure.json")
                if failure.get("failure_component") != "linear_solver":
                    break


def long_run(config, output, seed, device, references):
    method = "engd_l2_defect"
    training = output / "training" / method
    settings = config["long"]
    directory = output / "long"
    trajectory = directory / "trajectory"
    ridge = settings["lambda_evo"]
    if not evolve(training, method, seed, device, trajectory, ridge, settings["dt"],
                  settings["final"], config["evolution"], settings["snapshot_every"]):
        raise RuntimeError(f"long trajectory stopped: {trajectory / 'numerical_failure.json'}")
    for time in settings["times"]:
        step = round(time / settings["dt"]) if 0 < time < settings["final"] else None
        evaluate(method, seed, device, references, training if time == 0 else trajectory,
                 directory / "fields" / f"T_{time:g}", time, ridge if time else None, step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "short", "long"))
    parser.add_argument("--seed", type=int, default=91110008)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--references", type=Path, default=ROOT / "output/reference")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--initial", type=Path, help="optional compatible raw weights for train")
    args = parser.parse_args()
    config = read_json(ROOT / "configs/experiment_contract.json")
    output = args.output / f"seed_{args.seed}"
    methods = METHODS if args.method is None else (args.method,)
    if args.stage == "train":
        train(config, output, args.seed, args.device, methods, args.initial)
    else:
        times = config["long"]["times"] if args.stage == "long" else [0, config["short"]["final"]]
        missing = [str(args.references / f"T_{time:g}.npy") for time in times
                   if not (args.references / f"T_{time:g}.npy").is_file()]
        if missing:
            parser.error("generate the Fourier references first: " + ", ".join(missing))
        if args.stage == "short":
            short_grid(config, output, args.seed, args.device, methods, args.references)
        else:
            long_run(config, output, args.seed, args.device, args.references)


if __name__ == "__main__":
    main()
