"""Run the unchanged numerical core and retain solution snapshots at fixed times."""
import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch
import run as core


@contextmanager
def archive_checkpoints(output, config, interval):
    output = Path(output)
    dt = config['time']['dt']
    period = round(interval / dt)
    if period < 1 or not math.isclose(period * dt, interval, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError('archive interval must be a positive integer number of steps')
    directory = output / 'milestones'
    directory.mkdir(parents=True, exist_ok=True)
    index_path = directory / 'index.json'
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else dict(interval=interval, snapshots={})
    if index['interval'] != interval:
        raise ValueError('archive interval differs from the existing index')
    original_save = core.save

    def archive(path, state):
        name = f"checkpoint_step{state['step']:08d}.pt"
        target = directory / name
        if not target.exists():
            shutil.copy2(path, target)
        index['snapshots'][str(state['step'])] = dict(
            file=name, step=state['step'], time=state['step'] * dt,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        core.atomic_json(index_path, index)

    def save_and_archive(path, state):
        original_save(path, state)
        if Path(path) == output / 'checkpoint.pt' and state['step'] % period == 0:
            archive(path, state)

    checkpoint = output / 'checkpoint.pt'
    if checkpoint.exists():
        # Also retain the exact state at the beginning of this invocation.
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        archive(checkpoint, state)
    core.save = save_and_archive
    try:
        yield
    finally:
        core.save = original_save


def launch(config, output, device='cpu', steps=None, resume=False, interval=1.):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    record = dict(command=sys.argv, device=device, python=sys.executable,
                  torch=torch.__version__, archive_interval=interval,
                  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  purpose='checkpoint_archival_only; unchanged_numerical_core')
    started = time.perf_counter()
    try:
        with archive_checkpoints(output, config, interval):
            state = core.run(config, output, device, steps=steps, resume=resume)
        record.update(status='completed_invocation', step=state['step'])
        return state
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        record['wall_seconds'] = time.perf_counter() - started
        core.atomic_json(output / f'execution_archived_{stamp}.json', record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--archive-interval', type=float, default=1.)
    args = parser.parse_args()
    launch(json.loads(args.config.read_text(encoding='utf-8')), args.output,
           args.device, args.steps, args.resume, args.archive_interval)
