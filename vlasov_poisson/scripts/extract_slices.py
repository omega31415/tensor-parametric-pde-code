"""Evaluate archived rank-768 states and fine-grid SLDG on the paper slices."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import netcdf_file
import torch

SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE))

from model import TensorNetwork
from dg_interpolation import interpolation


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tnn-run", required=True, type=Path)
    parser.add_argument("--sldg-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run, reference_dir, output = args.tnn_run, args.sldg_run, args.output
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    config = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["config"]
    model = TensorNetwork(**config["model"], seed=config["seed"])
    model_digest = sha256(SOURCE / "model.py")
    index = json.loads((run / "milestones/index.json").read_text(encoding="utf-8"))["snapshots"]
    ref = {"cells": [16, 16, 64, 64], "order": 6}
    cells, order = ref['cells'], ref['order']

    x1, x2, v2 = 2*np.pi, 9*np.pi/8, 3/32
    x = (np.arange(512) + .5) * 4*np.pi / 512
    v = -6 + (np.arange(768) + .5) * 12 / 768
    v_line = np.linspace(-6, 6, 2401)
    px = interpolation(cells[0], order, x, 0, 4*np.pi)
    py = interpolation(cells[1], order, np.array([x2]), 0, 4*np.pi)
    pv = interpolation(cells[2], order, v, -6, 6)
    pu = interpolation(cells[3], order, np.array([v2]), -6, 6)
    # Average left and right polynomial traces at the x1 cell boundary.
    x_traces = np.array([np.nextafter(x1, -np.inf), np.nextafter(x1, np.inf)])
    px_line = interpolation(cells[0], order, x_traces, 0, 4*np.pi)
    assert len(np.unique(px_line.indices)) == 2 * order
    pv_line = interpolation(cells[2], order, v_line, -6, 6)
    iy, iu = py.indices, pu.indices

    def evaluate(theta, x_values, v_values):
        nodes = [torch.as_tensor(z, dtype=torch.float64)
                 for z in (x_values, [x2], v_values, [v2])]
        with torch.no_grad():
            a, b, c, d = model.evaluate(theta, nodes)
            return (c.T @ ((b[:, 0] * d[:, 0])[:, None] * a)).numpy()

    times = [0, 10, 20, 30]
    errors, records = [], []
    for time in times:
        step = round(time / config['time']['dt'])
        entry = index[str(step)]
        checkpoint = run / 'milestones' / entry['file']
        assert sha256(checkpoint) == entry['sha256']
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['config'] == config and state['step'] == step
        assert state['rows'][-1]['time'] == time
        assert state['source_sha256']['model.py'] == model_digest
        snapshot = reference_dir / f'out-t{time}.nc'
        with netcdf_file(snapshot, 'r', mmap=True) as nc:
            var = nc.variables['f']
            assert var.dimensions == ('v2', 'v1', 'x2', 'x1')
            assert var.shape == tuple(n * order for n in cells[::-1])
            block = np.array(var.data[iu[0]:iu[-1]+1, :, iy[0]:iy[-1]+1, :],
                             dtype=np.float64)
            del var
        nodal_slice = np.einsum('a,abdc,d->bc', pu.data, block, py.data)
        fine = (px @ (pv @ nodal_slice).T).T
        if time == 0:
            exact = np.exp(-.5 * (v[:, None]**2 + v2**2)) / (2*np.pi)
            exact = exact * (1 + config['alpha'] * (np.cos(x/2) + np.cos(x2/2)))
            assert np.max(np.abs(fine - exact)) < 1e-7
        error = evaluate(state['theta'], x, v) - fine
        assert error.shape == (len(v), len(x)) and np.isfinite(error).all()
        errors.append(error)
        record = dict(time=time, step=step, checkpoint_sha256=entry['sha256'],
                      sldg_snapshot=str(snapshot), max_abs=float(np.max(np.abs(error))))
        if time == 30:
            traces = (px_line @ (pv_line @ nodal_slice).T).T
            fine_line = traces.mean(axis=1)
            tnn_line = evaluate(state['theta'], [x1], v_line)[:, 0]
            background = np.exp(-.5 * (v_line**2 + v2**2)) / (2*np.pi)
            assert np.isfinite(tnn_line).all() and np.isfinite(traces).all()
            record['profile_trace_jump'] = float(np.max(np.abs(traces[:, 0]-traces[:, 1])))
            np.savez_compressed(output / 'terminal_profile.npz', v=v_line, tnn=tnn_line,
                                fine=fine_line, background=background, time=time,
                                x1=x1, x2=x2, v2=v2)
        records.append(record)
        print(json.dumps(record), flush=True)

    np.savez_compressed(output / 'slice_data.npz', x=x, v=v, x2=x2, v2=v2,
                        times=times, delta=np.stack(errors))
    (output / 'extraction_provenance.json').write_text(json.dumps(dict(
        run=str(run), config=config, model_sha256=model_digest,
        diagnostics_sha256=sha256(run / 'diagnostics.csv'),
        records=records, x1=x1, x2=x2, v2=v2,
        profile_boundary_convention='arithmetic mean of the two x1 traces',
        slice_grid=[len(x), len(v)], profile_points=len(v_line),
        sldg_cells=cells, sldg_order=order,
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
