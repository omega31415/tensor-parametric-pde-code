"""Frozen optimized production entry: t=0 weights, rtol1e-8, dt0.0025, batch256."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import torch
import run as core
import optimized_backend

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE_HASHES=core.source_hashes


def source_hashes():
    hashes=BASE_HASHES()
    for name in ('optimized_backend.py','cached_operator.py','optimized_launch.py','fork_initial.py','launch_archived.py'):
        hashes[name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    return hashes


def advance(model,theta,nodes,w,poisson,config):
    value,infos=optimized_backend.advance(model,theta,nodes,w,poisson,config,backend='cached',chunk=256)
    if len(infos)!=4 or any(i['matmat_chunk_size']!=256 or i['local_rank']!=256 or not i['converged'] for i in infos):
        raise RuntimeError('execution settings or residual acceptance mismatch')
    for info in infos:info['preconditioner_rebuilt_this_stage']=True
    return value,infos


core.source_hashes=source_hashes
core.advance=advance
from fork_initial import fork
from launch_archived import launch


def verify_bundle():
    expected=json.loads((ROOT/'configs/bundle_manifest.json').read_text(encoding='utf-8'))
    for name,digest in expected['files'].items():
        if hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('bundle hash mismatch: '+name)
    return expected


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--initial-source',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--steps',type=int)
    args=ap.parse_args()
    verify_bundle()
    config=json.loads((ROOT/'configs/production_base.json').read_text(encoding='utf-8'))
    if config['linear_solver']['paper_br_rank']!=256 or config['linear_solver']['rtol']!=1e-8 or config['linear_solver']['ridge']!=1e-7 or config['time']!={'dt':.0025,'final':30,'integrator':'rk4'}:
        raise ValueError('production numerical configuration mismatch')
    initial=torch.load(args.initial_source/'initial.pt',map_location='cpu',weights_only=False)
    if initial['step']!=0 or len(initial['rows'])!=1 or initial['rows'][0]['time']!=0 or initial['linear_history']:
        raise ValueError('source is not an unevolved initial state')
    out=args.output
    if not out.exists():
        fork(args.initial_source,config,out)
        state=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
        if not torch.equal(state['theta'],initial['theta']) or state['step']!=0:
            raise RuntimeError('initial parameters were not preserved')
        core.atomic_json(out/'initial_verification.json',dict(step=0,time=0,rows=1,linear_history=0,
            weights_bitwise_equal=True,source=str(args.initial_source.resolve()),
            source_initial_sha256=hashlib.sha256((args.initial_source/'initial.pt').read_bytes()).hexdigest(),
            config_sha256=hashlib.sha256((ROOT/'configs/production_base.json').read_bytes()).hexdigest(),
            initialization_refitted=False,source_sha256=source_hashes()))
        manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        manifest.update(device=args.device,execution_settings=dict(backend='cached_v2',batch_columns=256,
            local_sketch_rank=256,total_sketch_rank=1024,rebuild_every_rk_stages=1,
            archive_interval=1.,all_settings_fixed_from_t0=True),python=sys.version,torch=torch.__version__)
        core.atomic_json(out/'manifest.json',manifest)
    elif not args.resume:
        raise ValueError('output exists; explicit --resume required')
    state=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
    if state['config']!=config or state['source_sha256']!=source_hashes():
        raise RuntimeError('checkpoint configuration or frozen source mismatch')
    if args.prepare_only:
        print(json.dumps(dict(status='prepared',step=state['step'],initial_weights_equal=torch.equal(initial['theta'],state['theta']),output=str(out))),flush=True)
        return
    metadata=dict(device=args.device,torch=torch.__version__,python=sys.version,platform=platform.platform(),
        gpu=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None,
        start_step=state['step'],execution_backend='cached_v2',batch_columns=256,local_rank=256,
        rebuild_every_rk_stages=1,source_sha256=source_hashes())
    core.atomic_json(out/f'device_start_{state["step"]:08d}.json',metadata)
    print(json.dumps(metadata),flush=True)
    launch(config,out,device=args.device,steps=args.steps,resume=True,interval=1.)


if __name__=='__main__':main()
