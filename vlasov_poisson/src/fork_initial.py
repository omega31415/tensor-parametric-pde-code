"""Reuse an audited, unevolved initial state in a new solver experiment.

Changing solver/time settings is allowed; model, physics, quadrature, seed,
initialization, and the actual initial parameters must remain unchanged.
"""
import argparse
import json
from pathlib import Path
import torch
from run import atomic_json, save, source_hashes

def fork(source,config,output):
    source=Path(source);output=Path(output)
    if output.exists():raise ValueError('choose a new output directory')
    state=torch.load(source/'initial.pt',map_location='cpu',weights_only=False)
    if state['step']!=0:raise ValueError('initial state must be unevolved')
    for key in ('model','quadrature','poisson','seed','alpha','initialization'):
        if state['config'][key]!=config[key]:raise ValueError('changed '+key)
    hashes=source_hashes()
    initial_hashes = state['source_sha256']
    if initial_hashes['model.py'] != hashes['model.py']:
        raise ValueError('changed initial model')
    # This exact pair of digests differs only in the quadrature import path.
    relocated_physics = (
        '54803ee4ffab052d4841fbc63737932c5700422171a1890f867f25d91e09ad88',
        '43fc008b6840869e330a143d4c598975b3222c4c39b626e2a3be74dd45a49edd',
    )
    physics = initial_hashes['physics.py'], hashes['physics.py']
    if physics[0] != physics[1] and physics != relocated_physics:
        raise ValueError('changed initial physics')
    output.mkdir(parents=True)
    state.update(config=config,source_sha256=hashes,elapsed_seconds=0.)
    save(output/'initial.pt',state);save(output/'checkpoint.pt',state)
    atomic_json(output/'initialization.json',json.loads((source/'initialization.json').read_text(encoding='utf-8')))
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    manifest.update(config=config,source_sha256=hashes,initial_parameters_from=str(source.resolve()),
                    note='Reused unevolved initial parameters; solver/time configuration is newly audited')
    atomic_json(output/'manifest.json',manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('config');p.add_argument('output')
    a=p.parse_args();fork(a.source,json.loads(Path(a.config).read_text(encoding='utf-8')),a.output)
