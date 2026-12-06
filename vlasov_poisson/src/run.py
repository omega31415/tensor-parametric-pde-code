"""Train and evolve the TNN VP model; every accepted step is resumable."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import torch
from model import TensorNetwork, factor_targets
from physics import grids, initial_factors, inner, SeparatedPoisson, diagnostics, rhs_pairing
from gram import GramOperator, solve_cg

ROOT=Path(__file__).resolve().parent


def atomic_json(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)


def source_hashes():
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob('*.py')) if p.name in ('run.py','physics.py','gram.py','model.py','paper_br.py','initialization_targets.py')}
    for name in ('quadrature.py','br_pcg.py'):
        path=ROOT.parents[1]/'burgers/src'/name
        hashes['burgers/'+name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def save(path,state):
    temp=path.with_suffix('.tmp')
    torch.save(state,temp);os.replace(temp,path)


def setup(config,device):
    model=TensorNetwork(**config['model'],device=device,seed=config['seed'])
    nodes,weights=grids(**config['quadrature'],device=device)
    poisson=SeparatedPoisson(config['quadrature']['nx'],
                            length=config['quadrature'].get('length',4*math.pi),
                            device=device,**config['poisson'])
    return model,nodes,weights,poisson


def train(model,nodes,weights,config,out):
    settings=config['initialization']
    family=settings.get('target_family','redundant_rank3')
    if family=='cancel_pairs':
        from initialization_targets import compatible_targets
        target=compatible_targets(nodes,model.rank,config['alpha'],settings.get('pair_amplitude',.1))
    elif family=='redundant_rank3':target=factor_targets(nodes,model.rank,config['alpha'])
    else:raise ValueError('unknown initialization target family')
    norms=[(t.square()*w).sum().detach() for t,w in zip(target,weights)]
    def loss():
        return sum(((f-t).square()*w).sum()/n
                   for f,t,w,n in zip(model.evaluate(model.theta,nodes),target,weights,norms))
    optimizer=torch.optim.Adam([model.theta],lr=settings['adam_lr'])
    history=[];started=time.perf_counter()
    for step in range(settings['adam_steps']):
        optimizer.zero_grad();value=loss();value.backward();optimizer.step()
        if step%100==0 or step==settings['adam_steps']-1:
            history.append(dict(stage='Adam',iteration=step+1,loss=float(value.detach())))
    optimizer=torch.optim.LBFGS([model.theta],lr=1.,max_iter=settings['lbfgs_steps'],
                              history_size=30,line_search_fn='strong_wolfe',
                              tolerance_grad=1e-12,tolerance_change=1e-15)
    calls=0
    def closure():
        nonlocal calls
        optimizer.zero_grad();value=loss();value.backward();calls+=1
        if calls%100==0:
            history.append(dict(stage='LBFGS',iteration=calls,loss=float(value.detach())))
        return value
    if settings['lbfgs_steps']:
        optimizer.step(closure)
    if settings.get('linear_output_rcond') is not None:
        from initialization_targets import refit_outputs
        refit_outputs(model,nodes,weights,target,settings['linear_output_rcond'],family=='cancel_pairs')
    report=dict(seconds=time.perf_counter()-started,final_factor_loss=float(loss().detach()),
                lbfgs_closure_calls=calls,history=history,
                method='factorwise_supervised_Adam_LBFGS',defect_regularization=False)
    report.update(target_family=family,pair_amplitude=settings.get('pair_amplitude'),
                  linear_output_rcond=settings.get('linear_output_rcond'),
                  independent_output_parameters_during_evolution=True)
    atomic_json(out/'initialization.json',report)
    return report


def evaluate_initial(model,config,device):
    # Independent, refined quadrature including shifted spatial nodes.
    q=config['quadrature'].copy();q['nx']*=2;q['velocity_cells']*=2
    nodes,w=grids(**q,device=device)
    nodes[0]=nodes[0]+w[0][0]/3;nodes[1]=nodes[1]+w[1][0]/3
    with torch.no_grad():
        f=model.evaluate(model.theta,nodes);target=initial_factors(nodes,config['alpha'])
        norm=inner(target,target,w)
        error=inner(f,f,w)-2*inner(f,target,w)+norm
        rel=float((error.clamp_min(0)/norm).sqrt())
    # Field comparison uses uniform unshifted Fourier grid.
    nodes,w=grids(**q,device=device)
    p=SeparatedPoisson(q['nx'],length=q.get('length',4*math.pi),device=device,**config['poisson'])
    with torch.no_grad():
        f=model.evaluate(model.theta,nodes);t=initial_factors(nodes,config['alpha'])
        ef,_=p.field(f,w);et,_=p.field(t,w)
        error=sum(((a.T@b-c.T@d).square()*w[0][:,None]*w[1][None,:]).sum()
                  for (a,b),(c,d) in zip(ef,et))
        norm=sum(((a.T@b).square()*w[0][:,None]*w[1][None,:]).sum() for a,b in et)
        field_rel=float((error/norm).sqrt())
    return dict(refined_initial_relative_l2=rel,refined_initial_field_relative_l2=field_rel,
                validation_quadrature=q)


def evolve_rhs(model,theta,nodes,weights,poisson,config):
    start=time.perf_counter()
    operator=GramOperator(model,theta,nodes,weights)
    with torch.no_grad():
        f,df=model.evaluate(theta,nodes,True)
        fields,_=poisson.field(f,weights)
    # Only the independent test factors carry derivatives here.
    test=[a.detach().requires_grad_() for a in f]
    pairing=rhs_pairing(test,f,df,nodes,weights,fields)
    factor_rhs=torch.autograd.grad(pairing,test)
    rhs=operator.pullback(tuple(factor_rhs))[0].detach()
    direction,info=solve_cg(operator,rhs,**config['linear_solver'])
    info['rhs_seconds']=time.perf_counter()-start
    return direction,info


def advance(model,theta,nodes,w,poisson,config):
    dt=config['time']['dt'];infos=[]
    def rhs(t):
        direction,info=evolve_rhs(model,t,nodes,w,poisson,config);infos.append(info)
        return direction
    method=config['time']['integrator']
    k1=rhs(theta)
    if method=='euler':
        return theta+dt*k1,infos
    if method=='midpoint':
        return theta+dt*rhs(theta+dt*k1/2),infos
    if method=='rk4':
        k2=rhs(theta+dt*k1/2);k3=rhs(theta+dt*k2/2);k4=rhs(theta+dt*k3)
        return theta+dt*(k1+2*k2+2*k3+k4)/6,infos
    raise ValueError('unknown integrator')


def write_csv(path,rows):
    if not rows:return
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(temp,path)


def run(config,out,device,steps=None,resume=False,initialize_only=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(config.get('cpu_threads',2))
    hashes=source_hashes()
    if (out/'checkpoint.pt').exists() and not resume:
        raise ValueError('output already has a checkpoint; use --resume or a new output directory')
    model,nodes,w,poisson=setup(config,device)
    start=time.perf_counter()
    manifest=dict(config=config,source_sha256=hashes,python=sys.version,platform=platform.platform(),
                  torch=torch.__version__,device=device,parameter_count=model.theta.numel(),
                  gpu=torch.cuda.get_device_name(0) if str(device).startswith('cuda') else None,
                  poisson_multiplier_relative_error=poisson.multiplier_relative_error,
                  scope='TNN_Dirac_Frenkel_with_reference_physical_problem_not_reference_integrator')
    if resume:
        state=torch.load(out/'checkpoint.pt',map_location=device,weights_only=False)
        if state['config']!=config or state['source_sha256']!=hashes:
            raise ValueError('checkpoint config/source mismatch')
        with torch.no_grad():model.theta.copy_(state['theta'])
        elapsed_before=state['elapsed_seconds']
    else:
        atomic_json(out/'manifest.json',manifest)
        report=train(model,nodes,w,config,out)
        report.update(evaluate_initial(model,config,device))
        atomic_json(out/'initialization.json',report)
        with torch.no_grad():initial=diagnostics(model.evaluate(model.theta,nodes),nodes,w,poisson)
        row=dict(step=0,time=0.,**initial,mass_relative_drift=0.,energy_relative_drift=0.,
                 step_seconds=0.,cg_max_iterations=0,cg_max_relative_residual=0.)
        state=dict(theta=model.theta.detach().clone(),step=0,rows=[row],initial=initial,
                   linear_history=[],elapsed_seconds=time.perf_counter()-start,
                   config=config,source_sha256=hashes)
        save(out/'initial.pt',state);save(out/'checkpoint.pt',state)
        elapsed_before=0.
        print(json.dumps(dict(initialization=report),ensure_ascii=True),flush=True)
    final_step=round(config['time']['final']/config['time']['dt'])
    target_step=min(final_step,state['step']+steps) if steps is not None else final_step
    try:
        if not initialize_only:
            for step in range(state['step']+1,target_step+1):
                step_start=time.perf_counter()
                theta,infos=advance(model,model.theta.detach(),nodes,w,poisson,config)
                if not torch.isfinite(theta).all():raise RuntimeError('nonfinite parameters')
                with torch.no_grad():
                    values=diagnostics(model.evaluate(theta,nodes),nodes,w,poisson)
                if not all(math.isfinite(v) for v in values.values()):
                    raise RuntimeError('nonfinite diagnostics')
                with torch.no_grad():model.theta.copy_(theta)
                initial=state['initial']
                row=dict(step=step,time=step*config['time']['dt'],**values,
                         mass_relative_drift=(values['mass']-initial['mass'])/abs(initial['mass']),
                         energy_relative_drift=(values['total_energy']-initial['total_energy'])/abs(initial['total_energy']),
                         step_seconds=time.perf_counter()-step_start,
                         cg_max_iterations=max(i['iterations'] for i in infos),
                         cg_max_relative_residual=max(i['true_relative_residual'] for i in infos))
                state['rows'].append(row)
                state['linear_history'].extend([dict(step=step,stage=j+1,**i) for j,i in enumerate(infos)])
                state.update(theta=theta.detach().clone(),step=step,
                             elapsed_seconds=elapsed_before+time.perf_counter()-start)
                save(out/'checkpoint.pt',state)
                write_csv(out/'diagnostics.csv',state['rows'])
                write_csv(out/'linear_solves.csv',state['linear_history'])
                if step%config.get('log_every',10)==0 or step==target_step:
                    print(json.dumps(row),flush=True)
        write_csv(out/'diagnostics.csv',state['rows'])
        atomic_json(out/'status.json',dict(status='complete' if state['step']==final_step else 'partial',
                    step=state['step'],time=state['rows'][-1]['time'],
                    elapsed_seconds=state['elapsed_seconds'],
                    max_allocated_cuda_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0))
    except BaseException as error:
        atomic_json(out/'status.json',dict(status='failed',last_accepted_step=state['step'],
                    error=repr(error),linear_failure=getattr(error,'diagnostics',None)))
        raise
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--steps',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--initialize-only',action='store_true')
    args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8'))
    run(config,args.output,args.device,args.steps,args.resume,args.initialize_only)
