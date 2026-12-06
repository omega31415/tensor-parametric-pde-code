"""Opt-in RHS/RK4 backends; imports production code without modifying it.

The batch backend preserves the production derivatives. The cached backend is
experimental and must not be selected for production from short tests alone.
Callers own theta and output directories; no checkpoints or jobs are touched.
"""
import time
import torch
from gram import GramOperator,solve_cg
from physics import rhs_pairing
from cached_operator import CachedGramOperator


class BatchedGramOperator(GramOperator):
    def __init__(self,*args,chunk=64,**kwargs):
        super().__init__(*args,**kwargs)
        if chunk<1:raise ValueError('chunk must be positive')
        self.chunk=chunk

    def block_diagonal_matmat(self,block,directions,chunk=None):
        return super().block_diagonal_matmat(block,directions,self.chunk if chunk is None else chunk)

    def block_column_matmat(self,block,directions,chunk=None):
        return super().block_column_matmat(block,directions,self.chunk if chunk is None else chunk)


def evolve_rhs(model,theta,nodes,weights,poisson,config,backend='batch',chunk=64):
    if backend not in ('batch','cached'):raise ValueError('unknown backend')
    cls=BatchedGramOperator if backend=='batch' else CachedGramOperator
    start=time.perf_counter()
    operator=cls(model,theta,nodes,weights,chunk=chunk)
    with torch.no_grad():
        f,df=model.evaluate(theta,nodes,True)
        fields,_=poisson.field(f,weights)
    test=[a.detach().requires_grad_() for a in f]
    pairing=rhs_pairing(test,f,df,nodes,weights,fields)
    factor_rhs=torch.autograd.grad(pairing,test)
    rhs=operator.pullback(tuple(factor_rhs))[0].detach()
    direction,info=solve_cg(operator,rhs,**config['linear_solver'])
    info.update(rhs_seconds=time.perf_counter()-start,matmat_chunk_size=chunk,
                execution_backend=backend)
    return direction,info


def advance(model,theta,nodes,weights,poisson,config,backend='batch',chunk=64):
    if config['time']['integrator']!='rk4':raise ValueError('this adapter requires RK4')
    dt=config['time']['dt'];infos=[]
    def rhs(t):
        direction,info=evolve_rhs(model,t,nodes,weights,poisson,config,backend,chunk)
        infos.append(info)
        return direction
    k1=rhs(theta);k2=rhs(theta+dt*k1/2);k3=rhs(theta+dt*k2/2);k4=rhs(theta+dt*k3)
    return theta+dt*(k1+2*k2+2*k3+k4)/6,infos
