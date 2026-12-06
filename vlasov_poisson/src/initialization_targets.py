"""Nonredundant tangent directions at the same Landau initial function.

Three physical CP terms are supplemented with cancelling pairs. Parameters of
the paired output channels remain independent during evolution; this is an
initial state choice, not a tied-weight architecture or an analytic background.
"""
import math
import torch
from physics import initial_factors


def compatible_targets(nodes,rank,alpha=.01,pair_amplitude=.1):
    if rank<7 or (rank-3)%2 or pair_amplitude<=0:
        raise ValueError('compatible initialization requires odd rank >=7 and positive pair amplitude')
    base=initial_factors(nodes,alpha)
    # Balance the three physical term amplitudes over all four factors.
    target=[[] for _ in range(4)]
    for r in range(3):
        amplitude=1. if r==0 else alpha
        for d in range(4):
            a=base[d][r]
            if r==1 and d==0:a=a/alpha
            if r==2 and d==1:a=a/alpha
            target[d].append(a*amplitude**.25)
    specifications=[]
    for order in (1,2,3):
        for harmonic in (1,2):
            for phase in ('sin','cos'):
                for axis in (0,1):specifications.append((axis,harmonic,phase,order,False))
    specifications.extend([(0,1,'sin',1,True),(1,1,'sin',1,True)])
    for pair in range((rank-3)//2):
        axis,harmonic,phase,order,cross=specifications[pair%len(specifications)]
        factors=[]
        for d,x in enumerate(nodes):
            if d<2:
                if d==axis:
                    angle=harmonic*x/2
                    a=angle.sin() if phase=='sin' else angle.cos()
                elif cross:a=torch.cos(x/2)
                else:a=torch.ones_like(x)
            else:
                a=torch.exp(-x*x/2)/math.sqrt(2*math.pi)
                if d==axis+2:
                    polynomial=(x if order==1 else x*x-1 if order==2 else x*x*x-3*x)
                    a=a*polynomial/math.sqrt(math.factorial(order))
            factors.append(a*pair_amplitude**.25)
        for sign in (1.,-1.):
            for d in range(4):target[d].append(factors[d]*(sign if d==0 else 1.))
    return [torch.stack(a) for a in target]


def refit_outputs(model,nodes,weights,targets,rcond=1e-8,enforce_pairs=False):
    # CPU SVD is confined to initialization least squares; the Gram
    # preconditioner remains the released SVD-free implementation.
    theta=model.theta.detach().cpu().clone()
    with torch.no_grad():
        for d,(raw_x,layout,scale) in enumerate(zip(nodes,model.layout,model.scales)):
            x=raw_x.cpu();w=weights[d].cpu();target=targets[d].cpu()
            k=torch.arange(1,model.harmonics+1,dtype=theta.dtype)[:,None]
            z=k*scale*x[None,:]
            h=torch.stack((z.cos()/k,z.sin()/k),dim=1).flatten(0,1)
            for off,no,ni in layout[:-1]:
                h=torch.tanh(theta[off:off+no*ni].reshape(no,ni)@h+theta[off+no*ni:off+no*ni+no,None])
            off,no,ni=layout[-1]
            a=torch.cat([h,torch.ones(1,h.shape[1],dtype=theta.dtype)]).T
            solution=torch.linalg.lstsq(a*w.sqrt()[:,None],target.T*w.sqrt()[:,None],
                                      rcond=rcond,driver='gelsd').solution.T
            if enforce_pairs:
                for r in range(3,model.rank,2):
                    solution[r+1]=solution[r]*(-1 if d==0 else 1)
            theta[off:off+no*ni]=solution[:,:-1].flatten()
            theta[off+no*ni:off+no*ni+no]=solution[:,-1]
        model.theta.copy_(theta.to(model.theta.device))
