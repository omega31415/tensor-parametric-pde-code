"""Exact factor-contracted matrix-free Gram action and audited CG baseline.

No Nyström preconditioner is assumed. G = J* W J for the four-dimensional
tensor product quadrature; neither J on a full grid nor a dense G is stored.
"""
import time
import torch
from torch.func import jvp, vjp, vmap


class GramOperator:
    def __init__(self, model, theta, nodes, weights):
        self.model, self.theta, self.nodes, self.weights=model,theta,nodes,weights
        self.fun=lambda t: tuple(model.evaluate(t,nodes))
        f, self.pullback=vjp(self.fun, theta)
        self.f=[x.detach() for x in f]
        # Independent subnetworks permit true diagonal/block-column actions.
        # These local closures evaluate only one subnetwork, unlike padding a
        # local direction with zeros and invoking the full Gram operator.
        self.local_funs=[];self.local_pullbacks=[];self.local_theta=[]
        size=theta.numel()//4
        for d in range(4):
            start=d*size
            k=torch.arange(1,model.harmonics+1,dtype=theta.dtype,device=theta.device)[:,None]
            z=k*model.scales[d]*nodes[d][None,:]
            features=torch.stack((z.cos()/k,z.sin()/k),dim=1).flatten(0,1)
            layout=model.layout[d]
            def local(t,features=features,layout=layout,start=start):
                h=features
                for j,(offset,no,ni) in enumerate(layout):
                    offset-=start
                    h=t[offset:offset+no*ni].view(no,ni)@h+t[offset+no*ni:offset+no*ni+no,None]
                    if j!=len(layout)-1:h=torch.tanh(h)
                return h
            t=theta[start:start+size]
            _,pullback=vjp(local,t)
            self.local_funs.append(local);self.local_pullbacks.append(pullback);self.local_theta.append(t)
        self.c=[(a*w)@a.T for a,w in zip(self.f,weights)]
        self.excluded={}
        for i in range(4):
            for j in range(4):
                p=torch.ones_like(self.c[0])
                for k in range(4):
                    if k!=i and k!=j:
                        p=p*self.c[k]
                self.excluded[i,j]=p

    def action(self, direction):
        _,tangent=jvp(self.fun,(self.theta,),(direction,))
        tangent=[a.detach() for a in tangent]
        cross=[(a*w)@b.T for a,b,w in zip(self.f,tangent,self.weights)]
        adj=[]
        for i in range(4):
            h=self.excluded[i,i]@tangent[i]
            for j in range(4):
                if i!=j:
                    h=h+(self.excluded[i,j]*cross[j])@self.f[i]
            adj.append(h*self.weights[i])
        return self.pullback(tuple(adj))[0].detach()

    def matmat(self, directions, chunk=8):
        """Bounded batching of exact column actions; no Jacobian materialization."""
        return torch.cat([vmap(self.action,in_dims=1,out_dims=1)(directions[:,j:j+chunk])
                          for j in range(0,directions.shape[1],chunk)],dim=1)

    def block_diagonal_matmat(self, block, directions, chunk=8):
        def action(direction):
            _,tangent=jvp(self.local_funs[block],(self.local_theta[block],),(direction,))
            adj=(self.excluded[block,block]@tangent.detach())*self.weights[block]
            return self.local_pullbacks[block](adj)[0].detach()
        return torch.cat([vmap(action,in_dims=1,out_dims=1)(directions[:,j:j+chunk])
                          for j in range(0,directions.shape[1],chunk)],dim=1)

    def block_column_matmat(self, block, directions, chunk=8):
        def action(direction):
            _,tangent=jvp(self.local_funs[block],(self.local_theta[block],),(direction,))
            tangent=tangent.detach()
            cross=(self.f[block]*self.weights[block])@tangent.T
            result=[]
            for i in range(4):
                adj=(self.excluded[i,i]@tangent if i==block else
                     (self.excluded[i,block]*cross)@self.f[i])
                result.append(self.local_pullbacks[i](adj*self.weights[i])[0].detach())
            return torch.cat(result)
        return torch.cat([vmap(action,in_dims=1,out_dims=1)(directions[:,j:j+chunk])
                          for j in range(0,directions.shape[1],chunk)],dim=1)


def solve_cg(operator, rhs, ridge=1e-6, rtol=1e-6, atol=1e-12,
             max_iter=600, refresh=25, sketch_rank=0, sketch_seed=123, paper_br_rank=0,
             paper_global_rank=0):
    if ridge <= 0 or rtol < 0 or atol < 0 or max_iter < 1:
        raise ValueError('invalid CG settings')
    if paper_br_rank or paper_global_rank:
        if sketch_rank or (paper_br_rank and paper_global_rank):raise ValueError('choose one sketch')
        if paper_global_rank and paper_global_rank%4:raise ValueError('matched global rank must be divisible by 4')
        from paper_br import solve
        return solve(operator,rhs,ridge,rtol,atol,max_iter,refresh,
                     paper_br_rank or paper_global_rank//4,sketch_seed,
                     mode='range' if paper_br_rank else 'global')
    start=time.perf_counter()
    action=lambda p: operator.action(p)+ridge*p
    preconditioner=lambda r:r
    if sketch_rank:
        # Global Gaussian Nyström baseline. This is a new VP implementation,
        # not an assertion about the undocumented paper VP preconditioner.
        rank=min(sketch_rank,len(rhs))
        generator=torch.Generator(device=rhs.device).manual_seed(sketch_seed)
        q=torch.linalg.qr(torch.randn(len(rhs),rank,generator=generator,
                                     dtype=rhs.dtype,device=rhs.device),mode='reduced').Q
        y=operator.matmat(q)
        core=(q.T@y);core=(core+core.T)/2
        eig,v=torch.linalg.eigh(core)
        keep=eig>max(float(eig.max())*1e-12,torch.finfo(rhs.dtype).tiny)
        factor=(y@v[:,keep])/eig[keep].sqrt()
        u,s,_=torch.linalg.svd(factor,full_matrices=False)
        def preconditioner(r):
            ur=u.T@r
            return (r-u@ur)/ridge+u@(ur/(s*s+ridge))
    build_seconds=time.perf_counter()-start
    x=torch.zeros_like(rhs)
    norm=float(rhs.norm())
    target=max(atol,rtol*norm)
    r=rhs.clone();z=preconditioner(r);p=z.clone();rr=torch.dot(r,z)
    converged=float(r.norm())<=target
    iterations=0
    for it in range(max_iter if not converged else 0):
        ap=action(p)
        denom=torch.dot(p,ap)
        if not torch.isfinite(denom) or denom <= 0:
            raise RuntimeError('CG lost positive definiteness')
        alpha=rr/denom
        x=x+alpha*p
        r=r-alpha*ap
        iterations=it+1
        # True residual confirmation; restart when recurrence is refreshed.
        needs_check=float(r.norm())<=target or iterations%refresh==0
        if needs_check:
            r=rhs-action(x)
        z=preconditioner(r)
        new_rr=torch.dot(r,z)
        if float(r.norm())<=target:
            converged=True
            break
        p=z.clone() if needs_check else z+(new_rr/rr)*p
        rr=new_rr
    residual=rhs-action(x)
    elapsed=time.perf_counter()-start
    info=dict(solver='matrix_free_PCG' if sketch_rank else 'matrix_free_CG',
              preconditioner='global_spectral_Nystrom' if sketch_rank else 'identity',
              sketch_rank=sketch_rank,sketch_seed=sketch_seed,
              preconditioner_build_seconds=build_seconds,ridge=ridge,
              rtol=rtol,atol=atol,max_iter=max_iter,iterations=iterations,
              rhs_norm=norm,true_residual_norm=float(residual.norm()),
              true_relative_residual=float(residual.norm())/max(norm,1e-300),
              unregularized_relative_residual=float((residual+ridge*x).norm())/max(norm,1e-300),
              converged=converged,seconds=elapsed)
    if not converged:
        error=RuntimeError(f'CG failed: {info}')
        error.diagnostics=info
        raise error
    return x,info
