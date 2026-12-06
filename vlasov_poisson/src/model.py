"""Four independent one-dimensional TNN subnetworks with physical periods.

Uses the same weighted harmonic inputs and tanh MLP construction as Burgers,
but separate coordinate scales and matrix-free parameter differentiation.
"""
import math
import torch


class TensorNetwork:
    def __init__(self, rank=8, width=16, layers=4, harmonics=6, vmax=6.,
                 length=4*math.pi, device='cpu', seed=0):
        self.rank, self.harmonics = rank, harmonics
        self.scales = [2*math.pi/length]*2+[math.pi/vmax]*2
        sizes = [2*harmonics]+[width]*layers+[rank]
        self.layout = []
        generator = torch.Generator(device=device).manual_seed(seed)
        values = []
        offset = 0
        for d in range(4):
            block = []
            for ni, no in zip(sizes[:-1], sizes[1:]):
                weight = torch.randn(no, ni, generator=generator, dtype=torch.float64,
                                     device=device)/math.sqrt(ni)
                bias = torch.zeros(no, dtype=torch.float64, device=device)
                block.append((offset, no, ni))
                values.extend([weight.flatten(), bias])
                offset += no*ni+no
            self.layout.append(block)
        self.theta = torch.nn.Parameter(torch.cat(values))

    def evaluate(self, theta, nodes, derivatives=False):
        factors, grads = [], []
        for block, scale, x in zip(self.layout, self.scales, nodes):
            k = torch.arange(1, self.harmonics+1, dtype=x.dtype, device=x.device)[:,None]
            z = k*scale*x[None,:]
            h = torch.stack((z.cos()/k, z.sin()/k), dim=1).flatten(0,1)
            dh = torch.stack((-scale*z.sin(), scale*z.cos()), dim=1).flatten(0,1)
            for j, (offset, no, ni) in enumerate(block):
                weight = theta[offset:offset+no*ni].view(no,ni)
                bias = theta[offset+no*ni:offset+no*ni+no,None]
                h = weight@h+bias
                if derivatives:
                    dh = weight@dh
                if j != len(block)-1:
                    h = torch.tanh(h)
                    if derivatives:
                        dh = (1-h*h)*dh
            factors.append(h)
            grads.append(dh)
        return (factors, grads) if derivatives else factors


def factor_targets(nodes, rank, alpha=.01):
    """Balanced redundant rank-3 decomposition for factorwise pretraining.

    Redundancy supplies the requested rank without changing the initial target.
    Hidden weights start independently; no analytic background is added to f.
    """
    if rank < 3:
        raise ValueError('initialization requires rank >= 3')
    targets=[[] for _ in range(4)]
    for r in range(rank):
        group=r%3
        count=len(range(group,rank,3))
        scale=((1 if group==0 else alpha)/count)**.25
        for d,x in enumerate(nodes):
            if d >= 2:
                t=torch.exp(-x*x/2)/math.sqrt(2*math.pi)
            elif (group==1 and d==0) or (group==2 and d==1):
                t=torch.cos(x/2)
            else:
                t=torch.ones_like(x)
            targets[d].append(scale*t)
    return [torch.stack(a) for a in targets]
