"""Separated 2D2V VP operators. Factors have shape (rank, nodes).

Convention: rho=int f dv-1; -Delta phi=rho; E=-grad phi;
df/dt=-v.grad_x f-E.grad_v f. No full four-dimensional grid is needed.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import math
import numpy as np
import torch

_path = Path(__file__).resolve().parents[2] / 'burgers/src/quadrature.py'
_spec = importlib.util.spec_from_file_location('vp_burgers_quadrature', _path)
_quad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_quad)


def grids(nx=32, velocity_cells=12, velocity_order=6, vmax=6., length=4*math.pi,
          device='cpu'):
    x = torch.arange(nx, dtype=torch.float64, device=device)*length/nx
    wx = torch.full_like(x, length/nx)
    v, wv = _quad.composite_quadrature_1d(
        velocity_order, -vmax, vmax, velocity_cells, dtype=torch.float64, device=device)
    return [x, x, v.detach(), v.detach()], [wx, wx, wv.detach(), wv.detach()]


def initial_factors(nodes, alpha=.01):
    x, y, v, u = nodes
    one = lambda z: torch.ones_like(z)
    m = lambda z: torch.exp(-z*z/2)/math.sqrt(2*math.pi)
    return [torch.stack((one(x), alpha*torch.cos(x/2), one(x))),
            torch.stack((one(y), one(y), alpha*torch.cos(y/2))),
            m(v).repeat(3, 1), m(u).repeat(3, 1)]


def inner(a, b, weights):
    product = torch.ones((a[0].shape[0], b[0].shape[0]),
                         dtype=a[0].dtype, device=a[0].device)
    for ai, bi, wi in zip(a, b, weights):
        product = product * ((ai*wi) @ bi.T)
    return product.sum()


class SeparatedPoisson:
    """Laplace exponential sum, 1/lambda = int exp(-t lambda) dt.

    Gauss-Legendre in log(t), physically scaled Fourier wavenumbers.
    E is returned as two pairs of rank-(terms*source_rank) factors.
    The constant charge mode is projected out; its value is reported separately.
    Even-grid Nyquist derivatives are zero (real spectral convention).
    """
    def __init__(self, nx, length=4*math.pi, terms=160, tolerance=1e-10, device='cpu'):
        if nx < 4 or terms < 1 or not 0 < tolerance < 1:
            raise ValueError('invalid Poisson discretization')
        self.length, self.nx = length, nx
        self.k = 2*math.pi*torch.fft.fftfreq(nx, d=length/nx, dtype=torch.float64, device=device)
        lam_min = (2*math.pi/length)**2
        lam_max = float(2*self.k.square().max())
        lo = math.log(tolerance/lam_max)
        hi = math.log(math.log(1/tolerance)/lam_min)
        z, w = np.polynomial.legendre.leggauss(terms)
        s = torch.as_tensor((hi+lo)/2+(hi-lo)*z/2, dtype=torch.float64, device=device)
        self.t = s.exp()
        self.a = torch.as_tensor(w*(hi-lo)/2, dtype=torch.float64, device=device)*self.t
        self.heat = torch.exp(-self.t[:, None]*self.k[None, :].square())
        self.dk = self.k.clone()
        if nx % 2 == 0:
            self.dk[nx//2] = 0
        lam = (self.k[:, None]**2+self.k[None, :]**2).flatten()
        lam = lam[lam > 0]
        approx = (self.a[:, None]*torch.exp(-self.t[:, None]*lam)).sum(0)
        self.multiplier_relative_error = float((approx*lam-1).abs().max())
        if self.multiplier_relative_error > 10*tolerance:
            raise ValueError('exponential sum unresolved; increase poisson terms')

    def field(self, factors, weights):
        c = (factors[2]*weights[2]).sum(1)*(factors[3]*weights[3]).sum(1)
        fx, fy = (torch.fft.fft(factors[i], dim=-1) for i in range(2))
        h = self.heat[:, None, :]
        sx = torch.fft.ifft(h*fx[None], dim=-1).real
        sy = torch.fft.ifft(h*fy[None], dim=-1).real
        dx = torch.fft.ifft((-1j*self.dk)[None,None,:]*h*fx[None], dim=-1).real
        dy = torch.fft.ifft((-1j*self.dk)[None,None,:]*h*fy[None], dim=-1).real
        ac = self.a[:, None, None]*c[None, :, None]
        flat = lambda z: z.reshape(-1, self.nx)
        fields = [(flat(ac*dx), flat(sy)), (flat(ac*sx), flat(dy))]
        charge_mean = (c*factors[0].mean(1)*factors[1].mean(1)).sum()-1
        return fields, float(charge_mean.detach())


def diagnostics(factors, nodes, weights, poisson):
    moments = [(f*w).sum(1) for f, w in zip(factors, weights)]
    mass = torch.stack(moments).prod(0).sum()
    kinetic = mass*0
    for d in (2, 3):
        m = moments.copy()
        m[d] = (factors[d]*weights[d]*nodes[d]**2).sum(1)/2
        kinetic = kinetic+torch.stack(m).prod(0).sum()
    fields, mean = poisson.field(factors, weights)
    # 2D reconstruction is deliberate: avoids quadratic dependence on the
    # exponential-sum rank when evaluating energy.
    electric = sum(((a.T@b)**2*weights[0][:,None]*weights[1][None,:]).sum()
                   for a, b in fields)
    return dict(mass=float(mass), kinetic_energy=float(kinetic),
                electric_l2_squared=float(electric), electric_energy=float(electric/2),
                total_energy=float(kinetic+electric/2), charge_mean_removed=mean)


def rhs_pairing(test, factors, derivatives, nodes, weights, fields):
    """<test, N(f)> using 1D contractions and a 2D electric field only.

    Differentiating wrt test parameters gives the Dirac--Frenkel RHS.
    Source factors, derivatives, and E must be detached for this operation.
    """
    value = test[0].sum()*0
    for d in (0, 1):
        transport = factors.copy()
        transport[d] = derivatives[d]
        transport[d+2] = transport[d+2]*nodes[d+2]
        value = value-inner(test, transport, weights)
        e = fields[d][0].T@fields[d][1]
        # Spatial overlap for every pair of test/source ranks.
        ax = test[0][:,None,:]*factors[0][None,:,:]*weights[0]
        ay = test[1][:,None,:]*factors[1][None,:,:]*weights[1]
        spatial = torch.einsum('abx,xy,aby->ab', ax, e, ay)
        for j in (2, 3):
            source = derivatives[j] if j == d+2 else factors[j]
            spatial = spatial*((test[j]*weights[j])@source.T)
        value = value-spatial.sum()
    return value
