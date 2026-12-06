"""Evaluate the nodal polynomial inside each SLDG cell."""

import numpy as np
from scipy.sparse import csr_matrix


def interpolation(cells, order, targets, lower, upper):
    h = (upper-lower)/cells
    cell = np.clip(np.floor((targets-lower)/h).astype(int), 0, cells-1)
    z = 2*((targets-lower)/h-cell)-1
    nodes, _ = np.polynomial.legendre.leggauss(order)
    basis = np.ones((len(z),order))
    for j in range(order):
        for k in range(order):
            if k != j:
                basis[:,j] *= (z-nodes[k])/(nodes[j]-nodes[k])
    rows = np.repeat(np.arange(len(z)), order)
    cols = (cell[:,None]*order+np.arange(order)[None,:]).ravel()
    return csr_matrix((basis.ravel(), (rows,cols)), shape=(len(z),cells*order))
