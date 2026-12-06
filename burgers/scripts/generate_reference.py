"""Generate periodic Fourier–Galerkin references for the two-dimensional Burgers test."""

import argparse
from pathlib import Path

import numpy as np
from scipy.fft import fft, irfft2, next_fast_len, rfft2


def initial_coefficients(cutoff, grid):
    theta = 2 * np.pi * np.arange(grid) / grid
    s = np.sin(theta)
    x = fft(np.exp(3 * s) + np.exp(-3 * s), norm="forward")
    y = fft(np.exp(s) - np.exp(-s), norm="forward")
    modes = np.arange(-cutoff, cutoff + 1)
    return 0.01 * np.outer(x[modes], y[:cutoff + 1])


def integrate(times, output, cutoff=192, initial_grid=2048, dt=1e-4, workers=1):
    if any(not np.isfinite(t) or t < 0 or
           not np.isclose(round(t / dt) * dt, t, rtol=0, atol=1e-12) for t in times):
        raise ValueError("each requested time must be a nonnegative multiple of dt")
    steps = {round(t / dt): t for t in times}
    last_step = max(steps)
    if initial_grid <= 2 * cutoff:
        raise ValueError("the initial DFT grid must resolve the requested cutoff")
    # Padding beyond 3K prevents aliases in the quadratic term from entering [-K,K].
    padded_size = next_fast_len(3 * cutoff + 1, real=True)
    kx = np.arange(-cutoff, cutoff + 1)
    ky = np.arange(cutoff + 1)
    rows = kx % padded_size
    work = np.zeros((padded_size, padded_size // 2 + 1), dtype=np.complex128)
    derivative = -0.5j * (kx[:, None] + ky[None, :])
    diffusion = -0.01 * (kx[:, None] ** 2 + ky[None, :] ** 2)

    def rhs(state):
        work[rows, :cutoff + 1] = state
        field = irfft2(work, s=(padded_size, padded_size), norm="forward", workers=workers)
        field *= field
        product = rfft2(field, norm="forward", workers=workers)
        return derivative * product[rows, :cutoff + 1] + diffusion * state

    output.mkdir(parents=True, exist_ok=True)
    state = initial_coefficients(cutoff, initial_grid)
    for step in range(last_step + 1):
        if step in steps:
            # Restore negative y modes by Hermitian symmetry.
            full = np.concatenate((state[::-1, :0:-1].conj(), state), axis=1)
            path = output / f"T_{steps[step]:g}.npy"
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, full)
            path.with_suffix(".tmp").replace(path)
            print(path, flush=True)
        if step == last_step:
            break
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--times", nargs="+", type=float, default=[0, 0.005, 2, 4])
    parser.add_argument("--cutoff", type=int, default=192)
    parser.add_argument("--initial-grid", type=int, default=2048)
    parser.add_argument("--dt", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.cutoff, args.initial_grid, args.dt, args.workers) <= 0:
        parser.error("cutoff, initial grid, dt and workers must be positive")
    integrate(args.times, args.output, args.cutoff, args.initial_grid, args.dt, args.workers)


if __name__ == "__main__":
    main()
