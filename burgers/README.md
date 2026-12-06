# Two-dimensional viscous Burgers equation

The five initializations use the same
rank-50 TNN weights within each seed. The four Gauss–Newton variants use the
P2 weights and a BR-PCG cap of 40 iterations with absolute tolerance
`1e-13` and finite inexact direction acceptance. The paper figures use seed
`91110008`. Its archived untrained weights are in `inputs/raw_initial.pt`. The training command uses this file by default.

Generate the Fourier coefficients and run the TNN experiment from this directory.

```sh
python scripts/generate_reference.py --output output/reference --workers 4
python scripts/run_paper.py train --device cuda
python scripts/run_paper.py short --device cuda
python scripts/run_paper.py long --device cuda
python scripts/initialization_errors.py
```

The Fourier generator uses frequency cutoff 192, a 2048-point DFT grid per
dimension for the initial coefficients, and RK4 with time step `1e-4`.
Use `--times 0 0.005` for the short experiment alone. Pass `--references`
to use Fourier coefficients from a different directory.

The short sweep uses the nine evolution regularizations from `1e-12` through
`1e-4`, RK4 with time step `0.001`, and direct Gram solves. Linear-solver
failures are retried from the same initial weights with finite-direct
acceptance. The long run uses GN+`L2`+defect, time step `0.0005` and fixed
regularization `1e-12` to time 4, with field evaluations at times 0, 2 and 4.

`--method` selects one initializer for `train` or one row of the `short`
sweep. Use `--seed` consistently across stages. `--initial` accepts a
compatible raw checkpoint for comparison with an earlier initialization.
See [the configuration](configs/experiment_contract.json) for solver and
training options.

The GN checkpoint errors use a uniform 512 by 512 grid and the inverse Fourier transform of `T_0.npy`. The evaluation writes one row every 25 steps for each GN method. The Adam and L-BFGS training history contains `global_step`, `stage` and `fit_rel_l2`. The displayed Adam trend is the trailing mean of up to 50 Adam samples. The L-BFGS samples use their recorded values. The long-time field files contain the prediction and reference. Their signed difference on the paper grid is `(prediction - reference.real).T` for display with the first coordinate horizontal.
