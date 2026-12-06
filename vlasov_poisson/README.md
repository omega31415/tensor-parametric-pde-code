# Vlasov–Poisson

| Directory | Contents |
| --- | --- |
| `scripts/` | Paper run entry point, SLDG comparison and diagnostics |
| `src/` | TNN, initial factor fitting, VP operators, Gram solves and time integration |
| `configs/` | Production base configuration and checksum manifest |
| `inputs/compatible_initial/` | Archived time-zero state and its initialization record |

## Initialization

The rank-55 TNN was initialized on the CPU by supervised, weighted least-squares fitting of the four one-dimensional factor networks to analytic targets. The targets contain the three physical separable terms of the weak Landau initial distribution and 26 pairs of cancelling terms. Training used 3,000 Adam steps followed by L-BFGS (iteration cap 10,000), then a weighted least-squares refit of the output layers. The fit used no projection-defect term. See [the initialization record](inputs/compatible_initial/initialization.json) and [the fitting code](src/run.py).

The production run reads the saved time-zero weights. The Block-Range Nyström preconditioner is used for the Gram solves in time evolution. Its local sketch rank is 768, the ridge is `1e-7`, and the RK4 time step is 0.0025. The two shared numerical routines in `../burgers/src/` provide Gauss–Legendre quadrature and the Block-Range Nyström–PCG implementation.

## Time evolution

From this directory, run:

```sh
python scripts/launch_ranked.py --out output/tnn --device cuda
```

Use `--prepare-only` to verify the bundle and write the initial checkpoint. Running the command again resumes the trajectory. The solver advances to time 30 and archives a milestone every unit of time.

## Independent SLDG reference

Build the double-precision `vlasovpoissonpv-gpu` target from the upstream
SLDG repository at commit `05948ebb6d7940f7fce8b6fdf71cb74491810d5b`.
The upstream build instructions are in its README.
[SLDG source and build instructions](https://bitbucket.org/leinkemmer/sldg/src/05948ebb6d7940f7fce8b6fdf71cb74491810d5b/)

Run the executable in a dedicated reference output directory.

```sh
/path/to/vlasovpoissonpv-gpu --problem ll --dof "16 16 64 64 6 6 6 6" \
  --step_size 0.003125 --final_time 30 --snapshots 31 --fft true --max_cfl 4 \
  --mpi_grid "1 1 1 1" --gpu true --cuda_aware_mpi false --enable_p2p false \
  --vblock_grid "1 1"
```

The arguments set 16 by 16 by 64 by 64 cells in coordinate order
`(x1, x2, v1, v2)` and six Gauss nodes per cell in every coordinate.
The reference directory should contain `evolution.data` and the NetCDF
snapshots `out-t0.nc`, `out-t10.nc`, `out-t20.nc` and `out-t30.nc`.
Each full distribution snapshot at this resolution is about 10 GiB.

## Slice comparisons

```sh
python scripts/extract_slices.py --tnn-run output/tnn --sldg-run /path/to/reference --output output/slices
python scripts/diagnostic_values.py --diagnostics output/tnn/diagnostics.csv --evolution /path/to/reference/evolution.data --profile output/slices/terminal_profile.npz
```

The extraction interpolates SLDG at the paper slice coordinates and averages the two spatial traces at the terminal profile boundary. It writes signed TNN-minus-SLDG differences at times 0, 10, 20 and 30. The paper uses the last three for its difference panels.
