# Structure-exploiting dynamical tensor-parametric methods for evolutionary PDEs

Numerical experiments for the main article and its supplement. Use Python 3.11 or later, install the PyTorch build for your CPU or GPU, then run `python -m pip install -r requirements.txt` from this directory. Each experiment has a README, runnable commands in `scripts/`, numerical implementations in `src/`, and settings in `configs/`. Required input files go in `inputs/`.

| Experiment | Numerical quantities |
| --- | --- |
| [Gram solver benchmark](gram_solver_benchmark/README.md) | CG and three Nyström–PCG residual histories for the transport and Navier–Stokes systems |
| [Viscous Burgers](burgers/README.md) | Initialization errors, short-time regularization scan, and long-time signed field differences |
| [Vlasov–Poisson](vlasov_poisson/README.md) | Conservation, electric energy, terminal profile, and signed differences against fine-grid SLDG |
| [Periodic Poisson supplement](poisson_supplement/README.md) | Potential and electric-field errors for three neutral periodic sources |

Download the companion release asset `gram-inputs.zip` for the Gram benchmark. The Burgers initial state is under `burgers/inputs/`, the Vlasov–Poisson initial state is under `vlasov_poisson/inputs/compatible_initial/`, and the Poisson quadrature table is under `poisson_supplement/inputs/`. The Burgers reference generator and the instructions for running the external SLDG reference solver are provided with those experiments.
