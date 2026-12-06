# Gram solver benchmark

The benchmark compares unpreconditioned CG and three SVD-free Nyström–PCG variants (Global, Block-Raw and Block-Range) on the transport and Navier–Stokes Gram systems.

| Directory | Contents |
| --- | --- |
| `scripts/` | `run_benchmark.py` runs the comparison. `compute_residuals.py` computes the additional true residual samples used in the paper. |
| `src/` | `systems.py` defines and loads the two Gram systems. `sketches.py` generates and assembles the random sketches. `solver.py` implements Nyström preconditioning and CG/PCG. `benchmark.py` sets up and measures each comparison. |
| `configs/` | `sketch_seeds.json` sets the random seeds. |
| `inputs/` | Location for the original Gram inputs. `sha256.json` lists their digests. |

## Inputs and commands

Download the companion asset `gram-inputs.zip`. Extract it into an `inputs/` directory here, so that the four matrix and right-hand side files are under `inputs/gram-inputs/`. To read the files from another directory, pass `--data-dir PATH` to both commands.

From this directory, run:

```sh
python scripts/run_benchmark.py
python scripts/compute_residuals.py
```

Both commands default to the experiment's `output/cg_alg32_transport_ns/` directory. The benchmark records setup time, solver time, iteration counts and residuals. The second command uses the first repeat of each case to measure the additional true residuals and writes 40 histories to `paper_residuals.jsonl`.

The paper used CPU float64, PyTorch 2.9.1+cpu, 16 threads and three timing repeats with fixed sketches. CG is run once per system, regularization and repeat. A history may end at the 1,200-iteration cap. Timing values depend on the machine.
