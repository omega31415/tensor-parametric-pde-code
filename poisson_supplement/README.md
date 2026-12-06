# Three-dimensional periodic Poisson experiment

Run `python scripts/run_rank_study.py` from this directory. It calls the original `BenchmarkRunner.direct_rank_suite` for the three-dimensional configuration and writes the 63 potential and electric-field error pairs to `output/rank_errors.csv`.

The three neutral sources are the Gibbs cloud, the single-scale dipole mixture, and the two-scale mixture. The Yarvin calculation uses the bundled `inputs/weights_nodes.txt` quadrature table. The Fourier values are Parseval errors for the ideal tensor frequency band. The rank-study configuration sets a reporting floor of `1e-15`.

| Directory | Contents |
| --- | --- |
| `scripts/` | Entry point for the three-dimensional rank study |
| `src/` | Benchmark and Poisson numerical methods |
| `configs/` | Rank-study configuration |
| `inputs/` | Exponential-sum quadrature table |
