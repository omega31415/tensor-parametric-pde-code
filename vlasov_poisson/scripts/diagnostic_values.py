"""Export the conservation, field-energy, and terminal-profile data."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--evolution", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/diagnostic_values.npz"))
    args = parser.parse_args()
    tnn = np.genfromtxt(args.diagnostics, delimiter=",", names=True)
    fine = np.loadtxt(args.evolution)
    if not np.array_equal(tnn["step"], np.arange(12001)) or tnn["time"][-1] != 30 or fine[-1, 0] != 30:
        raise ValueError("Both completed trajectories are required")
    values = {}
    for name, recorded in (("mass", "mass_relative_drift"), ("total_energy", "energy_relative_drift")):
        drift = np.abs((tnn[name] - tnn[name][0]) / tnn[name][0])
        if not np.allclose(drift, np.abs(tnn[recorded]), rtol=1e-7, atol=5e-15):
            raise ValueError(f"Inconsistent {name} drift in the input trajectory")
        values[recorded] = drift
    with np.load(args.profile, allow_pickle=False) as p:
        if p["time"] != 30:
            raise ValueError("Expected the terminal profile at time 30")
        values.update(v=p["v"], tnn_profile=p["tnn"] - p["background"],
                      sldg_profile=p["fine"] - p["background"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, tnn_time=tnn["time"], tnn_energy=tnn["electric_energy"],
                        sldg_time=fine[:, 0], sldg_energy=fine[:, 5],
                        damping_slope=fine[0, 5] * np.exp(-2 * .1533 * fine[:, 0]), **values)


if __name__ == "__main__":
    main()
