import json
import itertools
import time

import numpy as np

from common import BASELINE, OUT, POP_SEED, observed, run, energy_distance

GRID_P_MEANS = [0.1, 0.3, 0.5]
GRID_NS = [2.5, 3.0, 3.5]

SCAN = {
    "P_mean": [0.1, 0.2, 0.3, 0.5, 0.8],
    "P_std": [0.05, 0.1, 0.15, 0.25, 0.4],
    "B_mean": [12.25, 12.45, 12.65, 12.85, 13.05],
    "B_std": [0.3, 0.4, 0.55, 0.7, 0.85],
    "n": [2.0, 2.5, 3.0, 3.5, 4.0],
    "beta": [0.01, 0.03, 0.05, 0.1, 0.2],
}


def summary(tag, p, seed, alive, det, obs_P, obs_Pdot):
    row = {"tag": tag, "seed": seed, **p, "n_alive": alive.number, "n_det": det.number}
    if det.number == 0:
        row.update(D_E=np.nan, med_logP=np.nan, med_logPdot=np.nan, med_dist=np.nan)
        return row
    row["D_E"] = energy_distance(obs_P, obs_Pdot, det.Ps, det.Pdots)
    row["med_logP"] = float(np.median(np.log10(det.Ps)))
    row["med_logPdot"] = float(np.median(np.log10(det.Pdots)))
    row["med_dist"] = float(np.median(det.distances))
    return row


def main():
    obs_P, obs_Pdot = observed()
    rows = []
    start = time.time()

    grid = {}
    for P_mean, n in itertools.product(GRID_P_MEANS, GRID_NS):
        p = dict(BASELINE, P_mean=P_mean, n=n)
        alive, det = run(p)
        rows.append(summary("grid", p, POP_SEED, alive, det, obs_P, obs_Pdot))
        key = f"{P_mean}_{n}"
        grid[key + "_P"] = det.Ps
        grid[key + "_Pdot"] = det.Pdots
        grid[key + "_d"] = det.distances
    np.savez(OUT + "grid_samples.npz", **grid)
    print("grid done", time.time() - start)

    scan = {}
    for name, values in SCAN.items():
        for value in values:
            p = dict(BASELINE, **{name: value})
            for s in range(3):
                alive, det = run(p, pop_seed=100 + s, flux_seed=200 + s)
                rows.append(summary("oat_" + name, p, s, alive, det, obs_P, obs_Pdot))
                if s == 0:
                    scan[f"{name}_{value}__P"] = det.Ps
                    scan[f"{name}_{value}__Pdot"] = det.Pdots
        print(name, "done", time.time() - start)
    np.savez(OUT + "oat_samples.npz", **scan)

    for s in range(10):
        alive, det = run(BASELINE, pop_seed=1000 + s, flux_seed=2000 + s)
        rows.append(summary("noise", BASELINE, s, alive, det, obs_P, obs_Pdot))
    print("noise done", time.time() - start)

    with open(OUT + "sweep_results.json", "w") as f:
        json.dump(rows, f, indent=0, default=float)


if __name__ == "__main__":
    main()
