import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    BASELINE,
    BIRTH_RATE,
    OUT,
    TOTAL_TIME,
    Inclination_Angles,
    Sample_Decay_Times,
    observed_distances,
    run,
)
from psrpop import Pulsars

with open("sautron2024_fig12_digitized.json") as f:
    SAUTRON = json.load(f)
EDGES = np.array(SAUTRON["bin_edges_kpc"])

CASES = [
    ("n = 2.5, fixed angle", dict(BASELINE, n=2.5), False, "C0"),
    ("n = 3, fixed angle", dict(BASELINE, n=3.0), False, "C2"),
    ("n = 3, angle evolves (Eq. 12)", dict(BASELINE, n=3.0), True, "C3"),
]


def counts(d):
    return np.histogram(np.clip(d, 0, 24.99), bins=EDGES)[0]


def sautron_counts(name):
    return np.array([0 if c is None else c for c in SAUTRON[name]], float)


def distance_plot(results, ism, obs):
    if ism:
        sautron_name = "Simulation with the ISM"
        title = "Detected pulsars vs distance, WITH the ISM (red lines in Sautron Fig. 12)"
        file = "angle_counts_with_ism.png"
    else:
        sautron_name = "Simulation without the ISM"
        title = "Detected pulsars vs distance, WITHOUT the ISM (black lines in Sautron Fig. 12)"
        file = "angle_counts_no_ism.png"

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for label, _, _, color in CASES:
        det = results[(label, ism)]
        ax.stairs(counts(det.distances), EDGES, color=color, lw=1.8, label=f"ours: {label} (N={det.number})")

    sautron = sautron_counts(sautron_name)
    atnf = sautron_counts("ATNF data")
    ax.stairs(sautron, EDGES, color="k", lw=1.4, ls="--", label=f"Sautron+24 simulation (N={sautron.sum():.0f})")
    ax.stairs(atnf, EDGES, color="0.5", lw=1.4, ls="--", label=f"Sautron+24 ATNF data (N={atnf.sum():.0f})")
    ax.stairs(counts(obs), EDGES, color="0.5", lw=1.4, label=f"ATNF, our cut (N={len(obs)})")

    ax.set(yscale="log", xlabel="distance [kpc]", ylabel="counts per 1.25 kpc bin", xlim=(0, 25), ylim=(0.8, 3000))
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT + file, dpi=150)
    plt.close(fig)


def angle_check_plot(psr_fixed, psr_evolved):
    p = Pulsars(nbraking=3.0)
    p.P0s = np.array([0.05, 0.1, 0.3, 0.3, 0.6])
    p.Bsurf0s = np.array([3e12, 1e13, 4e12, 1e12, 4e12])
    p.incl_angles = np.radians([60, 30, 45, 80, 20])
    tau_ds = Sample_Decay_Times(p.Bsurf0s)
    ages = np.logspace(2, 8, 300)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i in range(len(p.P0s)):
        one = Pulsars(nbraking=3.0)
        one.P0s = np.full(len(ages), p.P0s[i])
        one.Bsurf0s = np.full(len(ages), p.Bsurf0s[i])
        one.incl_angles = np.full(len(ages), p.incl_angles[i])
        one.ages = ages
        alphas = Inclination_Angles(one, np.full(len(ages), tau_ds[i]))
        ax1.plot(
            ages,
            np.degrees(alphas),
            label=f"P0={p.P0s[i]} s, B0={p.Bsurf0s[i]:.0e} G, " + rf"$\tau_d$={tau_ds[i]:.1e} yr",
        )
    ax1.set(xscale="log", xlabel="age [yr]", ylabel=r"inclination angle $\alpha$ [deg]", ylim=(0, 90))
    ax1.set_title("Eq. 12 solved for a few example pulsars", fontsize=10)
    ax1.legend(fontsize=7)

    bins = np.linspace(0, 180, 37)
    ax2.hist(np.degrees(psr_fixed.incl_angles), bins=bins, histtype="step", lw=1.6, label="at birth")
    ax2.hist(np.degrees(psr_evolved.incl_angles), bins=bins, histtype="step", lw=1.6, label="now (Eq. 12)")
    ax2.set(xlabel=r"$\alpha$ [deg]", ylabel="number of alive pulsars")
    ax2.set_title("All alive pulsars, before and after angle evolution", fontsize=10)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT + "angle_check.png", dpi=150)
    plt.close(fig)


def main():
    obs = observed_distances()
    results = {}
    alive = {}

    print(f"born: {int(BIRTH_RATE * TOTAL_TIME)} pulsars over {TOTAL_TIME:.0e} yr")
    print(f"{'case':<32} {'ISM':<5} {'alive':>8} {'detected':>9} {'median d':>9}")
    for label, p, angle_evolution, _ in CASES:
        for ism in [False, True]:
            psr, det = run(p, ism=ism, angle_evolution=angle_evolution)
            results[(label, ism)] = det
            alive[label] = psr
            print(f"{label:<32} {str(ism):<5} {psr.number:>8} {det.number:>9} {np.median(det.distances):>9.2f}")

    print(f"ATNF our cut: {len(obs)}, median d {np.median(obs):.2f}")
    print(f"Sautron no ISM total: {sautron_counts('Simulation without the ISM').sum():.0f}")
    print(f"Sautron with ISM total: {sautron_counts('Simulation with the ISM').sum():.0f}")

    seeds = []
    for s in range(3):
        row = []
        for label, p, angle_evolution, _ in CASES:
            _, det = run(p, pop_seed=100 + s, flux_seed=200 + s, ism=False, angle_evolution=angle_evolution)
            row.append(det.number)
        seeds.append(row)
    print("no ISM detections for 3 other seeds:", dict(zip([c[0] for c in CASES], np.array(seeds).T.tolist())))

    distance_plot(results, False, obs)
    distance_plot(results, True, obs)
    angle_check_plot(alive["n = 3, fixed angle"], alive["n = 3, angle evolves (Eq. 12)"])


if __name__ == "__main__":
    main()
