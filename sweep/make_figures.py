import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BASELINE, OUT, observed
from sweep import GRID_P_MEANS, GRID_NS

LABELS = {
    "B_std": r"$\sigma_{\log B}$",
    "B_mean": r"$\langle\log B\rangle$ [G]",
    "P_mean": r"$\langle P_0\rangle$ [s]",
    "beta": r"death line $\beta$",
    "P_std": r"$\sigma_{P_0}$ [s]",
    "n": "braking index n",
}


def ppdot_grid(df, obs_P, obs_Pdot):
    samples = np.load(OUT + "grid_samples.npz")
    x = np.logspace(-3, 1, 200)

    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), sharex=True, sharey=True)
    for i, P_mean in enumerate(GRID_P_MEANS):
        for j, n in enumerate(GRID_NS):
            ax = axes[i, j]
            key = f"{P_mean}_{n}"
            ax.scatter(obs_P, obs_Pdot, s=1.5, color="0.6", lw=0, zorder=1)
            ax.scatter(
                samples[key + "_P"],
                samples[key + "_Pdot"],
                s=1.5,
                color="C0",
                lw=0,
                alpha=0.6,
                zorder=2,
            )
            ax.plot(x, 1e-15 * 0.05 * x**2.75, "r--", lw=0.8)
            ax.set(xscale="log", yscale="log", xlim=(0.01, 20), ylim=(1e-18, 1e-11))

            r = df[(df.tag == "grid") & (df.P_mean == P_mean) & (df.n == n)].iloc[0]
            text = (
                rf"$\langle P_0\rangle$={P_mean} s, n={n}"
                + "\n"
                + rf"N$_{{det}}$={int(r.n_det)}  D$_E$={r.D_E * 1e3:.2f}e-3"
            )
            ax.text(
                0.03,
                0.97,
                text,
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.8),
            )
            if i == 2:
                ax.set_xlabel("P [s]")
            if j == 0:
                ax.set_ylabel(r"$\dot P$")

    fig.suptitle(
        f"Detectable synthetic pulsars (blue) vs ATNF normal pulsars (gray, N={len(obs_P)})\n"
        + r"rows: mean birth period, columns: braking index; B, P$_0$ width, death line at baseline",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT + "A_ppdot_grid_P0_vs_n.png", dpi=140)
    plt.close(fig)


def one_at_a_time(df, noise, n_obs):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (name, label) in zip(axes.flat, LABELS.items()):
        groups = df[df.tag == "oat_" + name].groupby(name)
        mean = groups.D_E.mean() * 1e3
        std = groups.D_E.std() * 1e3

        ax.errorbar(mean.index, mean.values, std.values, marker="o", color="C0", capsize=3)
        ax.axhspan(
            (noise.D_E.mean() - noise.D_E.std()) * 1e3,
            (noise.D_E.mean() + noise.D_E.std()) * 1e3,
            color="0.85",
        )
        ax.axvline(BASELINE[name], color="0.5", ls=":")
        ax.set_xlabel(label)
        ax.set_ylabel(r"energy distance D$_E$ [$10^{-3}$]  (lower = better)", color="C0", fontsize=8)
        ax.set_ylim(0, 3.2)

        ax2 = ax.twinx()
        n_det = groups.n_det.mean()
        ax2.plot(n_det.index, n_det.values, "s--", color="C3", ms=4)
        ax2.axhline(n_obs, color="C3", lw=0.6, ls=":")
        ax2.set_ylabel("N detectable", color="C3", fontsize=8)
        ax2.set_ylim(0, 3600)

    fig.suptitle(
        "One parameter at a time (others at baseline). Gray band: run-to-run noise of D$_E$. Red dotted: ATNF count",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT + "B_sensitivity_one_at_a_time.png", dpi=140)
    plt.close(fig)


def ranking(df, noise):
    rows = []
    for name in LABELS:
        groups = df[df.tag == "oat_" + name].groupby(name)
        shape_change = (groups.D_E.mean().max() - groups.D_E.mean().min()) / noise.D_E.std()
        count_change = groups.n_det.mean().max() / groups.n_det.mean().min()
        rows.append((name, shape_change, count_change))
    rows.sort(key=lambda r: r[1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    ax1.barh([LABELS[r[0]] for r in rows], [r[1] for r in rows], color="C0")
    ax1.set_xlabel(r"change in P-$\dot P$ shape (D$_E$ range / noise)")
    ax2.barh([LABELS[r[0]] for r in rows], [r[2] for r in rows], color="C3")
    ax2.set_xlabel("change in number detected (max / min)")
    fig.suptitle(r"Which population inputs matter most for the P-$\dot P$ diagram", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT + "C_parameter_ranking.png", dpi=140)
    plt.close(fig)

    print(rows)


def main():
    obs_P, obs_Pdot = observed()
    with open(OUT + "sweep_results.json") as f:
        df = pd.DataFrame(json.load(f))
    noise = df[df.tag == "noise"]

    ppdot_grid(df, obs_P, obs_Pdot)
    one_at_a_time(df, noise, len(obs_P))
    ranking(df, noise)


if __name__ == "__main__":
    main()
