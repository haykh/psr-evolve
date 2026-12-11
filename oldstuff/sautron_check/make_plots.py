import sys

sys.path.insert(0, "..")
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from psrpop import Read_Catalogue, IsNormalPulsar

r = np.load("runs.npz")
S = json.load(open("../sweep/sautron2024_fig12_digitized.json"))
edges = np.array(S["bin_edges_kpc"])
w = np.diff(edges)
cat = Read_Catalogue("../data.txt")
m = (cat["P0"] != "*") & (cat["P1"] != "*") & (cat["DIST"] != "*")
oP = cat["P0"][m].astype(float)
oPd = cat["P1"][m].astype(float)
od = cat["DIST"][m].astype(float)
ok = (oP > 0) & (oPd > 0) & IsNormalPulsar(oP, oPd)
oP, oPd, od = oP[ok], oPd[ok], od[ok]


def h(x):
    return np.histogram(np.clip(x, 0, 24.99), bins=edges, density=True)[0]


def dens(c):
    c = np.array(c, float)
    return c / (c.sum() * w)


rows = json.load(open("../sweep/out/sweep_results.json"))
noise = [x for x in rows if x["tag"] == "noise"]
nd = np.array([x["n_det"] for x in noise])
de = np.array([x["D_E"] for x in noise]) * 1e3
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.plot(range(len(nd)), nd, "o", color="C0")
a1.axhline(nd.mean(), color="C0", ls="--")
a1.axhline(len(oP), color="0.4", ls=":", label=f"ATNF normal pulsars ({len(oP)})")
a1.set(
    xlabel="seed",
    ylabel="N detected",
    title=f"N detected: {nd.mean():.0f} ± {nd.std():.0f}",
)
a1.legend(fontsize=8)
a2.plot(range(len(de)), de, "o", color="C3")
a2.axhline(de.mean(), color="C3", ls="--")
a2.set(
    xlabel="seed",
    ylabel="energy distance D$_E$ [$10^{-3}$]",
    title=f"D$_E$: {de.mean():.2f} ± {de.std():.2f}",
)
fig.suptitle(
    "Plot 1. Same baseline parameters, 10 different random seeds (from the Nov 20 sweep)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig("plot1_seed_variation.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, model, title in [
    (axes[0], "ours", "Our inputs (n = 2.5, Gaussian P0, 2M pulsars, ages to 100 Myr)"),
    (
        axes[1],
        "paper",
        "Paper's birth inputs (log-normal P0 and B0, isotropic α, 1M pulsars, ages to 41 Myr)",
    ),
]:
    for s in range(3):
        ax.stairs(
            h(r[f"{model}_{s}_d"]),
            edges,
            color="C1",
            lw=1.4,
            alpha=0.8,
            label="with ISM, 3 seeds" if s == 0 else None,
        )
    ax.stairs(h(r[f"{model}_noism_d"]), edges, color="k", lw=1.4, label="without ISM")
    ax.stairs(h(od), edges, color="C0", lw=1.8, label=f"ATNF (N={len(od)})")
    ax.stairs(
        dens(S["Simulation with the ISM"]),
        edges,
        color="C1",
        ls="--",
        lw=1.2,
        label="Sautron+24 with ISM",
    )
    ax.stairs(
        dens(S["Simulation without the ISM"]),
        edges,
        color="k",
        ls="--",
        lw=1.2,
        label="Sautron+24 without ISM",
    )
    ax.set(
        yscale="log",
        ylim=(1e-4, 0.5),
        xlim=(0, 25),
        xlabel="distance [kpc]",
        title=title,
    )
    ax.title.set_fontsize(9)
axes[0].set_ylabel("normalized counts")
axes[0].legend(fontsize=8)
fig.suptitle("Plot 2. Distance distribution of detected pulsars", fontsize=10)
fig.tight_layout()
fig.savefig("plot2_distance.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
x = np.logspace(-2, 1.3, 100)
for ax, model, title in [
    (axes[0], "ours", "Our inputs"),
    (axes[1], "paper", "Paper's birth inputs"),
]:
    ax.scatter(oP, oPd, s=2, color="0.6", lw=0, label="ATNF")
    ax.scatter(
        r[f"{model}_0_P"],
        r[f"{model}_0_Pd"],
        s=2,
        color="C0",
        lw=0,
        alpha=0.6,
        label=f"simulated detected (N={len(r[f'{model}_0_P'])})",
    )
    ax.plot(x, 1e-15 * 0.05 * x**2.75, "r--", lw=0.8, label="death line β=0.05")
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.01, 20),
        ylim=(1e-18, 1e-11),
        xlabel="P [s]",
        title=title,
    )
    ax.legend(fontsize=8, loc="upper left", markerscale=4)
axes[0].set_ylabel("Pdot")
fig.suptitle("Plot 3. P-Pdot diagram", fontsize=10)
fig.tight_layout()
fig.savefig("plot3_ppdot.png", dpi=150)

for model in ["ours", "paper"]:
    ds = [np.median(r[f"{model}_{s}_d"]) for s in range(3)]
    ns = [len(r[f"{model}_{s}_d"]) for s in range(3)]
    print(
        model,
        "N",
        ns,
        "median d",
        np.round(ds, 2),
        "noISM median",
        round(np.median(r[f"{model}_noism_d"]), 2),
    )
print("ATNF median d", round(np.median(od), 2), len(od))
print("noise", nd.mean(), nd.std(), de.mean(), de.std(), len(nd))
