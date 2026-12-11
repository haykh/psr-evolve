import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    BASELINE,
    BIRTH_RATE,
    FLUX_SEED,
    INTERP,
    OUT,
    POP_SEED,
    TOTAL_TIME,
    SeededRNG,
    Detectable_Geometric,
    Detectable_Radioflux,
    IsNormalPulsar,
    Read_Catalogue,
    Simulate_Evolution,
    make_params,
)

with open("sautron2024_fig12_digitized.json") as f:
    SAUTRON = json.load(f)
EDGES = np.array(SAUTRON["bin_edges_kpc"])


def density(counts):
    counts = np.array(counts, float)
    return counts / (counts.sum() * np.diff(EDGES))


def hist(d):
    return np.histogram(np.clip(d, 0, 24.99), bins=EDGES, density=True)[0]


def detect(geo, ism):
    params = make_params(BASELINE, ism)
    with SeededRNG(FLUX_SEED):
        rad = geo.select(Detectable_Radioflux, params)
    rad.dm_interpolator = INTERP
    return rad.select(lambda q, _: IsNormalPulsar(q.Ps, q.Pdots), params)


def main():
    params = make_params(BASELINE)
    with SeededRNG(POP_SEED):
        psr = Simulate_Evolution(
            params,
            birth_rate=BIRTH_RATE,
            total_time=TOTAL_TIME,
            nbraking=BASELINE["n"],
            beta=BASELINE["beta"],
            dm_interpolator=INTERP,
        )
    geo = psr.select(Detectable_Geometric, params)
    geo.dm_interpolator = INTERP

    with_ism = detect(geo, True)
    no_ism = detect(geo, False)

    cat = Read_Catalogue("../data.txt")
    m = (cat["P0"] != "*") & (cat["P1"] != "*") & (cat["DIST"] != "*")
    dist = cat["DIST"][m].astype(float)
    P0 = cat["P0"][m].astype(float)
    obs = dist[(dist < 25) & (P0 > 0.1)]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.stairs(hist(with_ism.distances), EDGES, color="red", lw=1.8, label=f"Ours: with the ISM (N={with_ism.number})")
    ax.stairs(hist(no_ism.distances), EDGES, color="black", lw=1.8, label=f"Ours: without the ISM (N={no_ism.number})")
    ax.stairs(hist(obs), EDGES, color="blue", lw=1.8, label=f"ATNF data, our cut (N={len(obs)})")
    ax.stairs(density(SAUTRON["Simulation with the ISM"]), EDGES, color="red", lw=1.2, ls="--", label="Sautron+24: with the ISM")
    ax.stairs(density(SAUTRON["Simulation without the ISM"]), EDGES, color="black", lw=1.2, ls="--", label="Sautron+24: without the ISM")
    ax.stairs(density(SAUTRON["ATNF data"]), EDGES, color="blue", lw=1.2, ls="--", label="Sautron+24: ATNF data")
    ax.stairs(density(SAUTRON["Dirson et al. (2022)"]), EDGES, color="green", lw=1.2, ls="--", label="Sautron+24: Dirson et al. (2022)")
    ax.set(yscale="log", xlabel="d (kpc)", ylabel="Normalized counts", xlim=(0, 25), ylim=(1e-4, 1))
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.set_title("Distance distribution: our model (solid) vs Sautron et al. 2024 Fig. 12 (dashed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT + "figure1_dm_scattering_with_sautron.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.stairs(hist(obs), EDGES, color="C0", lw=1.8, label="observed (ATNF)")
    ax.stairs(hist(with_ism.distances), EDGES, color="C1", lw=1.8, label="ours: synthetic detectable")
    ax.stairs(hist(psr.distances), EDGES, color="C2", lw=1.8, label="ours: all synthetic")
    ax.stairs(density(SAUTRON["Simulation with the ISM"]), EDGES, color="C1", lw=1.2, ls="--", label="Sautron+24: synthetic detectable (with ISM)")
    ax.stairs(density(SAUTRON["ATNF data"]), EDGES, color="C0", lw=1.2, ls="--", label="Sautron+24: ATNF data")
    ax.set(yscale="log", xlabel="Distance [kpc]", ylabel="Normalized counts", xlim=(0, 25), ylim=(1e-4, 1))
    ax.legend(fontsize=8)
    ax.set_title("Simulated vs observed distances, with Sautron et al. 2024 Fig. 12 curves", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT + "figure2_simulated_vs_observed_with_sautron.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
