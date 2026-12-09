import sys
import warnings

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, "..")

from psrpop import (
    Distribution,
    Simulate_Evolution,
    Detectable_Geometric,
    Detectable_Radioflux,
    IsNormalPulsar,
    Read_Catalogue,
    SampleDistance,
    Sample_Decay_Times,
    Inclination_Angles,
)
from oompy import Units as u

warnings.filterwarnings("ignore")

BIRTH_RATE = 2 / 100
TOTAL_TIME = 1e8
POP_SEED = 42
FLUX_SEED = 7
OUT = "out/"

BASELINE = {
    "P_mean": 0.3,
    "P_std": 0.15,
    "B_mean": 12.65,
    "B_std": 0.55,
    "n": 2.5,
    "beta": 0.05,
}


def MW_Radial(R, R1, RSun, a, b):
    return ((R + R1) / (RSun + R1)) ** a * np.exp(-b * (R - RSun) / (RSun + R1))


def MW_Z(z, hc):
    return np.exp(-np.abs(z) / hc)


RADIAL = Distribution(xmin=0, xmax=20, pdf=MW_Radial, R1=0.55, RSun=8.5, a=1.64, b=4.0)
Z_DIST = Distribution(xmin=-5, xmax=5, pdf=MW_Z, hc=0.18)


def make_params(p, ism=True):
    return {
        "init_model": {
            "radial_distribution": RADIAL,
            "z_distribution": Z_DIST,
            "Bsurf": {"mean_log10": p["B_mean"], "std_log10": p["B_std"]},
            "P": {"mean": p["P_mean"], "std": p["P_std"], "threshold": 0.85e-3},
        },
        "detectability": {
            "h_em": 3e5 * u.m,
            "tau_DM_coeff": 1.0 if ism else 0.0,
            "tau_scat_coeff": 1.0 if ism else 0.0,
            "tau_samp_coeff": 1.0,
        },
        "dummy": {},
    }


class SeededRNG:
    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        self.original = np.random.default_rng
        gen = self.original(self.seed)
        np.random.default_rng = lambda *args, **kwargs: gen
        np.random.seed(self.seed)

    def __exit__(self, *exc):
        np.random.default_rng = self.original


def load_interpolator():
    d = np.load("../dm_grid.npz")
    return RegularGridInterpolator(
        (d["l"], d["angl"], d["dist"]),
        d["dm_grid"],
        method="linear",
        bounds_error=False,
        fill_value=None,
    )


INTERP = load_interpolator()


def observed():
    cat = Read_Catalogue("../data.txt")
    m = (cat["P0"] != "*") & (cat["P1"] != "*")
    P = cat["P0"][m].astype(float)
    Pdot = cat["P1"][m].astype(float)
    ok = (P > 0) & (Pdot > 0) & IsNormalPulsar(P, Pdot)
    return P[ok], Pdot[ok]


def observed_distances():
    cat = Read_Catalogue("../data.txt")
    m = (cat["P0"] != "*") & (cat["P1"] != "*") & (cat["DIST"] != "*")
    P = cat["P0"][m].astype(float)
    Pdot = cat["P1"][m].astype(float)
    dist = cat["DIST"][m].astype(float)
    ok = (P > 0) & (Pdot > 0) & IsNormalPulsar(P, Pdot)
    return dist[ok]


def run(p, pop_seed=POP_SEED, flux_seed=FLUX_SEED, ism=True, angle_evolution=False):
    params = make_params(p, ism)

    with SeededRNG(pop_seed):
        psr = Simulate_Evolution(
            params,
            birth_rate=BIRTH_RATE,
            total_time=TOTAL_TIME,
            nbraking=p["n"],
            beta=p["beta"],
            dm_interpolator=INTERP,
        )
        if angle_evolution:
            tau_ds = Sample_Decay_Times(psr.Bsurf0s)
            psr.incl_angles = Inclination_Angles(psr, tau_ds)

    geo = psr.select(Detectable_Geometric, params)
    geo.dm_interpolator = INTERP

    with SeededRNG(flux_seed):
        rad = geo.select(Detectable_Radioflux, params)
    rad.dm_interpolator = INTERP

    det = rad.select(lambda q, _: IsNormalPulsar(q.Ps, q.Pdots), params)
    return psr, det


def energy_distance(obs_P, obs_Pdot, P, Pdot, max_n=3000, seed=0):
    if len(P) < 5:
        return np.nan

    A = np.array([np.log(obs_P), np.log(obs_Pdot)]).T
    B = np.array([np.log(P), np.log(Pdot)]).T

    if len(B) > max_n:
        rng = np.random.default_rng(seed)
        B = B[rng.choice(len(B), max_n, replace=False)]

    return float(SampleDistance(A, B))
