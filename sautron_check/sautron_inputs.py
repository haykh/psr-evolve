import sys
sys.path.insert(0, "..")
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from psrpop import Pulsars, Distribution, Detectable_Geometric, Detectable_Radioflux, Above_Deathline, IsNormalPulsar, Read_Catalogue
from oompy import Units as u

def MW_Radial(R, R1, RSun, a, b):
    return ((R + R1) / (RSun + R1)) ** a * np.exp(-b * (R - RSun) / (RSun + R1))

def MW_Z(z, hc):
    return np.exp(-np.abs(z) / hc)

RAD = Distribution(xmin=0, xmax=20, pdf=MW_Radial, R1=0.55, RSun=8.5, a=1.64, b=4.0)
ZD = Distribution(xmin=-5, xmax=5, pdf=MW_Z, hc=0.18)
d = np.load("../dm_grid.npz")
INTERP = RegularGridInterpolator((d["l"], d["angl"], d["dist"]), d["dm_grid"], bounds_error=False, fill_value=None)
DET = {"h_em": 3e5 * u.m, "tau_DM_coeff": 1.0, "tau_scat_coeff": 1.0, "tau_samp_coeff": 1.0}

def make_pop(model, seed):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    if model == "ours":
        n, tmax, nbrak = int(0.02 * 1e8), 1e8, 2.5
        P0 = rng.normal(0.3, 0.15, 3 * n)
        P0 = P0[P0 > 0.00085][:n]
        B0 = 10 ** rng.normal(12.65, 0.55, n)
        alpha = rng.random(n) * np.pi
    else:
        n, tmax, nbrak = 1000000, 41 * 1e6, 3.0
        P0 = 10 ** rng.normal(np.log10(0.129), 0.45, n)
        B0 = 10 ** rng.normal(np.log10(2.75e12), 0.5, n)
        alpha = np.arccos(2 * rng.random(n) - 1)
    r = RAD.sample(n)
    z = ZD.sample(n)
    phi = 2 * np.pi * rng.random(n)
    cth = 2 * rng.random(n) - 1
    sth = np.sqrt(1 - cth ** 2)
    ph2 = 2 * np.pi * rng.random(n)
    psr = Pulsars(nbraking=nbrak, dm_interpolator=INTERP)
    psr.add(np.vstack((r * np.cos(phi), r * np.sin(phi), z)).T, alpha, np.vstack((sth * np.cos(ph2), sth * np.sin(ph2), cth)).T, P0, B0)
    psr.ages = rng.uniform(0, tmax, n)
    psr.mask(Above_Deathline(psr, 0.05))
    return psr

def detect(psr, seed, ism=True):
    det = dict(DET)
    if not ism:
        det["tau_DM_coeff"] = 0.0
        det["tau_scat_coeff"] = 0.0
    params = {"detectability": det, "dummy": {}}
    geo = psr.select(Detectable_Geometric, params)
    geo.dm_interpolator = INTERP
    np.random.seed(seed)
    orig = np.random.default_rng
    g = orig(seed)
    np.random.default_rng = lambda *a, **k: g
    rad = geo.select(Detectable_Radioflux, params)
    np.random.default_rng = orig
    keep = IsNormalPulsar(rad.Ps, rad.Pdots)
    return rad.Ps[keep], rad.Pdots[keep], rad.distances[keep]

results = {}
for model in ["ours", "paper"]:
    for s in range(3):
        psr = make_pop(model, 100 + s)
        P, Pd, dist = detect(psr, 200 + s)
        results[f"{model}_{s}"] = (P, Pd, dist)
        print(model, s, len(P), flush=True)
    P, Pd, dist = detect(make_pop(model, 100), 200, ism=False)
    results[f"{model}_noism"] = (P, Pd, dist)
    print(model, "no ISM", len(P), flush=True)
np.savez("runs.npz", **{k + "_" + q: v[i] for k, v in results.items() for i, q in enumerate(["P", "Pd", "d"])})
