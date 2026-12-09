import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

warnings.filterwarnings('ignore')

import psrpop
from psrpop import (Distribution, Simulate_Evolution, Detectable_Geometric,
                    Detectable_Radioflux, IsNormalPulsar, Read_Catalogue,
                    Plot_PPdot)
from oompy import Units as u

BIRTH_RATE = 2. / 100.
TOTAL_TIME = 1e7
N_BRAKING = 2.5
BETA = 0.05
POP_SEED = 42
FLUX_SEED = 7


def MW_Radial(R, R1, RSun, a, b):
    return ((R + R1) / (RSun + R1))**a * np.exp(-b * (R - RSun) / (RSun + R1))


def MW_Z(z, hc):
    return np.exp(-np.abs(z) / hc)


def make_params(dm_on, scat_on):
    return {
        'init_model': {
            'radial_distribution': Distribution(xmin=0, xmax=20, pdf=MW_Radial,
                                                R1=0.55, RSun=8.5, a=1.64, b=4.0),
            'z_distribution': Distribution(xmin=-5, xmax=5, pdf=MW_Z, hc=0.18),
            'Bsurf': {'mean_log10': 12.65, 'std_log10': 0.55},
            'P': {'mean': 0.3, 'std': 0.15, 'threshold': 0.85e-3},
        },
        'detectability': {
            'h_em': 3e5 * u.m,
            'tau_DM_coeff': 1.0 if dm_on else 0.0,
            'tau_scat_coeff': 1.0 if scat_on else 0.0,
            'tau_samp_coeff': 1.0,
        },
        'dummy': {},
    }


class SeededRNG:
    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        self._orig = np.random.default_rng
        np.random.default_rng = lambda *a, **k: self._orig(self.seed)
        np.random.seed(self.seed)

    def __exit__(self, *exc):
        np.random.default_rng = self._orig


def load_interpolator():
    d = np.load('dm_grid.npz')
    return RegularGridInterpolator((d['l'], d['angl'], d['dist']), d['dm_grid'],
                                   method='linear', bounds_error=False, fill_value=None)


def observed_catalogue():
    """Catalogue columns after the notebook's '*' mask, plus its two cuts.

    notebook cell 15 uses  dist[(dist < 25) & (p0 > 0.1)]  for the distance
    histogram; cell 16 uses the IsNormalPulsar cut for the P-Pdot plane.

    Returns None if the catalogue file is not available, in which case the
    figures that need the observed sample are skipped. Figure 1 does not use
    the catalogue at all, so it is always produced.
    """
    try:
        cat = Read_Catalogue()
    except Exception as exc:
        print('catalogue not available (%s: %s) - observed curves skipped'
              % (type(exc).__name__, exc))
        return None
    m = (cat['P0'] != '*') & (cat['P1'] != '*') & (cat['DIST'] != '*')
    p0 = cat['P0'][m].astype(float)
    p1 = cat['P1'][m].astype(float)
    dist = cat['DIST'][m].astype(float)
    cell15_dist = dist[(dist < 25) & (p0 > 0.1)]
    normal = IsNormalPulsar(p0, p1)
    return p0[normal], p1[normal], cell15_dist


def detect(base, interp, dm_on, scat_on):
    params = make_params(dm_on, scat_on)
    with SeededRNG(FLUX_SEED):
        sel = base.select(Detectable_Radioflux, params)
    sel.dm_interpolator = interp
    return sel.select(lambda p, _: IsNormalPulsar(p.Ps, p.Pdots), params)


def main():
    interp = load_interpolator()

    with SeededRNG(POP_SEED):
        psr = Simulate_Evolution(make_params(True, True), birth_rate=BIRTH_RATE,
                                 total_time=TOTAL_TIME, nbraking=N_BRAKING,
                                 beta=BETA, dm_interpolator=interp)
    psr.dm_interpolator = interp
    print('born and above death line: %d' % psr.number)

    base = psr.select(Detectable_Geometric, make_params(True, True))
    base.dm_interpolator = interp
    print('after geometric beaming: %d' % base.number)

    full = detect(base, interp, True, True)
    no_dm = detect(base, interp, False, False)
    print('detectable WITH  tau_DM + tau_scat: %d' % full.number)
    print('detectable WITHOUT tau_DM + tau_scat: %d' % no_dm.number)

    catalogue = observed_catalogue()
    obs = None if catalogue is None else catalogue[2]

    # ---- Figure 1: same content as Sautron et al. Fig. 12 ----
    # Their Fig. 12 is "Distance distribution to Earth for observed and
    # simulated populations", and Sect. 3.2 reports that removing the ISM
    # dispersion / scattering effect on the radio pulse profile brings the
    # simulated distribution much closer to the observed one. So the figure
    # carries three curves: observed, simulated with those terms, and
    # simulated without them.
    #
    # Both simulated curves come from the same population and the same
    # geometric cut, and SeededRNG pins the random flux scatter to one draw,
    # so the only difference between them is tau_DM_coeff / tau_scat_coeff.
    # Plot style follows notebook cell 15: step histograms, default binning,
    # density normalised, log y, no title.
    print('with tau_DM + tau_scat   ', full.number)
    print('without tau_DM + tau_scat', no_dm.number)

    # Legend follows Sautron et al. Fig. 12, which reads
    #   Simulation with the ISM / ATNF data / Dirson et al. (2022) /
    #   Simulation without the ISM
    # We reproduce all of those except the Dirson et al. (2022) curve, which
    # is their comparison dataset rather than anything our model produces.
    fig = plt.figure()
    plt.hist(full.distances, histtype='step', density=True,
             label='Simulation with the ISM')
    if obs is not None:
        plt.hist(obs, histtype='step', density=True, label='ATNF data')
    plt.hist(no_dm.distances, histtype='step', density=True,
             label='Simulation without the ISM')
    plt.xlabel('Distance [kpc]')
    plt.ylabel('Normalized counts')
    plt.legend()
    plt.yscale('log')
    fig.savefig('figure1_dm_scattering.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote figure1_dm_scattering.png')

    if catalogue is None:
        np.savez('figure_distances.npz', with_terms=full.distances,
                 without_terms=no_dm.distances, all_synthetic=psr.distances,
                 synth_P=full.Ps, synth_Pdot=full.Pdots)
        summarise(full, no_dm, psr, None)
        return
    obs_p0, obs_p1, obs_p0_dist = catalogue

    # ---- Figure 2: simulated vs observed (notebook cell 15, verbatim) ----
    observed_dist = obs_p0_dist
    synthetic_dist = full.distances
    all_synthetic_dist = psr.distances
    print('number of observed psrs', len(observed_dist))
    print('number of synthetic psrs', len(synthetic_dist))
    print('number of all synthetic psrs', len(all_synthetic_dist))

    fig = plt.figure()
    plt.hist(observed_dist, histtype='step', density=True, label='observed')
    plt.hist(synthetic_dist, histtype='step', density=True, label='synthetic')
    plt.hist(all_synthetic_dist, histtype='step', density=True, label='all synthetic')
    plt.xlabel('Distance [kpc]')
    plt.ylabel('Normalized counts')
    plt.legend()
    plt.yscale('log')
    fig.savefig('figure2_simulated_vs_observed.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote figure2_simulated_vs_observed.png')

    # ---- Figure 3: P-Pdot, simulated vs observed (same plot as notebook cell 16) ----
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(obs_p0, obs_p1, s=3, color='gray', zorder=-1,
               label='observed (%d)' % len(obs_p0))
    Plot_PPdot(full, ax=ax, color=None, beta=BETA, s=5, lw=0,
               label='synthetic, detectable (%d)' % full.number)
    ax.set_xlabel(r'$P$ [s]', fontsize=13)
    ax.set_ylabel(r'$\dot{P}$', fontsize=13)
    ax.set_title('Simulated vs observed pulsars in the $P$-$\\dot{P}$ plane', fontsize=12)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(alpha=0.3)
    fig.savefig('figure3_ppdot.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote figure3_ppdot.png')

    np.savez('figure_distances.npz', with_terms=full.distances,
             without_terms=no_dm.distances, all_synthetic=psr.distances,
             observed=obs, synth_P=full.Ps, synth_Pdot=full.Pdots,
             obs_P=obs_p0, obs_Pdot=obs_p1)

    summarise(full, no_dm, psr, obs)


def summarise(full, no_dm, psr, obs):
    rows = [('with DM+scat', full.distances),
            ('without DM+scat', no_dm.distances),
            ('all synthetic', psr.distances)]
    if obs is not None:
        rows.append(('observed', obs))
    print()
    print('%-22s %7s %8s %8s %8s' % ('sample', 'N', 'median', 'mean', 'max'))
    for name, d in rows:
        print('%-22s %7d %8.2f %8.2f %8.2f' % (name, len(d), np.median(d), d.mean(), d.max()))


if __name__ == '__main__':
    main()
