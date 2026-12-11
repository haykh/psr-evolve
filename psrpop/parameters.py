import numpy as np
from oompy import Units as u


def MW_Radial(R, R1, RSun, a, b):
    return R * ((R + R1) / (RSun + R1)) ** a * np.exp(-b * (R - RSun) / (RSun + R1))


def MW_Z(z, hc):
    return np.exp(-np.abs(z) / hc)


def NormalDistribution(x, mean, sigma):
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def MaxwellianDistribution(x, sigma):
    return x**2 * np.exp(-0.5 * (x / sigma) ** 2)


def SpiralArm(R, k, r0, phi0):
    return k * np.log(R / r0) + phi0


GALACTIC_POTENTIAL = {
    "bulge": {"mass_Msun": 1.02e10, "a_kpc": 0.0, "b_kpc": 0.267},
    "disk": {"mass_Msun": 6.50e10, "a_kpc": 4.4, "b_kpc": 0.308},
    "halo": {"mass_Msun": 2.9e11, "a_kpc": 7.7},
    # the paper's nucleus is a pure point mass; the softening only regularizes r -> 0
    "nucleus": {"mass_Msun": 4e6, "softening_kpc": 1e-3},
    # PEFRL step: h = min(max_timestep, accuracy * sqrt(r / |a|), time left), at least min_timestep;
    # sqrt(r/|a|) is the local dynamical time, so only passages through the inner Galaxy are refined
    "max_timestep_Myr": 0.5,
    "min_timestep_Myr": 1e-4,
    "accuracy": 0.02,
}

BIRTH_PARAMETERS = {
    "alpha_d": 1.5,
    "sun_position": np.array([0, 8.5, 0.015]),  # kpc
    "tau_d_choices": {
        "probabilities": [0.23, 0.46, 0.31],
        "tau1_yr": [1.5e5, 3.5e5, 2.5e6],
        "B1_G": [1e12, 3e12, 2e13],
    },
    "radial_distribution": {
        "xmin": 0,
        "xmax": 20,
        "pdf": MW_Radial,
        "R1": 0.55,
        "RSun": 8.5,
        "a": 1.64,
        "b": 4.0,
    },
    "z_distribution": {
        "xmin": -5,
        "xmax": 5,
        "pdf": MW_Z,
        "hc": 0.18,
    },
    "log_period_distribution": {
        "xmin": -3,
        "xmax": 1,
        "pdf": NormalDistribution,
        "mean": np.log10(0.129),
        "sigma": 0.45,
    },
    "log_surface_magnetic_field_distribution": {
        "xmin": 10,
        "xmax": 14,
        "pdf": NormalDistribution,
        "mean": np.log10(2.75e12),
        "sigma": 0.5,
    },
    "kick_velocity_distribution": {
        "xmin": 0,
        "xmax": 1000,
        "pdf": MaxwellianDistribution,
        "sigma": 265,
    },
    "azimuthal_spread": {
        "spiral_formula": SpiralArm,
        "radial_bias": 0.35,
        "rotation_period_Myr": 250,
        "spiral_arms": [
            {
                "k": 4.95,
                "r0": 3.35,
                "phi0": 0.77,
            },
            {
                "k": 5.46,
                "r0": 3.56,
                "phi0": 3.82,
            },
            {
                "k": 5.77,
                "r0": 3.71,
                "phi0": 2.09,
            },
            {
                "k": 5.37,
                "r0": 3.67,
                "phi0": 5.76,
            },
        ],
    },
    "radial_spread": {
        "sigma": 0.07,
    },
}


DETECTABILITY_PARAMETERS = {
    "h_em": 3e5 * u.m,
    "Fr_mJy": 9,
    "Fj": {
        "mean": 0,
        "sigma": np.sqrt(0.2),
    },
    "S0_mJy": 0.05,
    "Delta_f_ch_kHz": 3000,
    "f_GHz": 1.374,
    "tau_samp_usec": 250,
    "signal_to_noise_threshold": 10,
    "death_valley": {
        "eta": 0.15,
        "T6": [1.9, 2.8],
        "b": [30, 60],
        "alphal": [0, 65],
    },
}
