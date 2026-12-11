from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .parameters import BIRTH_PARAMETERS as DEFAULTS
from .utils import Distribution


class TauDChoicesParams:
    probabilities: npt.NDArray[np.float64]
    tau1_yr: npt.NDArray[np.float64]
    B1_G: npt.NDArray[np.float64]

    def __init__(self, probabilities, tau1_yr, B1_G):
        self.probabilities = np.array(probabilities)
        self.tau1_yr = np.array(tau1_yr)
        self.B1_G = np.array(B1_G)


class PulsarInitializer:
    """
    A class to initialize the properties of pulsars.

    Parameters accepted in kwargs:
    ------------------------------
    - alpha_d: float, default=1.5
    - sun_position: array-like of shape (3,), default=[0, 8.5, 0.015] (kpc)
    - radial_distribution: dict with keys 'xmin', 'xmax', 'pdf', 'R1', 'RSun', 'a', 'b'
    - z_distribution: dict with keys 'xmin', 'xmax', 'pdf', 'hc'
    - log_period_distribution: dict with keys 'xmin', 'xmax', 'pdf', 'mean', 'sigma'
    - log_surface_magnetic_field_distribution: dict with keys 'xmin', 'xmax', 'pdf', 'mean', 'sigma'
    - kick_velocity_distribution: dict with keys 'xmin', 'xmax', 'pdf', 'sigma'
    - azimuthal_spread: dict with keys 'spiral_formula', 'radial_bias', 'rotation_period', 'spiral_arms'
    - radial_spread: dict with key 'sigma'
    """

    seed: int | None
    rng: np.random.Generator
    alpha_d: float
    sun_position: npt.NDArray[np.float64]  # kpc
    tau_d_choices_params: TauDChoicesParams
    radial_distribution: Distribution
    z_distribution: Distribution
    log_period_distribution: Distribution
    log_surface_magnetic_field_distribution: Distribution
    kick_velocity_distribution: Distribution

    def __init__(self, seed: int | None = None, **kwargs):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.alpha_d = kwargs.get("alpha_d", DEFAULTS["alpha_d"])
        self.sun_position = kwargs.get("sun_position", DEFAULTS["sun_position"])
        self.tau_d_choices_params = TauDChoicesParams(
            **kwargs.get("tau_d_choices", DEFAULTS["tau_d_choices"])
        )
        self.radial_spread = kwargs.get("radial_spread", DEFAULTS["radial_spread"])
        self.azimuthal_spread = kwargs.get(
            "azimuthal_spread", DEFAULTS["azimuthal_spread"]
        )
        for dist_name in [
            "radial_distribution",
            "z_distribution",
            "log_period_distribution",
            "log_surface_magnetic_field_distribution",
            "kick_velocity_distribution",
        ]:
            dist_params = kwargs.get(dist_name, DEFAULTS[dist_name])
            setattr(self, dist_name, Distribution(**dist_params))

    def positions(
        self, number: float
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """
        3 x (n,) arrays of R [kpc], phi [radians], z [kpc]
        """
        number = int(number)

        z_kpc_rnd = self.z_distribution.sample(size=number, rng=self.rng)
        r_kpc_rnd = self.radial_distribution.sample(size=number, rng=self.rng)

        arm_indices = self.rng.integers(
            0, len(self.azimuthal_spread["spiral_arms"]), size=number
        )
        arm_params = {
            key: np.array([arm[key] for arm in self.azimuthal_spread["spiral_arms"]])[
                arm_indices
            ]
            for key in ("k", "r0", "phi0")
        }
        phi_rnd = self.azimuthal_spread["spiral_formula"](r_kpc_rnd, **arm_params)
        phi_corr = self.rng.uniform(low=0, high=2 * np.pi, size=number) * np.exp(
            -self.azimuthal_spread["radial_bias"] * r_kpc_rnd
        )
        r_corr = (
            self.rng.normal(
                size=number,
            )
            * self.radial_spread["sigma"]
            * r_kpc_rnd
        )

        r_kpc_rnd += r_corr
        phi_rnd += phi_corr

        return (r_kpc_rnd, phi_rnd, z_kpc_rnd)

    def inclinations(self, number: float) -> npt.NDArray[np.float64]:
        """
        (n,) array of inclinations in radians
        """
        return np.arccos(2 * self.rng.random(int(number)) - 1)

    def spin_axis_orientations(self, number: float) -> npt.NDArray[np.float64]:
        """
        (n, 3) array of spin axis orientations as unit vectors
        """
        number = int(number)
        costh_rnd = -1 + 2 * self.rng.random(number)
        phi_rnd = 2 * np.pi * self.rng.random(number)
        sinth_rnd = np.sqrt(1 - costh_rnd**2)
        return np.vstack(
            (sinth_rnd * np.cos(phi_rnd), sinth_rnd * np.sin(phi_rnd), costh_rnd)
        ).T

    def periods(self, number: float) -> npt.NDArray[np.float64]:
        """
        (n,) array of periods in seconds
        """
        return np.power(
            10, self.log_period_distribution.sample(size=int(number), rng=self.rng)
        )

    def surface_magnetic_fields(self, number: float) -> npt.NDArray[np.float64]:
        """
        (n,) array of surface magnetic fields in Gauss
        """
        return np.power(
            10,
            self.log_surface_magnetic_field_distribution.sample(
                size=int(number), rng=self.rng
            ),
        )

    def tau_ds(
        self,
        number: float,
        surface_magnetic_field: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        (n,) array of tau_d values in years
        """
        probabilities = self.tau_d_choices_params.probabilities
        tau1_values = self.tau_d_choices_params.tau1_yr
        B1_values = self.tau_d_choices_params.B1_G
        random_indices = self.rng.choice(
            len(probabilities), size=int(number), p=probabilities
        )
        B1s = np.array(B1_values)[random_indices]
        tau1s = np.array(tau1_values)[random_indices]
        return tau1s * ((B1s / surface_magnetic_field) ** self.alpha_d)

    def kick_speeds(self, number: float) -> npt.NDArray[np.float64]:
        """
        (n,) array of kick speeds in km/s
        """
        return self.kick_velocity_distribution.sample(
            size=int(number), rng=self.rng
        ) * self.rng.choice([-1, 1], size=int(number))
