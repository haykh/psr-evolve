import numpy as np
import numpy.typing as npt
from oompy import Constants as c
from oompy import Units as u

from .parameters import DETECTABILITY_PARAMETERS as DEFAULTS


class DeathValleyParams:
    eta: float
    T6: list[float]
    b: list[float]
    alphal: list[float]

    def __init__(self, **kwargs):
        self.eta = kwargs.get("eta", DEFAULTS["death_valley"]["eta"])
        self.T6 = kwargs.get("T6", DEFAULTS["death_valley"]["T6"])
        self.b = kwargs.get("b", DEFAULTS["death_valley"]["b"])
        self.alphal = kwargs.get("alphal", DEFAULTS["death_valley"]["alphal"])


class FjParams:
    mean: float
    sigma: float

    def __init__(self, **kwargs):
        self.mean = kwargs.get("mean", DEFAULTS["Fj"]["mean"])
        self.sigma = kwargs.get("sigma", DEFAULTS["Fj"]["sigma"])


class Detectability:
    h_em_ovr_c_sec: float  # dimensionless
    Fr_mJy: float  # in mJy
    Fj_params: FjParams  # dimensionless
    S0_mJy: float  # in mJy
    Delta_f_ch_kHz: float  # in kHz
    f_GHz: float  # in GHz
    tau_samp_usec: float  # in microseconds
    signal_to_noise_threshold: float  # dimensionless
    death_valley_params: DeathValleyParams  # dimensionless

    def __init__(self, **kwargs):
        self.h_em_ovr_c_sec = (
            kwargs.get("h_em", DEFAULTS["h_em"]) / c.c >> "sec"
        ).value
        self.Fr_mJy = kwargs.get("Fr_mJy", DEFAULTS["Fr_mJy"])
        self.Fj_params = FjParams(**kwargs.get("Fj", DEFAULTS["Fj"]))
        self.S0_mJy = kwargs.get("S0_mJy", DEFAULTS["S0_mJy"])
        self.Delta_f_ch_kHz = kwargs.get("Delta_f_ch_kHz", DEFAULTS["Delta_f_ch_kHz"])
        self.f_GHz = kwargs.get("f_GHz", DEFAULTS["f_GHz"])
        self.tau_samp_usec = kwargs.get("tau_samp_usec", DEFAULTS["tau_samp_usec"])
        self.signal_to_noise_threshold = kwargs.get(
            "signal_to_noise_threshold", DEFAULTS["signal_to_noise_threshold"]
        )
        self.death_valley_params = DeathValleyParams(
            **kwargs.get("death_valley", DEFAULTS["death_valley"])
        )

    def geometric(
        self,
        position: npt.NDArray[np.float64],
        sun_position: npt.NDArray[np.float64],
        spin_axis_orientation: npt.NDArray[np.float64],
        period: npt.NDArray[np.float64],
        inclination: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.bool_]:
        """
        Returns a boolean array indicating which pulsars are detectable based on geometric considerations.
        """

        sun_to_psr = position - sun_position
        norms = np.linalg.norm(sun_to_psr, axis=1)[:, np.newaxis]
        sun_to_psr_direction = sun_to_psr / norms

        xis = np.arccos(np.sum(spin_axis_orientation * sun_to_psr_direction, axis=1))

        rhos = 3 * np.sqrt(np.pi * self.h_em_ovr_c_sec / (2 * period))

        return (
            (
                (np.abs(xis - inclination) <= rhos)
                | (np.abs(xis - (np.pi - inclination)) <= rhos)
            )
            & (inclination >= rhos)
            & (inclination <= np.pi - rhos)
        )

    def radioflux(
        self,
        position: npt.NDArray[np.float64],
        sun_position: npt.NDArray[np.float64],
        distance: npt.NDArray[np.float64],
        spin_axis_orientation: npt.NDArray[np.float64],
        period: npt.NDArray[np.float64],
        spindown_power: npt.NDArray[np.float64],
        inclination: npt.NDArray[np.float64],
        dispersion_measure: npt.NDArray[np.float64] | None = None,
        rng: np.random.Generator | None = None,
    ) -> npt.NDArray[np.bool_]:
        """
        Returns a boolean array indicating which pulsars are detectable based on radio flux considerations.
        """
        if rng is None:
            rng = np.random.default_rng()

        number = position.shape[0]

        sun_to_psr = position - sun_position
        norms = np.linalg.norm(sun_to_psr, axis=1)[:, np.newaxis]
        sun_to_psr_direction = sun_to_psr / norms

        xis = np.arccos(np.sum(spin_axis_orientation * sun_to_psr_direction, axis=1))
        rhos = 3 * np.sqrt(np.pi * self.h_em_ovr_c_sec / (2 * period))

        erg_s_to_W = (u.erg / u.sec >> "W").value

        Fj = rng.normal(
            loc=self.Fj_params.mean, scale=self.Fj_params.sigma, size=number
        )
        Fr_mJy = (
            self.Fr_mJy
            * distance**-2
            * (spindown_power * erg_s_to_W / 1e29) ** 0.25
            * 10**Fj
        )

        if dispersion_measure is not None:
            delta_f_ch_Hz = self.Delta_f_ch_kHz * 1e3
            f_Hz = self.f_GHz * 1e9
            tau_DM_sec = 8.3e15 * delta_f_ch_Hz * dispersion_measure / f_Hz**3
            tau_scat_sec = (
                3.6e-9 * dispersion_measure**2.2 * (1 + 1.94e-3 * dispersion_measure**2)
            )
        else:
            tau_DM_sec = 0.0
            tau_scat_sec = 0.0
        tau_samp_sec = self.tau_samp_usec * 1e-6

        alphas = np.where(
            np.abs(xis - inclination) <= rhos,
            inclination,
            np.pi - inclination,
        )
        # capture warnings for invalid values in arccos
        with np.errstate(invalid="ignore", divide="ignore"):
            w_r = 2 * np.arccos(
                (np.cos(rhos) - np.cos(alphas) * np.cos(xis))
                / (np.sin(alphas) * np.sin(xis))
            )
        tilda_w_r = (
            (w_r * period / (2 * np.pi)) ** 2
            + tau_samp_sec**2
            + tau_DM_sec**2
            + tau_scat_sec**2
        ) ** 0.5
        tilda_w_r = np.where(tilda_w_r > period, period * 0.99, tilda_w_r)

        S_min_survey_mJy = self.S0_mJy * np.sqrt(1 / ((period / tilda_w_r) - 1))

        return Fr_mJy / S_min_survey_mJy >= self.signal_to_noise_threshold

    def death_line__(
        self,
        period: npt.NDArray[np.float64],
        eta: float,
        T6: float,
        b: float,
        alphal: float,
    ) -> npt.NDArray[np.float64]:
        """
        Returns the period derivative values for the death line.
        """
        return 3.16e-19 * T6**4 * period**2 / (eta**2 * b * np.cos(alphal) ** 2)

    def death_valley(
        self,
        period: npt.NDArray[np.float64],
        period_derivative: npt.NDArray[np.float64],
        rng: np.random.Generator | None = None,
    ) -> npt.NDArray[np.bool_]:
        """
        Returns a boolean array indicating which pulsars are detectable based on the death valley criterion.
        """
        if rng is None:
            rng = np.random.default_rng()

        number = period.shape[0]

        alphal_min, alphal_max = self.death_valley_params.alphal
        T6_min, T6_max = self.death_valley_params.T6
        b_min, b_max = self.death_valley_params.b
        eta = self.death_valley_params.eta

        alphal_rnd = rng.uniform(
            low=np.deg2rad(alphal_min), high=np.deg2rad(alphal_max), size=number
        )
        T6_rnd = rng.uniform(low=T6_min, high=T6_max, size=number)
        b_rnd = rng.uniform(low=b_min, high=b_max, size=number)

        period_derivative_crit = self.death_line__(
            period, eta, T6_rnd, b_rnd, alphal_rnd
        )
        return period_derivative >= period_derivative_crit

    def death_valley_lines(
        self, period: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Returns the period derivative values for the death valley lines min & max.
        """

        eta = self.death_valley_params.eta
        T6_min, T6_max = self.death_valley_params.T6
        b_min, b_max = self.death_valley_params.b
        alphal_min, alphal_max = self.death_valley_params.alphal

        return (
            self.death_line__(period, eta, T6_min, b_max, alphal_min),
            self.death_line__(period, eta, T6_max, b_min, alphal_max),
        )
