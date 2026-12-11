from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from oompy import Constants as c
from oompy import Units as u
from scipy.special import lambertw

from .galaxy import GalacticPotential
from .psr_init import PulsarInitializer


class PulsarInitialConditions:
    position: tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]  # 3 x (n,), units: kpc, radians, kpc
    kick_velocity: npt.NDArray[np.float64]  # shape: (n, 3), units: km/s
    inclination: npt.NDArray[np.float64]  # shape: (n,): radians
    spin_axis_orientation: npt.NDArray[np.float64]  # shape: (n, 3), unit vector
    period: npt.NDArray[np.float64]  # shape: (n,), units: s
    surface_magnetic_field: npt.NDArray[np.float64]  # shape: (n,), units: G
    tau_d: npt.NDArray[np.float64]  # shape: (n,), units: years

    def __init__(self, number: float, generator: PulsarInitializer):
        self.position = generator.positions(number)
        self.inclination = generator.inclinations(number)
        self.spin_axis_orientation = generator.spin_axis_orientations(number)
        speeds = generator.kick_speeds(number)
        self.kick_velocity = speeds[:, np.newaxis] * self.spin_axis_orientation
        self.period = generator.periods(number)
        self.surface_magnetic_field = generator.surface_magnetic_fields(number)
        self.tau_d = generator.tau_ds(number, self.surface_magnetic_field)


def inclination_evolution(
    alpha,
    alpha0,
    K_omega0_sqr_tau_d_B0_sqr,
    alpha_d,
    t_ovr_tau_d,
):
    return (
        np.log(np.sin(alpha0))
        + 1 / (2 * np.sin(alpha0) ** 2)
        + K_omega0_sqr_tau_d_B0_sqr
        * (np.cos(alpha0) ** 4 / np.sin(alpha0) ** 2)
        * alpha_d
        / (alpha_d - 2)
        * ((1 + t_ovr_tau_d) ** (1 - 2 / alpha_d) - 1)
        - np.log(np.sin(alpha))
        - 1 / (2 * np.sin(alpha) ** 2)
    )


class Pulsars:
    generator: PulsarInitializer
    initial_properties: PulsarInitialConditions
    age: npt.NDArray[np.float64]  # shape: (n,), units: years

    __position: npt.NDArray[np.float64]  # shape: (n, 3), units: kpc
    __velocity: npt.NDArray[np.float64]  # shape: (n, 3), units: km/s
    __distance: npt.NDArray[np.float64]  # shape: (n,), units: kpc
    __surface_magnetic_field: npt.NDArray[np.float64]  # shape: (n,), units: G
    __period: npt.NDArray[np.float64]  # shape: (n,), units: s
    __period_derivative: npt.NDArray[np.float64]  # shape: (n,), units: s/s
    __spindown_power: npt.NDArray[np.float64]  # shape: (n,), units: erg/s
    __inclination: npt.NDArray[np.float64]  # shape: (n,), units: radians

    def __init__(
        self,
        seed: int | None = None,
        **kwargs,
    ):
        self.generator = PulsarInitializer(seed, **kwargs)

    def populate(
        self,
        t: float,
        birth_rate: float,
        potential: GalacticPotential | None = None,
    ):
        number = t * birth_rate
        self.initial_properties = PulsarInitialConditions(number, self.generator)
        self.age = self.generator.rng.random(int(number)) * t

        self.__position, self.__velocity = self.get_positions_velocities(
            self.age, potential
        )
        self.__distance = self.get_distances()
        self.__surface_magnetic_field = self.get_surface_magnetic_fields()
        self.__inclination = self.get_inclinations()
        self.__period = self.get_periods(self.inclination)
        self.__period_derivative = self.get_period_derivatives(
            self.period,
            self.surface_magnetic_field,
            self.inclination,
        )
        self.__spindown_power = self.get_spindown_powers(
            self.period,
            self.period_derivative,
        )

    @property
    def position(self) -> npt.NDArray[np.float64]:
        return self.__position

    @property
    def velocity(self) -> npt.NDArray[np.float64]:
        return self.__velocity

    @property
    def distance(self) -> npt.NDArray[np.float64]:
        return self.__distance

    @property
    def surface_magnetic_field(self) -> npt.NDArray[np.float64]:
        return self.__surface_magnetic_field

    @property
    def period(self) -> npt.NDArray[np.float64]:
        return self.__period

    @property
    def period_derivative(self) -> npt.NDArray[np.float64]:
        return self.__period_derivative

    @property
    def spindown_power(self) -> npt.NDArray[np.float64]:
        return self.__spindown_power

    @property
    def inclination(self) -> npt.NDArray[np.float64]:
        return self.__inclination

    def mask(self, mask: npt.NDArray[np.bool_]) -> Pulsars:
        """
        Returns a new Pulsars object with only the pulsars that satisfy the mask.
        """
        new = Pulsars(seed=self.generator.seed)
        new.generator = self.generator
        new.initial_properties = self.initial_properties
        new.age = self.age[mask]
        new.__position = self.__position[mask]
        new.__velocity = self.__velocity[mask]
        new.__distance = self.__distance[mask]
        new.__surface_magnetic_field = self.__surface_magnetic_field[mask]
        new.__period = self.__period[mask]
        new.__period_derivative = self.__period_derivative[mask]
        new.__spindown_power = self.__spindown_power[mask]
        new.__inclination = self.__inclination[mask]
        return new

    def get_birth_positions(
        self, age: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        (n, 3) array of birth positions in kpc (spiral arms rotated back by the age)
        """
        r, phi, z = self.initial_properties.position
        phi = phi + (
            2
            * np.pi
            * age
            / (self.generator.azimuthal_spread["rotation_period_Myr"] * 1e6)
        )
        return np.vstack((r * np.cos(phi), r * np.sin(phi), z)).T

    def get_positions_velocities(
        self,
        age: npt.NDArray[np.float64],
        potential: GalacticPotential | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        (n, 3) arrays of current positions in kpc and velocities in km/s

        Without a potential, pulsars move on straight lines with their kick velocity.
        With a potential, they start with the kick plus the circular velocity of the
        (clockwise rotating) Galaxy and their orbits are integrated over their age.
        """
        birth_position = self.get_birth_positions(age)
        kick = self.initial_properties.kick_velocity
        if potential is None:
            km_s_to_kpc_yr = (1 * u.km / u.sec >> "kpc yr^-1").value
            return birth_position + kick * age[:, np.newaxis] * km_s_to_kpc_yr, kick

        x, y = birth_position[:, 0], birth_position[:, 1]
        R = np.hypot(x, y)
        v_circ = potential.circular_velocity(R)
        with np.errstate(divide="ignore", invalid="ignore"):
            rotation = np.where(
                R[:, np.newaxis] > 0,
                v_circ[:, np.newaxis]
                * np.vstack((y, -x, np.zeros_like(x))).T
                / R[:, np.newaxis],
                0.0,
            )
        return potential.evolve(birth_position, kick + rotation, age)

    def get_distances(self) -> npt.NDArray[np.float64]:
        """
        (n,) array of distances in kpc
        """
        return np.linalg.norm(
            self.__position - self.generator.sun_position,
            axis=1,
        )

    def get_surface_magnetic_fields(self) -> npt.NDArray[np.float64]:
        """
        (n,) array of surface magnetic fields in Gauss
        """
        return self.initial_properties.surface_magnetic_field * (
            1 + self.age / self.initial_properties.tau_d
        ) ** (-1 / self.generator.alpha_d)

    def get_periods(
        self, inclination: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        (n,) array of periods in seconds
        """
        omega0 = 2 * np.pi / self.initial_properties.period
        alpha0 = self.initial_properties.inclination
        with np.errstate(divide="ignore", invalid="ignore"):
            omega = (
                omega0
                * (np.cos(alpha0) ** 2 / np.sin(alpha0))
                * (np.sin(inclination) / np.cos(inclination) ** 2)
            )
            return 2 * np.pi / omega

    def get_spindown_powers(
        self,
        period: npt.NDArray[np.float64],
        period_derivative: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        (n,) array of spindown powers in erg/s
        """
        I = 1e38 * u.kg * u.m**2
        omega = 2 * np.pi / period
        omega_dot = 2 * np.pi * period_derivative / period**2
        return (I >> "CGS").value * omega * omega_dot

    def get_period_derivatives(
        self,
        period: npt.NDArray[np.float64],
        surface_magnetic_field: npt.NDArray[np.float64],
        inclination: npt.NDArray[np.float64],
        n_braking: float = 3,
    ) -> npt.NDArray[np.float64]:
        """
        (n,) array of period derivatives in seconds per second
        """
        R = 12 * u.km
        I = 1e38 * u.kg * u.m**2
        B_G = 1 * u.G
        Kffe = (R**6 * B_G**2 / (I * c.c**3) >> "CGS").value

        omega = 2 * np.pi / period
        sin_alpha = np.sin(inclination)
        with np.errstate(divide="ignore", invalid="ignore"):
            omega_dot = (
                -Kffe
                * surface_magnetic_field**2
                * (1 + sin_alpha**2)
                * omega**n_braking
            )
            return -omega_dot * period**2 / (2 * np.pi)

    def get_inclinations(self) -> npt.NDArray[np.float64]:
        """
        (n,) array of inclinations in radians
        """
        R = 12 * u.km
        I = 1e38 * u.kg * u.m**2
        K = R**6 / (I * c.c**3)
        B0 = 1 * u.G
        Omega0 = 1 / u.sec
        tau_d = 1 * u.yr

        K_omega0_sqr_tau_d_B0_sqr = (K * Omega0**2 * B0**2 * tau_d >> "").value
        K_omega0_sqr_tau_d_B0_sqr *= (
            self.initial_properties.surface_magnetic_field**2
            * (2 * np.pi / self.initial_properties.period) ** 2
            * self.initial_properties.tau_d
        )
        t_ovr_tau_d = self.age / self.initial_properties.tau_d
        alpha0 = self.initial_properties.inclination
        alpha_d = self.generator.alpha_d
        sin0_sqr = np.sin(alpha0) ** 2
        C = (
            0.5 * np.log(sin0_sqr)
            + 1 / (2 * sin0_sqr)
            + K_omega0_sqr_tau_d_B0_sqr
            * (np.cos(alpha0) ** 4 / sin0_sqr)
            * alpha_d
            / (alpha_d - 2)
            * ((1 + t_ovr_tau_d) ** (1 - 2 / alpha_d) - 1)
        )
        y = -lambertw(-np.exp(-2 * C), k=-1).real
        a = np.arcsin(np.sqrt(1 / y))
        return np.where(alpha0 < np.pi / 2, a, np.pi - a)

    def export(self, filename: str):
        np.savez(
            filename,
            position=self.position,
            velocity=self.velocity,
            distance=self.distance,
            surface_magnetic_field=self.surface_magnetic_field,
            period=self.period,
            period_derivative=self.period_derivative,
            spindown_power=self.spindown_power,
            inclination=self.inclination,
        )

    def plot_ppdot(
        self,
        ax=None,
        cmap: str = "viridis",
        color: str | None = "age",
        mask: npt.NDArray[np.bool_] | None = None,
        **kwargs,
    ):
        if ax is None:
            ax = plt.gca()

        period = self.period[mask] if mask is not None else self.period
        period_derivative = (
            self.period_derivative[mask] if mask is not None else self.period_derivative
        )
        print(f"Count: {len(period)}")

        detectability = kwargs.pop("detectability", None)

        if color is not None:
            colors = getattr(self, color)
            colors = colors[mask] if mask is not None else colors

            if np.min(colors) != np.max(colors):
                if np.min(colors) > 0 and np.max(colors) / np.min(colors) > 100:
                    norm_colors = np.log10(colors / np.min(colors)) / np.log10(
                        np.max(colors) / np.min(colors)
                    )
                else:
                    norm_colors = (colors - np.min(colors)) / (
                        np.max(colors) - np.min(colors)
                    )
            elif colors.max() > 0:
                norm_colors = colors / colors.max()
            else:
                norm_colors = colors

            ax.scatter(
                period,
                period_derivative,
                color=plt.get_cmap(cmap)(norm_colors),
                **kwargs,
            )
        else:
            ax.scatter(period, period_derivative, **kwargs)

        if detectability is not None:
            ps = np.logspace(-2, 2, 100)
            pdot_min, pdot_max = detectability.death_valley_lines(ps)
            ax.fill_between(
                ps,
                pdot_min,
                pdot_max,
                color="gray",
                alpha=0.5,
            )

        ax.set(
            xlim=(1e-2, 30),
            ylim=(1e-19, 1e-11),
            xscale="log",
            yscale="log",
            xlabel=r"$P$ [s]",
            ylabel=r"$\dot{P}$",
        )

        return ax

    def plot_distances(
        self,
        ax=None,
        data: dict | None = None,
        mask: npt.NDArray[np.bool_] | None = None,
        **kwargs,
    ):
        if ax is None:
            ax = plt.gca()

        distances = self.distance[mask] if mask is not None else self.distance

        if data is None:
            data = {
                "bin_edges_kpc": np.linspace(0, 25, 21),
            }

        ax.hist(distances, bins=data["bin_edges_kpc"], histtype="step", **kwargs)

        if "Simulation without the ISM" in data:
            ax.step(
                data["bin_edges_kpc"][:-1],
                data["Simulation without the ISM"],
                color="C1",
                label="Sautron+ 2024 (no ISM)",
            )

        if "ATNF data" in data:
            ax.bar(
                data["bin_edges_kpc"][:-1],
                data["ATNF data"],
                width=np.diff(data["bin_edges_kpc"]),
                align="edge",
                alpha=0.25,
                color="C2",
                label="ATNF",
            )

        ax.set(
            xlabel="distance [kpc]",
            ylabel="count",
            yscale="log",
            xlim=(data["bin_edges_kpc"][0], data["bin_edges_kpc"][-1]),
        )
        if "Simulation without the ISM" in data or "ATNF data" in data:
            ax.legend()
        return ax
