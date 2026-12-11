from __future__ import annotations

import numba as nb
import numpy as np
import numpy.typing as npt
from oompy import Constants as c
from oompy import Units as u

from .parameters import GALACTIC_POTENTIAL as DEFAULTS

G_KPC3_MSUN_MYR2 = (c.G * u.Msun * u.Myr**2 / u.kpc**3 >> "").value
KM_S_TO_KPC_MYR = (u.km / u.sec >> "kpc Myr^-1").value

# PEFRL coefficients (Omelyan, Mryglod & Folk 2002)
_XI = 0.1786178958448091
_LAMBDA = -0.2123418310626054
_CHI = -0.06626458266981849


@nb.njit(inline="always", fastmath=True)
def _acceleration(x, y, z, params):
    """Acceleration [kpc/Myr^2] at (x, y, z) [kpc]; params = (GMb, ab, bb, GMd, ad, bd, GMh, ah, GMn, eps2)."""
    GMb, ab, bb, GMd, ad, bd, GMh, ah, GMn, eps2 = params
    R2 = x * x + y * y
    z2 = z * z

    # bulge, Miyamoto-Nagai (eqs 16-17)
    sb = np.sqrt(z2 + bb * bb)
    Db = R2 + (ab + sb) ** 2
    fb = GMb / (Db * np.sqrt(Db))
    # disk, Miyamoto-Nagai (eqs 16-17)
    sd = np.sqrt(z2 + bd * bd)
    Dd = R2 + (ad + sd) ** 2
    fd = GMd / (Dd * np.sqrt(Dd))
    # halo, NFW (eq 19), and nucleus, Kepler (eq 21): both radial
    r2 = R2 + z2 + 1e-30
    r = np.sqrt(r2)
    fh = GMh / r2 * (np.log1p(r / ah) / r - 1.0 / (r + ah))
    rn2 = r2 + eps2
    fn = GMn / (rn2 * np.sqrt(rn2))

    f_cyl = fb + fd + fh + fn
    ax = -f_cyl * x
    ay = -f_cyl * y
    az = -(fb * (ab + sb) / sb + fd * (ad + sd) / sd + fh + fn) * z
    return ax, ay, az


@nb.njit(parallel=True, fastmath=True, cache=True)
def _pefrl_kernel(pos, vel, age, max_dt, min_dt, accuracy, params):
    """Integrate each orbit independently over its own age; pos [kpc] & vel [kpc/Myr] are updated in place."""
    n = pos.shape[0]
    for i in nb.prange(n):
        T = age[i]
        if T <= 0.0:
            continue
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        vx, vy, vz = vel[i, 0], vel[i, 1], vel[i, 2]
        ax, ay, az = _acceleration(x, y, z, params)
        t = 0.0
        while t < T:
            # step size from the latest force evaluation (local dynamical time)
            a2 = ax * ax + ay * ay + az * az
            r = np.sqrt(x * x + y * y + z * z)
            h = max_dt
            if a2 > 0.0:
                h = min(h, max(min_dt, accuracy * np.sqrt(r / np.sqrt(a2))))
            if t + h >= T:
                h = T - t
                t = T
            else:
                t += h
            x += _XI * h * vx
            y += _XI * h * vy
            z += _XI * h * vz
            ax, ay, az = _acceleration(x, y, z, params)
            k = 0.5 * (1.0 - 2.0 * _LAMBDA) * h
            vx += k * ax
            vy += k * ay
            vz += k * az
            x += _CHI * h * vx
            y += _CHI * h * vy
            z += _CHI * h * vz
            ax, ay, az = _acceleration(x, y, z, params)
            vx += _LAMBDA * h * ax
            vy += _LAMBDA * h * ay
            vz += _LAMBDA * h * az
            k = (1.0 - 2.0 * (_CHI + _XI)) * h
            x += k * vx
            y += k * vy
            z += k * vz
            ax, ay, az = _acceleration(x, y, z, params)
            vx += _LAMBDA * h * ax
            vy += _LAMBDA * h * ay
            vz += _LAMBDA * h * az
            x += _CHI * h * vx
            y += _CHI * h * vy
            z += _CHI * h * vz
            ax, ay, az = _acceleration(x, y, z, params)
            k = 0.5 * (1.0 - 2.0 * _LAMBDA) * h
            vx += k * ax
            vy += k * ay
            vz += k * az
            x += _XI * h * vx
            y += _XI * h * vy
            z += _XI * h * vz
        pos[i, 0], pos[i, 1], pos[i, 2] = x, y, z
        vel[i, 0], vel[i, 1], vel[i, 2] = vx, vy, vz


@nb.njit(parallel=True, fastmath=True, cache=True)
def _acceleration_kernel(pos, params):
    out = np.empty_like(pos)
    for i in nb.prange(pos.shape[0]):
        out[i, 0], out[i, 1], out[i, 2] = _acceleration(
            pos[i, 0], pos[i, 1], pos[i, 2], params
        )
    return out


class GalacticPotential:
    """
    Milky Way potential: bulge + disk (Miyamoto-Nagai), NFW halo and a Keplerian nucleus.

    Parameters accepted in kwargs (see DEFAULTS):
    ---------------------------------------------
    - bulge: dict with keys 'mass_Msun', 'a_kpc', 'b_kpc'
    - disk: dict with keys 'mass_Msun', 'a_kpc', 'b_kpc'
    - halo: dict with keys 'mass_Msun', 'a_kpc'
    - nucleus: dict with keys 'mass_Msun', 'softening_kpc'
    - max_timestep_Myr: float, largest PEFRL step
    - min_timestep_Myr: float, smallest PEFRL step
    - accuracy: float, step as a fraction of the local dynamical time sqrt(r/|a|)
    """

    bulge: dict[str, float]
    disk: dict[str, float]
    halo: dict[str, float]
    nucleus: dict[str, float]
    max_timestep_Myr: float
    min_timestep_Myr: float
    accuracy: float

    def __init__(self, **kwargs):
        for key in [
            "bulge",
            "disk",
            "halo",
            "nucleus",
            "max_timestep_Myr",
            "min_timestep_Myr",
            "accuracy",
        ]:
            setattr(self, key, kwargs.get(key, DEFAULTS[key]))

    @property
    def _params(self) -> tuple[float, ...]:
        G = G_KPC3_MSUN_MYR2
        return (
            G * self.bulge["mass_Msun"],
            float(self.bulge["a_kpc"]),
            float(self.bulge["b_kpc"]),
            G * self.disk["mass_Msun"],
            float(self.disk["a_kpc"]),
            float(self.disk["b_kpc"]),
            G * self.halo["mass_Msun"],
            float(self.halo["a_kpc"]),
            G * self.nucleus["mass_Msun"],
            float(self.nucleus["softening_kpc"]) ** 2,
        )

    def acceleration(
        self, position: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        (n, 3) array of accelerations in kpc/Myr^2 at positions (n, 3) in kpc
        """
        pos = np.ascontiguousarray(position, dtype=np.float64)
        return _acceleration_kernel(pos, self._params)

    def circular_velocity(self, R: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        (n,) array of circular velocities in km/s at galactocentric radii R in kpc (in the plane)
        """
        R = np.asarray(R, dtype=np.float64)
        pos = np.zeros((R.size, 3))
        pos[:, 0] = R.ravel()
        a_R = -self.acceleration(pos)[:, 0]
        return (
            np.sqrt(np.maximum(a_R * R.ravel(), 0)).reshape(R.shape) / KM_S_TO_KPC_MYR
        )

    def evolve(
        self,
        position: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        time: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Integrates each orbit for its own time.

        position: (n, 3) in kpc; velocity: (n, 3) in km/s; time: (n,) in years
        returns: position (n, 3) in kpc and velocity (n, 3) in km/s after `time`
        """
        pos = np.array(position, dtype=np.float64, order="C", copy=True)
        vel = (
            np.array(velocity, dtype=np.float64, order="C", copy=True) * KM_S_TO_KPC_MYR
        )
        age_Myr = np.ascontiguousarray(time, dtype=np.float64) / 1e6
        _pefrl_kernel(
            pos,
            vel,
            age_Myr,
            float(self.max_timestep_Myr),
            float(self.min_timestep_Myr),
            float(self.accuracy),
            self._params,
        )
        return pos, vel / KM_S_TO_KPC_MYR
