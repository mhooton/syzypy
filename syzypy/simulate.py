"""A made-up night of data with a known answer, for trying the package out."""

import numpy as np

from .model import eclipse_flux

__all__ = ["simulated_eclipse"]

#: An invented hot Jupiter. It is not meant to be any real planet.
ORBIT = dict(t_eclipse=2460000.60, period=1.3, rp_rs=0.12, a_rs=4.0, inc=86.0)


def simulated_eclipse(depth=1500e-6, noise=1200e-6, n_points=320, seed=1):
    """Simulate seven hours of ground-based photometry around one eclipse.

    The baseline is a slow drift in time plus a slope with airmass, and the
    noise is random and uncorrelated from point to point.

    Returns
    -------
    night : dict
        Arrays ``time`` (days), ``flux``, ``flux_err`` and ``airmass``.
    orbit : dict
        The planet's ``t_eclipse``, ``period``, ``rp_rs``, ``a_rs`` and ``inc``,
        ready to pass to `syzypy.fit_eclipse`.
    """
    rng = np.random.default_rng(seed)
    hours = np.linspace(-3.8, 3.2, n_points)
    time = ORBIT["t_eclipse"] + hours / 24.0
    airmass = 1.0 / np.cos(np.radians(10.0 + 14.0 * np.abs(hours + 0.9)))
    baseline = 1.0 + 4e-4 * hours - 3e-3 * (airmass - 1.0)
    flux = baseline * eclipse_flux(time, depth, **ORBIT)
    flux = flux + rng.normal(0.0, noise, n_points)
    night = dict(time=time, flux=flux, flux_err=np.full(n_points, noise),
                 airmass=airmass)
    return night, dict(ORBIT)
