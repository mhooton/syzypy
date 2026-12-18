"""Made-up light curves with known answers, for trying syzypy out."""

import numpy as np

from .data import LightCurve
from .model import light_curve_model

__all__ = ["PLANET", "simulated_light_curve", "simulated_eclipse"]

#: An invented hot Jupiter. It is not meant to be any real planet.
PLANET = dict(t0=2460000.0, period=1.3, rp_rs=0.12, b=0.28, a_rs=4.0)


def simulated_light_curve(time, *, name, band=None, noise=1e-3, seed=1,
                          regressors=None, slopes=None, time_order=0,
                          **parameters):
    """A light curve drawn from the model, with a baseline and white noise.

    The flux is ``(1 + sum of slope * regressor) * model + noise``, with the
    model from `syzypy.light_curve_model` and ``parameters`` passed to it.
    ``slopes`` gives each regressor's slope, by name.
    """
    time = np.asarray(time, dtype=float)
    regressors = dict(regressors or {})
    baseline = np.ones(time.size)
    for key, slope in dict(slopes or {}).items():
        baseline += slope * np.asarray(regressors[key], dtype=float)
    flux = baseline * light_curve_model(time, **parameters)
    flux += np.random.default_rng(seed).normal(0.0, noise, time.size)
    return LightCurve(time, flux, noise, name=name, band=band,
                      regressors=regressors, time_order=time_order)


def simulated_eclipse(depth=1500e-6, noise=1200e-6, n_points=320, seed=1,
                      epoch=0, name="night1", band="z"):
    """Seven hours of ground-based photometry around one eclipse.

    The baseline is a slow drift in time plus a slope with airmass, and the
    noise is random and independent from point to point.

    Returns
    -------
    lc : LightCurve
        With airmass as a regressor and a straight line in time.
    truth : dict
        The parameters used, those of `PLANET` and the depth.
    """
    hours = np.linspace(-3.8, 3.2, n_points)
    t_eclipse = PLANET["t0"] + (epoch + 0.5) * PLANET["period"]
    time = t_eclipse + hours / 24.0
    airmass = 1.0 / np.cos(np.radians(10.0 + 14.0 * np.abs(hours + 0.9)))
    rng = np.random.default_rng(seed)
    baseline = 1.0 + 4e-4 * hours - 3e-3 * (airmass - 1.0)
    flux = baseline * light_curve_model(time, depth=depth, **PLANET)
    flux += rng.normal(0.0, noise, n_points)
    lc = LightCurve(time, flux, noise, name=name, band=band,
                    regressors={"airmass": airmass}, time_order=1)
    return lc, dict(PLANET, depth=depth)
