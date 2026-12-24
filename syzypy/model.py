"""Transits and eclipses of a planet on a circular orbit, drawn with batman.

The flux, relative to the star alone, is

    flux(t) = transit(t) + depth * visible(t)

``transit`` is the starlight left after the planet's disc blocks part of the
star, with quadratic limb darkening. ``visible`` is the fraction of the
planet's disc in view: 0 in mid-eclipse, 1 well away from it. The planet's
brightness is taken to be constant over a light curve.

Times follow a quadratic ephemeris. Transit number N (a whole number) and
eclipse number N (a whole number plus one half) happen at

    t(N) = t0 + N * period + 0.5 * N**2 * dP_dN

eclipses then being shifted by the light-travel time across the orbit,
2 a sin(i) / c, and by ``dt_ecl``. ``dP_dN`` is the change in period per orbit,
as in Patra et al. (2017) and Yee et al. (2020); zero means a fixed period.
"""

import math

import numpy as np

# batman imports distutils, which Python dropped in 3.12; importing setuptools
# first puts back the copy that it carries
import setuptools  # noqa: F401
import batman

__all__ = ["PARAMETERS", "light_curve_model", "transit_time",
           "inclination", "limb_darkening", "light_travel_delay",
           "total_duration", "stellar_density"]

_R_SUN = 6.957e8            # m, IAU nominal
_C = 299_792_458.0          # m / s
_G = 6.6743e-11             # m^3 / kg / s^2
_DAY = 86_400.0             # s
_INF = math.inf

#: Every parameter syzypy knows: meaning, unit, lowest and highest allowed
#: values, and whether it can differ from one light curve or band to another.
PARAMETERS = {
    "t0":     ("mid-transit time at epoch 0", "days", -_INF, _INF, False),
    "period": ("orbital period at epoch 0", "days", 0.0, _INF, False),
    "dP_dN":  ("change in period per orbit", "days", -_INF, _INF, False),
    "rp_rs":  ("planet radius / star radius", "", 0.0, 1.0, False),
    "b":      ("impact parameter", "", 0.0, _INF, False),
    "a_rs":   ("orbital radius / star radius", "", 1.0, _INF, False),
    "r_star": ("star's radius, for the light-travel delay", "R_sun", 0.0, _INF,
               False),
    "depth":  ("eclipse depth: planet's flux / star's flux", "", -_INF, _INF,
               True),
    "dt_ecl": ("eclipse time minus the time the transits predict", "days",
               -_INF, _INF, True),
    "q1":     ("limb darkening, Kipping (2013) q1", "", 0.0, 1.0, True),
    "q2":     ("limb darkening, Kipping (2013) q2", "", 0.0, 1.0, True),
    "sigma":  ("extra noise, added in quadrature to the error bars",
               "flux", 0.0, _INF, True),
}


def transit_time(epoch, t0, period, dP_dN=0.0):
    """Mid-time of transit ``epoch`` (or eclipse, for a half-integer epoch),
    before any light-travel delay."""
    return t0 + epoch * period + 0.5 * epoch**2 * dP_dN


def inclination(b, a_rs):
    """Orbital inclination in degrees, from the impact parameter."""
    return np.degrees(np.arccos(np.asarray(b) / a_rs))


def limb_darkening(q1, q2):
    """Quadratic coefficients u1, u2 from Kipping's (2013) q1, q2."""
    root = np.sqrt(q1)
    return 2.0 * root * q2, root * (1.0 - 2.0 * q2)


def light_travel_delay(a_rs, r_star, b):
    """How much later an eclipse is seen than half an orbit after a transit,
    in days: the light crosses the orbit, 2 a sin(i) / c."""
    sin_i = np.sqrt(1.0 - (np.asarray(b) / a_rs) ** 2)
    return 2.0 * a_rs * r_star * _R_SUN * sin_i / _C / _DAY


def total_duration(period, rp_rs, a_rs, b):
    """Time from first to fourth contact, in the unit of ``period``. NaN when
    the planet misses the star."""
    sin_i = np.sqrt(1.0 - (np.asarray(b) / a_rs) ** 2)
    chord = np.sqrt(np.maximum((1.0 + rp_rs) ** 2 - np.asarray(b) ** 2, 0.0))
    with np.errstate(invalid="ignore"):
        out = period / np.pi * np.arcsin(np.minimum(chord / (a_rs * sin_i), 1.0))
    return np.where(np.asarray(b) < 1.0 + rp_rs, out, np.nan)


def stellar_density(period, a_rs):
    """Mean density of the star in g/cm^3, from Kepler's third law (planet's
    mass neglected). ``period`` in days."""
    seconds = np.asarray(period) * _DAY
    return 3.0 * np.pi * np.asarray(a_rs) ** 3 / (_G * seconds**2) / 1000.0


def epochs_near(time, t0, period):
    """Numbers of the transit and of the eclipse nearest the middle of ``time``."""
    phase = (0.5 * (np.min(time) + np.max(time)) - t0) / period
    return round(phase), round(phase - 0.5) + 0.5


class Curve:
    """The model at one fixed set of times, keeping batman's set-up between
    calls so that each new set of parameters costs only microseconds.

    ``transit`` and ``eclipse`` say which of the two to draw; light curves
    that cover only one skip the other.
    """

    def __init__(self, time, *, transit_epoch, eclipse_epoch, transit, eclipse,
                 start):
        self.time = np.ascontiguousarray(time, dtype=float)
        self.transit_epoch, self.eclipse_epoch = transit_epoch, eclipse_epoch
        self.transit, self.eclipse = bool(transit), bool(eclipse)
        inc = float(inclination(start["b"], start["a_rs"]))
        if self.transit:
            p = batman.TransitParams()
            p.t0, p.per = start["t0"], start["period"]
            p.rp, p.a, p.inc, p.ecc, p.w = start["rp_rs"], start["a_rs"], inc, 0.0, 90.0
            p.u = list(limb_darkening(start["q1"], start["q2"]))
            p.limb_dark = "quadratic"
            self._transit_params = p
            self._transit_model = batman.TransitModel(p, self.time)
        if self.eclipse:
            p = batman.TransitParams()
            p.per = start["period"]
            p.t_secondary = start["t0"] + eclipse_epoch * start["period"]
            p.t0 = p.t_secondary - 0.5 * p.per
            p.rp, p.a, p.inc, p.ecc, p.w = start["rp_rs"], start["a_rs"], inc, 0.0, 90.0
            p.u, p.limb_dark, p.fp = [], "uniform", 1e-3
            self._eclipse_params = p
            self._eclipse_model = batman.TransitModel(p, self.time,
                                                      transittype="secondary")

    def __call__(self, t0, period, dP_dN, rp_rs, b, a_rs, r_star=None,
                 depth=0.0, dt_ecl=0.0, q1=None, q2=None):
        inc = math.degrees(math.acos(b / a_rs))
        if self.transit:
            p = self._transit_params
            n = self.transit_epoch
            p.t0 = transit_time(n, t0, period, dP_dN)
            p.per = period + n * dP_dN
            p.rp, p.a, p.inc = rp_rs, a_rs, inc
            p.u = list(limb_darkening(q1, q2))
            flux = self._transit_model.light_curve(p)
        else:
            flux = np.ones(self.time.size)
        if self.eclipse and depth != 0.0:
            p = self._eclipse_params
            n = self.eclipse_epoch
            delay = 0.0 if r_star is None else light_travel_delay(a_rs, r_star, b)
            p.per = period + n * dP_dN
            p.t_secondary = transit_time(n, t0, period, dP_dN) + delay + dt_ecl
            p.t0 = p.t_secondary - 0.5 * p.per
            p.rp, p.a, p.inc, p.fp = rp_rs, a_rs, inc, depth
            flux = flux + (self._eclipse_model.light_curve(p) - 1.0)
        return flux

    def eclipse_time(self, t0, period, dP_dN, rp_rs, b, a_rs, r_star=None,
                     dt_ecl=0.0, **_):
        """Mid-time of the eclipse this light curve covers, as seen."""
        delay = 0.0 if r_star is None else light_travel_delay(a_rs, r_star, b)
        return transit_time(self.eclipse_epoch, t0, period, dP_dN) + delay + dt_ecl


def light_curve_model(time, *, t0, period, rp_rs, b, a_rs, depth=None,
                      q1=None, q2=None, dP_dN=0.0, r_star=None, dt_ecl=0.0):
    """Flux of the star and planet together, relative to the star alone.

    The transit is drawn if ``q1`` and ``q2`` are given, and the eclipse if
    ``depth`` is. Without ``r_star`` the light-travel delay is left out. A light
    curve spanning several orbits is drawn with the period of the orbit at its
    middle.
    """
    time = np.asarray(time, dtype=float)
    if not 0.0 < rp_rs < 1.0:
        raise ValueError(f"rp_rs must be between 0 and 1, not {rp_rs}")
    if not 0.0 <= b < a_rs or a_rs <= 1.0:
        raise ValueError(f"need 0 <= b < a_rs and a_rs > 1, not b = {b}, "
                         f"a_rs = {a_rs}")
    if (q1 is None) != (q2 is None):
        raise ValueError("give both q1 and q2, or neither")
    transit_epoch, eclipse_epoch = epochs_near(time, t0, period)
    values = dict(t0=t0, period=period, dP_dN=dP_dN, rp_rs=rp_rs, b=b,
                  a_rs=a_rs, r_star=r_star, dt_ecl=dt_ecl, q1=q1, q2=q2,
                  depth=0.0 if depth is None else depth)
    curve = Curve(time, transit_epoch=transit_epoch, eclipse_epoch=eclipse_epoch,
                  transit=q1 is not None, eclipse=depth is not None,
                  start=values)
    return curve(**values)
