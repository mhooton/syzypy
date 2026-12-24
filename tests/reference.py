"""An independent secondary-eclipse model in pure numpy, used only by the tests.

syzypy itself draws light curves with batman. This file was the package's
own eclipse model in version 0.0.1; it is kept so that batman's eclipses are
checked against geometry worked out separately.

Assumptions:

* circular orbit;
* a planet disc of uniform brightness, which does not change during the night;
* instantaneous flux (no averaging over the exposure time).

Lengths are in stellar radii. Times can be in any unit, as long as ``t``,
``t_eclipse`` and ``period`` share it. ``t_eclipse`` is the mid-eclipse time as
seen by the observer, so it already contains the light-travel delay across the
orbit.
"""

import numpy as np

__all__ = ["planet_separation", "overlap_area", "visible_fraction",
           "eclipse_flux"]


def planet_separation(t, t_eclipse, period, a_rs, inc):
    """Distance between the planet and star centres on the sky.

    Parameters
    ----------
    t : float or array
        Times of observation.
    t_eclipse : float
        Time of mid-eclipse; any eclipse of the planet will do.
    period : float
        Orbital period.
    a_rs : float
        Orbital radius in stellar radii, a/R*.
    inc : float
        Orbital inclination in degrees (90 = edge-on).

    Returns
    -------
    z : ndarray
        Separation in stellar radii.
    behind : ndarray of bool
        True on the half of the orbit where the planet is further away than
        the star.
    """
    phase = 2.0 * np.pi * (np.asarray(t, dtype=float) - t_eclipse) / period
    cos_inc = np.cos(np.radians(inc))
    z = a_rs * np.sqrt(np.sin(phase) ** 2 + (cos_inc * np.cos(phase)) ** 2)
    return z, np.cos(phase) > 0.0


def overlap_area(z, rp_rs):
    """Area shared by the star's disc (radius 1) and the planet's disc.

    The standard formula for two overlapping circles. Writing it with
    ``arctan2`` avoids special cases: separate discs give 0, and a planet
    entirely on the star's disc gives the planet's full area.
    """
    k = rp_rs
    kite = np.sqrt(np.maximum(
        (1.0 + k - z) * (z + k - 1.0) * (z - k + 1.0) * (z + k + 1.0), 0.0))
    return (k**2 * np.arctan2(kite, z**2 + k**2 - 1.0)
            + np.arctan2(kite, z**2 + 1.0 - k**2)
            - 0.5 * kite)


def visible_fraction(t, *, t_eclipse, period, rp_rs, a_rs, inc):
    """Fraction of the planet's disc that is not hidden by the star.

    1 away from the eclipse, 0 when the planet is fully hidden, and in between
    during ingress and egress. Parameters are those of `planet_separation`,
    plus ``rp_rs``, the planet-to-star radius ratio.
    """
    if not 0.0 < rp_rs < 1.0:
        raise ValueError("rp_rs must be between 0 and 1")
    z, behind = planet_separation(t, t_eclipse, period, a_rs, inc)
    hidden = overlap_area(z, rp_rs) / (np.pi * rp_rs**2)
    return np.where(behind, 1.0 - hidden, 1.0)


def eclipse_flux(t, depth, *, t_eclipse, period, rp_rs, a_rs, inc):
    """Light curve of a secondary eclipse, in units of the star's own flux.

    The flux is 1 when the planet is fully hidden and ``1 + depth`` when it is
    fully visible, so ``depth`` is the planet-to-star flux ratio.
    """
    return 1.0 + depth * visible_fraction(
        t, t_eclipse=t_eclipse, period=period, rp_rs=rp_rs, a_rs=a_rs, inc=inc)
