import batman
import numpy as np
import pytest

from syzypy import LightCurve, light_curve_model
from syzypy.model import (inclination, light_travel_delay, limb_darkening,
                          stellar_density, total_duration, transit_time)

import reference

ORBIT = dict(t0=2460000.0, period=1.3, rp_rs=0.12, b=0.28, a_rs=4.0)
ECLIPSE = ORBIT["t0"] + 0.5 * ORBIT["period"]
NIGHT = ECLIPSE + np.linspace(-0.25, 0.25, 2001)


def reference_eclipse(time, depth, orbit, t_eclipse):
    return reference.eclipse_flux(
        time, depth, t_eclipse=t_eclipse, period=orbit["period"],
        rp_rs=orbit["rp_rs"], a_rs=orbit["a_rs"],
        inc=float(inclination(orbit["b"], orbit["a_rs"])))


@pytest.mark.parametrize("changes", [
    {}, {"b": 0.0}, {"rp_rs": 0.01}, {"a_rs": 12.0, "period": 7.0},
    {"b": 1.0},    # grazing: the planet is never fully hidden
])
def test_eclipse_matches_independent_geometry(changes):
    orbit = {**ORBIT, **changes}
    t_ecl = orbit["t0"] + 0.5 * orbit["period"]
    time = t_ecl + np.linspace(-0.25, 0.25, 2001)
    ours = light_curve_model(time, depth=1.5e-3, **orbit)
    theirs = reference_eclipse(time, 1.5e-3, orbit, t_ecl)
    assert np.ptp(ours) > 5e-4
    # 1e-9 is 0.001 ppm: what double precision allows with times near 2.46e6
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-9)


def test_transit_matches_batman():
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = ORBIT["t0"], ORBIT["period"], ORBIT["rp_rs"], ORBIT["a_rs"]
    p.inc, p.ecc, p.w = float(inclination(ORBIT["b"], ORBIT["a_rs"])), 0.0, 90.0
    p.u, p.limb_dark = list(limb_darkening(0.36, 0.3)), "quadratic"
    time = ORBIT["t0"] + np.linspace(-0.1, 0.1, 500)
    theirs = batman.TransitModel(p, time).light_curve(p)
    ours = light_curve_model(time, q1=0.36, q2=0.3, **ORBIT)
    assert np.ptp(ours) > 0.01
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_transit_and_eclipse_in_one_curve():
    time = ORBIT["t0"] + np.linspace(-0.2, 0.9, 5000)
    both = light_curve_model(time, q1=0.36, q2=0.3, depth=2e-3, **ORBIT)
    transit = light_curve_model(time, q1=0.36, q2=0.3, **ORBIT)
    eclipse = light_curve_model(time, depth=2e-3, **ORBIT)
    np.testing.assert_allclose(both, transit + eclipse - 1.0, atol=1e-15)
    # out of both events the planet adds its full flux
    assert both[np.argmin(np.abs(time - (ORBIT["t0"] + 0.3)))] == pytest.approx(1.002)


def mid_eclipse(time, flux):
    """Centre of the eclipse, from the midpoint of its half-depth crossings."""
    half = 0.5 * (flux.max() + flux.min())
    low = time[flux < half]
    return 0.5 * (low.min() + low.max())


def test_decay_moves_eclipses_by_the_quadratic_ephemeris():
    dP_dN = -1e-9
    n = 3400.5
    t_ecl = transit_time(n, ORBIT["t0"], ORBIT["period"], dP_dN)
    assert t_ecl - (ORBIT["t0"] + n * ORBIT["period"]) == pytest.approx(0.5 * n**2 * dP_dN)
    time = t_ecl + np.linspace(-0.2, 0.2, 40001)
    flux = light_curve_model(time, depth=1e-3, dP_dN=dP_dN, **ORBIT)
    assert mid_eclipse(time, flux) == pytest.approx(t_ecl, abs=2e-5)
    # the period at this epoch is used for the shape of the eclipse
    local = {**ORBIT, "period": ORBIT["period"] + n * dP_dN}
    shape = reference_eclipse(time, 1e-3, local, t_ecl)
    np.testing.assert_allclose(flux, shape, atol=1e-9)


def test_light_travel_delay():
    # WASP-12b-like: a/R* = 3.0, R* = 1.6 R_sun gives about 22 s
    delay = light_travel_delay(3.0, 1.6, 0.0) * 86400
    assert delay == pytest.approx(2 * 3.0 * 1.6 * 6.957e8 / 299792458.0)
    assert 20 < delay < 25
    time = NIGHT
    late = light_curve_model(time, depth=1e-3, r_star=1.0, dt_ecl=0.001, **ORBIT)
    shift = light_travel_delay(ORBIT["a_rs"], 1.0, ORBIT["b"]) + 0.001
    expected = reference_eclipse(time, 1e-3, ORBIT, ECLIPSE + shift)
    np.testing.assert_allclose(late, expected, atol=1e-9)


def test_limb_darkening_inverts_kipping():
    u1, u2 = limb_darkening(0.36, 0.3)
    assert (u1 + u2) ** 2 == pytest.approx(0.36)
    assert u1 / (2 * (u1 + u2)) == pytest.approx(0.3)


def test_total_duration_matches_contact_geometry():
    t14 = total_duration(ORBIT["period"], ORBIT["rp_rs"], ORBIT["a_rs"], ORBIT["b"])
    outside = ORBIT["t0"] + np.array([-0.5, 0.5]) * t14 * 1.0001
    inside = ORBIT["t0"] + np.array([-0.5, 0.5]) * t14 * 0.9999
    assert np.all(light_curve_model(outside, q1=0.36, q2=0.3, **ORBIT) == 1.0)
    assert np.all(light_curve_model(inside, q1=0.36, q2=0.3, **ORBIT) < 1.0)
    assert np.isnan(total_duration(1.3, 0.1, 4.0, 1.2))


def test_stellar_density_of_the_sun():
    assert stellar_density(365.256, 215.03) == pytest.approx(1.41, abs=0.01)


def test_big_endian_input_from_fits():
    time = NIGHT.astype(">f8")
    lc = LightCurve(time, np.ones(time.size, ">f8"), 1e-3, name="night1")
    assert lc.time.dtype.isnative
    np.testing.assert_array_equal(light_curve_model(lc.time, depth=1e-3, **ORBIT),
                                  light_curve_model(NIGHT, depth=1e-3, **ORBIT))


@pytest.mark.parametrize("changes, message", [
    ({"rp_rs": 0.0}, "rp_rs"), ({"b": 5.0}, "b < a_rs"), ({"a_rs": 0.9}, "a_rs > 1"),
])
def test_rejects_impossible_orbits(changes, message):
    with pytest.raises(ValueError, match=message):
        light_curve_model(NIGHT, depth=1e-3, **{**ORBIT, **changes})
