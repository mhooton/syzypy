import batman
import numpy as np
import pytest

from syzypy import eclipse_flux, visible_fraction

ORBIT = dict(t_eclipse=0.0, period=1.3, rp_rs=0.12, a_rs=4.0, inc=86.0)
TIME = np.linspace(-0.25, 0.25, 2001)


@pytest.mark.parametrize("changes", [
    {}, {"inc": 90.0}, {"rp_rs": 0.01}, {"a_rs": 12.0, "period": 7.0},
    {"inc": 75.0},    # grazing: the planet is never fully hidden
])
def test_matches_batman(changes):
    orbit = {**ORBIT, **changes}
    p = batman.TransitParams()
    p.per, p.rp, p.a, p.inc = (orbit[n] for n in ("period", "rp_rs", "a_rs", "inc"))
    p.t0, p.t_secondary = -0.5 * p.per, 0.0
    p.ecc, p.w, p.u, p.limb_dark, p.fp = 0.0, 90.0, [], "uniform", 1.5e-3
    theirs = batman.TransitModel(p, TIME, transittype="secondary").light_curve(p)
    ours = eclipse_flux(TIME, 1.5e-3, **orbit)
    assert np.ptp(ours) > 0.0
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_limits():
    middle, outside = visible_fraction([0.0, 0.25], **ORBIT)
    assert middle == pytest.approx(0.0, abs=1e-12)
    assert outside == 1.0


def contact_time(edge):
    """Time after mid-eclipse at which the two centres are ``edge`` apart."""
    cos2 = np.cos(np.radians(ORBIT["inc"]))**2
    sin2 = ((edge / ORBIT["a_rs"])**2 - cos2) / (1.0 - cos2)
    return ORBIT["period"] / (2.0 * np.pi) * np.arcsin(np.sqrt(sin2))


def test_contact_times():
    """Egress starts and ends where the geometry of two circles says."""
    start = contact_time(1.0 - ORBIT["rp_rs"])
    end = contact_time(1.0 + ORBIT["rp_rs"])
    early, late = 0.999, 1.001
    before, after = visible_fraction([start * early, start * late], **ORBIT)
    assert before == pytest.approx(0.0, abs=1e-12) and after > 1e-6
    before, after = visible_fraction([end * early, end * late], **ORBIT)
    assert before < 1.0 - 1e-6 and after == 1.0


def test_repeats_every_period_and_ignores_the_transit():
    one = visible_fraction(TIME, **ORBIT)
    np.testing.assert_allclose(
        visible_fraction(TIME + 5 * ORBIT["period"], **ORBIT), one, atol=1e-9)
    # half an orbit later the planet is in front of the star, fully in view
    assert np.all(visible_fraction(TIME + 0.5 * ORBIT["period"], **ORBIT) == 1.0)


def test_rejects_impossible_radius():
    with pytest.raises(ValueError, match="rp_rs"):
        visible_fraction(TIME, **{**ORBIT, "rp_rs": 0.0})
