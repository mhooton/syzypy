import numpy as np
import pytest
from scipy import integrate

from syzypy import (PLANET, Fit, LightCurve, LogUniform, Normal, TruncNormal,
                    Uniform, simulated_eclipse, simulated_light_curve)
from syzypy.likelihood import baseline_loglike


def eclipse_priors(truth, **changes):
    priors = {k: truth[k] for k in PLANET}
    priors.update(depth=Uniform(-0.005, 0.005))
    priors.update(changes)
    return priors


def test_one_free_parameter_matches_direct_integration():
    """With only the depth free, the posterior and the evidence can be worked
    out by integrating over the depth numerically. Nested sampling should
    agree to within its own uncertainty."""
    lc, truth = simulated_eclipse(seed=3)
    fit = Fit(lc, eclipse_priors(truth, sigma=0.0))
    assert fit.free == ["depth"]
    result = fit.run(live_points=400, seed=2)

    part = fit._parts[0]
    def log_like(depth):
        values = fit.values([depth])
        model = part.curve(**fit.curve_arguments(values, part))
        return baseline_loglike(model, lc.matrix, lc.flux, part.variance,
                                part.weight_mean, part.weight_sd)
    peak = log_like(truth["depth"])
    grid = np.linspace(-0.005, 0.005, 4001)
    density = np.exp([log_like(d) - peak for d in grid]) / 0.01
    evidence = np.log(integrate.trapezoid(density, grid)) + peak
    mean = integrate.trapezoid(grid * density, grid) / integrate.trapezoid(density, grid)
    sd = np.sqrt(integrate.trapezoid((grid - mean) ** 2 * density, grid)
                 / integrate.trapezoid(density, grid))

    samples = result.samples["depth"]
    assert abs(samples.mean() - mean) < 0.1 * sd
    assert samples.std() == pytest.approx(sd, rel=0.06)
    assert abs(result.log_evidence - evidence) < 3 * result.log_evidence_err + 0.05


def test_noise_term_fixes_wrong_error_bars():
    """Error bars quoted 1.6 times too small: with sigma free the depth's
    uncertainty is still the right size, over many nights."""
    pulls, sigmas = [], []
    for seed in range(30):
        lc, truth = simulated_eclipse(seed=100 + seed, noise=1.6e-3)
        lc = LightCurve(lc.time, lc.flux, 1e-3, name=lc.name, band=lc.band,
                        regressors=lc.regressors, time_order=1)
        fit = Fit(lc, eclipse_priors(truth, dt_ecl=Normal(0.0, 0.003)))
        result = fit.run(live_points=150, seed=seed)
        depth = result.samples["depth"]
        pulls.append((np.median(depth) - truth["depth"]) / depth.std())
        sigmas.append(np.median(result.samples["sigma_night1"]))
    assert abs(np.mean(pulls)) < 3.0 / np.sqrt(30)
    assert 0.7 < np.std(pulls) < 1.35
    # sqrt(1.6^2 - 1) = 1.25 times the quoted 1e-3
    assert np.median(sigmas) == pytest.approx(1.25e-3, rel=0.1)


def test_each_eclipse_its_own_depth():
    nights, depths = [], [1.0e-3, 1.5e-3, 2.0e-3]
    for i, depth in enumerate(depths):
        lc, truth = simulated_eclipse(depth=depth, epoch=10 * i, seed=i,
                                      name=f"night{i + 1}")
        nights.append(lc)
    priors = {k: truth[k] for k in PLANET}
    priors.update({f"depth_night{i + 1}": Uniform(-0.005, 0.005) for i in range(3)},
                  sigma=0.0)
    fit = Fit(nights, priors)
    assert fit.free == ["depth_night1", "depth_night2", "depth_night3"]
    result = fit.run(live_points=300)
    for i, depth in enumerate(depths):
        samples = result.samples[f"depth_night{i + 1}"]
        assert abs(np.median(samples) - depth) < 3 * samples.std()


def test_names_resolve_from_light_curve_to_band_to_all():
    a = simulated_eclipse(name="a", band="z")[0]
    b = simulated_eclipse(name="b", band="z", epoch=5)[0]
    c = simulated_eclipse(name="c", band="i", epoch=9)[0]
    priors = {k: PLANET[k] for k in PLANET}
    priors.update(depth_z=Uniform(0, 0.005), depth=Uniform(0, 0.005),
                  sigma_c=LogUniform(1e-5, 1e-2))
    fit = Fit([a, b, c], priors)
    assert fit.entries["depth_z"].used_by == ["a", "b"]
    assert fit.entries["depth"].used_by == ["c"]
    assert fit.entries["sigma_a"].default and not fit.entries["sigma_c"].default
    assert "depth_z" in fit._repr_html_() and "(default)" in fit._repr_html_()


def test_orbital_decay_is_recovered():
    dP_dN = -1.0e-9
    curves = []
    for i, epoch in enumerate([0, 2000, 4000, 1000.5, 3000.5]):
        centre = PLANET["t0"] + epoch * PLANET["period"] + 0.5 * epoch**2 * dP_dN
        time = centre + np.linspace(-0.12, 0.12, 300)
        curves.append(simulated_light_curve(
            time, name=f"lc{i}", band="z", noise=5e-4, seed=i, dP_dN=dP_dN,
            depth=2e-3, q1=0.36, q2=0.3, **PLANET))
    priors = dict(PLANET, t0=Normal(PLANET["t0"], 0.002),
                  period=Normal(PLANET["period"], 1e-5),
                  dP_dN=Uniform(-1e-8, 1e-8), depth=2e-3, q1=0.36, q2=0.3,
                  sigma=0.0)
    result = Fit(curves, priors).run(live_points=300)
    samples = result.samples["dP_dN"]
    assert abs(np.median(samples) - dP_dN) < 3 * samples.std()
    assert samples.std() < 0.1 * abs(dP_dN)
    rate = np.median(result.samples["dP_dt"])
    assert rate == pytest.approx(dP_dN / PLANET["period"] * 365.25 * 86400e3, rel=0.2)


def test_transit_shape_is_recovered():
    time = PLANET["t0"] + 7 * PLANET["period"] + np.linspace(-0.12, 0.12, 400)
    lc = simulated_light_curve(time, name="tess", noise=3e-4, seed=4,
                               q1=0.36, q2=0.3, **PLANET)
    priors = dict(t0=Normal(PLANET["t0"], 0.003), period=PLANET["period"],
                  rp_rs=Uniform(0.05, 0.2), b=Uniform(0.0, 1.0),
                  a_rs=Uniform(2.0, 8.0), q1=0.36, q2=0.3, sigma=0.0)
    result = Fit(lc, priors).run(live_points=300)
    for key in ("t0", "rp_rs", "b", "a_rs"):
        samples = result.samples[key]
        assert abs(np.median(samples) - PLANET[key]) < 3 * samples.std(), key
    assert {"inc", "t14", "rho_star"} <= set(result.samples)


def test_results_can_be_read_and_saved(tmp_path):
    lc, truth = simulated_eclipse()
    result = Fit(lc, eclipse_priors(truth)).run(live_points=100)
    text = result.summary()
    assert "depth" in text and "ln Z" in text and "night1:airmass" in text
    assert "depth" in result._repr_html_()
    rows = {r["key"]: r for r in result.table()}
    assert rows["depth"]["unit"] == "ppm" and rows["depth"]["group"] == "fitted"
    assert rows["night1:airmass"]["group"] == "baseline"
    result.to_csv(tmp_path / "samples.csv")
    saved = np.genfromtxt(tmp_path / "samples.csv", delimiter=",", names=True)
    np.testing.assert_allclose(saved["depth"], result.samples["depth"])
    assert result.curves["night1"].chi2 > 0


@pytest.mark.parametrize("changes, message", [
    ({"deph": Uniform(0, 1e-2)}, "did you mean 'depth'"),
    ({"b": None}, "need a prior or a value: b"),
    ({"q1": 0.3, "q2": 0.3}, "would not affect any light curve"),
    ({"depth": None}, "needs an eclipse depth"),
    ({"b": Normal(0.1, 0.2)}, "b must be at least 0"),
    ({"night1:airmass": Uniform(-1, 1)}, "needs a Normal prior"),
    ({"night2:airmass": Normal(0, 1e-3)}, "no light curve has the baseline term"),
    ({"t0": PLANET["t0"] + 0.3}, "covers neither a transit nor an eclipse"),
    ({"depth": 1e-3, "sigma": 1e-4}, "nothing to fit"),
])
def test_mistakes_are_explained(changes, message):
    lc, truth = simulated_eclipse()
    priors = {k: v for k, v in eclipse_priors(truth, **changes).items()
              if v is not None}
    with pytest.raises(ValueError, match=message):
        Fit(lc, priors)


def test_transits_need_limb_darkening():
    time = PLANET["t0"] + np.linspace(-0.1, 0.1, 100)
    lc = simulated_light_curve(time, name="t", q1=0.3, q2=0.3, **PLANET)
    with pytest.raises(ValueError, match="needs limb darkening"):
        Fit(lc, dict(PLANET, rp_rs=TruncNormal(0.12, 0.01, 0.0, 1.0)))


def test_names_must_not_clash():
    a = simulated_eclipse(name="z", band="i")[0]
    b = simulated_eclipse(name="b", band="z")[0]
    with pytest.raises(ValueError, match="ambiguous"):
        Fit([a, b], dict(PLANET, depth=Uniform(0, 1e-2)))
    with pytest.raises(ValueError, match="more than once"):
        Fit([a, a], dict(PLANET, depth=Uniform(0, 1e-2)))
