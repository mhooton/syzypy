import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from syzypy import eclipse_flux, fit_eclipse, simulated_eclipse


def fit(night, orbit, **changes):
    options = dict(regressors={"airmass": night["airmass"]}, time_order=1)
    options.update(changes)
    return fit_eclipse(night["time"], night["flux"], night["flux_err"],
                       **options, **orbit)


def test_recovers_a_noiseless_eclipse():
    night, orbit = simulated_eclipse(depth=1500e-6, noise=1e-9)
    night["flux_err"][:] = 1e-5
    result = fit(night, orbit)
    assert result.depth == pytest.approx(1500e-6, abs=1e-8)
    assert result.chi2 < 1e-3


@pytest.mark.parametrize("depth", [1500e-6, 0.0])
def test_uncertainties_are_the_right_size(depth):
    """Over many simulated nights the answer is unbiased, and the 68% interval
    holds the true depth 68% of the time, even when there is no eclipse."""
    results = []
    for seed in range(400):
        night, orbit = simulated_eclipse(depth=depth, seed=seed)
        results.append(fit(night, orbit))
    pulls = np.array([(r.depth - depth) / r.depth_err for r in results])
    covered = np.mean([r.depth_lower <= depth <= r.depth_upper for r in results])
    assert abs(pulls.mean()) < 3.0 / np.sqrt(400)
    assert abs(pulls.std() - 1.0) < 3.0 / np.sqrt(800)
    assert abs(covered - 0.683) < 3.0 * np.sqrt(0.683 * 0.317 / 400)


def test_matches_brute_force_integration():
    """With only a constant baseline, the integral over its weight can be done
    numerically on a fine grid instead of by the formula."""
    night, orbit = simulated_eclipse()
    result = fit(night, orbit, regressors=None, time_order=0)
    depths = result.depth_grid
    levels = result.coefficients["constant"] + np.linspace(-8e-4, 8e-4, 401)
    shape = np.array([eclipse_flux(night["time"], d, **orbit) for d in depths])
    weight = 1.0 / night["flux_err"]**2
    # chi-squared for every pair, written out as a quadratic in the level
    chi2 = (np.sum(weight * night["flux"]**2)
            - 2.0 * np.outer(shape @ (weight * night["flux"]), levels)
            + np.outer(shape**2 @ weight, levels**2))
    pdf = np.exp(-0.5 * (chi2 - chi2.min())).sum(axis=1)
    pdf /= np.sum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(depths))
    np.testing.assert_allclose(result.depth_pdf, pdf, atol=1e-4 * pdf.max())


def test_depth_does_not_depend_on_units():
    night, orbit = simulated_eclipse()
    reference = fit(night, orbit)
    scaled = dict(night, flux=5e4 * night["flux"], flux_err=5e4 * night["flux_err"],
                  airmass=100.0 - 7.0 * night["airmass"])
    result = fit(scaled, orbit)
    assert result.depth == pytest.approx(reference.depth, rel=1e-6)
    assert result.depth_err == pytest.approx(reference.depth_err, rel=1e-6)


def test_any_epoch_gives_the_same_answer():
    night, orbit = simulated_eclipse()
    reference = fit(night, orbit)
    earlier = dict(orbit, t_eclipse=orbit["t_eclipse"] - 40 * orbit["period"])
    result = fit(night, earlier)
    assert result.depth == pytest.approx(reference.depth, rel=1e-6)
    assert result.t_eclipse == pytest.approx(orbit["t_eclipse"], abs=1e-6)


def test_big_endian_input():
    """FITS tables hold big-endian numbers, which some compiled codes misread."""
    night, orbit = simulated_eclipse()
    swapped = {name: values.astype(">f8") for name, values in night.items()}
    assert fit(swapped, orbit).depth == fit(night, orbit).depth


def test_warns_about_wrong_error_bars():
    night, orbit = simulated_eclipse()
    assert "NOTE" not in fit(night, orbit).summary()
    night["flux_err"] = night["flux_err"] / 2.0
    assert "NOTE" in fit(night, orbit).summary()


def test_one_number_for_the_error_bars():
    night, orbit = simulated_eclipse()
    reference = fit(night, orbit)
    night["flux_err"] = 1200e-6
    assert fit(night, orbit).depth == pytest.approx(reference.depth)


def test_mistakes_are_explained():
    night, orbit = simulated_eclipse()
    with_nan = dict(night, flux=np.where(np.arange(320) == 5, np.nan, night["flux"]))
    with pytest.raises(ValueError, match="1 NaN"):
        fit(with_nan, orbit)
    with pytest.raises(ValueError, match="equally long"):
        fit(dict(night, flux=night["flux"][:-1]), orbit)
    with pytest.raises(ValueError, match="greater than zero"):
        fit(dict(night, flux_err=0.0), orbit)
    with pytest.raises(ValueError, match="in and out of eclipse"):
        fit(night, dict(orbit, t_eclipse=orbit["t_eclipse"] + 0.25 * orbit["period"]))
    with pytest.raises(ValueError, match="transit"):
        fit(night, dict(orbit, t_eclipse=orbit["t_eclipse"] + 0.5 * orbit["period"]))
    with pytest.raises(ValueError, match="'flat' is constant"):
        fit(night, orbit, regressors={"flat": np.ones(320)})
    with pytest.raises(ValueError, match="told apart"):
        fit(night, orbit, regressors={"a": night["airmass"],
                                      "b": 2.0 * night["airmass"] + 1.0})
    # squaring a raw Julian date leaves too few digits to be of use
    with pytest.raises(ValueError, match="told apart"):
        fit(night, orbit, time_order=0, regressors={
            "t": night["time"], "t squared": night["time"]**2})


def test_plot_draws():
    night, orbit = simulated_eclipse()
    figure = fit(night, orbit).plot()
    assert len(figure.axes) == 3
