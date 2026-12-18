import numpy as np
import pytest
from scipy import integrate, stats

from syzypy.likelihood import baseline_loglike, baseline_posterior

RNG = np.random.default_rng(4)
N = 60
MODEL = 1.0 + 1e-3 * (np.arange(N) > 30)
MATRIX = np.column_stack([np.ones(N), np.linspace(-1, 1, N), RNG.normal(size=N)])
MEAN = np.array([1.0, 0.0, 0.0])
SD = np.array([0.01, 0.002, 0.003])
VARIANCE = (1e-3 * (1.0 + RNG.uniform(size=N))) ** 2
FLUX = (MATRIX @ np.array([1.001, 5e-4, -2e-4])) * MODEL + RNG.normal(0, np.sqrt(VARIANCE))


def test_matches_the_full_gaussian():
    columns = MATRIX * MODEL[:, None]
    covariance = np.diag(VARIANCE) + columns @ np.diag(SD**2) @ columns.T
    expected = stats.multivariate_normal(columns @ MEAN, covariance).logpdf(FLUX)
    ours = baseline_loglike(MODEL, MATRIX, FLUX, VARIANCE, MEAN, SD)
    assert ours == pytest.approx(expected, abs=1e-8)


def test_matches_a_numerical_integral_over_one_weight():
    matrix, mean, sd = MATRIX[:, :1], MEAN[:1], SD[:1]

    ours = baseline_loglike(MODEL, matrix, FLUX, VARIANCE, mean, sd)

    def integrand(w):
        # shifted by our answer only to keep exp() in range
        return np.exp(stats.norm(MODEL * w, np.sqrt(VARIANCE)).logpdf(FLUX).sum()
                      + stats.norm(mean[0], sd[0]).logpdf(w) - ours)

    centre, cov = baseline_posterior(MODEL, matrix, FLUX, VARIANCE, mean, sd)
    width = np.sqrt(cov[0, 0])
    value, _ = integrate.quad(integrand, centre[0] - 12 * width,
                              centre[0] + 12 * width, epsabs=0, epsrel=1e-10)
    assert np.log(value) == pytest.approx(0.0, abs=1e-7)


def test_posterior_of_the_weights():
    """Mean and covariance agree with the standard least-squares formulae."""
    columns = MATRIX * MODEL[:, None]
    precision = columns.T @ (columns / VARIANCE[:, None]) + np.diag(SD**-2.0)
    cov = np.linalg.inv(precision)
    centre = cov @ (columns.T @ (FLUX / VARIANCE) + MEAN / SD**2)
    ours_centre, ours_cov = baseline_posterior(MODEL, MATRIX, FLUX, VARIANCE, MEAN, SD)
    np.testing.assert_allclose(ours_centre, centre, rtol=1e-9)
    np.testing.assert_allclose(ours_cov, cov, rtol=1e-8)
