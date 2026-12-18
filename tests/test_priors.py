import numpy as np
import pytest
from scipy import stats

from syzypy.priors import (Fixed, LogUniform, Normal, TruncNormal, Uniform,
                           as_prior)

U = np.linspace(0.001, 0.999, 41)


@pytest.mark.parametrize("prior, frozen", [
    (Uniform(-2.0, 5.0), stats.uniform(-2.0, 7.0)),
    (Normal(1.5e-3, 3e-4), stats.norm(1.5e-3, 3e-4)),
    (TruncNormal(0.3, 0.2, 0.0, 1.0), stats.truncnorm(-1.5, 3.5, 0.3, 0.2)),
    # both limits far above the mean, where a naive formula loses precision
    (TruncNormal(0.0, 1.0, 6.0, 8.0), stats.truncnorm(6.0, 8.0)),
    (LogUniform(1e-6, 1e-1), stats.loguniform(1e-6, 1e-1)),
])
def test_transform_matches_scipy(prior, frozen):
    ours = np.array([prior.transform(u) for u in U])
    np.testing.assert_allclose(ours, frozen.ppf(U), rtol=1e-9, atol=1e-14)


def test_numbers_fix_parameters():
    prior = as_prior(4)
    assert isinstance(prior, Fixed) and not prior.free
    assert prior.transform(0.3) == 4.0 and repr(prior) == "4"
    assert as_prior(np.float64(2.5)).value == 2.5
    with pytest.raises(TypeError, match="'b'"):
        as_prior("0.3", name="b")


@pytest.mark.parametrize("make, message", [
    (lambda: Uniform(1.0, 1.0), "lower < upper"),
    (lambda: Normal(0.0, 0.0), "sd > 0"),
    (lambda: TruncNormal(0.0, 1.0, 2.0, 1.0), "lower < upper"),
    (lambda: TruncNormal(0.0, 1.0, 50.0, 60.0), "no probability"),
    (lambda: LogUniform(0.0, 1.0), "0 < lower"),
    (lambda: Normal(float("nan"), 1.0), "finite"),
])
def test_bad_priors_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_mass_outside():
    assert Uniform(0.0, 4.0).mass_outside(1.0, 10.0) == pytest.approx(0.25)
    assert Normal(0.0, 1.0).mass_outside(0.0, np.inf) == pytest.approx(0.5)
    assert TruncNormal(0.0, 1.0, -1.0, 1.0).mass_outside(0.0, 5.0) == pytest.approx(0.5)
    assert LogUniform(1e-4, 1.0).mass_outside(1e-2, 1.0) == pytest.approx(0.5)
    assert Fixed(2.0).mass_outside(0.0, 1.0) == 1.0


def test_priors_compare_by_value():
    assert Normal(1.0, 2.0) == Normal(1.0, 2.0) != Normal(1.0, 3.0)
    assert repr(TruncNormal(0.3, 0.2, 0, 1)) == "TruncNormal(0.3, 0.2, 0, 1)"
