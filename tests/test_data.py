import numpy as np
import pytest

from syzypy import LightCurve

TIME = 2460000.5 + np.linspace(0.0, 0.3, 50)
FLUX = np.ones(50)


def test_sorts_by_time_and_keeps_regressors_aligned():
    order = np.random.default_rng(1).permutation(50)
    airmass = 1.0 + TIME - TIME.min()
    lc = LightCurve(TIME[order], FLUX[order] + order, 1e-3, name="night1",
                    regressors={"airmass": airmass[order]}, time_order=2)
    assert np.all(np.diff(lc.time) > 0)
    np.testing.assert_array_equal(lc.regressors["airmass"], airmass)
    assert lc.terms == ["constant", "time", "time^2", "airmass"]
    assert lc.matrix.shape == (50, 4)
    assert "night1" in repr(lc) and "airmass" in lc._repr_html_()


@pytest.mark.parametrize("kwargs, message", [
    ({"name": "night 1"}, "name"),
    ({"name": "1night"}, "name"),
    ({"name": "n1", "band": "z band"}, "band"),
    ({"name": "n1", "time_order": 1.5}, "time_order"),
    ({"name": "n1", "regressors": {"sky": np.ones(49)}}, "shape"),
    ({"name": "n1", "regressors": {"sky": np.ones(50)}}, "constant"),
])
def test_bad_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LightCurve(TIME, FLUX, 1e-3, **kwargs)


def test_bad_data_are_refused():
    with pytest.raises(ValueError, match="NaN"):
        LightCurve(TIME, np.where(TIME > TIME[40], np.nan, 1.0), 1e-3, name="n")
    with pytest.raises(ValueError, match="greater than zero"):
        LightCurve(TIME, FLUX, 0.0, name="n")
    with pytest.raises(ValueError, match="too few"):
        LightCurve(TIME[:3], FLUX[:3], 1e-3, name="n", time_order=2)
    with pytest.raises(ValueError, match="median flux of zero"):
        LightCurve(TIME, FLUX - 1.0, 1e-3, name="n")
