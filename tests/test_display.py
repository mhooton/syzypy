import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from syzypy import PLANET, Fit, Uniform, simulated_eclipse, simulated_light_curve
from syzypy.display import format_value


@pytest.mark.parametrize("value, plus, minus, text", [
    (1412.3, 200.4, 199.6, "1412 ± 200"),
    (1412.3, 250.0, 150.0, "1412 +250 / −150"),
    (0.2873, 0.0412, 0.0398, "0.287 ± 0.041"),
    (2460000.65123, 0.00187, 0.00191, "2460000.6512 ± 0.0019"),
    (-1.02e-9, 4.1e-11, 4.0e-11, "(-1.020 ± 0.040) × 1e-9"),
    (5.0, 0.0, 0.0, "5.0000"),
])
def test_format_value(value, plus, minus, text):
    assert format_value(value, plus, minus) == text


@pytest.fixture(scope="module")
def result():
    nights = [simulated_eclipse(epoch=3 * i, seed=i, name=f"night{i}")[0]
              for i in range(4)]
    time = PLANET["t0"] + np.linspace(-0.1, 0.75, 600)
    nights.append(simulated_light_curve(time, name="phase", band="z", seed=9,
                                        depth=1.5e-3, q1=0.3, q2=0.3, **PLANET))
    priors = dict(PLANET, depth=Uniform(-0.005, 0.005), q1=0.3, q2=0.3)
    return Fit(nights, priors).run(live_points=60)


def test_every_figure_draws(result):
    for figure in (result.plot(), result.plot_corner(), result.plot_noise(),
                   result.fit.light_curves[0].plot()):
        assert figure.axes
        figure.canvas.draw()
        plt.close(figure)


def test_noise_plot_labels_are_plain_numbers(result):
    # over one or two decades matplotlib labels minor ticks in powers of ten
    # that overlap; the labels should be plain numbers, minor ticks unlabelled
    figure = result.plot_noise()
    figure.canvas.draw()
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t.get_text() for t in axis.get_ticklabels() if t.get_text()]
            assert len(labels) >= 2
            for text in labels:
                float(text)
            assert not any(t.get_text() for t in axis.get_ticklabels(minor=True))
    plt.close(figure)


def test_html(result):
    page = result._repr_html_()
    for text in ("ln Z", "depth", "phase", "Baseline weights"):
        assert text in page
    assert "transit and eclipse" in result.fit._repr_html_()


def test_beta_is_left_for_the_user_to_ask_for(result):
    """It is in ``result.curves``, but not in the tables or the figures. High
    values still bring a warning, in words."""
    figure = result.plot_noise()
    titles = [ax.get_title(loc="left") for ax in figure.axes]
    plt.close(figure)
    assert "night1" in titles
    for text in (result._repr_html_(), result.summary(), *titles):
        assert "&#946;" not in text and "β" not in text and "beta" not in text
    curve = result.curves["night1"]
    before, curve.beta = curve.beta, 1.6
    page = result._repr_html_()
    curve.beta = before
    assert "correlated in time" in page and "1.60" not in page
