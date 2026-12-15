"""Measure the depth of one secondary eclipse.

The model is

    flux(t) = baseline(t) * (1 + depth * visible(t))

where ``visible`` is the fraction of the planet in view and ``baseline`` is a
weighted sum of a constant, powers of time and any regressors. The shape and
timing of the eclipse are held fixed; the depth and the baseline weights are
fitted.

For any one depth the model is linear in the baseline weights, so the best
weights, and the integral of the likelihood over all possible weights, have
exact formulae. That leaves a single unknown, the depth, whose probability
distribution is worked out on a grid. Nothing is sampled at random, so the same
data always give the same answer.

Priors are flat in the depth and in the baseline weights. The depth may come
out negative. A negative depth is unphysical, but forbidding it would push
every weak or absent eclipse towards a false detection.
"""

from dataclasses import dataclass, field

import numpy as np

from .baseline import design_matrix
from .model import planet_separation, visible_fraction

__all__ = ["EclipseResult", "fit_eclipse"]

_PPM = 1e6
_GRID_POINTS = 241
_GRID_HALF_WIDTH = 6.0   # in units of the depth's estimated uncertainty


@dataclass
class EclipseResult:
    """What `fit_eclipse` returns. Depths are planet-to-star flux ratios."""

    depth: float              #: median of the depth's distribution
    depth_lower: float        #: 16th percentile
    depth_upper: float        #: 84th percentile
    depth_grid: np.ndarray = field(repr=False)
    depth_pdf: np.ndarray = field(repr=False)   #: normalised to unit area
    coefficients: dict        #: baseline weights at the median depth
    chi2: float               #: chi-squared at the median depth
    dof: int                  #: data points minus fitted parameters
    time: np.ndarray = field(repr=False)
    flux: np.ndarray = field(repr=False)
    flux_err: np.ndarray = field(repr=False)
    visible: np.ndarray = field(repr=False)     #: fraction of the planet in view
    baseline: np.ndarray = field(repr=False)    #: at the median depth
    t_eclipse: float = field(repr=False)        #: the eclipse in these data

    @property
    def depth_err(self):
        """Half the width of the central 68% interval."""
        return 0.5 * (self.depth_upper - self.depth_lower)

    @property
    def model(self):
        """The fitted light curve, baseline included."""
        return self.baseline * (1.0 + self.depth * self.visible)

    @property
    def residuals(self):
        """Data minus model."""
        return self.flux - self.model

    def summary(self):
        """The result in words, with a check on the error bars."""
        up = (self.depth_upper - self.depth) * _PPM
        down = (self.depth - self.depth_lower) * _PPM
        lines = [
            f"Eclipse depth: {self.depth * _PPM:.0f} (+{up:.0f} / -{down:.0f}) ppm",
            f"Baseline: {', '.join(self.coefficients)}",
            f"Data: {self.time.size} points, "
            f"{np.count_nonzero(self.visible < 1.0)} of them in eclipse",
            f"Chi-squared: {self.chi2:.1f} for {self.dof} degrees of freedom",
        ]
        # chi-squared has mean dof and standard deviation sqrt(2 dof)
        if abs(self.chi2 - self.dof) > 3.0 * np.sqrt(2.0 * self.dof):
            ratio = np.sqrt(self.chi2 / self.dof)
            lines.append(
                f"NOTE: the scatter about the model is {ratio:.2f} times what "
                "the error bars predict. Either the error bars are wrong or "
                "the model is missing something. The depth's uncertainty "
                "above takes the error bars at face value.")
        return "\n".join(lines)

    def plot(self, n_bins=25):
        """Draw the data, the eclipse and the residuals. Returns the figure."""
        from .plots import plot_result
        return plot_result(self, n_bins=n_bins)


def _checked(time, flux, flux_err):
    """The data as plain float arrays, or an error saying what is wrong."""
    # dtype=float also converts the big-endian numbers found in FITS tables
    time, flux, flux_err = (np.asarray(a, dtype=float)
                            for a in (time, flux, flux_err))
    if flux_err.ndim == 0:
        flux_err = np.full(flux.shape, float(flux_err))
    if time.ndim != 1 or not time.shape == flux.shape == flux_err.shape:
        raise ValueError("time, flux and flux_err must be one-dimensional and "
                         f"equally long; got shapes {time.shape}, {flux.shape} "
                         f"and {flux_err.shape}")
    for name, values in (("time", time), ("flux", flux), ("flux_err", flux_err)):
        bad = np.count_nonzero(~np.isfinite(values))
        if bad:
            raise ValueError(f"{name} has {bad} NaN or infinite values; "
                             "remove those points first")
    if np.any(flux_err <= 0.0):
        raise ValueError("every flux_err must be greater than zero")
    return time, flux, flux_err


def _solve_baseline(depth, columns, visible, flux):
    """Best baseline weights for one depth, with the fit's log-probability.

    ``columns`` and ``flux`` have already been divided by the error bars.
    Returns the weights, chi-squared, and the log of the likelihood integrated
    over every possible set of weights (up to a constant).
    """
    q, r = np.linalg.qr(columns * (1.0 + depth * visible)[:, None])
    projection = q.T @ flux
    weights = np.linalg.solve(r, projection)
    chi2 = np.sum((flux - q @ projection) ** 2)
    log_volume = -np.sum(np.log(np.abs(np.diag(r))))
    return weights, chi2, -0.5 * chi2 + log_volume


def _starting_point(columns, visible, flux):
    """Estimate the depth and its uncertainty by a straight linear fit.

    Treats the eclipse as a column added to the baseline instead of something
    multiplying it, which is very nearly right for a shallow eclipse.
    """
    level = columns @ np.linalg.lstsq(columns, flux, rcond=None)[0]
    full = np.column_stack([columns, visible * level])
    size = np.sqrt(np.sum(full**2, axis=0))
    singular = np.linalg.svd(full / size, compute_uv=False)
    if singular[-1] < 1e-6 * singular[0]:
        raise ValueError(
            "the eclipse and the baseline terms cannot be told apart: at least "
            "one is a combination of the others. Remove a regressor, or lower "
            "time_order")
    covariance = np.linalg.inv((full / size).T @ (full / size))
    depth = (covariance @ ((full / size).T @ flux))[-1] / size[-1]
    return depth, np.sqrt(covariance[-1, -1]) / size[-1]


def _percentiles(grid, pdf, levels):
    """Values of ``grid`` below which the given fractions of the area lie."""
    steps = 0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    return np.interp(levels, cumulative / cumulative[-1], grid)


def fit_eclipse(time, flux, flux_err, *, t_eclipse, period, rp_rs, a_rs, inc,
                regressors=None, time_order=0):
    """Fit the depth of one secondary eclipse and a linear baseline.

    Parameters
    ----------
    time, flux, flux_err : array
        The light curve. ``flux`` needs no particular normalisation.
        ``flux_err`` may be a single number.
    t_eclipse : float
        Time of mid-eclipse, in the same time system as ``time``. Any eclipse
        of the planet will do; the one nearest the data is used.
    period : float
        Orbital period, in the same unit as ``time``.
    rp_rs, a_rs, inc : float
        Radius ratio Rp/R*, scaled orbital radius a/R* and inclination in
        degrees, normally taken from the planet's transits.
    regressors : dict or DataFrame, optional
        Named arrays to include in the baseline, such as airmass, sky level or
        position on the detector, one value per data point.
    time_order : int, optional
        Highest power of time in the baseline. The default, 0, is a constant.

    Returns
    -------
    EclipseResult
    """
    time, flux, flux_err = _checked(time, flux, flux_err)
    orbit = dict(t_eclipse=t_eclipse, period=period, a_rs=a_rs, inc=inc)

    z, behind = planet_separation(time, **orbit)
    if np.any(~behind & (z < 1.0 + rp_rs)):
        raise ValueError("some of the data are taken during a transit, which "
                         "this version does not model; remove them first")
    visible = visible_fraction(time, rp_rs=rp_rs, **orbit)
    if np.ptp(visible) == 0.0:
        raise ValueError("the data need to cover times both in and out of "
                         "eclipse; check t_eclipse and period")

    matrix, names = design_matrix(time, regressors, time_order)
    dof = time.size - len(names) - 1
    if dof < 1:
        raise ValueError(f"{time.size} data points are too few to fit "
                         f"{len(names) + 1} parameters")
    columns = matrix / flux_err[:, None]
    scaled_flux = flux / flux_err

    centre, sigma = _starting_point(columns, visible, scaled_flux)
    grid = centre + sigma * np.linspace(-_GRID_HALF_WIDTH, _GRID_HALF_WIDTH,
                                        _GRID_POINTS)
    log_pdf = np.array([_solve_baseline(depth, columns, visible, scaled_flux)[2]
                        for depth in grid])
    pdf = np.exp(log_pdf - log_pdf.max())
    if max(pdf[0], pdf[-1]) > 1e-4:
        raise RuntimeError("the depth's distribution runs off the edge of the "
                           "grid, so its percentiles would be wrong; the data "
                           "may be too noisy to constrain the depth")
    pdf /= np.sum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid))
    lower, median, upper = _percentiles(grid, pdf, [0.1587, 0.5, 0.8413])

    weights, chi2, _ = _solve_baseline(median, columns, visible, scaled_flux)
    epoch = np.round((0.5 * (time.min() + time.max()) - t_eclipse) / period)
    return EclipseResult(
        depth=float(median), depth_lower=float(lower), depth_upper=float(upper),
        depth_grid=grid, depth_pdf=pdf,
        coefficients=dict(zip(names, weights.tolist())),
        chi2=float(chi2), dof=dof,
        time=time, flux=flux, flux_err=flux_err, visible=visible,
        baseline=matrix @ weights, t_eclipse=float(t_eclipse + epoch * period))
