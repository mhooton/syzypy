"""Figures: the data, the fit, the posterior and the noise. matplotlib only."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.ndimage import gaussian_filter

from .model import Curve
from .results import binned_scatter

__all__ = ["plot_light_curve", "plot_fit", "plot_trace", "plot_corner",
           "plot_noise"]

_POINTS, _BINS, _MODEL, _PRIOR = "0.72", "0.15", "#2a78d6", "#d9730d"
_COLUMNS = 3


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3)


def _plain_log_axis(axis, low, high):
    """Label a log axis at 1, 2, 5, 10, ... as plain numbers. Over a decade or
    two, matplotlib labels the minor ticks too, in powers of ten that run into
    each other."""
    decades = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
    for steps in ((1, 2, 5), (1, 1.5, 2, 3, 4, 5, 6, 8)):
        ticks = [m * 10.0**d for d in decades for m in steps if low <= m * 10.0**d <= high]
        if len(ticks) >= 2:
            break
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def _binned(x, y, y_err, n_bins):
    """Weighted means of ``y`` in equal steps of ``x``, with their errors."""
    edges = np.linspace(x.min(), x.max(), n_bins + 1)
    index = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
    weight = 1.0 / y_err**2
    total = np.bincount(index, weight, n_bins)
    used = total > 0.0
    centre = np.bincount(index, weight * x, n_bins)[used] / total[used]
    mean = np.bincount(index, weight * y, n_bins)[used] / total[used]
    return centre, mean, 1.0 / np.sqrt(total[used])


def _offset(time):
    return math.floor(time.min())


def plot_light_curve(lc):
    """The flux and each regressor against time, before any fit."""
    rows = 1 + len(lc.regressors)
    fig, axes = plt.subplots(rows, 1, figsize=(7.0, 2.2 + 1.3 * rows),
                             sharex=True, squeeze=False, layout="constrained",
                             height_ratios=[2.5] + [1] * (rows - 1))
    axes = axes[:, 0]
    start = _offset(lc.time)
    x = lc.time - start
    axes[0].errorbar(x, lc.flux, lc.flux_err, fmt="o", ms=2.5, color=_POINTS,
                     ecolor=_POINTS, elinewidth=0.6, mec="none")
    axes[0].set_ylabel("Flux")
    axes[0].ticklabel_format(axis="y", useOffset=False)
    axes[0].set_title(lc.name + (f" ({lc.band})" if lc.band else ""), loc="left",
                      fontsize="medium")
    for ax, (name, values) in zip(axes[1:], lc.regressors.items()):
        ax.plot(x, values, "-", color=_BINS, lw=1)
        ax.set_ylabel(name)
    for ax in axes:
        _tidy(ax)
    axes[-1].set_xlabel(f"BJD_TDB − {start}")
    fig.align_ylabels(axes)
    return fig


def _reference_time(curve_fit):
    """Mid-eclipse or mid-transit, whichever the light curve covers."""
    a = curve_fit.arguments
    if curve_fit.eclipse and not curve_fit.transit:
        return curve_fit.eclipse_time, "Hours from mid-eclipse"
    if curve_fit.transit and not curve_fit.eclipse:
        n = curve_fit.curve.transit_epoch
        t = a["t0"] + n * a["period"] + 0.5 * n**2 * a["dP_dN"]
        return t, "Hours from mid-transit"
    start = _offset(curve_fit.light_curve.time)
    return start, f"Hours from BJD_TDB {start}"


def _smooth_model(curve_fit):
    """The transit or eclipse on a fine grid of times, for drawing."""
    lc, old = curve_fit.light_curve, curve_fit.curve
    count = int(min(20000, max(2000, 1440.0 * np.ptp(lc.time))))
    grid = np.linspace(lc.time.min(), lc.time.max(), count)
    start = dict(curve_fit.arguments)
    start.setdefault("q1", 0.3), start.setdefault("q2", 0.3)
    curve = Curve(grid, transit_epoch=old.transit_epoch,
                  eclipse_epoch=old.eclipse_epoch, transit=old.transit,
                  eclipse=old.eclipse, start=start)
    return grid, curve(**curve_fit.arguments)


def _fit_panels(fig, curve_fit, n_bins):
    lc = curve_fit.light_curve
    centre, label = _reference_time(curve_fit)
    hours = 24.0 * (lc.time - centre)
    grid, smooth = _smooth_model(curve_fit)
    grid_hours = 24.0 * (grid - centre)
    scale = np.abs(curve_fit.baseline)
    error = np.sqrt(curve_fit.variance) / scale
    panels = [
        ("Flux", lc.flux, (hours, curve_fit.model), np.sqrt(curve_fit.variance)),
        ("Flux / baseline − 1 (ppm)", 1e6 * (lc.flux / curve_fit.baseline - 1.0),
         (grid_hours, 1e6 * (smooth - 1.0)), 1e6 * error),
        ("Residuals (ppm)", 1e6 * curve_fit.residuals / scale,
         (grid_hours[[0, -1]], np.zeros(2)), 1e6 * error),
    ]
    axes = fig.subplots(3, 1, sharex=True, height_ratios=[3, 3, 2])
    for ax, (ylabel, data, (mx, my), err) in zip(axes, panels):
        ax.plot(hours, data, "o", ms=2.5, color=_POINTS, mec="none", label="Data")
        bx, by, be = _binned(hours, data, err, n_bins)
        ax.errorbar(bx, by, be, fmt="o", ms=4, lw=1.1, color=_BINS,
                    label="Binned", zorder=3)
        ax.plot(mx, my, color=_MODEL, lw=1.8, label="Best fit", zorder=4)
        ax.set_ylabel(ylabel)
        _tidy(ax)
    axes[0].ticklabel_format(axis="y", useOffset=False)
    axes[0].set_title(lc.name + (f" ({lc.band})" if lc.band else ""), loc="left",
                      fontsize="medium")
    axes[-1].set_xlabel(label)
    fig.align_ylabels(axes)
    return axes


def plot_fit(result, n_bins=30):
    """For each light curve: data and best fit; the transit or eclipse alone,
    after dividing by the baseline; and the residuals."""
    curves = list(result.curves.values())
    columns = min(len(curves), _COLUMNS)
    rows = math.ceil(len(curves) / columns)
    fig = plt.figure(figsize=(4.6 * columns, 6.8 * rows), layout="constrained")
    subfigures = fig.subfigures(rows, columns, squeeze=False).ravel()
    for subfigure, curve_fit in zip(subfigures, curves):
        axes = _fit_panels(subfigure, curve_fit, n_bins)
    for subfigure in subfigures[len(curves):]:
        subfigure.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=3, frameon=False)
    return fig


def _label(result, key):
    _, unit = result._scale(key)
    return key + (f"\n({unit})" if unit else "")


def _prior(result, key):
    """The prior on a free parameter or a baseline weight; None for a derived
    quantity, which has no prior of its own."""
    fit = result.fit
    if key in fit.free:
        return fit.entries[key].prior
    for lc in fit.light_curves:
        if key.startswith(f"{lc.name}:"):
            return fit.weight_priors(lc)[key[len(lc.name) + 1:]]
    return None


def _prior_curve(prior, scale, log=False):
    """Points along a prior and its density there, per display unit (or per
    factor of ten), from the slope of its cumulative probability."""
    u = np.linspace(5e-4, 1.0 - 5e-4, 2001)
    x = scale * np.array([prior.transform(q) for q in u])
    density = np.gradient(u, np.log10(x) if log else x)
    x = np.concatenate([x[:1], x, x[-1:]])      # drop to zero at each end
    return x, np.concatenate([[0.0], density, [0.0]])


def plot_trace(result, keys=None):
    """How the sampler closed in on the answer, and what it learned.

    Left: every point the sampler visited, from the whole prior (on the left)
    to the best fit (on the right). The axis is -ln X, where X is the fraction
    of the prior still being searched. Darker points carry more weight in the
    posterior. The top panel shows how much of the evidence has been collected;
    the run stops once almost none is left. Right: the posterior against the
    prior. Values in display units (ppm, minutes, ...).
    """
    keys = list(keys) if keys is not None else list(result.fit.free)
    unknown = [k for k in keys if k not in result.fit.free]
    if unknown:
        raise ValueError(f"only sampled parameters have a trace, not {unknown}; "
                         f"they are {list(result.fit.free)}")
    run = result.dynesty_results
    depth = -np.asarray(run.logvol)
    weight = np.exp(run.logwt - run.logz[-1])
    shade = weight / weight.max()
    order = np.argsort(shade)
    n = len(keys)
    fig, axes = plt.subplots(n + 1, 2, figsize=(8.5, 1.2 + 1.5 * n),
                             squeeze=False, layout="constrained",
                             width_ratios=[2.2, 1], height_ratios=[0.8] + [1] * n)
    top = axes[0, 0]
    top.fill_between(depth, np.exp(run.logz - run.logz[-1]), color=_MODEL, alpha=0.25, lw=0)
    top.plot(depth, np.exp(run.logz - run.logz[-1]), color=_MODEL, lw=1.2)
    top.set_ylim(0, 1.05)
    top.set_ylabel("Evidence\ncollected", fontsize="small")
    for row, key in enumerate(keys, start=1):
        trace, marginal = axes[row]
        scale = result._scale(key)[0]
        prior = _prior(result, key)
        visited = scale * run.samples[:, result.fit.free.index(key)]
        posterior = scale * result.samples[key]
        log = type(prior).__name__ == "LogUniform"
        x, density = _prior_curve(prior, scale, log)
        shift = 0.0
        if not log and abs(np.median(posterior)) > 1e5:      # a date: count from a whole day
            shift = math.floor(x.min())
        trace.scatter(depth[order], visited[order] - shift, c=shade[order], s=3,
                      cmap="Blues", vmin=-0.35, vmax=1.0, lw=0, rasterized=True)
        low, high = min(x.min(), visited.min()), max(x.max(), visited.max())
        if log:
            bins = np.geomspace(low, high, 61)
            trace.set_yscale("log"), marginal.set_xscale("log")
            heights = np.histogram(posterior, bins)[0] / posterior.size / np.diff(np.log10(bins))
        else:
            bins = np.linspace(low, high, 61)
            if np.std(posterior) < 2.0 * (bins[1] - bins[0]):      # narrow: finer steps
                bins = np.linspace(low, high, min(3001, int(3 * (high - low) / np.std(posterior)) + 2))
            heights = np.histogram(posterior, bins)[0] / posterior.size / np.diff(bins)
        marginal.stairs(heights, bins - shift, color=_MODEL, fill=True, alpha=0.35)
        marginal.stairs(heights, bins - shift, color=_MODEL, lw=1.2, label="Posterior")
        marginal.plot(x - shift, density, color=_PRIOR, lw=1.4, label="Prior")
        marginal.set_ylim(0, 1.08 * max(heights.max(), density.max()))
        marginal.set_yticks([])
        marginal.spines["left"].set_visible(False)
        name = _label(result, key)
        if shift:
            name = f"{key} − {shift:.0f}"
        trace.set_ylabel(name, fontsize="small")
        marginal.set_xlabel(name.replace("\n", " "), fontsize="small")
    for ax in axes[:, 0]:
        ax.set_xlim(0, depth.max())
        ax.label_outer(remove_inner_ticks=False)
    axes[-1, 0].set_xlabel("−ln X   (whole prior → best fit)", fontsize="small")
    for ax in axes.ravel():
        _tidy(ax)
        ax.tick_params(labelsize="x-small")
    for ax in axes[1:, 1]:
        ax.spines["left"].set_visible(False)
    axes[0, 1].axis("off")
    axes[0, 1].legend(*axes[1, 1].get_legend_handles_labels(), frameon=False,
                      loc="center", fontsize="small")
    return fig


def plot_corner(result, keys=None):
    """Posterior of each parameter on the diagonal, with its prior in orange,
    and pairs below. Values in display units (ppm, minutes, ...)."""
    from .display import format_value
    keys = list(keys) if keys is not None else list(result.fit.free)
    data = [result.samples[k] * result._scale(k)[0] for k in keys]
    n = len(keys)
    size = max(1.6, min(2.4, 9.0 / n))
    fig, axes = plt.subplots(n, n, figsize=(size * n + 0.6, size * n + 0.4),
                             squeeze=False, layout="constrained")
    for i in range(n):
        low, mid, high = np.percentile(data[i], [15.87, 50, 84.13])
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            _tidy(ax)
            if i == j:
                counts, edges, _ = ax.hist(data[i], bins=40, histtype="step",
                                           density=True, color=_BINS, lw=1.2)
                prior = _prior(result, keys[i])
                if prior is not None:
                    limits = ax.get_xlim()
                    ax.plot(*_prior_curve(prior, result._scale(keys[i])[0]),
                            color=_PRIOR, lw=1.2)
                    ax.set_xlim(limits)
                    ax.set_ylim(0, 1.15 * counts.max())
                for x, style in ((low, "--"), (mid, "-"), (high, "--")):
                    ax.axvline(x, color=_MODEL, lw=1, ls=style)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                ax.set_title(format_value(mid, high - mid, mid - low),
                             fontsize="small")
            else:
                _contours(ax, data[j], data[i])
                if j > 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel(_label(result, keys[i]), fontsize="small")
            if i == n - 1:
                ax.set_xlabel(_label(result, keys[j]), fontsize="small")
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize="x-small")
            for label in ax.get_xticklabels():
                label.set_rotation(40)
                label.set_horizontalalignment("right")
    return fig


def _contours(ax, x, y, bins=30):
    """Points and the contours holding 39% and 86% of the samples (the 1 and 2
    sigma regions of a two-dimensional Gaussian), from a lightly smoothed
    histogram."""
    ax.plot(x, y, ".", ms=1.5, color=_POINTS, alpha=0.4, rasterized=True)
    counts, xe, ye = np.histogram2d(x, y, bins=bins)
    counts = gaussian_filter(counts, 1.0)
    flat = np.sort(counts.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    levels = [flat[min(np.searchsorted(cumulative, q), flat.size - 1)]
              for q in (0.86, 0.39)]
    if 0 < levels[0] < levels[1]:
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
        ax.contour(xc, yc, counts.T, levels=levels, colors=[_MODEL],
                   linewidths=[0.9, 1.3])


def plot_noise(result):
    """Scatter of the binned residuals against bin width, one panel per light
    curve, with the 1/sqrt(N) fall of white noise for comparison. Bins hold
    equal numbers of consecutive points; the widths assume the median cadence,
    and the last width leaves eight bins."""
    curves = list(result.curves.values())
    columns = min(len(curves), _COLUMNS)
    rows = math.ceil(len(curves) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 3.2 * rows),
                             squeeze=False, layout="constrained")
    for ax, c in zip(axes.ravel(), curves):
        lc = c.light_curve
        cadence = np.median(np.diff(lc.time)) * 1440.0
        sizes = np.unique(np.geomspace(1, max(2, lc.size // 8), 16).round().astype(int))
        measured, expected = binned_scatter(1e6 * c.residuals / c.baseline, sizes)
        widths = sizes * cadence
        ax.loglog(widths, measured, "o-", ms=3.5, lw=1.2, color=_BINS,
                  label="Residuals")
        ax.loglog(widths, expected, "--", lw=1.2, color=_MODEL,
                  label="White noise")
        ax.set_title(lc.name, loc="left", fontsize="medium")
        ax.set_xlabel("Bin width (minutes)")
        ax.set_ylabel("Scatter (ppm)")
        _plain_log_axis(ax.xaxis, *ax.get_xlim())
        _plain_log_axis(ax.yaxis, *ax.get_ylim())
        _tidy(ax)
    for ax in axes.ravel()[len(curves):]:
        ax.set_visible(False)
    axes.ravel()[0].legend(frameon=False, fontsize="small")
    return fig
