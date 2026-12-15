"""Plots of a fit. matplotlib only."""

import matplotlib.pyplot as plt
import numpy as np

__all__ = ["plot_result"]

_POINTS, _BINS, _MODEL = "0.75", "0.15", "#2a78d6"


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


def plot_result(result, n_bins=25):
    """Three panels: the data, the eclipse alone, and the residuals."""
    order = np.argsort(result.time)
    hours = 24.0 * (result.time - result.t_eclipse)[order]
    eclipse = result.depth * result.visible
    panels = [
        ("Flux", result.flux, result.model, result.flux_err),
        ("Flux / baseline − 1\n(ppm)",
         1e6 * (result.flux / result.baseline - 1.0), 1e6 * eclipse,
         1e6 * result.flux_err / np.abs(result.baseline)),
        ("Residuals\n(ppm)", 1e6 * result.residuals / np.abs(result.baseline),
         np.zeros(hours.size), 1e6 * result.flux_err / np.abs(result.baseline)),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.0), sharex=True,
                             height_ratios=[3, 3, 2], layout="constrained")
    for ax, (label, data, model, error) in zip(axes, panels):
        ax.plot(hours, data[order], "o", ms=3, color=_POINTS, mec="none",
                label="Data")
        centre, mean, mean_err = _binned(hours, data[order], error[order], n_bins)
        ax.errorbar(centre, mean, mean_err, fmt="o", ms=5, lw=1.2, color=_BINS,
                    label="Binned data", zorder=3)
        ax.plot(hours, model[order], color=_MODEL, lw=2, label="Model", zorder=4)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].ticklabel_format(axis="y", useOffset=False)
    axes[-1].set_xlabel("Hours from mid-eclipse")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=3, frameon=False)
    fig.align_ylabels(axes)
    return fig
