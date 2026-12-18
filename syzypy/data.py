"""Light curves: the data, with their name, band and baseline terms."""

import re

import numpy as np

from .baseline import design_matrix

__all__ = ["LightCurve"]

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class LightCurve:
    """One light curve: a night, a TESS sector, a visit.

    Parameters
    ----------
    time, flux, flux_err : array
        Times in days, normally BJD_TDB (``t0`` must use the same system),
        fluxes in any unit, and their uncertainties.
        ``flux_err`` may be a single number.
    name : str
        A short label, used in parameter names such as ``sigma_<name>`` and
        ``depth_<name>``. Letters, digits and underscores, starting with a
        letter.
    band : str, optional
        The filter, such as ``"z"`` or ``"TESS"``. Light curves in the same
        band can share a depth and limb darkening through parameters such as
        ``depth_<band>``.
    regressors : dict or DataFrame, optional
        Named arrays to include in the baseline, such as airmass, sky level or
        position on the detector, one value per data point.
    time_order : int, optional
        Highest power of time in the baseline. The default, 0, is a constant
        only.
    """

    def __init__(self, time, flux, flux_err, *, name, band=None,
                 regressors=None, time_order=0):
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"a light curve's name must be letters, digits "
                             f"and underscores, starting with a letter; got "
                             f"{name!r}")
        if band is not None and (not isinstance(band, str) or not _NAME.match(band)):
            raise ValueError(f"a band must be letters, digits and underscores, "
                             f"starting with a letter; got {band!r}")
        if int(time_order) != time_order or time_order < 0:
            raise ValueError(f"time_order must be 0 or a positive whole number, "
                             f"not {time_order!r}")
        self.name, self.band, self.time_order = name, band, int(time_order)
        self.time, self.flux, self.flux_err = _checked(time, flux, flux_err)
        order = np.argsort(self.time, kind="stable")
        self.time, self.flux, self.flux_err = (
            a[order] for a in (self.time, self.flux, self.flux_err))

        raw = dict(regressors if regressors is not None else {})
        self.regressors = {}
        for key, values in raw.items():
            values = np.asarray(values, dtype=float)
            if values.shape != order.shape:
                raise ValueError(f"regressor '{key}' of light curve '{name}' "
                                 f"has shape {values.shape}, but time has "
                                 f"shape {order.shape}")
            self.regressors[str(key)] = values[order]
        self.matrix, self.terms = design_matrix(self.time, self.regressors,
                                                self.time_order)
        if self.time.size <= len(self.terms):
            raise ValueError(f"light curve '{name}' has {self.time.size} points, "
                             f"too few for {len(self.terms)} baseline terms")
        self.level = float(np.median(self.flux))
        if self.level == 0.0:
            raise ValueError(f"light curve '{name}' has a median flux of zero; "
                             "syzypy needs fluxes, not flux differences")

    @property
    def size(self):
        return self.time.size

    def __repr__(self):
        band = f", band={self.band!r}" if self.band else ""
        return (f"LightCurve(name={self.name!r}{band}, {self.size} points, "
                f"baseline: {', '.join(self.terms)})")

    def _repr_html_(self):
        from .display import light_curve_table
        return light_curve_table([self])

    def plot(self):
        """Draw the light curve and each regressor against time."""
        from .plots import plot_light_curve
        return plot_light_curve(self)


def _checked(time, flux, flux_err):
    """The data as native float arrays, or an error saying what is wrong."""
    # dtype=float also converts the big-endian numbers found in FITS tables,
    # which batman would otherwise misread
    time, flux, flux_err = (np.array(a, dtype=float)
                            for a in (time, flux, flux_err))
    if flux_err.ndim == 0:
        flux_err = np.full(flux.shape, float(flux_err))
    if time.ndim != 1 or not time.shape == flux.shape == flux_err.shape:
        raise ValueError("time, flux and flux_err must be one-dimensional and "
                         f"equally long; got shapes {time.shape}, {flux.shape} "
                         f"and {flux_err.shape}")
    for label, values in (("time", time), ("flux", flux), ("flux_err", flux_err)):
        bad = np.count_nonzero(~np.isfinite(values))
        if bad:
            raise ValueError(f"{label} has {bad} NaN or infinite values; "
                             "remove those points first")
    if np.any(flux_err <= 0.0):
        raise ValueError("every flux_err must be greater than zero")
    return time, flux, flux_err
