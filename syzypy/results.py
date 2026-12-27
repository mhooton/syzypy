"""What a fit returns: posterior samples, evidence, best fit and checks."""

import csv

import numpy as np

from .likelihood import baseline_posterior
from .model import (inclination, light_travel_delay, limb_darkening,
                    stellar_density, total_duration)

__all__ = ["Result"]

_YEAR_MS = 365.25 * 86400.0 * 1000.0

#: How each kind of number is shown: scale factor, unit, description.
DISPLAY = {
    "t0": (1.0, "BJD_TDB", None),
    "period": (1.0, "days", None),
    "dP_dN": (1.0, "days per orbit", None),
    "rp_rs": (1.0, "", None),
    "b": (1.0, "", None),
    "a_rs": (1.0, "", None),
    "r_star": (1.0, "R_sun", None),
    "depth": (1e6, "ppm", None),
    "dt_ecl": (1440.0, "minutes", None),
    "q1": (1.0, "", None),
    "q2": (1.0, "", None),
    "sigma": (1e6, "ppm", None),        # divided by the light curve's level too
    "inc": (1.0, "degrees", "orbital inclination"),
    "t14": (24.0, "hours", "transit duration, first to fourth contact"),
    "rho_star": (1.0, "g/cm^3", "star's mean density"),
    "dP_dt": (1.0, "ms per year", "rate of change of the period"),
    "u1": (1.0, "", "limb darkening, quadratic u1"),
    "u2": (1.0, "", "limb darkening, quadratic u2"),
    "t_eclipse": (1.0, "BJD_TDB", "mid-eclipse time, as seen"),
    "weight": (1e6, "ppm", "baseline weight, relative to the median flux"),
    "constant": (1.0, "", "baseline level, relative to the median flux"),
}


class CurveFit:
    """The best fit to one light curve, and its residuals."""

    def __init__(self, part, values, fit):
        lc = part.lc
        self.light_curve, self.name, self.curve = lc, lc.name, part.curve
        arguments = fit.curve_arguments(values, part)
        self.arguments = arguments
        self.astrophysical = part.curve(**arguments)
        self.variance = part.variance + values[part.keys["sigma"]] ** 2
        weights, _ = baseline_posterior(self.astrophysical, lc.matrix, lc.flux,
                                        self.variance, part.weight_mean,
                                        part.weight_sd)
        self.weights = dict(zip(lc.terms, weights))
        self.baseline = lc.matrix @ weights
        self.model = self.baseline * self.astrophysical
        self.residuals = lc.flux - self.model
        self.chi2 = float(np.sum(self.residuals**2 / self.variance))
        self.log_likelihood = -0.5 * (self.chi2 + float(
            np.sum(np.log(2.0 * np.pi * self.variance))))
        self.rms_ppm = float(1e6 * np.std(self.residuals / self.baseline))
        self.beta = red_noise_beta(lc.time, self.residuals / self.baseline)
        self.transit, self.eclipse = fit._coverage[lc.name]
        self.eclipse_time = (part.curve.eclipse_time(**arguments)
                             if self.eclipse else None)


def binned_scatter(residuals, sizes):
    """Scatter of the residuals averaged in bins of ``n`` consecutive points,
    for each ``n`` in ``sizes``, and what independent noise would give,
    sigma / sqrt(n) (Pont et al. 2006; Winn et al. 2008). Points left over at
    the end are dropped, so every bin holds exactly ``n``. NaN where there
    would be fewer than four bins."""
    residuals = np.asarray(residuals, dtype=float)
    sigma = np.std(residuals, ddof=1)
    measured, expected = [], []
    for n in sizes:
        m = residuals.size // int(n)
        if m < 4:
            measured.append(np.nan), expected.append(np.nan)
            continue
        means = residuals[: m * int(n)].reshape(m, int(n)).mean(axis=1)
        measured.append(np.std(means, ddof=1))
        expected.append(sigma / np.sqrt(n))
    return np.array(measured), np.array(expected)


def red_noise_beta(time, residuals, minutes=(5.0, 10.0, 15.0, 20.0, 30.0)):
    """How much more the binned residuals scatter than white noise predicts.

    The ratio of the two numbers from `binned_scatter` for bins lasting 5 to
    30 minutes, and its median over those widths: about 1 for white noise,
    larger when the noise is correlated. NaN if the light curve is too short
    or its points too sparse to tell.
    """
    if time.size < 8:
        return float("nan")
    cadence = np.median(np.diff(time)) * 1440.0
    sizes = sorted({int(round(w / cadence)) for w in minutes} - {0, 1})
    if not sizes:
        return float("nan")
    measured, expected = binned_scatter(residuals, sizes)
    ratios = (measured / expected)[np.isfinite(measured)]
    return float(np.median(ratios)) if ratios.size else float("nan")


class Result:
    """The outcome of `Fit.run`.

    Attributes
    ----------
    samples : dict
        Equally weighted posterior samples of every free parameter, of the
        derived quantities and of the baseline weights.
    log_evidence, log_evidence_err : float
        ln Z and its uncertainty, for comparing models of the same data.
    best : dict
        Every parameter at the highest-likelihood sample.
    curves : dict
        For each light curve, the best fit: model, baseline, residuals,
        variance of each point, chi-squared, log-likelihood and the red-noise
        factor beta.
    bic : float
        Bayesian information criterion (Schwarz 1978), k ln N - 2 ln L, at the
        best fit; lower is better. k counts the free parameters and the
        baseline weights. It uses the likelihood rather than chi-squared
        because a free ``sigma`` keeps chi-squared close to the number of
        points whatever the model.
    beta_applied : dict
        The factor multiplying each light curve's error bars, if this result
        came from `refit_with_beta`; otherwise empty.
    """

    def __init__(self, fit, results, *, elapsed, seed, settings):
        self.fit = fit
        self.elapsed, self.seed, self.settings = elapsed, seed, settings
        self.n_calls = int(np.sum(results.ncall))
        self.log_evidence = float(results.logz[-1])
        self.log_evidence_err = float(results.logzerr[-1])
        self.dynesty_results = results

        rng = np.random.default_rng([seed, 1])
        equal = results.samples_equal(rstate=rng)
        self.samples = {k: equal[:, i] for i, k in enumerate(fit.free)}
        self.kinds = {k: fit.entries[k].kind for k in fit.free}
        best = int(np.argmax(results.logl))
        self.max_log_likelihood = float(results.logl[best])
        self.best = fit.values(results.samples[best])
        self._derive(equal)
        self._draw_weights(equal, rng)
        self.curves = {p.lc.name: CurveFit(p, self.best, fit) for p in fit._parts}
        self.beta_applied = {}
        fitted = len(fit.free) + sum(len(p.lc.terms) for p in fit._parts)
        points = sum(p.lc.size for p in fit._parts)
        self.bic = float(fitted * np.log(points) - 2.0 * sum(
            c.log_likelihood for c in self.curves.values()))

    # -- filling in -----------------------------------------------------------

    def _all_values(self, equal):
        """Every parameter's value in each sample, as arrays."""
        fit = self.fit
        values = {k: np.full(len(equal), v, dtype=float)
                  for k, v in fit._fixed.items()}
        values.update({k: equal[:, i] for i, k in enumerate(fit.free)})
        return values

    def _derive(self, equal):
        fit, v = self.fit, self._all_values(equal)
        free = set(fit.free)
        derived = {}
        if free & {"b", "a_rs"}:
            derived["inc"] = inclination(v["b"], v["a_rs"])
        if free & {"period", "rp_rs", "a_rs", "b"} and any(
                t for t, _ in fit._coverage.values()):
            derived["t14"] = total_duration(v["period"], v["rp_rs"], v["a_rs"], v["b"])
        if free & {"period", "a_rs"}:
            derived["rho_star"] = stellar_density(v["period"], v["a_rs"])
        if "dP_dN" in free:
            derived["dP_dt"] = v["dP_dN"] / v["period"] * _YEAR_MS
        pairs = []
        for part in fit._parts:
            q1, q2 = part.keys["q1"], part.keys["q2"]
            if q1 and (q1, q2) not in pairs and {q1, q2} & free:
                pairs.append((q1, q2))
        for q1, q2 in pairs:
            suffix = q1[2:] if q1[2:] == q2[2:] else f"_{q1[2:]}{q2[2:]}"
            derived[f"u1{suffix}"], derived[f"u2{suffix}"] = limb_darkening(v[q1], v[q2])
        timing = {"t0", "period", "dP_dN", "r_star"}
        for part in fit._parts:
            if not fit._coverage[part.lc.name][1]:
                continue
            dt = part.keys["dt_ecl"]
            if free & (timing | {dt} | ({"b", "a_rs"} if "r_star" in v else set())):
                n = part.curve.eclipse_epoch
                t = v["t0"] + n * v["period"] + 0.5 * n**2 * v.get("dP_dN", 0.0)
                if "r_star" in v:
                    t = t + light_travel_delay(v["a_rs"], v["r_star"], v["b"])
                derived[f"t_eclipse_{part.lc.name}"] = t + v[dt]
        for key, values in derived.items():
            self.samples[key] = np.asarray(values, dtype=float)
            self.kinds[key] = key.split("_")[0] if key[:2] in ("u1", "u2") else (
                "t_eclipse" if key.startswith("t_eclipse") else key)

    def _draw_weights(self, equal, rng):
        """One draw of the baseline weights for each sample, from their exact
        distribution given that sample's other parameters."""
        fit = self.fit
        for part in fit._parts:
            draws = np.empty((len(equal), len(part.lc.terms)))
            for i, theta in enumerate(equal):
                values = fit.values(theta)
                model = part.curve(**fit.curve_arguments(values, part))
                variance = part.variance + values[part.keys["sigma"]] ** 2
                centre, cov = baseline_posterior(model, part.lc.matrix,
                                                 part.lc.flux, variance,
                                                 part.weight_mean, part.weight_sd)
                draws[i] = centre + np.linalg.cholesky(cov) @ rng.standard_normal(centre.size)
            for j, term in enumerate(part.lc.terms):
                key = f"{part.lc.name}:{term}"
                self.samples[key] = draws[:, j]
                self.kinds[key] = "constant" if term == "constant" else "weight"

    # -- reading ----------------------------------------------------------------

    def _scale(self, key):
        kind = self.kinds[key]
        scale, unit, _ = DISPLAY.get(kind, (1.0, "", None))
        if kind in ("sigma", "weight", "constant"):
            level = self._level(key)
            scale = scale / abs(level)
        return scale, unit

    def _level(self, key):
        if ":" in key:
            name = key.split(":")[0]
        else:
            name = self.fit.entries[key].used_by[0]
        return next(lc.level for lc in self.fit.light_curves if lc.name == name)

    def group(self, key):
        if ":" in key:
            return "baseline"
        return "fitted" if key in self.fit.free else "derived"

    def table(self):
        """One row per quantity: key, group, median and the distances to the
        16th and 84th percentiles, all in display units, and the unit."""
        rows = []
        for key, values in self.samples.items():
            scale, unit = self._scale(key)
            low, mid, high = np.nanpercentile(values, [15.87, 50.0, 84.13])
            rows.append(dict(key=key, group=self.group(key), median=mid * scale,
                             plus=(high - mid) * scale, minus=(mid - low) * scale,
                             unit=unit, kind=self.kinds[key]))
        return rows

    def summary(self):
        """The result as plain text."""
        from .display import format_value
        lines = []
        for group, title in (("fitted", "Fitted"), ("derived", "Derived"),
                             ("baseline", "Baseline weights")):
            rows = [r for r in self.table() if r["group"] == group]
            if not rows:
                continue
            lines.append(f"{title}:")
            width = max(len(r["key"]) for r in rows)
            for r in rows:
                text = format_value(r["median"], r["plus"], r["minus"])
                lines.append(f"  {r['key']:<{width}}  {text} {r['unit']}".rstrip())
        lines.append(f"ln Z = {self.log_evidence:.2f} ± {self.log_evidence_err:.2f}")
        for name, c in self.curves.items():
            dof = c.light_curve.size
            lines.append(f"{name}: chi-squared {c.chi2:.1f} for {dof} points, "
                         f"rms {c.rms_ppm:.0f} ppm")
        for name, factor in self.beta_applied.items():
            lines.append(f"{name}: error bars multiplied by beta = {factor:.2f}")
        lines.append(f"{self.n_calls} likelihood calls in {self.elapsed:.1f} s")
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()

    def _repr_html_(self):
        from .display import result_html
        return result_html(self)

    def refit_with_beta(self, **options):
        """Fit again with every error bar multiplied by beta, a simple way to
        allow for correlated noise (Winn et al. 2008).

        Each point's error bar becomes beta times its whole noise in this fit,
        the extra noise ``sigma`` included, and ``sigma`` is then fixed at
        zero: left free, it would shrink to cancel the change. A light curve
        whose beta is below 1 keeps its noise as it is. The number of live
        points, the stopping rule and the seed are those of this fit unless
        given in ``options``, which go to `Fit.run`.

        The evidence and BIC of the new result can't be compared with this
        one's, because the error bars differ.
        """
        from .data import LightCurve
        from .fit import Fit
        if self.beta_applied:
            raise ValueError("this fit's error bars have already been "
                             "multiplied by beta")
        factors, light_curves = {}, []
        for name, c in self.curves.items():
            if not np.isfinite(c.beta):
                raise ValueError(f"beta can't be measured for light curve "
                                 f"'{name}': it has too few points, or they "
                                 "are too far apart")
            factors[name] = max(1.0, c.beta)
            lc = c.light_curve
            light_curves.append(LightCurve(
                lc.time, lc.flux, factors[name] * np.sqrt(c.variance),
                name=lc.name, band=lc.band, regressors=lc.regressors,
                time_order=lc.time_order))
        priors = {k: p for k, p in self.fit.priors.items()
                  if k != "sigma" and not k.startswith("sigma_")}
        priors["sigma"] = 0.0
        options = {"live_points": self.settings["live_points"],
                   "dlogz": self.settings["dlogz"], "seed": self.seed, **options}
        result = Fit(light_curves, priors).run(**options)
        result.beta_applied = factors
        return result

    def to_csv(self, path):
        """Write the posterior samples, one column per quantity, in the fit's
        own units (not the display units)."""
        keys = list(self.samples)
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(keys)
            writer.writerows(np.column_stack([self.samples[k] for k in keys]).tolist())

    def plot(self, n_bins=30):
        """Data and best fit for each light curve. Returns the figure."""
        from .plots import plot_fit
        return plot_fit(self, n_bins=n_bins)

    def plot_trace(self, keys=None):
        """The sampler's path from the whole prior to the best fit, and each
        posterior against its prior, for the sampled parameters (or ``keys``)."""
        from .plots import plot_trace
        return plot_trace(self, keys)

    def plot_corner(self, keys=None):
        """Pairwise posterior of the fitted parameters (or of ``keys``), with
        each prior in orange."""
        from .plots import plot_corner
        return plot_corner(self, keys)

    def plot_noise(self):
        """Scatter of the binned residuals against bin width, for each light
        curve, with what white noise would give."""
        from .plots import plot_noise
        return plot_noise(self)
