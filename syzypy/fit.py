"""Set up a fit to one or more light curves, and run it by nested sampling.

Every parameter is named in one dictionary of priors. A number fixes it; a
prior from `syzypy.priors` makes it free. The names are

    t0, period, dP_dN, rp_rs, b, a_rs, r_star        shared by every light curve
    depth, dt_ecl, q1, q2, sigma                      can differ between them

A parameter of the second kind can be given for everything at once (``depth``),
for one band (``depth_z``) or for one light curve (``depth_night1``); the most
specific one present is used. Baseline weights are named
``<light curve>:<term>`` and take normal priors only.
"""

import difflib
import math
import time as clock

import numpy as np

from .data import LightCurve
from .likelihood import baseline_loglike
from .model import PARAMETERS, Curve, epochs_near, total_duration, transit_time
from .priors import Fixed, LogUniform, Normal, as_prior

__all__ = ["Fit"]

_SHARED = [name for name, spec in PARAMETERS.items() if not spec[4]]
_PER_CURVE = [name for name, spec in PARAMETERS.items() if spec[4]]
_REQUIRED = ["t0", "period", "rp_rs", "b", "a_rs"]
_OUTSIDE_TOLERANCE = 1e-3


def _round_scale(level):
    """The power of ten nearest a light curve's median flux, so that default
    priors read as round numbers."""
    return 10.0 ** round(math.log10(abs(level)))


class Entry:
    """One named parameter of a fit, with its prior and who uses it."""

    def __init__(self, key, kind, prior, default=False):
        self.key, self.kind, self.prior, self.default = key, kind, prior, default
        self.used_by = []

    @property
    def free(self):
        return self.prior.free


class Part:
    """What the likelihood needs for one light curve."""

    def __init__(self, lc, curve, keys, weight_mean, weight_sd, defaults):
        self.lc, self.curve, self.keys = lc, curve, keys
        self.weight_mean, self.weight_sd = weight_mean, weight_sd
        self.default_weights = defaults     # terms whose priors are defaults
        self.variance = lc.flux_err**2


class Fit:
    """A fit of transits and eclipses to one or more light curves.

    Parameters
    ----------
    light_curves : LightCurve or list of LightCurve
    priors : dict
        Parameter name to prior, or to a number to hold it fixed. See the
        module's documentation for the names.

    Displayed in a notebook, a Fit shows its light curves and every parameter
    with its prior, so the set-up can be checked before `run`.
    """

    def __init__(self, light_curves, priors):
        if isinstance(light_curves, LightCurve):
            light_curves = [light_curves]
        self.light_curves = list(light_curves)
        if not self.light_curves:
            raise ValueError("give at least one light curve")
        if not all(isinstance(lc, LightCurve) for lc in self.light_curves):
            raise TypeError("light_curves must be LightCurve objects")
        self._check_names()
        given = {str(k): as_prior(v, str(k)) for k, v in dict(priors).items()}
        self.priors = given
        weights = {k: v for k, v in given.items() if ":" in k}
        params = {k: v for k, v in given.items() if ":" not in k}
        self._check_keys(params)
        self.entries = {}
        self._keys = {}
        self._resolve_shared(params)
        self._resolve_per_curve(params)
        self._check_limits()
        self._check_unused(params)
        self.free = [k for k, e in self.entries.items() if e.free]
        self._fixed = {k: e.prior.value for k, e in self.entries.items()
                       if not e.free}
        self._transforms = [self.entries[k].prior.transform for k in self.free]
        self._unit_keys = [k for k, e in self.entries.items()
                           if e.kind in ("q1", "q2")]
        self._sigma_keys = [k for k, e in self.entries.items() if e.kind == "sigma"]
        self._parts = [self._part(lc, weights) for lc in self.light_curves]
        unused = set(weights) - {f"{p.lc.name}:{t}" for p in self._parts
                                 for t in p.lc.terms}
        if unused:
            raise ValueError(f"no light curve has the baseline term(s) "
                             f"{sorted(unused)}; terms are named "
                             f"<light curve>:<term>, for example "
                             f"{self._parts[0].lc.name}:{self._parts[0].lc.terms[0]}")
        if not self.free:
            raise ValueError("every parameter is fixed, so there is nothing "
                             "to fit")

    # -- setting up -------------------------------------------------------

    def _check_names(self):
        names = [lc.name for lc in self.light_curves]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"light curve names must be different; "
                             f"{repeated} appear more than once")
        bands = {lc.band for lc in self.light_curves if lc.band}
        clash = sorted(set(names) & bands)
        if clash:
            raise ValueError(f"{clash} is used both as a light curve's name and "
                             "as a band, so a name such as depth_<that> would "
                             "be ambiguous; rename one")

    def _candidates(self, parameter, lc):
        keys = [f"{parameter}_{lc.name}"]
        if lc.band:
            keys.append(f"{parameter}_{lc.band}")
        return keys + [parameter]

    def _check_keys(self, params):
        known = set(_SHARED)
        for lc in self.light_curves:
            for parameter in _PER_CURVE:
                known.update(self._candidates(parameter, lc))
        unknown = sorted(set(params) - known)
        if unknown:
            hints = []
            for key in unknown:
                close = difflib.get_close_matches(key, sorted(known), n=1)
                hints.append(f"'{key}'" + (f" (did you mean '{close[0]}'?)"
                                           if close else ""))
            raise ValueError(
                f"unknown parameter {', '.join(hints)}. The names are "
                f"{', '.join(_SHARED)}; and {', '.join(_PER_CURVE)}, each "
                "alone or followed by _<band> or _<light curve name>")

    def _add(self, key, kind, prior, default=False):
        if key not in self.entries:
            self.entries[key] = Entry(key, kind, prior, default)
        return self.entries[key]

    def _resolve_shared(self, params):
        missing = [k for k in _REQUIRED if k not in params]
        if missing:
            raise ValueError(f"these parameters need a prior or a value: "
                             f"{', '.join(missing)}")
        for key in _SHARED:
            if key in params:
                self._add(key, key, params[key])
            elif key == "dP_dN":
                self._add(key, key, Fixed(0.0), default=True)
        centre = {k: e.prior.centre for k, e in self.entries.items()}
        self._centre = centre
        duration = float(total_duration(centre["period"], centre["rp_rs"],
                                        centre["a_rs"], centre["b"]))
        if not math.isfinite(duration):
            raise ValueError("with the central values of b, rp_rs and a_rs the "
                             "planet misses the star, so there is no transit "
                             "or eclipse to fit")
        self._duration = duration

    def _resolve_per_curve(self, params):
        self._coverage = {}
        for lc in self.light_curves:
            keys = {}
            for parameter in _PER_CURVE:
                key = next((k for k in self._candidates(parameter, lc)
                            if k in params), None)
                keys[parameter] = key
            transit, eclipse = self._covers(lc, params, keys)
            self._coverage[lc.name] = (transit, eclipse)
            if not transit and not eclipse:
                raise ValueError(
                    f"light curve '{lc.name}' covers neither a transit nor an "
                    "eclipse of the planet as t0 and period predict; check "
                    "them, and that time and t0 use the same time system")
            if transit and (keys["q1"] is None or keys["q2"] is None):
                raise ValueError(
                    f"light curve '{lc.name}' covers a transit, so it needs "
                    f"limb darkening: give q1 and q2 (or q1_{lc.band or lc.name} "
                    "and q2_...), or cut the transit out of the data")
            if eclipse and keys["depth"] is None:
                raise ValueError(
                    f"light curve '{lc.name}' covers an eclipse, so it needs "
                    f"an eclipse depth: give depth, depth_{lc.band or lc.name} "
                    f"or depth_{lc.name}")
            needed = {"depth": eclipse, "dt_ecl": eclipse, "q1": transit,
                      "q2": transit, "sigma": True}
            for parameter, used in needed.items():
                if not used:
                    keys[parameter] = None
                    continue
                key = keys[parameter]
                if key is None and parameter == "sigma":
                    key = f"sigma_{lc.name}"
                    scale = _round_scale(lc.level)
                    self._add(key, parameter, LogUniform(1e-6 * scale, 0.1 * scale),
                              default=True)
                elif key is None and parameter == "dt_ecl":
                    key = "dt_ecl"
                    self._add(key, parameter, Fixed(0.0), default=True)
                else:
                    self._add(key, parameter, params[key])
                self.entries[key].used_by.append(lc.name)
                keys[parameter] = key
            self._keys[lc.name] = keys
        if "r_star" in self.entries:
            users = [lc.name for lc in self.light_curves
                     if self._coverage[lc.name][1]]
            self.entries["r_star"].used_by.extend(users)
        for key in _SHARED:
            if key in self.entries and key != "r_star":
                self.entries[key].used_by.extend(lc.name for lc in self.light_curves)

    def _covers(self, lc, params, keys):
        """Whether ``lc`` holds part of a transit and of an eclipse, judged
        with each prior's central value and allowing for its spread."""
        c, e = self._centre, self.entries
        n, m = epochs_near(lc.time, c["t0"], c["period"])
        spread = lambda key: e[key].prior.spread if key in e else 0.0
        half = 0.55 * self._duration

        def near(epoch, extra_centre, extra_spread):
            centre = transit_time(epoch, c["t0"], c["period"], c.get("dP_dN", 0.0))
            centre += extra_centre
            slack = 3.0 * (spread("t0") + abs(epoch) * spread("period")
                           + 0.5 * epoch**2 * spread("dP_dN") + extra_spread)
            period = c["period"] + epoch * c.get("dP_dN", 0.0)
            offset = (lc.time - centre + 0.5 * period) % period - 0.5 * period
            return bool(np.any(np.abs(offset) < half + slack))

        dt_key = keys["dt_ecl"]
        dt = params[dt_key] if dt_key else Fixed(0.0)
        return near(n, 0.0, 0.0), near(m, dt.centre, dt.spread)

    def _check_limits(self):
        for key, entry in self.entries.items():
            _, unit, lower, upper, _ = PARAMETERS[entry.kind]
            outside = entry.prior.mass_outside(lower, upper)
            if outside > _OUTSIDE_TOLERANCE:
                limits = (f"at least {lower:g}" if upper == math.inf
                          else f"between {lower:g} and {upper:g}")
                raise ValueError(
                    f"{key} must be {limits}, but {100 * outside:.1f}% of its "
                    f"prior, {entry.prior!r}, lies outside that range. Use "
                    "Uniform or TruncNormal to keep it inside")

    def _check_unused(self, params):
        unused = [k for k in params if k in self.entries
                  and not self.entries[k].used_by]
        unused += [k for k in params if k not in self.entries]
        if unused:
            raise ValueError(
                f"{', '.join(sorted(set(unused)))} would not affect any light "
                "curve: none of the light curves it applies to covers the "
                "transit or eclipse it describes. Remove it")

    def _part(self, lc, weights):
        mean, sd, defaults = [], [], set()
        for term in lc.terms:
            key = f"{lc.name}:{term}"
            prior = weights.get(key)
            if prior is None:
                scale = _round_scale(lc.level)
                prior = (Normal(lc.level, 0.1 * scale) if term == "constant"
                         else Normal(0.0, 0.01 * scale))
                defaults.add(term)
            elif not isinstance(prior, Normal):
                raise ValueError(
                    f"baseline weight {key} needs a Normal prior, so that it "
                    f"can be integrated out exactly; got {prior!r}. To leave "
                    "a term out, drop it from the light curve instead")
            mean.append(prior.mean)
            sd.append(prior.sd)
        transit, eclipse = self._coverage[lc.name]
        start = {k: e.prior.centre for k, e in self.entries.items()}
        keys = self._keys[lc.name]
        for parameter in ("q1", "q2"):
            start[parameter] = start[keys[parameter]] if keys[parameter] else None
        n, m = epochs_near(lc.time, start["t0"], start["period"])
        curve = Curve(lc.time, transit_epoch=n, eclipse_epoch=m, transit=transit,
                      eclipse=eclipse, start=start)
        return Part(lc, curve, keys, np.array(mean), np.array(sd), defaults)

    def weight_priors(self, lc):
        """The normal priors on ``lc``'s baseline weights, by term."""
        part = next(p for p in self._parts if p.lc is lc or p.lc.name == lc)
        return {t: Normal(m, s) for t, m, s in
                zip(part.lc.terms, part.weight_mean, part.weight_sd)}

    # -- the sampler's two functions ----------------------------------------

    def values(self, theta):
        """Every parameter's value, from the free ones in the order of `free`."""
        values = dict(self._fixed)
        values.update(zip(self.free, theta))
        return values

    def prior_transform(self, u):
        return np.array([f(x) for f, x in zip(self._transforms, u)])

    def curve_arguments(self, values, part):
        """The model's arguments for one light curve."""
        keys = part.keys
        out = {k: values[k] for k in ("t0", "period", "rp_rs", "b", "a_rs")}
        out["dP_dN"] = values.get("dP_dN", 0.0)
        out["r_star"] = values.get("r_star")
        for parameter in ("depth", "dt_ecl", "q1", "q2"):
            if keys[parameter]:
                out[parameter] = values[keys[parameter]]
        return out

    def _possible(self, v):
        if not (0.0 < v["rp_rs"] < 1.0 and v["a_rs"] > 1.0
                and 0.0 <= v["b"] < v["a_rs"] and v["period"] > 0.0):
            return False
        if v.get("r_star", 1.0) <= 0.0:
            return False
        if any(not 0.0 <= v[k] <= 1.0 for k in self._unit_keys):
            return False
        return all(v[k] >= 0.0 for k in self._sigma_keys)

    def log_likelihood(self, theta):
        v = self.values(theta)
        if not self._possible(v):
            return -np.inf
        total = 0.0
        for part in self._parts:
            model = part.curve(**self.curve_arguments(v, part))
            variance = part.variance + v[part.keys["sigma"]] ** 2
            total += baseline_loglike(model, part.lc.matrix, part.lc.flux,
                                      variance, part.weight_mean, part.weight_sd)
        return total

    # -- running --------------------------------------------------------------

    def run(self, *, live_points=500, dlogz=0.1, seed=1, progress=False,
            **options):
        """Sample the posterior with dynesty's nested sampler.

        Parameters
        ----------
        live_points : int
            More gives a smoother posterior and a more precise evidence, and
            takes proportionally longer.
        dlogz : float
            Stop when the evidence still to come is estimated to change
            log(Z) by less than this.
        seed : int
            Seed of the random numbers; the same seed gives the same answer.
        progress : bool
            Print dynesty's running summary.
        options
            Passed on to ``dynesty.NestedSampler``, for example ``sample`` or
            ``bound``.

        Returns
        -------
        Result
        """
        import dynesty
        from .results import Result

        # uniform sampling inside ellipsoids is quickest in few dimensions;
        # random walks cope better with more, and with curved posteriors
        settings = dict(sample="unif" if len(self.free) <= 4 else "rwalk",
                        bound="multi")
        settings.update(options)
        rng = np.random.default_rng(seed)
        sampler = dynesty.NestedSampler(self.log_likelihood, self.prior_transform,
                                        len(self.free), nlive=live_points,
                                        rstate=rng, **settings)
        started = clock.perf_counter()
        sampler.run_nested(dlogz=dlogz, print_progress=progress)
        elapsed = clock.perf_counter() - started
        return Result(self, sampler.results, elapsed=elapsed, seed=seed,
                      settings=dict(live_points=live_points, dlogz=dlogz,
                                    **settings))

    def __repr__(self):
        free = ", ".join(self.free)
        return (f"Fit({len(self.light_curves)} light curve(s); "
                f"{len(self.free)} free: {free})")

    def _repr_html_(self):
        from .display import fit_html
        return fit_html(self)
