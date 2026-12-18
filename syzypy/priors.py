"""Priors: what is believed about each parameter before the data are seen.

A plain number fixes a parameter. Any of the classes below makes it free:

    Uniform(lower, upper)
    Normal(mean, sd)
    TruncNormal(mean, sd, lower, upper)
    LogUniform(lower, upper)      flat in the logarithm, for scales such as noise

The nested sampler draws numbers between 0 and 1 and each prior turns them
into a value of its parameter (`transform`), so priors are always proper:
every one of them integrates to one. That is what makes the Bayesian evidence
meaningful.
"""

import math

import numpy as np
from scipy.special import ndtr, ndtri

__all__ = ["Fixed", "Uniform", "Normal", "TruncNormal", "LogUniform",
           "as_prior"]


def _number(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number, not {value!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, not {value}")
    return value


def _show(value):
    """The shortest text that reads back as exactly ``value``."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") and "e" not in text else text


class Prior:
    """Base class. Subclasses set `free`, `centre` and `spread`."""

    free = True

    def transform(self, u):
        """The parameter's value at cumulative probability ``u``."""
        raise NotImplementedError

    def mass_outside(self, lower, upper):
        """Fraction of the prior's probability outside ``[lower, upper]``."""
        raise NotImplementedError

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)

    def __hash__(self):
        return hash((type(self).__name__, tuple(sorted(vars(self).items()))))


class Fixed(Prior):
    """A parameter held at one value. A plain number means the same."""

    free = False

    def __init__(self, value):
        self.value = _number(value, "value")

    centre = property(lambda self: self.value)
    spread = property(lambda self: 0.0)

    def transform(self, u):
        return self.value

    def mass_outside(self, lower, upper):
        return 0.0 if lower <= self.value <= upper else 1.0

    def __repr__(self):
        return _show(self.value)


class Uniform(Prior):
    """Every value between ``lower`` and ``upper`` equally likely."""

    def __init__(self, lower, upper):
        self.lower, self.upper = _number(lower, "lower"), _number(upper, "upper")
        if not self.lower < self.upper:
            raise ValueError(f"Uniform needs lower < upper, not "
                             f"{self.lower} and {self.upper}")

    centre = property(lambda self: 0.5 * (self.lower + self.upper))
    spread = property(lambda self: (self.upper - self.lower) / math.sqrt(12.0))

    def transform(self, u):
        return self.lower + u * (self.upper - self.lower)

    def mass_outside(self, lower, upper):
        inside = max(0.0, min(upper, self.upper) - max(lower, self.lower))
        return 1.0 - inside / (self.upper - self.lower)

    def __repr__(self):
        return f"Uniform({_show(self.lower)}, {_show(self.upper)})"


class Normal(Prior):
    """A Gaussian with the given mean and standard deviation."""

    def __init__(self, mean, sd):
        self.mean, self.sd = _number(mean, "mean"), _number(sd, "sd")
        if not self.sd > 0.0:
            raise ValueError(f"Normal needs sd > 0, not {self.sd}")

    centre = property(lambda self: self.mean)
    spread = property(lambda self: self.sd)

    def transform(self, u):
        return self.mean + self.sd * ndtri(u)

    def mass_outside(self, lower, upper):
        return float(ndtr((lower - self.mean) / self.sd)
                     + ndtr((self.mean - upper) / self.sd))

    def __repr__(self):
        return f"Normal({_show(self.mean)}, {_show(self.sd)})"


class TruncNormal(Prior):
    """A Gaussian cut off below ``lower`` and above ``upper``."""

    def __init__(self, mean, sd, lower, upper):
        self.mean, self.sd = _number(mean, "mean"), _number(sd, "sd")
        self.lower, self.upper = _number(lower, "lower"), _number(upper, "upper")
        if not self.sd > 0.0:
            raise ValueError(f"TruncNormal needs sd > 0, not {self.sd}")
        if not self.lower < self.upper:
            raise ValueError(f"TruncNormal needs lower < upper, not "
                             f"{self.lower} and {self.upper}")
        a, b = self._limits()
        if (ndtr(-a) - ndtr(-b) if a > 0 else ndtr(b) - ndtr(a)) <= 0.0:
            raise ValueError("TruncNormal's limits lie so far out in the tail "
                             "that it holds no probability; check them")

    def _limits(self):
        return (self.lower - self.mean) / self.sd, (self.upper - self.mean) / self.sd

    @property
    def centre(self):
        return min(max(self.mean, self.lower), self.upper)

    @property
    def spread(self):
        return min(self.sd, (self.upper - self.lower) / math.sqrt(12.0))

    def transform(self, u):
        a, b = self._limits()
        if a > 0.0:     # both limits above the mean: work in the upper tail
            z = -ndtri(ndtr(-a) - u * (ndtr(-a) - ndtr(-b)))
        else:
            z = ndtri(ndtr(a) + u * (ndtr(b) - ndtr(a)))
        return min(max(self.mean + self.sd * z, self.lower), self.upper)

    def mass_outside(self, lower, upper):
        lo, hi = max(lower, self.lower), min(upper, self.upper)
        if lo >= hi:
            return 1.0
        a, b = self._limits()
        whole = ndtr(b) - ndtr(a)
        inside = ndtr((hi - self.mean) / self.sd) - ndtr((lo - self.mean) / self.sd)
        return float(max(0.0, 1.0 - inside / whole))

    def __repr__(self):
        return (f"TruncNormal({_show(self.mean)}, {_show(self.sd)}, "
                f"{_show(self.lower)}, {_show(self.upper)})")


class LogUniform(Prior):
    """Flat in the logarithm between ``lower`` and ``upper`` (both > 0).

    Suits a scale whose size is unknown to within orders of magnitude, such as
    extra noise: each factor of ten is equally likely.
    """

    def __init__(self, lower, upper):
        self.lower, self.upper = _number(lower, "lower"), _number(upper, "upper")
        if not 0.0 < self.lower < self.upper:
            raise ValueError(f"LogUniform needs 0 < lower < upper, not "
                             f"{self.lower} and {self.upper}")

    centre = property(lambda self: math.sqrt(self.lower * self.upper))
    spread = property(lambda self: (self.upper - self.lower) / math.sqrt(12.0))

    def transform(self, u):
        return self.lower * (self.upper / self.lower) ** u

    def mass_outside(self, lower, upper):
        if upper <= self.lower or lower >= self.upper:
            return 1.0
        lo, hi = max(lower, self.lower), min(upper, self.upper)
        return 1.0 - math.log(hi / lo) / math.log(self.upper / self.lower)

    def __repr__(self):
        return f"LogUniform({_show(self.lower)}, {_show(self.upper)})"


def as_prior(value, name="parameter"):
    """A prior from what the user gave: a number fixes the parameter."""
    if isinstance(value, Prior):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return Fixed(value)
    raise TypeError(f"the prior for '{name}' must be a number (to fix it) or "
                    f"one of Uniform, Normal, TruncNormal, LogUniform; got "
                    f"{value!r}")
