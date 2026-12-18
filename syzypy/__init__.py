"""syzypy: fit transits and secondary eclipses of exoplanets."""

__version__ = "0.1.0.dev0"

from .data import LightCurve
from .model import light_curve_model
from .priors import Fixed, LogUniform, Normal, TruncNormal, Uniform

__all__ = ["LightCurve", "light_curve_model",
           "Fixed", "Uniform", "Normal", "TruncNormal", "LogUniform"]
