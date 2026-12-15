"""syzypy: fit secondary eclipses of exoplanets, with linear baselines."""

from .model import eclipse_flux, visible_fraction

__version__ = "0.0.1"

__all__ = ["eclipse_flux", "visible_fraction"]
