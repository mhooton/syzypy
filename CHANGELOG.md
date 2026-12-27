# Changelog

## 0.1.0 (unreleased)

- Fit any number of light curves at once with `Fit`, sampled by dynesty's
  nested sampler. Results come with the Bayesian evidence.
- Transits as well as eclipses, both drawn by batman. The orbit is described
  by `rp_rs`, `b` and `a_rs` (no longer an inclination).
- Priors: a number fixes a parameter; `Uniform`, `Normal`, `TruncNormal` and
  `LogUniform` free it.
- Parameters can be shared by all light curves, by a band, or held by one
  light curve, by name: `depth`, `depth_z`, `depth_night1`.
- A free mid-eclipse offset (`dt_ecl`), an extra-noise term for each light
  curve, a quadratic ephemeris for orbital decay (`dP_dN`), and the
  light-travel delay across the orbit (`r_star`).
- The baseline weights are integrated out exactly instead of sampled, and
  reported afterwards.
- Notebook tables for light curves, fits and results; plots of the data, the
  fit, the posterior and binned residuals; the red-noise factor β.
- The Bayesian information criterion (`result.bic`), and a second fit with the
  error bars multiplied by β (`result.refit_with_beta()`).
- A trace plot (`result.plot_trace()`), and priors drawn on the corner plot.
- Replaces `fit_eclipse`, its grid in depth, and `eclipse_flux`.

## 0.0.1 (unreleased)

First version: the depth of one secondary eclipse on one night, with a linear
baseline.
