# syzypy

Fit transits and secondary eclipses of exoplanets, with linear baselines.
Pronounced "sizzy-pie", from *syzygy*: three bodies in a line.

**Early development.** The interface may still change.

## Install

```bash
pip install git+https://github.com/mhooton/syzypy
```

It needs numpy, scipy, matplotlib, [`batman`](https://github.com/lkreidberg/batman)
for the light curves and [`dynesty`](https://github.com/joshspeagle/dynesty)
for the sampling. batman ships ready-built for Python 3.9 to 3.13; on newer
versions pip compiles it, which needs a C compiler.

## Use

```python
from syzypy import Fit, Normal, Uniform, simulated_eclipse

lc, truth = simulated_eclipse(depth=1500e-6)    # a LightCurve, and the answers

fit = Fit(lc, dict(
    t0=truth["t0"], period=truth["period"],     # numbers are held fixed
    rp_rs=truth["rp_rs"], b=truth["b"], a_rs=truth["a_rs"],
    depth=Uniform(-0.005, 0.005),               # priors are fitted
    dt_ecl=Normal(0.0, 0.005),
))
fit             # in a notebook: a table of the light curves and every prior
result = fit.run()
result          # a table of the results
result.plot()
```

```
Fitted:
  depth         1404 ± 205 ppm
  dt_ecl        1.7 ± 2.7 minutes
  sigma_night1  14 +70 / −12 ppm
...
ln Z = 1702.76 ± 0.09
night1: chi-squared 267.5 for 320 points, rms 1098 ppm
22438 likelihood calls in 2.5 s
```

![The simulated data and the fitted eclipse](https://raw.githubusercontent.com/mhooton/syzypy/main/examples/one_eclipse.png)

[`examples/eclipses.ipynb`](examples/eclipses.ipynb) goes through this and a
fit to three eclipses at once.

For your own data:

```python
from syzypy import LightCurve

night = LightCurve(time, flux, flux_err, name="night1", band="z",
                   regressors={"airmass": airmass, "sky": sky}, time_order=1)
```

`time` is in days, normally BJD_TDB, in the same system as `t0`. Data read from
FITS tables can be passed directly.

## The model

    flux(t) = baseline(t) × (transit(t) + depth × visible(t))

`transit` is the starlight left when the planet crosses the star, with
quadratic limb darkening. `visible` is the fraction of the planet's disc in
view: 0 in mid-eclipse, 1 well away from it. Both come from batman, for a
circular orbit. The baseline is a weighted sum of a constant, powers of time
and the regressors.

Transits and eclipses follow a quadratic ephemeris. Transit N happens at

    t0 + N × period + ½ N² × dP_dN

and eclipses half an orbit later, plus the light-travel time across the orbit,
2a sin(i)/c, plus `dt_ecl`.

## Parameters

| Name | Meaning | Default |
|---|---|---|
| `t0` | mid-transit time at epoch 0 (days) | required |
| `period` | orbital period at epoch 0 (days) | required |
| `dP_dN` | change in period per orbit (days) | 0 |
| `rp_rs` | planet radius / star radius | required |
| `b` | impact parameter | required |
| `a_rs` | orbital radius / star radius | required |
| `r_star` | star's radius in R☉, for the light-travel delay | delay left out |
| `depth` | eclipse depth: planet's flux / star's flux | needed for eclipses |
| `dt_ecl` | eclipse time minus the time the transits predict (days) | 0 |
| `q1`, `q2` | limb darkening (Kipping 2013) | needed for transits |
| `sigma` | extra noise, added in quadrature to the error bars | free, log-uniform |

The last five can differ between light curves. `depth` applies to every light
curve, `depth_z` to those in band `z`, and `depth_night1` to the light curve
named `night1`; the most specific one given is used. One shared depth, one per
band, or one per eclipse are therefore a matter of naming.

Each parameter takes a number, which fixes it, or a prior: `Uniform(lower,
upper)`, `Normal(mean, sd)`, `TruncNormal(mean, sd, lower, upper)` or
`LogUniform(lower, upper)`. Priors that reach impossible values, names that
are misspelt or that no light curve uses, and transits without limb
darkening are reported before anything runs.

## The baseline is integrated, not sampled

For a given transit and eclipse, the flux is linear in the baseline weights.
With normal priors on the weights, the likelihood can be integrated over every
possible set of weights exactly, so the sampler never has to explore them. The
baseline's uncertainty is still carried into every other parameter. On a
simulated night, the depth's uncertainty came out at 199 ppm this way and at
200 ppm with every weight sampled, against 84 ppm if the baseline were frozen
at its best fit. The weights are reported all the same, drawn from their exact
distribution for each posterior sample.

By default the constant has a wide prior around the median flux, and every
other weight a prior centred on zero with a width of 1% of the flux per
standard deviation of its regressor (or across half the light curve, for
time).
Set your own as `"night1:airmass": Normal(0, 0.005)`. Their widths affect the
evidence, ln Z, which is what to compare when choosing between baselines.

## What comes back

`fit.run()` samples the posterior with dynesty and returns a `Result`:

- `result.samples`: every free parameter, derived quantities (inclination,
  transit duration, stellar density, dP/dt, u1 and u2, mid-eclipse times) and
  the baseline weights;
- `result.log_evidence` and its uncertainty, and `result.bic`;
- `result.curves`: for each light curve, the best fit, residuals,
  chi-squared and β, the factor by which binned residuals exceed white noise
  on 5 to 30 minute scales (Winn et al. 2008);
- `result.plot()`, the data and the fit; `result.plot_trace()`, the sampler's
  path from the prior to the posterior; `result.plot_corner()`, pairs of
  parameters; `result.plot_noise()`, binned residuals; and
  `result.to_csv(path)`. The trace and corner plots draw each prior over its
  posterior.

## Correlated noise

When β is well above 1, the uncertainties are too small.
`result.refit_with_beta()` multiplies every error bar by β and fits again.
Multiplying `flux_err` by β yourself changes nothing while `sigma` is free,
because `sigma` shrinks to compensate: use the whole noise,
`beta * sqrt(variance)` from `result.curves`, and fix `sigma=0`.

For the same reason, don't compare models with χ² + k ln N while `sigma` is
free. It keeps χ² close to the number of points for every model. `result.bic`
uses the likelihood instead.

## What it does not do yet

- Orbits are circular.
- Correlated noise is measured (β, `plot_noise`) but not modelled.
- The planet's brightness is constant through a light curve: no phase curve.
- The flux is not averaged over the exposure time.

Planned: eccentric and precessing orbits, and models of correlated noise.

## Tests

`python -m pytest` checks batman's eclipses against independent geometry, the
integrated likelihood against direct integration, the sampled posterior and
evidence of a one-parameter problem against numerical integration, the
uncertainties on simulated nights whose error bars are wrong, and the
recovery of separate depths, orbital decay and a transit's shape.

## Licence

BSD 3-Clause. See `LICENSE`. batman, which syzypy calls, is GPLv3.
