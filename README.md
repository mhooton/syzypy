# syzypy

Fit secondary eclipses of exoplanets, with linear baselines. Pronounced
"sizzy-pie", from *syzygy*: three bodies in a line.

**Early development.** This version does one thing: it measures the depth of
one secondary eclipse in one light curve. The interface will change.

## Install

```bash
pip install git+https://github.com/mhooton/syzypy
```

It needs only numpy and matplotlib, and nothing has to be compiled.

## Use

```python
from syzypy import fit_eclipse, simulated_eclipse

night, orbit = simulated_eclipse(depth=1500e-6)

result = fit_eclipse(
    night["time"], night["flux"], night["flux_err"],
    regressors={"airmass": night["airmass"]}, time_order=1, **orbit)

print(result.summary())
result.plot()
```

```
Eclipse depth: 1412 (+200 / -200) ppm
Baseline: constant, time, airmass
Data: 320 points, 125 of them in eclipse
Chi-squared: 268.1 for 316 degrees of freedom
```

![The simulated data and the fitted eclipse](https://raw.githubusercontent.com/mhooton/syzypy/main/examples/one_eclipse.png)

For your own data, `orbit` is replaced by `t_eclipse`, `period`, `rp_rs`,
`a_rs` and `inc`, normally taken from the planet's transits. `regressors` is a
dictionary or a table of anything you measured alongside the flux: airmass, sky
level, position on the detector.

## What it does

The model is

    flux(t) = baseline(t) × (1 + depth × visible(t))

`visible` is the fraction of the planet's disc in view, from the overlap of two
circles. `depth` is the planet's flux divided by the star's. The baseline is a
weighted sum of a constant, powers of time and your regressors.

For any one depth, the best baseline weights have an exact solution, and so
does the integral over all the weights they could have had. That leaves one
unknown, the depth, whose probability distribution is computed on a grid. The
uncertainty on the baseline is therefore included in the uncertainty on the
depth, however many regressors there are, and no sampler has to converge.

The depth is allowed to be negative. A negative depth is unphysical, but
forbidding it would push every weak or absent eclipse towards a false detection.

## What it does not do yet

- **It takes your error bars at face value.** The summary says when the scatter
  does not match them, but the uncertainty on the depth is not adjusted.
- **It assumes noise that is independent from point to point.** Correlated
  noise makes the true uncertainty larger than the one quoted.
- **The eclipse time and the orbit are held fixed**, and the orbit is circular.
- **There are no transits**, and no joint fits to several light curves.
- The planet's brightness is constant through the night, and the flux is not
  averaged over the exposure time.

Planned, roughly in order: a free mid-eclipse time and noise level, a test for
correlated noise, joint fits to several nights and instruments, depths that
vary from eclipse to eclipse, transits, and orbital decay and precession.

## Tests

`python -m pytest` checks the eclipse shape against
[`batman`](https://github.com/lkreidberg/batman), the analytic integral against
a numerical one, and the quoted uncertainties against 800 simulated nights.

## Licence

BSD 3-Clause. See `LICENSE`.
