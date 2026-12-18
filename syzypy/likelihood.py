"""The likelihood of one light curve, with its baseline integrated out.

The data are modelled as

    flux = (matrix @ w) * model + noise

where ``model`` is the transit and eclipse, the columns of ``matrix`` are the
baseline terms, ``w`` their weights, and the noise is Gaussian and independent
with the given variances. The weights have independent normal priors.

Because the flux depends linearly on the weights, the integral of the
likelihood over every possible set of weights has an exact formula: the data
are Gaussian with covariance  V + B S B^T,  where V holds the variances,
B = matrix * model and S the prior variances of the weights. The uncertainty
on the baseline is therefore carried into every other parameter, just as if
the weights had been sampled, at a fraction of the cost.

The formula is evaluated with the Woodbury identity, so the work grows with
the number of points times the square of the number of terms.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

__all__ = ["baseline_loglike", "baseline_posterior"]

_LOG_2PI = np.log(2.0 * np.pi)


def baseline_loglike(model, matrix, flux, variance, mean, sd):
    """Log-likelihood of ``flux``, integrated over the baseline weights.

    Parameters
    ----------
    model : array (n,)
        Transit and eclipse, multiplying the baseline.
    matrix : array (n, k)
        The baseline's columns.
    flux, variance : array (n,)
        The data and the variance of each point.
    mean, sd : array (k,)
        Means and standard deviations of the weights' normal priors.
    """
    columns = matrix * model[:, None]
    residual = flux - columns @ mean
    scaled = columns * sd                       # B S^(1/2)
    weighted = scaled / variance[:, None]       # V^-1 B S^(1/2)
    inner = scaled.T @ weighted
    inner.flat[:: inner.shape[0] + 1] += 1.0    # I + S^(1/2) B^T V^-1 B S^(1/2)
    try:
        lower = np.linalg.cholesky(inner)
    except np.linalg.LinAlgError:
        return -np.inf
    projected = solve_triangular(lower, weighted.T @ residual, lower=True)
    chi2 = np.sum(residual**2 / variance) - projected @ projected
    log_det = 2.0 * np.sum(np.log(np.diag(lower))) + np.sum(np.log(variance))
    return -0.5 * (chi2 + log_det + flux.size * _LOG_2PI)


def baseline_posterior(model, matrix, flux, variance, mean, sd):
    """Mean and covariance of the baseline weights, given everything else."""
    columns = matrix * model[:, None]
    weighted = columns / variance[:, None]
    precision = columns.T @ weighted + np.diag(1.0 / sd**2)
    factor = cho_factor(precision)
    centre = mean + cho_solve(factor, weighted.T @ (flux - columns @ mean))
    return centre, cho_solve(factor, np.eye(mean.size))
