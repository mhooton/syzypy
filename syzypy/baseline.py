"""The linear baseline: everything in the light curve that is not the eclipse."""

import numpy as np

__all__ = ["design_matrix"]


def design_matrix(time, regressors=None, time_order=0):
    """Build the baseline's columns: a constant, powers of time, regressors.

    Each regressor has its mean subtracted and is divided by its standard
    deviation. That changes only the meaning of its coefficient (the change in
    flux for a one-standard-deviation rise), not the fit. Time is measured from
    the middle of the data and scaled to run from -1 to 1, because powers of a
    raw Julian date cannot be told apart at double precision.

    Returns the matrix, one column per term, and the list of term names.
    """
    time = np.asarray(time, dtype=float)
    columns, names = [np.ones(time.size)], ["constant"]

    scaled = time - 0.5 * (time.min() + time.max())
    scaled = scaled / np.abs(scaled).max()
    for power in range(1, time_order + 1):
        columns.append(scaled**power)
        names.append("time" if power == 1 else f"time^{power}")

    for name, values in dict(regressors if regressors is not None else {}).items():
        values = np.asarray(values, dtype=float)
        if values.shape != time.shape:
            raise ValueError(f"regressor '{name}' has shape {values.shape}, "
                             f"but time has shape {time.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"regressor '{name}' contains NaN or infinity")
        spread = values.std()
        if spread <= 1e-12 * np.abs(values).max():
            raise ValueError(f"regressor '{name}' is constant, so it cannot be "
                             "told apart from the constant term")
        columns.append((values - values.mean()) / spread)
        names.append(str(name))

    return np.column_stack(columns), names
