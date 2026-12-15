"""Fit one simulated eclipse and save the figure shown in the README."""

from pathlib import Path

from syzypy import fit_eclipse, simulated_eclipse

night, orbit = simulated_eclipse(depth=1500e-6)

result = fit_eclipse(
    night["time"], night["flux"], night["flux_err"],
    regressors={"airmass": night["airmass"]}, time_order=1, **orbit)

print(result.summary())
result.plot().savefig(Path(__file__).with_name("one_eclipse.png"), dpi=130)
