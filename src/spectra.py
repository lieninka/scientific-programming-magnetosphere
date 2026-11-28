"""Power-law fitting used in the research section.

The particle spectrum of Alves et al. (2018) is a power law
``dN/deps ~ eps^-p`` over a finite window.  These helpers fit the slope in
log-log space and estimate the local slope, which is how the notebook checks
that the fitted window is a genuine power-law plateau.
"""

import numpy as np


def fit_power_law(x, y, xmin, xmax):
    """Least-squares fit of ``log y`` against ``log x`` over [xmin, xmax].

    Returns a dict with the index ``p`` (positive for a falling spectrum),
    its standard error, the number of points and the boolean mask.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (x >= xmin) & (x <= xmax) & (y > 0) & np.isfinite(y)
    if mask.sum() < 3:
        raise ValueError("Need at least three positive points in the fit window.")
    slope, cov = np.polyfit(np.log(x[mask]), np.log(y[mask]), 1, cov=True)
    return {
        "p": -slope[0],
        "p_err": float(np.sqrt(cov[0, 0])),
        "n": int(mask.sum()),
        "mask": mask,
        "intercept": float(slope[1]),
    }


def local_slope(x, y):
    """Local logarithmic slope -d ln y / d ln x (positive for a falling spectrum)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lx = np.log(x)
    ly = np.log(y)
    return -np.gradient(ly, lx)
