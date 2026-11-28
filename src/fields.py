"""Magnetic-field models used in the lecture.

The main model is the Earth's dipole field.  A uniform field is included
because the gyration formula is derived and verified there first.

All positions are in metres, all fields in tesla.
"""

import numpy as np
from scipy.optimize import brentq

from .constants import B_SURFACE, R_E


def dipole_field(pos, B0=B_SURFACE, R=R_E):
    """Earth's dipole field at ``pos`` (SI units).

    The z axis points geographic north; the Earth's dipole moment points
    south, so ``m_hat = -z_hat``.  At the equator this gives B along +z
    (northward), as on the dayside of the Earth:

        B(r) = B0 (R/r)^3 [3 (m_hat . r_hat) r_hat - m_hat]

    Parameters
    ----------
    pos : array_like, shape (3,) or (N, 3)
        Position vector(s) in metres.
    B0 : float
        Equatorial field strength at the surface r = R [T].
    R : float
        Radius at which ``B0`` is defined [m].

    Returns
    -------
    ndarray, shape (3,) or (N, 3)
        Magnetic field in tesla.
    """
    p = np.atleast_2d(np.asarray(pos, dtype=float))
    r = np.linalg.norm(p, axis=1)
    rhat = p / r[:, None]
    mhat = np.array([0.0, 0.0, -1.0])  # Earth's dipole moment points south
    cos = rhat @ mhat
    B = B0 * (R / r)[:, None] ** 3 * (3.0 * cos[:, None] * rhat - mhat)
    return B[0] if np.ndim(pos) == 1 else B


def uniform_field(B_vec):
    """Return a constant-field function with the same signature as dipole_field."""
    B_vec = np.asarray(B_vec, dtype=float)

    def field(pos):
        p = np.atleast_2d(np.asarray(pos, dtype=float))
        return np.broadcast_to(B_vec, p.shape).copy()

    return field


def dipole_B_magnitude(r, lam, B0=B_SURFACE, R=R_E):
    """|B| at radius ``r`` and magnetic latitude ``lam`` (radians)."""
    return B0 * (R / r) ** 3 * np.sqrt(1.0 + 3.0 * np.sin(lam) ** 2)


def field_line_radius(r_eq, lam):
    """Radius of the dipole field line that crosses the equator at ``r_eq``."""
    return r_eq * np.cos(lam) ** 2


def B_along_field_line(lam, B_eq):
    """|B| along a dipole field line, normalised to its equatorial value."""
    return B_eq * np.sqrt(1.0 + 3.0 * np.sin(lam) ** 2) / np.cos(lam) ** 6


def mirror_latitude(alpha_eq):
    """Magnetic latitude of the mirror point for equatorial pitch angle alpha_eq.

    Uses the first adiabatic invariant (mu = const) and energy conservation:

        sin^2(alpha_eq) = B_eq / B_mirror
                        = cos^6(lam) / sqrt(1 + 3 sin^2(lam)).

    Returns the latitude in radians.  For alpha_eq -> 0 the mirror point tends
    to the magnetic pole (pi/2).
    """
    s2 = np.sin(alpha_eq) ** 2
    if s2 <= 0.0:
        return np.pi / 2
    if s2 >= 1.0:
        return 0.0

    def f(lam):
        c = np.cos(lam)
        return c ** 6 / np.sqrt(1.0 + 3.0 * np.sin(lam) ** 2) - s2

    return brentq(f, 0.0, np.pi / 2)


def dipole_gradient(pos, B0=B_SURFACE, R=R_E, step=1.0e3):
    """Numerical gradient of the dipole field magnitude, shape (N, 3)."""
    p = np.atleast_2d(np.asarray(pos, dtype=float))
    grad = np.zeros_like(p)
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = step
        bp = np.linalg.norm(dipole_field(p + dp, B0, R), axis=1)
        bm = np.linalg.norm(dipole_field(p - dp, B0, R), axis=1)
        grad[:, k] = (bp - bm) / (2.0 * step)
    return grad
