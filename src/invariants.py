"""Analytic formulas and conserved quantities for single-particle motion.

These are the formulas the notebook derives with SymPy and then checks against
the numerical trajectories.
"""

import numpy as np
from scipy.constants import c, e, m_p

from .constants import B_SURFACE, R_E
from .fields import mirror_latitude

try:  # NumPy 2.0 renamed trapz; keep both versions working
    _trapezoid = np.trapezoid
except AttributeError:  # pragma: no cover
    _trapezoid = np.trapz


def kinetic_energy(v, mass):
    """Non-relativistic kinetic energy [J] for a velocity vector [m/s]."""
    return 0.5 * mass * np.dot(v, v)


def relativistic_kinetic_energy(u, mass):
    """Kinetic energy [J] from the proper velocity u = gamma v [m/s]."""
    return mass * c ** 2 * (np.sqrt(1.0 + np.dot(u, u) / c ** 2) - 1.0)


def magnetic_moment(v, B, mass):
    """First adiabatic invariant mu = m v_perp^2 / (2 B) [J/T].

    Parameters
    ----------
    v : ndarray, shape (3,)
        Velocity in m/s.
    B : ndarray, shape (3,)
        Magnetic field in tesla.
    mass : float
        Particle mass in kg.
    """
    v = np.asarray(v, dtype=float)
    B = np.asarray(B, dtype=float)
    B2 = np.dot(B, B)
    v2 = np.dot(v, v)
    v_par2 = np.dot(v, B) ** 2 / B2
    return 0.5 * mass * (v2 - v_par2) / np.sqrt(B2)


def gyro_period(B, mass, charge):
    """Cyclotron period T_c = 2 pi m / (|q| B) [s]."""
    return 2.0 * np.pi * mass / (abs(charge) * B)


def gyro_frequency(B, mass, charge):
    """Angular cyclotron frequency omega_c = |q| B / m [rad/s]."""
    return abs(charge) * B / mass


def gyro_radius(v_perp, B, mass, charge):
    """Gyroradius r_L = m v_perp / (|q| B) [m]."""
    return mass * v_perp / (abs(charge) * B)


def bounce_period(alpha_eq, energy_eV, L, mass=m_p, charge=e,
                  B0=B_SURFACE, R=R_E, n=4000):
    """Bounce period [s] from the integral T_b = 4 int ds / v_parallel.

    The field line is r = r_eq cos^2(lam); v_parallel at latitude lam is
    v sqrt(1 - B(lam)/B_mirror), with B_mirror set by the first adiabatic
    invariant.  This is the standard dipole estimate.
    """
    K = energy_eV * e
    v = np.sqrt(2.0 * K / mass)
    r_eq = L * R
    lam_m = mirror_latitude(alpha_eq)
    # Stop just before the mirror point, where v_parallel vanishes and the
    # integrand has an integrable 1/sqrt singularity.
    lam = np.linspace(0.0, lam_m * (1.0 - 1.0e-6), n)
    r = r_eq * np.cos(lam) ** 2
    dr = -2.0 * r_eq * np.cos(lam) * np.sin(lam)
    ds = np.sqrt(dr ** 2 + r ** 2)
    B_eq = B0 / L ** 3
    B = B_eq * np.sqrt(1.0 + 3.0 * np.sin(lam) ** 2) / np.cos(lam) ** 6
    B_m = B_eq / np.sin(alpha_eq) ** 2
    v_par = v * np.sqrt(np.clip(1.0 - B / B_m, 0.0, None))
    integrand = ds / np.maximum(v_par, 1e-12 * v)
    return 4.0 * _trapezoid(integrand, lam)


def drift_period_estimate(energy_eV, L, mass=m_p, charge=e,
                          B0=B_SURFACE, R=R_E):
    """Order-of-magnitude gradient-curvature drift period [s].

    Uses the equatorial grad-B drift v_d ~ (3/2) r_L v / r, which is the
    correct coefficient for a 90-degree pitch angle in a dipole.  The bounce
    average for smaller pitch angles changes the coefficient by a factor of
    order unity; the notebook compares this estimate with the measured value.
    """
    K = energy_eV * e
    v = np.sqrt(2.0 * K / mass)
    r = L * R
    B = B0 / L ** 3
    r_L = mass * v / (abs(charge) * B)
    v_d = 1.5 * r_L * v / r
    return 2.0 * np.pi * r / v_d
