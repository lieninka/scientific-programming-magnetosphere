"""Physics checks for the magnetosphere lecture.

Every test compares the code with an analytic result; none of them merely
checks that a function returns an array of the right shape.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

from src.constants import B_SURFACE, CHARGE, MASS, R_E
from src.fields import (B_along_field_line, dipole_B_magnitude, dipole_field,
                        field_line_radius, mirror_latitude)
from src.invariants import (bounce_period, gyro_period, gyro_radius,
                            magnetic_moment)
from src.pushers import integrate_boris, integrate_rk45
from src.spectra import fit_power_law

QM = CHARGE / MASS


def make_initial_state(L=6.0, energy_eV=1.0e4, alpha_deg=30.0):
    """Equatorial start with a prescribed pitch angle (alpha to B)."""
    r0 = L * R_E
    pos = np.array([r0, 0.0, 0.0])
    B = dipole_field(pos)
    bhat = B / np.linalg.norm(B)
    # A unit vector perpendicular to B (in the equatorial plane here).
    e_perp = np.cross(bhat, np.array([1.0, 0.0, 0.0]))
    e_perp /= np.linalg.norm(e_perp)
    v = np.sqrt(2.0 * energy_eV * CHARGE / MASS)
    a = np.deg2rad(alpha_deg)
    vel = v * (np.cos(a) * bhat + np.sin(a) * e_perp)
    return pos, vel


def test_gyro_period_and_radius_uniform_field():
    """Boris on a uniform field must reproduce T_c and r_L."""
    B0 = 1.0e-5
    field = lambda p: np.array([0.0, 0.0, B0])
    v = 1.0e6
    pos0 = np.zeros(3)
    vel0 = np.array([v, 0.0, 0.0])

    Tc = gyro_period(B0, MASS, CHARGE)
    rL = gyro_radius(v, B0, MASS, CHARGE)
    dt = Tc / 200.0
    out = integrate_boris(field, pos0, vel0, QM, MASS, dt, 1000)

    # Period from the unwrapped gyro-phase.
    phase = np.unwrap(np.arctan2(out["vel"][:, 1], out["vel"][:, 0]))
    omega = np.polyfit(out["t"], phase, 1)[0]
    assert 2.0 * np.pi / abs(omega) == pytest.approx(Tc, rel=1e-3)

    # The guiding centre is fixed and the mean radius is r_L.  The
    # instantaneous radius wobbles by O(v dt) because positions and velocities
    # are stored half a step apart (leapfrog), so we check the mean.
    gc = pos0 + np.cross(vel0, field(pos0)) / QM / B0 ** 2
    radii = np.linalg.norm(out["pos"] - gc, axis=1)
    assert np.mean(radii) == pytest.approx(rL, rel=2e-3)

    # Energy is conserved to machine precision.
    assert np.ptp(out["energy"]) / out["energy"][0] < 1e-12


def test_boris_energy_conservation_in_dipole():
    """A static magnetic field does no work: energy must not drift."""
    pos0, vel0 = make_initial_state()
    Tc = gyro_period(B_SURFACE / 6.0 ** 3, MASS, CHARGE)
    dt = Tc / 40.0
    out = integrate_boris(dipole_field, pos0, vel0, QM, MASS, dt, int(80.0 / dt))
    assert np.max(np.abs(out["energy"] / out["energy"][0] - 1.0)) < 1e-10


def test_magnetic_moment_conserved_along_bounce():
    """mu is an adiabatic invariant: a few percent over several bounces."""
    pos0, vel0 = make_initial_state(energy_eV=1.0e4, alpha_deg=30.0)
    Tc = gyro_period(B_SURFACE / 6.0 ** 3, MASS, CHARGE)
    dt = Tc / 40.0
    out = integrate_boris(dipole_field, pos0, vel0, QM, MASS, dt, int(80.0 / dt))
    mu = out["mu"]
    assert np.max(np.abs(mu / mu[0] - 1.0)) < 0.10


def test_dipole_field_is_divergence_free():
    """Numerical div B must vanish away from the origin."""
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(20, 3))
    pts = pts / np.linalg.norm(pts, axis=1)[:, None]
    pts = pts * rng.uniform(2 * R_E, 10 * R_E, size=(20, 1))
    h = 1.0e3
    div = np.zeros(len(pts))
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        Bp = dipole_field(pts + d)[:, k]
        Bm = dipole_field(pts - d)[:, k]
        div += (Bp - Bm) / (2 * h)
    Bmag = np.linalg.norm(dipole_field(pts), axis=1)
    assert np.max(np.abs(div) / (Bmag / np.linalg.norm(pts, axis=1))) < 1e-6


def test_field_line_is_r_eq_cos_squared():
    """Integrate dr/dlambda = -2 r tan(lambda) and compare with the closed form."""
    r_eq = 6.0 * R_E
    sol = solve_ivp(lambda lam, r: -2.0 * r * np.tan(lam), (0.0, 1.0),
                    [r_eq], rtol=1e-11, atol=1.0, dense_output=True)
    for lam in np.linspace(0.1, 1.0, 5):
        assert sol.sol(lam)[0] == pytest.approx(field_line_radius(r_eq, lam),
                                                rel=1e-8)


def test_mirror_latitude_satisfies_invariant():
    """At the mirror point sin^2(alpha_eq) = B_eq / B_mirror."""
    alpha = np.deg2rad(30.0)
    lam_m = mirror_latitude(alpha)
    B_eq = 1.0  # normalised
    B_m = B_along_field_line(lam_m, B_eq)
    assert np.sin(alpha) ** 2 == pytest.approx(B_eq / B_m, rel=1e-8)


def test_bounce_period_matches_integral():
    """The simulated bounce period agrees with the analytic integral."""
    pos0, vel0 = make_initial_state(energy_eV=1.0e4, alpha_deg=30.0)
    Tc = gyro_period(B_SURFACE / 6.0 ** 3, MASS, CHARGE)
    dt = Tc / 40.0
    out = integrate_boris(dipole_field, pos0, vel0, QM, MASS, dt, int(240.0 / dt))
    r = np.linalg.norm(out["pos"], axis=1)
    # r is minimal at the two mirror points; successive minima are half a
    # bounce apart.
    peaks, _ = find_peaks(-r, distance=int(40.0 / dt))
    assert len(peaks) >= 2
    half_period = np.mean(np.diff(out["t"][peaks]))
    predicted = bounce_period(np.deg2rad(30.0), 1.0e4, 6.0, MASS, CHARGE,
                              B_SURFACE, R_E)
    assert 2.0 * half_period == pytest.approx(predicted, rel=0.15)


def test_proton_drifts_westward():
    """With B northward at the equator, a proton drifts westward (phi decreases)."""
    pos0, vel0 = make_initial_state(energy_eV=1.0e6, alpha_deg=30.0)
    Tc = gyro_period(B_SURFACE / 6.0 ** 3, MASS, CHARGE)
    dt = Tc / 10.0
    out = integrate_boris(dipole_field, pos0, vel0, QM, MASS, dt, int(100.0 / dt), record_every=10)
    phi = np.unwrap(np.arctan2(out["pos"][:, 1], out["pos"][:, 0]))
    assert phi[-1] < phi[0]


def test_power_law_fit_recovers_known_index():
    """The fitter returns p = 2.75 for a synthetic p = 2.75 spectrum."""
    eps = np.logspace(0.5, 2.0, 120)
    rng = np.random.default_rng(1)
    dnde = eps ** -2.75 * (1.0 + 0.01 * rng.normal(size=eps.size))
    res = fit_power_law(eps, dnde, 4.0, 100.0)
    assert res["p"] == pytest.approx(2.75, abs=0.05)
