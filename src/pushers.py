"""Particle integrators: the relativistic Boris pusher and an RK45 reference.

The Boris pusher is the workhorse of particle-in-cell codes because the
magnetic rotation is exact: in a pure magnetic field the kinetic energy is
conserved to machine precision for *any* time step.  We use the same update as
in the PIC learning path (``boris.py``), here written in SI units.
"""

import numpy as np
from scipy.integrate import solve_ivp

from .constants import C_LIGHT
from .invariants import magnetic_moment, kinetic_energy


def boris_push(u, E, B, qm, dt):
    """Advance the proper velocity ``u = gamma * v`` by one Boris step.

    Parameters
    ----------
    u : ndarray, shape (3,)
        Proper velocity in m/s.
    E, B : ndarray, shape (3,)
        Electric and magnetic fields in SI units.
    qm : float
        Charge-to-mass ratio q/m in C/kg.
    dt : float
        Time step in seconds.

    Returns
    -------
    ndarray, shape (3,)
        Updated proper velocity.
    """
    u = np.asarray(u, dtype=float)
    E = np.asarray(E, dtype=float)
    B = np.asarray(B, dtype=float)

    # 1. Half of the electric kick.
    um = u + 0.5 * qm * dt * E

    # 2. Rotation vector; t is tan(theta/2) * n_hat, not the angle itself.
    gamma = np.sqrt(1.0 + np.dot(um, um) / C_LIGHT ** 2)
    t = 0.5 * qm * dt * B / gamma
    s = 2.0 * t / (1.0 + np.dot(t, t))

    # 3. Two cross products = one pure rotation (Rodrigues' formula).
    up = um + np.cross(um, t)
    uplus = um + np.cross(up, s)

    # 4. Second half of the electric kick.
    return uplus + 0.5 * qm * dt * E


def velocity_from_u(u):
    """Convert proper velocity u = gamma v to the physical velocity v."""
    return u / np.sqrt(1.0 + np.dot(u, u) / C_LIGHT ** 2)


def integrate_boris(field, pos0, vel0, qm, mass, dt, nsteps, record_every=1):
    """Integrate the Lorentz force with the Boris pusher (E = 0).

    Parameters
    ----------
    field : callable
        ``field(pos) -> B`` in tesla.
    pos0 : array_like, shape (3,)
        Initial position in metres.
    vel0 : array_like, shape (3,)
        Initial velocity in m/s.
    qm : float
        Charge-to-mass ratio in C/kg.
    mass : float
        Particle mass in kg (used for the energy and mu diagnostics).
    dt : float
        Time step in seconds.
    nsteps : int
        Number of steps.
    record_every : int
        Store every ``record_every``-th step.

    Returns
    -------
    dict
        Arrays ``t``, ``pos``, ``vel``, ``B``, ``mu``, ``energy``, ``pitch``.
    """
    pos = np.asarray(pos0, dtype=float).copy()
    vel = np.asarray(vel0, dtype=float).copy()
    gamma = 1.0 / np.sqrt(1.0 - np.dot(vel, vel) / C_LIGHT ** 2)
    u = gamma * vel

    nrec = nsteps // record_every + 1
    out = {
        "t": np.zeros(nrec),
        "pos": np.zeros((nrec, 3)),
        "vel": np.zeros((nrec, 3)),
        "B": np.zeros((nrec, 3)),
        "mu": np.zeros(nrec),
        "energy": np.zeros(nrec),
        "pitch": np.zeros(nrec),
    }

    j = 0
    for i in range(nsteps + 1):
        if i % record_every == 0:
            Bv = field(pos)
            v = velocity_from_u(u)
            Bmag = np.linalg.norm(Bv)
            vmag = np.linalg.norm(v)
            cos_pitch = np.dot(v, Bv) / (vmag * Bmag)
            out["t"][j] = i * dt
            out["pos"][j] = pos
            out["vel"][j] = v
            out["B"][j] = Bv
            out["mu"][j] = magnetic_moment(v, Bv, mass)
            out["energy"][j] = kinetic_energy(v, mass)
            out["pitch"][j] = np.degrees(np.arccos(np.clip(cos_pitch, -1, 1)))
            j += 1
        if i == nsteps:
            break
        Bv = field(pos)
        u = boris_push(u, np.zeros(3), Bv, qm, dt)
        v = velocity_from_u(u)
        pos = pos + dt * v

    for key in ("t", "pos", "vel", "B", "mu", "energy", "pitch"):
        out[key] = out[key][:j]
    return out


def integrate_rk45(field, pos0, vel0, qm, t_max, t_eval=None,
                   rtol=1e-9, atol=1e-12, max_step=np.inf):
    """Integrate the same equations with SciPy's adaptive RK45.

    The state is ``[x, y, z, vx, vy, vz]`` and the right-hand side is
    ``dx/dt = v``, ``dv/dt = (q/m) v x B``.
    """
    pos0 = np.asarray(pos0, dtype=float)
    vel0 = np.asarray(vel0, dtype=float)
    y0 = np.concatenate([pos0, vel0])

    def rhs(t, y):
        p = y[:3]
        v = y[3:]
        a = qm * np.cross(v, field(p))
        return np.concatenate([v, a])

    return solve_ivp(rhs, (0.0, t_max), y0, method="RK45", t_eval=t_eval,
                     rtol=rtol, atol=atol, max_step=max_step)
