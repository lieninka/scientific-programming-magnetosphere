"""Physical constants and default parameters used throughout the lecture.

Everything is in SI units unless a name says otherwise.  The values are the
standard CODATA values shipped with SciPy, so the notebook and the tests use
exactly the same numbers.
"""

from scipy.constants import c, e, m_e, m_p, epsilon_0, mu_0

# ---------------------------------------------------------------------------
# Earth and its dipole field
# ---------------------------------------------------------------------------
R_E = 6.371e6          # mean Earth radius [m]
B_SURFACE = 3.12e-5    # equatorial field strength at the surface [T]
                       # (the surface field at the poles is about twice this)

# ---------------------------------------------------------------------------
# Default test particle: a proton
# ---------------------------------------------------------------------------
MASS = m_p             # [kg]
CHARGE = e             # [C]

# Convenient aliases
M_P = m_p
M_E = m_e
E_CHARGE = e
C_LIGHT = c
EPS0 = epsilon_0
MU0 = mu_0
