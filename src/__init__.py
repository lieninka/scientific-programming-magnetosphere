"""Single-particle motion in the Earth's dipole field.

Modules
-------
constants : physical constants and Earth parameters
fields    : dipole field, field lines, mirror latitude
pushers   : Boris pusher and RK45 reference integrator
invariants: magnetic moment, gyro/bounce/drift formulas
spectra   : power-law fitting for the research section
"""

from .constants import B_SURFACE, CHARGE, MASS, R_E
from .fields import dipole_field, field_line_radius, mirror_latitude
from .invariants import (bounce_period, drift_period_estimate, gyro_period,
                         gyro_radius, magnetic_moment)
from .pushers import boris_push, integrate_boris, integrate_rk45

__all__ = [
    "B_SURFACE",
    "CHARGE",
    "MASS",
    "R_E",
    "dipole_field",
    "field_line_radius",
    "mirror_latitude",
    "bounce_period",
    "drift_period_estimate",
    "gyro_period",
    "gyro_radius",
    "magnetic_moment",
    "boris_push",
    "integrate_boris",
    "integrate_rk45",
]
