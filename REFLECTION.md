# Reflection

**Topic:** charged particles in the Earth's dipole field — gyration, bounce and drift, with a research outlook on the kink instability in relativistic jets.

## What was done

- **The lecture.** Ten timed sections, 60 minutes, with a SymPy derivation in every physics section, symbol tables with SI units, five numerical checks, and three audience exercises.
- **The code.** A relativistic Boris pusher, a dipole field, analytic formulas for the gyro, bounce and drift scales, and a power-law fitter for the research section. The same physics is checked in `tests/test_magnetosphere.py`.
- **The numbers.** Gyration period and radius agree with the analytic values to better than 0.2%; the magnetic moment is conserved to 5.6% over a bounce; the mirror latitude agrees with the adiabatic prediction to 0.3°; the drift period measured over 600 s (502 s) is within a factor 1.14 of the order-of-magnitude estimate (442 s).
- **The research reproduction.** The smallest size of Alves et al. (2018), Fig. 4a, rerun with WarpX 22.11: the magnetic energy drops by 78%, the particles gain 66% of it, the total energy is conserved to 0.7%, and the spectrum fits `p = 2.87 ± 0.02` against `2.78 ± 0.02` for the digitized paper curve. The initial spectrum was calibrated to the paper's Fig. 4a (0.0085 dex RMS against the loading model, about 0.08 dex against the paper curve).

## What did not work / what I could not show

- **The drift period is only measured over about one cycle.** A full drift period at 1 MeV is 502 s, which we do see; at 10 keV it is 12 hours, which we do not. The 10 keV drift is quoted from the formula, not measured.
- **The magnetic moment is conserved to 5.6%, not to machine precision.** This is physics, not a bug: at 10 keV the ratio `T_b/T_c` is about 250, so the adiabatic approximation has a finite correction. A lower-energy particle would conserve μ better but would drift too slowly to show.
- **The single-particle model has no electric field, no collisions, and a static, aligned dipole.** The real magnetosphere is tilted, compressed by the solar wind, and has a magnetotail. The lecture says so explicitly.
- **The research reproduction is at `R̄ = 3.3`, not the paper's main `R̄ ≈ 8`.** The production run needs 0.22 TB of particle memory and is prepared but not executed within this assignment. The slope agreement at 3.3 is encouraging but not a substitute for the main run.
- **An earlier initial condition was 6.7× too hot.** The fit window was filled by the thermal spectrum and the fitter returned `p ≈ 5.4`. I kept this in the lecture because the diagnosis — calibrating the initial spectrum against the paper's Fig. 4a — is the useful part, and it motivates the initial-spectrum panel.
- **The PIC-ladder and kink-slice figures are precomputed.** They cannot be rerun in a 60-minute lecture; the notebook says so and shows the saved results.

## What I would change

- **Add a second resolution for the WarpX run.** One resolution cannot separate a physical slope from a numerical one. The paper used 4–12 cells per gyroradius; we used the lowest end.
- **Measure the drift for a full period at 10 keV with a guiding-centre code.** A full-orbit Boris run would need 10⁵–10⁶ steps; a guiding-centre integrator would make the long-time behaviour cheap and would let us show several drift periods.
- **Add a tilted dipole.** A 10° tilt would show drift-shell splitting and the day–night asymmetry — the first step toward a real magnetosphere.
- **Use a real magnetic field model (IGRF/dipole + solar wind).** The analytic dipole is the right first model, but the radiation-belt environment is not axisymmetric.
- **Spend less time on the 3D rendering and more on the audience exercise.** The 3D panel is pretty but the meridional plane carries the physics; the exercise is where the audience learns.
