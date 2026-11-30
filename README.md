# Charged Particles in the Earth's Dipole Field: Gyration, Bounce and Drift

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lieninka/scientific-programming-magnetosphere/blob/main/lecture.ipynb)

**Final assignment, Scientific Programming for Physics: one-hour notebook lecture.**

## Summary

I simulate a proton trapped in the Earth's dipole field and build the whole chain from the Lorentz force to a verified numerical trajectory:

- **Physics with units.** Every formula is introduced with a symbol table giving the meaning and the SI unit of each quantity: the Lorentz force, cyclotron frequency, gyroradius, magnetic moment, dipole field, mirror points and gradient-curvature drift.
- **Derivations with SymPy.** The gyration orbit, the magnetic moment, the dipole field line, the divergence and curl of the dipole, the mirror-latitude equation and the Boris rotation are all derived or checked symbolically in the notebook.
- **A pusher built from scratch.** The relativistic Boris step is implemented in `src/pushers.py`; the notebook shows that the magnetic rotation preserves `|u|` exactly, and compares it with `scipy.integrate.solve_ivp` (RK45).
- **Five physics checks.** Gyration period and radius, energy conservation, magnetic-moment conservation, the dipole field-line shape, and the mirror latitude are checked against analytic results in the notebook and in `pytest`.
- **A research outlook.** The last section connects the single-particle physics to a research reproduction: the kink instability in relativistic jets (Alves, Zrake & Fiuza 2018). I reran the smallest size of their Fig. 4a with WarpX 22.11 and reproduced the power-law slope and the energy transfer.

The lecture is built as **10 timed sections (60 min)**, with an audience exercise (easy / medium / stretch) and a solutions notebook.

**Route:** analytic/textbook reproduction, plus reproduction of a published research result (Alves et al. 2018).

## How to run

**Colab (recommended):** click the badge above, then *Runtime → Run all*. The first cell clones this repository and checks the packages. The whole notebook runs in about one minute on a free CPU.

**Locally:**

```bash
git clone https://github.com/lieninka/scientific-programming-magnetosphere.git
cd scientific-programming-magnetosphere
pip install -r requirements.txt
jupyter notebook lecture.ipynb        # then Run all
python -m pytest -q tests             # the same physics checks
```

No absolute paths, no manual steps. Two energies are used: 10 keV for the bounce and magnetic-moment demo, 1 MeV for the drift demo. The choice is explained in section 3; both are integrated with the same code.

## Physics checks

The notebook prints a table and stops with an `assert` if a check fails. The same checks are in `tests/test_magnetosphere.py`.

| # | check | result |
|---|---|---|
| 1 | gyration period and radius against $T_c=2\pi m/(qB)$ and $r_L=mv_\perp/(qB)$ | $<0.2\%$ |
| 2 | energy conservation in a static dipole (Boris) | $6.7\times10^{-15}$ |
| 3 | magnetic moment along a bounce | $5.6\%$ |
| 4 | field line $r=r_{\rm eq}\cos^2\lambda$ | $1.9\times10^{-9}$ |
| 5 | mirror latitude from $\sin^2\alpha=B_{\rm eq}/B_m$ | $0.3^\circ$ |

## The research section

Section 8 has three parts:

1. **The PIC ladder.** Our learning path from a single Boris step to a self-consistent 1D3V PIC code, with the validation criterion of each level: vacuum wave, plasma dispersion ($\omega^2=\omega_{pe}^2+c^2k^2$), Gauss law ($\|\nabla\cdot E-\rho\|/\|\rho\|=1.6\times10^{-13}$), two-stream growth rate (max error 2.7%), and energy conservation. These runs take minutes to hours; the figure `figures/pic_ladder.png` is precomputed and included for the lecture.
2. **The Alves et al. (2018) result.** A magnetized plasma column with $\sigma=1$–$10$ develops the kink instability; the induced field $\mathbf E=-\mathbf v\times\mathbf B$ produces a power-law spectrum with $p=2.75$, about 50% of the magnetic energy going into nonthermal particles, and a maximum energy gain $\Delta\varepsilon_{\rm max}\approx1.9\,eB_0R_c$.
3. **Our reproduction.** A WarpX 22.11 run at $\bar R=3.3$ (304×304×152, 2.25×10⁸ macroparticles): the magnetic energy drops by 78%, the particles gain 66% of it, the total energy is conserved to 0.7%, and the final spectrum fits $p=2.87\pm0.02$ over 18–109 $m_ec^2$, compared with $2.78\pm0.02$ for the digitized paper curve at the same size. The initial spectrum is calibrated to the paper's Fig. 4a.

**Status and limitations.** This is the smallest size in the paper's scan, not the main $\bar R\approx8$ run; one resolution, one realization; no convergence study yet. The next step is a production run at $\bar R=8.3$ (0.22 TB, about 4–10 A100-hours). An earlier initial condition was 6.7× too hot and returned $p\approx5.4$; that diagnosis is part of the story in section 8.4.

## Files

| file | content |
|---|---|
| `lecture.ipynb` | the lecture notebook (outputs cleared) |
| `lecture_executed.html` | the same notebook with all outputs (backup, for people without Python) |
| `lecture_zh.ipynb` | Chinese notes version: same code, Chinese explanations and teaching notes |
| `solutions.ipynb` | solutions of the audience exercises |
| `src/constants.py` | physical constants and Earth parameters |
| `src/fields.py` | dipole field, field lines, mirror latitude |
| `src/pushers.py` | relativistic Boris pusher and RK45 cross-check |
| `src/invariants.py` | magnetic moment, gyro/bounce/drift formulas |
| `src/spectra.py` | power-law fitting for the research section |
| `tests/test_magnetosphere.py` | pytest checks (the same physics as the notebook) |
| `data/` | reduced diagnostics of the WarpX run and digitized paper curves |
| `figures/` | original schematics (L-shells, dipole coordinates, Yee grid + leapfrog, Rodrigues), Boris–RK45 comparison, PIC-ladder and kink-slice figures, two animations; `make_figures.py` regenerates them |
| `papers/Alves2018_kink_acceleration_bilingual.pdf` | the paper being reproduced (bilingual copy) |
| `requirements.txt` | numpy, scipy, matplotlib, sympy, jupyter, pytest |
| `REFLECTION.md` | one-page reflection |

## Sources and licences

- W. Baumjohann and R. A. Treumann, *Basic Space Plasma Physics*, Imperial College Press (1996): single-particle motion, adiabatic invariants.
- M. G. Kivelson and C. T. Russell (eds.), *Introduction to Space Physics*, Cambridge University Press (1995): radiation belts, ring current.
- 涂传诒 et al., *日地空间物理学* (2nd ed.), Science Press (2020). The PDF is **not** redistributed here for copyright reasons; for a copy, contact **lie.ninka520@gmail.com**.
- E. P. Alves, J. Zrake and F. Fiuza, *Efficient Nonthermal Particle Acceleration by the Kink Instability in Relativistic Jets*, Phys. Rev. Lett. 121, 245101 (2018), arXiv:1810.05154. A bilingual copy is included in `papers/`; the digitized curves in `data/alves_paper_fig4a_*.csv` and `data/alves_paper_fig2a.csv` were extracted from the published figures for comparison.
- The Boris pusher follows the standard algorithm of J. P. Boris (1970) and the presentation in Birdsall & Langdon, *Plasma Physics via Computer Simulation* (1991). The code in `src/pushers.py` was written for this project.
- The new code and text in this repository are under the MIT licence (see `LICENSE`).

## AI assistant declaration

I used the AI assistant **Claude (Anthropic)** for this project:

- **Structure and text:** planning the 60-minute lecture, drafting the explanations and symbol tables, and the first version of this README and `REFLECTION.md`.
- **Code:** drafting `src/fields.py`, `src/pushers.py`, `src/invariants.py`, `src/spectra.py`, the tests, and the notebook cells.
- **Research section:** help with the analysis scripts and figures of the WarpX reproduction (the runs themselves were prepared and executed by me on the cluster).

I read every cell, ran the notebook from top to bottom, checked the printed numbers against the analytic formulas, and I am responsible for the submission.
