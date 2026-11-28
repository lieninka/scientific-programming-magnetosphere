"""Illustrations for the magnetosphere lecture (English labels, DejaVu Sans, white background).

Usage (from this folder or anywhere):
    python make_figures.py                 # compute data once (cached in figure_data.npz), draw everything
    python make_figures.py --only lshells coords yee rodrigues boris traj drift
    python make_figures.py --recompute     # rerun the particle integrations

Outputs in this folder:
    magnetosphere_Lshells.png, dipole_coordinates.png, yee_grid_pic.png,
    rodrigues_rotation.png, boris_vs_rk45.png, trajectory_3d.gif, drift_phase.gif

Data come from the repository's own code (src/fields.py, src/pushers.py) with the
lecture's parameters: L = 6, alpha_eq = 30 deg; 10 keV with dt = Tc/40 (section 6.1),
1 MeV with dt = Tc/10 (section 6.3); uniform-field test of section 4.4 for the energy plot.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib import animation                                   # noqa: E402
from matplotlib.patches import (Arc, Circle, FancyArrowPatch,       # noqa: E402
                                FancyBboxPatch)
from mpl_toolkits.mplot3d import proj3d                            # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scipy.constants import e                                      # noqa: E402
from src.constants import B_SURFACE, CHARGE, MASS, R_E             # noqa: E402
from src.fields import dipole_field                                # noqa: E402
from src.invariants import gyro_period                             # noqa: E402
from src.pushers import integrate_boris, integrate_rk45            # noqa: E402

# ---- restrained palette: Earth blue, field-line grey, one accent ------------------
EARTH = "#2f6db5"
EARTH_FILL = "#dbe8f6"
GREY = "0.62"
GREY_DARK = "0.35"
INK = "0.12"
ACCENT = "#b8322a"
ACCENT2 = "#c7801f"
DPI = 180

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "axes.labelsize": 14, "axes.titlesize": 16, "legend.fontsize": 11,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})

L_SHELL = 6.0
B_EQ = B_SURFACE / L_SHELL ** 3
TC = gyro_period(B_EQ, MASS, CHARGE)


def initial_state(L=6.0, energy_eV=1e4, alpha_deg=30.0):
    """Same start as the lecture: equator of the L shell, pitch angle alpha to the local field."""
    pos = np.array([L * R_E, 0.0, 0.0])
    B = dipole_field(pos)
    bhat = B / np.linalg.norm(B)
    e_perp = np.cross(bhat, np.array([1.0, 0.0, 0.0]))
    e_perp /= np.linalg.norm(e_perp)
    v = np.sqrt(2.0 * energy_eV * e / MASS)
    a = np.deg2rad(alpha_deg)
    return pos, v * (np.cos(a) * bhat + np.sin(a) * e_perp)


def field_line(L, n=600, lam_max=None):
    """(x, z) in units of R_E of the dipole line r = L cos^2(lambda), cut at the surface."""
    lm = np.arccos(np.sqrt(1.0 / L)) if lam_max is None else lam_max
    lam = np.linspace(-lm, lm, n)
    r = L * np.cos(lam) ** 2
    return r * np.cos(lam), r * np.sin(lam)


# =================================== data ===========================================
def compute(path):
    out = {}
    p0, v0 = initial_state(L_SHELL, 1e4, 30.0)                      # section 6.1
    dt = TC / 40.0
    b = integrate_boris(dipole_field, p0, v0, CHARGE / MASS, MASS, dt, int(160.0 / dt), record_every=2)
    out["traj_t"], out["traj_pos"] = b["t"], b["pos"] / R_E
    p0, v0 = initial_state(L_SHELL, 1e6, 30.0)                      # section 6.3
    dt = TC / 10.0
    d = integrate_boris(dipole_field, p0, v0, CHARGE / MASS, MASS, dt, int(600.0 / dt), record_every=10)
    out["drift_t"], out["drift_pos"] = d["t"], d["pos"] / R_E
    Bt, vt = 1.0e-5, 1.0e6                                           # section 4.4
    f = lambda p: np.array([0.0, 0.0, Bt])                           # noqa: E731
    Tct = gyro_period(Bt, MASS, CHARGE)
    for ratio in (10, 100):
        dtt = Tct / ratio
        o = integrate_boris(f, np.zeros(3), np.array([vt, 0.0, 0.0]), CHARGE / MASS, MASS, dtt,
                            int(20 * Tct / dtt))
        out[f"boris{ratio}_t"] = o["t"] / Tct
        out[f"boris{ratio}_err"] = np.abs(o["energy"] / o["energy"][0] - 1.0)
        out[f"boris{ratio}_n"] = len(o["t"]) - 1
    for k, rtol in (("rk6", 1e-6), ("rk9", 1e-9)):
        te = np.linspace(0.0, 20 * Tct, 2001)
        sol = integrate_rk45(f, np.zeros(3), np.array([vt, 0.0, 0.0]), CHARGE / MASS, 20 * Tct,
                             t_eval=te, rtol=rtol, atol=1e-12)
        E = np.sum(sol.y[3:] ** 2, axis=0)
        out[f"{k}_t"], out[f"{k}_err"], out[f"{k}_nfev"] = sol.t / Tct, np.abs(E / E[0] - 1.0), sol.nfev
    np.savez_compressed(path, **out)
    return dict(np.load(path))


# ============================ 1. L-shells and belts ==================================
def fig_lshells(D):
    fig, ax = plt.subplots(figsize=(10.4, 5.7))
    # radiation belts: soft shading in (L, lambda), drawn as RGBA images under the lines
    x = np.linspace(-9.5, 9.5, 900)
    z = np.linspace(-4.6, 4.6, 440)
    X, Z = np.meshgrid(x, z)
    r = np.hypot(X, Z)
    lam = np.arctan2(Z, np.abs(X))
    Lmap = r / np.maximum(np.cos(lam) ** 2, 1e-9)
    inside = r >= 1.0
    for Lc, w, lw_deg, col, amax in ((1.6, 0.32, 22, ACCENT2, 0.42), (4.6, 1.05, 30, EARTH, 0.30)):
        I = np.exp(-((Lmap - Lc) / w) ** 2) * np.exp(-(np.degrees(lam) / lw_deg) ** 2) * inside
        rgba = np.zeros(I.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(col)
        rgba[..., 3] = amax * I
        ax.imshow(rgba, extent=(x[0], x[-1], z[0], z[-1]), origin="lower", zorder=0, interpolation="bilinear")
    for Lv in np.arange(1.5, 10.01, 0.5):                            # background lines
        xs, zs = field_line(Lv)
        for sgn in (1, -1):
            ax.plot(sgn * xs, zs, color="0.86", lw=0.5, zorder=1)
    for Lv in (2, 4, 6, 8):
        xs, zs = field_line(Lv)
        col, lw = (ACCENT, 1.8) if Lv == 6 else (GREY_DARK, 1.0)
        for sgn in (1, -1):
            ax.plot(sgn * xs, zs, color=col, lw=lw, zorder=3)
        ax.text(Lv + 0.08, 0.12, f"L={Lv}", fontsize=11, color=col, ha="left", va="bottom", zorder=5)
    ax.add_patch(Circle((0, 0), 1.0, fc=EARTH_FILL, ec=EARTH, lw=1.3, zorder=4))
    ax.text(0, 0, "Earth", ha="center", va="center", fontsize=11, color=EARTH, zorder=5)
    ax.axhline(0, color=GREY, lw=0.8, ls=(0, (5, 4)), zorder=2)
    ax.plot([0, 0], [-4.45, 4.45], color=GREY, lw=0.8, ls=(0, (1.5, 3)), zorder=2)
    lbl = dict(fc="white", ec="none", pad=1.5, alpha=0.85)
    ax.text(0.15, 4.2, "dipole axis", fontsize=10.5, color=GREY_DARK, ha="left", bbox=lbl, zorder=6)
    ax.text(-9.3, 0.12, "magnetic equator", fontsize=10.5, color=GREY_DARK, ha="left", va="bottom",
            bbox=lbl, zorder=6)
    ax.add_patch(FancyArrowPatch((0, -0.5), (6, -0.5), arrowstyle="<->", mutation_scale=11,
                                 color=ACCENT, lw=1.1, zorder=6))
    ax.text(3.0, -0.68, r"$r_{\rm eq}=L\,R_E=6\,R_E$", color=ACCENT, ha="center", va="top", fontsize=12.5,
            bbox=lbl, zorder=6)
    lam25 = np.deg2rad(25.0)
    p25 = 6 * np.cos(lam25) ** 2 * np.array([np.cos(lam25), np.sin(lam25)])
    ax.annotate(r"field line $r=L\,R_E\cos^2\lambda$", xy=p25, xytext=(6.0, 3.55), color=ACCENT, fontsize=12,
                ha="left", va="center", bbox=lbl, zorder=7,
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.8, shrinkA=2, shrinkB=1))
    ax.annotate("inner belt", xy=(-1.6, -0.35), xytext=(-3.9, -3.2), color=ACCENT2, fontsize=11.5, ha="center",
                bbox=lbl, zorder=7, arrowprops=dict(arrowstyle="-", color=ACCENT2, lw=0.8, shrinkB=1))
    ax.annotate("outer belt", xy=(-4.6, -1.0), xytext=(-7.3, -3.2), color=EARTH, fontsize=11.5, ha="center",
                bbox=lbl, zorder=7, arrowprops=dict(arrowstyle="-", color=EARTH, lw=0.8, shrinkB=1))
    ax.set(xlim=(-9.5, 9.5), ylim=(-4.6, 4.6), xlabel=r"$x\ /\ R_E$", ylabel=r"$z\ /\ R_E$",
           title="Dipole field lines, L-shells and the radiation belts")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(HERE / "magnetosphere_Lshells.png", dpi=DPI)
    plt.close(fig)


# ============================ 2. dipole coordinates ==================================
def fig_coords(D):
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    L, lamP = 4.0, np.deg2rad(25.0)
    xs, zs = field_line(L)
    ax.plot(xs, zs, color=GREY_DARK, lw=1.3)
    ax.add_patch(Circle((0, 0), 1.0, fc=EARTH_FILL, ec=EARTH, lw=1.3, zorder=3))
    ax.text(0, -0.45, "Earth", ha="center", fontsize=10.5, color=EARTH, zorder=4)
    ax.axhline(0, color=GREY, lw=0.8, ls=(0, (5, 4)))
    ax.plot([0, 0], [-1.85, 2.8], color=GREY, lw=0.8, ls=(0, (1.5, 3)))
    ax.text(0.1, 2.62, r"dipole axis ($z$)", fontsize=11, color=GREY_DARK)
    ax.text(9.3, -0.07, "magnetic equator", fontsize=11, color=GREY_DARK, ha="right", va="top")
    ax.plot(0, 0, "o", color=INK, ms=4, zorder=5)
    ax.text(-0.1, 0.08, "O", fontsize=12, ha="right", va="bottom", color=INK, zorder=5)
    rP = L * np.cos(lamP) ** 2
    rh = np.array([np.cos(lamP), np.sin(lamP)])
    lh = np.array([-np.sin(lamP), np.cos(lamP)])
    P = rP * rh
    ax.plot([0, P[0]], [0, P[1]], color=INK, lw=1.2, zorder=4)
    ax.text(0.55 * P[0] - 0.05, 0.55 * P[1] + 0.1, r"$r$", fontsize=14, ha="right", color=INK)
    # coordinate lines through P: radial line (r increases) and the arc r = const (lambda increases)
    ext = P + 0.85 * rh
    ax.add_patch(FancyArrowPatch(P, ext, arrowstyle="-|>", mutation_scale=10, color=GREY, lw=0.9,
                                 ls=(0, (2, 2))))
    ax.text(*(ext + (0.05, -0.05)), r"$r$ increases", fontsize=10.5, color=GREY_DARK, va="top")
    lam_arc = np.linspace(np.deg2rad(12), np.deg2rad(41), 80)
    ax.plot(rP * np.cos(lam_arc[:-4]), rP * np.sin(lam_arc[:-4]), color=GREY, lw=0.9, ls=(0, (2, 2)))
    ax.add_patch(FancyArrowPatch((rP * np.cos(lam_arc[-5]), rP * np.sin(lam_arc[-5])),
                                 (rP * np.cos(lam_arc[-1]), rP * np.sin(lam_arc[-1])),
                                 arrowstyle="-|>", mutation_scale=10, color=GREY, lw=0.9))
    ax.text(rP * np.cos(lam_arc[-1]) - 0.08, rP * np.sin(lam_arc[-1]) + 0.05, r"$\lambda$ increases",
            fontsize=10.5, color=GREY_DARK, ha="right", va="bottom")
    ax.add_patch(Arc((0, 0), 2.9, 2.9, theta1=0, theta2=np.degrees(lamP), color=INK, lw=1.0, zorder=5))
    ax.text(1.62 * np.cos(lamP / 2), 1.62 * np.sin(lamP / 2), r"$\lambda$", fontsize=14, color=INK,
            va="center")
    ax.plot(L, 0, "o", color=GREY_DARK, ms=4)
    ax.add_patch(FancyArrowPatch((0, -0.32), (L, -0.32), arrowstyle="<->", mutation_scale=11,
                                 color=GREY_DARK, lw=1.0, zorder=5))
    ax.text(2.45, -0.4, r"$r_{\rm eq}=L\,R_E$", fontsize=12.5, ha="center", va="top", color=GREY_DARK)
    ax.text(3.3, -1.42, r"$r=r_{\rm eq}\cos^2\lambda$", fontsize=13, color=GREY_DARK, va="center")
    # field components at P (m_hat = -z_hat: B points north at the equator)
    s = 1.25
    Br, Bl = -2 * np.sin(lamP), np.cos(lamP)
    pr, pl, pB = P + s * Br * rh, P + s * Bl * lh, P + s * (Br * rh + Bl * lh)
    for a, b in ((pr, pB), (pl, pB)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=GREY, lw=0.8, ls=(0, (2, 2)))
    ax.add_patch(FancyArrowPatch(P, pr, arrowstyle="-|>", mutation_scale=14, color=EARTH, lw=1.6, zorder=7))
    ax.add_patch(FancyArrowPatch(P, pl, arrowstyle="-|>", mutation_scale=14, color=EARTH, lw=1.6, zorder=7))
    ax.add_patch(FancyArrowPatch(P, pB, arrowstyle="-|>", mutation_scale=16, color=ACCENT, lw=2.0, zorder=8))
    ax.plot(*P, "o", color=INK, ms=5, zorder=9)
    ax.text(P[0] + 0.12, P[1] - 0.05, "P", fontsize=12, ha="left", va="top", color=INK)
    ax.text(*(pr + (0.02, -0.12)), r"$B_r$", fontsize=13, color=EARTH, ha="left", va="top")
    ax.text(*(pl + (0.08, 0.0)), r"$B_\lambda$", fontsize=13, color=EARTH, ha="left")
    ax.text(*(pB + (-0.1, 0.05)), r"$\mathbf{B}$", fontsize=14, color=ACCENT, ha="right")
    box = ("$B_r=-2B_0\\,(R_E/r)^3\\sin\\lambda$\n"
           "$B_\\lambda=B_0\\,(R_E/r)^3\\cos\\lambda$\n"
           "$|\\mathbf{B}|=B_0\\,(R_E/r)^3\\sqrt{1+3\\sin^2\\lambda}$")
    ax.text(5.1, 2.7, box, fontsize=12.5, va="top", ha="left", linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="0.8", lw=0.8))
    ax.text(5.1, 1.05, r"$B_r$ along $\hat{r}$, $B_\lambda$ along $\hat{\lambda}$ (northward);" "\n"
            r"$\mathbf{B}$ is tangent to the field line." "\n" r"$B_0=3.12\times10^{-5}$ T at $r=R_E$.",
            fontsize=11, color=GREY_DARK, va="top", linespacing=1.5)
    ax.set(xlim=(-1.4, 9.6), ylim=(-1.85, 2.85), xlabel=r"$x\ /\ R_E$", ylabel=r"$z\ /\ R_E$",
           title=r"Dipole coordinates $(r,\lambda)$ and field components")
    ax.set_aspect("equal")
    fig.savefig(HERE / "dipole_coordinates.png", dpi=DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =============================== 3. Yee grid + PIC ===================================
def fig_yee(D):
    """(a) One Yee cell: E and J along the edges at their midpoints (red), B normal to the faces at
    their centres (blue); macro-particles deposit J onto the edges and gather B from the faces.
    (b) Leapfrog in time: E and x at integer steps n; J, B and v at half steps n +- 1/2."""
    fig = plt.figure(figsize=(16, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.2])

    # ---------------- (a) one Yee cell ----------------
    ax = fig.add_subplot(gs[0], projection="3d", proj_type="ortho")
    ax.view_init(elev=22, azim=-58)
    ax.computed_zorder = False
    unit = np.eye(3)
    hidden = np.array([0.0, 1.0, 0.0])                       # the corner facing away from the viewer
    corners = [np.array(c, float) for c in np.ndindex(2, 2, 2)]
    for a in corners:
        for c in corners:
            if np.abs(a - c).sum() == 1 and tuple(a) < tuple(c):
                back = np.allclose(a, hidden) or np.allclose(c, hidden)
                ax.plot(*np.c_[a, c], color="0.72" if back else "0.35", lw=0.9 if back else 1.3,
                        ls=(0, (3, 3)) if back else "-", zorder=1)
    for d in range(3):                                       # E and J along each edge, at its midpoint
        o1, o2 = [k for k in range(3) if k != d]
        for p in (0, 1):
            for q in (0, 1):
                m = 0.5 * unit[d] + p * unit[o1] + q * unit[o2]
                if np.allclose(np.delete(m, d), np.delete(hidden, d)):
                    continue                                 # the three edges through the hidden corner
                ax.add_artist(Arrow3D(m - 0.14 * unit[d], m + 0.14 * unit[d], arrowstyle="-|>",
                                      mutation_scale=13, color=ACCENT, lw=2.0, zorder=3))
    ax.text(0.62, 1.0, 1.08, r"$E_x,\ J_x$", fontsize=15, color=ACCENT, ha="left", va="bottom")
    ax.text(-0.05, 0.5, 1.1, r"$E_y,\ J_y$", fontsize=15, color=ACCENT, ha="right", va="bottom")
    ax.text(-0.08, 0.0, 0.5, r"$E_z,\ J_z$", fontsize=15, color=ACCENT, ha="right", va="center")
    face = [np.array([1.0, 0.5, 0.5]), np.array([0.5, 0.0, 0.5]), np.array([0.5, 0.5, 1.0])]
    for d, c in enumerate(face):                             # B normal to each visible face, at its centre
        ax.scatter(*c, s=22, color=EARTH, depthshade=False, zorder=3)
        ax.add_artist(Arrow3D(c, c + 0.25 * unit[d], arrowstyle="-|>", mutation_scale=14, color=EARTH, lw=2.0,
                              zorder=3))
    ax.text(1.3, 0.5, 0.5, r"$B_x$", fontsize=15, color=EARTH, ha="left", va="center")
    ax.text(0.4, 0.0, 0.5, r"$B_y$", fontsize=15, color=EARTH, ha="right", va="center")
    ax.text(0.5, 0.5, 1.3, r"$B_z$", fontsize=15, color=EARTH, ha="center", va="bottom")
    # P2 sits at the cell centre (the clearest spot in this view); the transfer arrows are curved so
    # they do not read as continuations of the straight field-component arrows
    P1, P2, P3 = np.array([0.62, 0.25, 0.3]), np.array([0.5, 0.5, 0.5]), np.array([0.25, 0.3, 0.7])
    for tgt in (0.5 * unit[0], unit[0] + 0.5 * unit[2], unit[0] + 0.5 * unit[1]):   # deposit -> J on edges
        ax.add_artist(Arrow3D(P1, tgt, arrowstyle="-|>", mutation_scale=12, color=ACCENT, lw=1.3,
                              ls=(0, (4, 2)), shrinkA=6, shrinkB=3, zorder=2,
                              connectionstyle="arc3,rad=0.2"))
    for c in (face[0], face[2]):                                                   # gather B -> particle
        ax.add_artist(Arrow3D(c, P2, arrowstyle="-|>", mutation_scale=12, color=EARTH, lw=1.3,
                              ls=(0, (4, 2)), shrinkA=3, shrinkB=6, zorder=2,
                              connectionstyle="arc3,rad=0.3"))
    for p in (P1, P2, P3):
        ax.scatter(*p, s=110, color=INK, depthshade=False, zorder=4)
    o = np.array([-0.34, -0.34, -0.12])                      # coordinate triad
    for d, name in enumerate("xyz"):
        ax.add_artist(Arrow3D(o, o + 0.36 * unit[d], arrowstyle="-|>", mutation_scale=13, color=INK, lw=1.1,
                              zorder=3))
        ax.text(*(o + 0.47 * unit[d]), f"${name}$", fontsize=15, color=INK, ha="center", va="center")
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=9, color=INK),
               plt.Line2D([], [], color=ACCENT, lw=1.5, ls=(0, (4, 2))),
               plt.Line2D([], [], color=EARTH, lw=1.5, ls=(0, (4, 2)))]
    ax.legend(handles, ["macro-particle", r"deposit: particle $\to$ $\mathbf{J}$ on edges",
                        r"gather: $\mathbf{B}$ on faces $\to$ particle"],
              loc="lower right", fontsize=13, handlelength=2.2)
    lim = (-0.45, 1.35)
    ax.set(xlim=lim, ylim=lim, zlim=lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.15)
    ax.set_axis_off()
    ax.set_title("(a) Yee cell: E, J on edges, B on faces", fontsize=16)

    # ---------------- (b) leapfrog in time ----------------
    b = fig.add_subplot(gs[1])
    tl = [r"$n-1$", r"$n-\frac{1}{2}$", r"$n$", r"$n+\frac{1}{2}$", r"$n+1$", r"$n+\frac{3}{2}$", r"$n+2$"]
    b.add_patch(FancyArrowPatch((-0.5, 0), (6.75, 0), arrowstyle="-|>", mutation_scale=15, color=INK, lw=1.1))
    b.text(6.85, 0, r"$t$", fontsize=16, va="center")
    for k in range(7):
        red = k % 2 == 0
        b.plot(k, 0, "o" if red else "s", color=ACCENT if red else EARTH, ms=10, zorder=5)
    for k in range(5):                                       # alternating: red above (n -> n+1), blue below
        red = k % 2 == 0
        b.add_patch(FancyArrowPatch((k, 0), (k + 2, 0), arrowstyle="-|>", mutation_scale=15,
                                    color=ACCENT if red else EARTH, lw=1.7, shrinkA=9, shrinkB=9,
                                    connectionstyle=f"arc3,rad={-0.55 if red else 0.55}"))
    b.add_patch(FancyArrowPatch((2, 1.0), (4, 1.0), arrowstyle="<->", mutation_scale=12, color=GREY_DARK,
                                lw=1.0, shrinkA=0, shrinkB=0))
    for k in (2, 4):
        b.plot([k, k], [0.88, 1.12], color=GREY_DARK, lw=1.0)
    b.text(3, 1.1, r"$\Delta t$", fontsize=16, color=GREY_DARK, ha="center", va="bottom")
    yT, yF, yP = -1.0, -1.65, -2.25                          # bottom rows: time level, fields, particles
    for k in range(7):
        red = k % 2 == 0
        col = ACCENT if red else EARTH
        b.text(k, yT, tl[k], fontsize=14, ha="center", va="center", color=INK)
        b.text(k, yF, r"$\mathbf{E}$" if red else r"$\mathbf{J},\mathbf{B}$", fontsize=16, color=col,
               ha="center", va="center")
        b.text(k, yP, r"$\mathbf{x}$" if red else r"$\mathbf{v}$", fontsize=16, color=col,
               ha="center", va="center")
    for y, lab in ((yT, "time level"), (yF, "fields (Yee)"), (yP, "particles (Boris)")):
        b.text(-0.7, y, lab, fontsize=14, ha="right", va="center", color=GREY_DARK)
    b.plot([-2.9, 6.6], [yT - 0.32, yT - 0.32], color="0.85", lw=0.8)
    b.text(1.9, -3.0, r"push $\mathbf{x},\mathbf{v}$ $\rightarrow$ deposit $\mathbf{J}$ $\rightarrow$ "
           r"advance $\mathbf{B},\mathbf{E}$ $\rightarrow$ gather $\mathbf{E},\mathbf{B}$ $\rightarrow$ push $\ldots$",
           fontsize=14, ha="center", va="center", color=GREY_DARK)
    b.set(xlim=(-3.0, 7.1), ylim=(-3.3, 1.5))
    b.axis("off")
    b.set_title("(b) leapfrog in time: integer and half steps", fontsize=16)
    fig.savefig(HERE / "yee_grid_pic.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================ 4. Rodrigues / Boris rotation ==========================
class Arrow3D(FancyArrowPatch):
    def __init__(self, a, b, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._v3 = np.array([a, b], dtype=float).T

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._v3, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


def fig_rodrigues(D):
    """Boris rotation as geometry. (a) 3D: u, u_par, u_perp, rotated u', theta sector.
    (b) view along n_hat: u_perp -> u'_perp by theta, built from the tangent step |u_perp| tan(theta/2)
    (1st cross product) and the chord (2nd cross product). No formulas: the lecture text has them."""
    from matplotlib.patches import Wedge
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    theta = np.deg2rad(70.0)
    tmag = np.tan(theta / 2)
    n = np.array([0.0, 0.0, 1.0])
    u = np.array([1.0, 0.0, 0.6])
    t = tmag * n
    w = u + np.cross(u, t)                       # after the 1st cross product
    s = 2 * t / (1 + tmag ** 2)
    u_rot = u + np.cross(w, s)                   # after the 2nd cross product: u rotated by theta
    h = u[2]
    C0, O = np.array([0.0, 0.0, h]), np.zeros(3)
    ang_rot = np.arctan2(u_rot[1], u_rot[0])     # = -theta (rotation sense of q > 0 about +B)
    fs = 15
    fig = plt.figure(figsize=(14.5, 6.8))

    # ---------------- (a) 3D view ----------------
    ax = fig.add_axes([0.0, 0.0, 0.5, 0.9], projection="3d", proj_type="ortho")
    ax.view_init(elev=22, azim=-42)
    th = np.linspace(0, 2 * np.pi, 240)
    ax.plot_trisurf(np.r_[0, np.cos(th)], np.r_[0, np.sin(th)], np.full(241, h), color=EARTH_FILL, alpha=0.22,
                    linewidth=0)
    ax.plot(np.cos(th), np.sin(th), h, color=GREY, lw=0.9)
    ph = np.linspace(0.0, ang_rot, 60)
    sector = [[tuple(C0)] + [(0.62 * np.cos(a), 0.62 * np.sin(a), h) for a in ph]]
    ax.add_collection3d(Poly3DCollection(sector, facecolor=ACCENT2, alpha=0.28, edgecolor="none"))
    ax.plot(0.62 * np.cos(ph), 0.62 * np.sin(ph), h, color=ACCENT2, lw=1.2)
    ax.text(0.78 * np.cos(ang_rot / 2), 0.78 * np.sin(ang_rot / 2), h, r"$\theta$", fontsize=17, color=INK,
            ha="center", va="center")
    ax.add_artist(Arrow3D((0, 0, -0.08), (0, 0, 1.6), arrowstyle="-|>", mutation_scale=16, color=INK, lw=1.0,
                          shrinkA=0, shrinkB=0))
    ax.text(0.07, 0.0, 1.62, r"$\hat{n}=\hat{\mathbf{B}}$", fontsize=fs + 1, color=INK)
    arrows = [(O, C0, "#7fa7d9", 3.2, r"$\mathbf{u}_\parallel$ (along $\hat{n}$)"),
              (C0, u, EARTH, 1.4, r"$\mathbf{u}_\perp$ (in the rotation plane)"),
              (O, u, EARTH, 2.2, r"$\mathbf{u}$ (before)"),
              (O, u_rot, ACCENT, 2.2, r"$\mathbf{u}'$ (after rotation)")]
    for a, b, col, lw, _ in arrows:
        ax.add_artist(Arrow3D(a, b, arrowstyle="-|>", mutation_scale=17, color=col, lw=lw))
    ax.plot([0], [0], [0], "o", color=INK, ms=3.5)
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-0.1, 1.6))
    ax.set_box_aspect((1, 1, 0.8))
    ax.set_axis_off()
    handles = [plt.Line2D([], [], color=col, lw=max(lw, 1.6)) for _, _, col, lw, _ in arrows]
    ax.legend(handles, [lab for *_, lab in arrows], loc="lower left", bbox_to_anchor=(0.02, 0.02),
              fontsize=13, handlelength=1.8)
    ax.set_title(r"(a) $\mathbf{u}$ rotated about $\hat{n}$ by $\theta$", fontsize=16, y=0.97)

    # ---------------- (b) view along n_hat ----------------
    b = fig.add_axes([0.53, 0.05, 0.45, 0.83])
    A, W, C = u[:2], w[:2], u_rot[:2]
    b.plot(np.cos(th), np.sin(th), color=GREY, lw=0.9, ls=(0, (4, 3)))
    b.add_patch(Wedge((0, 0), 0.34, np.degrees(ang_rot), 0, fc=ACCENT2, alpha=0.28, ec="none"))
    b.text(0.2 * np.cos(ang_rot / 2), 0.2 * np.sin(ang_rot / 2), r"$\theta$", fontsize=17, color=INK,
           ha="center", va="center")
    angW = np.arctan2(W[1], W[0])
    b.add_patch(Arc((0, 0), 1.36, 1.36, theta1=np.degrees(angW), theta2=0, color=GREY_DARK, lw=1.0))
    b.text(0.52 * np.cos(angW / 2), 0.52 * np.sin(angW / 2), r"$\theta/2$", fontsize=fs, color=GREY_DARK,
           ha="center", va="center")
    w0 = 0.36 * W / np.linalg.norm(W)
    b.plot([w0[0], W[0]], [w0[1], W[1]], color=GREY, lw=1.0, ls=(0, (2, 2)))
    b.add_patch(FancyArrowPatch((0, 0), A, arrowstyle="-|>", mutation_scale=16, color=EARTH, lw=2.0))
    b.add_patch(FancyArrowPatch((0, 0), C, arrowstyle="-|>", mutation_scale=16, color=ACCENT, lw=2.0))
    b.add_patch(FancyArrowPatch(A, W, arrowstyle="-|>", mutation_scale=14, color=GREY_DARK, lw=1.5))
    b.add_patch(FancyArrowPatch(A, C, arrowstyle="-|>", mutation_scale=14, color=ACCENT2, lw=1.5,
                                ls=(0, (4, 2))))
    b.plot(0, 0, "o", color=INK, ms=4.5)
    b.text(-0.08, 0.08, r"$\hat{n}$ out of page", fontsize=13, color=INK, ha="right", va="bottom")
    # labels outside the arrow tips
    b.text(A[0] + 0.07, A[1] + 0.05, r"$\mathbf{u}_\perp$", fontsize=fs + 2, color=EARTH, va="bottom")
    b.text(C[0] - 0.06, C[1] - 0.07, r"$\mathbf{u}'_\perp$", fontsize=fs + 2, color=ACCENT, ha="right", va="top")
    b.text(A[0] + 0.09, 0.5 * (A[1] + W[1]),
           "1st cross product\nalong $\\mathbf{u}_\\perp\\times\\hat{n}$,\nlength $u_\\perp\\tan(\\theta/2)$",
           fontsize=13, color=GREY_DARK, va="center", ha="left", linespacing=1.35)
    d1 = (C - A) / np.linalg.norm(C - A)
    d2 = W / np.linalg.norm(W)
    lab = A + 0.66 * (C - A) + 0.17 * d2
    b.text(*lab, "2nd cross product:\nchord at right angles\nto the dashed bisector", fontsize=13,
           color=ACCENT2, ha="left", va="top", linespacing=1.35)
    q = A + d1 * np.dot(d2 * np.dot(A, d2) - A, d1)
    sq = 0.06
    b.plot([q[0] - d1[0] * sq, q[0] - d1[0] * sq - d2[0] * sq, q[0] - d2[0] * sq],
           [q[1] - d1[1] * sq, q[1] - d1[1] * sq - d2[1] * sq, q[1] - d2[1] * sq], color=GREY_DARK, lw=0.9)
    b.set(xlim=(-1.25, 2.55), ylim=(-1.55, 1.2))
    b.set_aspect("equal")
    b.axis("off")
    b.set_title(r"(b) view along $\hat{n}$: two cross products = rotation by $\theta$", fontsize=16)
    fig.savefig(HERE / "rodrigues_rotation.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =============================== 5. Boris vs RK45 ===================================
def fig_boris(D):
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    floor = 1e-17
    curves = [("boris10", EARTH, "-", f"Boris, $\\Delta t=T_c/10$ ({int(D['boris10_n'])} steps)"),
              ("boris100", EARTH, (0, (5, 2)), f"Boris, $\\Delta t=T_c/100$ ({int(D['boris100_n'])} steps)"),
              ("rk6", ACCENT, "-", f"RK45, rtol $=10^{{-6}}$ ({int(D['rk6_nfev'])} evaluations)"),
              ("rk9", ACCENT, (0, (5, 2)), f"RK45, rtol $=10^{{-9}}$ ({int(D['rk9_nfev'])} evaluations)")]
    for k, col, ls, lab in curves:
        tt, err = D[f"{k}_t"][1:], np.maximum(D[f"{k}_err"][1:], floor)
        ax.plot(tt, err, color=col, ls=ls, lw=1.4, label=lab)
    eps = np.finfo(float).eps
    ax.axhline(eps, color=GREY, lw=0.8, ls=":")
    ax.text(19.8, eps / 1.8, r"double-precision round-off, $2.2\times10^{-16}$", fontsize=10.5,
            color=GREY_DARK, va="top", ha="right")
    ax.text(1.7, 1.6e-17, r"exact zeros are drawn at $10^{-17}$", fontsize=10, color=GREY_DARK, va="bottom")
    ax.set_yscale("log")
    ax.set(xlim=(0, 20), ylim=(floor, 1e-3), xlabel=r"time $t\ /\ T_c$",
           ylabel=r"relative energy error $|K/K_0-1|$",
           title="Energy conservation in a uniform field: Boris vs RK45")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.6))
    fig.tight_layout()
    fig.savefig(HERE / "boris_vs_rk45.png", dpi=DPI)
    plt.close(fig)


# ================================ 6. 3D trajectory GIF ===============================
def gif_traj(D, nframes=100, fps=20):
    pos = D["traj_pos"][::2]
    tt = D["traj_t"][::2]
    fig = plt.figure(figsize=(6.0, 4.6))
    ax = fig.add_axes([0, 0, 1, 0.93], projection="3d", proj_type="persp")
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color=EARTH_FILL,
                    edgecolor=EARTH, linewidth=0.15, alpha=0.9, shade=False)
    for phi in np.deg2rad(np.arange(0, 360, 45)):
        xs, zs = field_line(6.0)
        ax.plot(xs * np.cos(phi), xs * np.sin(phi), zs, color="0.72", lw=0.6)
    xs, zs = field_line(6.0)
    ax.plot(xs, 0 * xs, zs, color=GREY_DARK, lw=0.9)
    line, = ax.plot([], [], [], color=ACCENT, lw=0.8)
    head, = ax.plot([], [], [], "o", color=ACCENT, ms=4)
    for art in [*ax.lines, *ax.collections]:          # the zoomed scene is wider than the square 3D axes
        art.set_clip_on(False)
    ax.set(xlim=(-6.5, 6.5), ylim=(-6.5, 6.5), zlim=(-4.0, 4.0))
    ax.set_box_aspect((1, 1, 0.62), zoom=1.7)
    ax.set_axis_off()
    fig.text(0.5, 0.97, r"10 keV proton on the $L=6$ shell, $\alpha_{\rm eq}=30^\circ$", ha="center", va="top",
             fontsize=13)
    tlabel = fig.text(0.03, 0.05, "", fontsize=11, color=GREY_DARK)
    idx = np.linspace(1, len(pos) - 1, nframes).astype(int)

    def update(k):
        i = idx[k]
        line.set_data_3d(pos[:i, 0], pos[:i, 1], pos[:i, 2])
        head.set_data_3d(pos[i - 1:i, 0], pos[i - 1:i, 1], pos[i - 1:i, 2])
        ax.view_init(elev=18, azim=-70 + 50 * k / (nframes - 1))
        tlabel.set_text(f"t = {tt[i]:5.1f} s")
        return line, head, tlabel

    ani = animation.FuncAnimation(fig, update, frames=nframes, blit=False)
    ani.save(HERE / "trajectory_3d.gif", writer=animation.PillowWriter(fps=fps), dpi=150)
    plt.close(fig)


# ================================== 7. drift GIF =====================================
def gif_drift(D, nframes=100, fps=20):
    xy = D["drift_pos"][:, :2]
    tt = D["drift_t"]
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.11, top=0.9)
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(6 * np.cos(th), 6 * np.sin(th), color=GREY, lw=0.8, ls=(0, (5, 4)))
    ax.text(6 * np.cos(np.deg2rad(128)), 6 * np.sin(np.deg2rad(128)) + 0.25, r"$r=6\,R_E$", fontsize=11,
            color=GREY_DARK, ha="center", zorder=8, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.add_patch(Circle((0, 0), 1.0, fc=EARTH_FILL, ec=EARTH, lw=1.2, zorder=3))
    ax.text(0, 0, "Earth", ha="center", va="center", fontsize=10.5, color=EARTH, zorder=4)
    ax.add_patch(FancyArrowPatch((7.35 * np.cos(np.deg2rad(55)), 7.35 * np.sin(np.deg2rad(55))),
                                 (7.35 * np.cos(np.deg2rad(15)), 7.35 * np.sin(np.deg2rad(15))),
                                 connectionstyle="arc3,rad=-0.22", arrowstyle="-|>", mutation_scale=15,
                                 color=INK, lw=1.3))
    ax.text(7.4 * np.cos(np.deg2rad(42)), 7.4 * np.sin(np.deg2rad(42)), "westward\ndrift", fontsize=11.5,
            color=INK, ha="left", va="bottom")
    ax.plot(*xy[0], "o", ms=7, mfc="white", mec=INK, mew=1.4, zorder=6)
    ax.text(xy[0, 0] + 0.25, xy[0, 1] - 0.35, "start", fontsize=11, color=INK, va="top")
    line, = ax.plot([], [], color=EARTH, lw=0.7)
    head, = ax.plot([], [], "o", color=ACCENT, ms=5, zorder=7)
    tlabel = ax.text(-8.3, -8.3, "", fontsize=11, color=GREY_DARK)
    ax.text(-8.3, 7.7, r"view from the north ($+z$ out of page)", fontsize=10.5, color=GREY_DARK)
    ax.set(xlim=(-8.6, 8.6), ylim=(-8.6, 8.6), xlabel=r"$x\ /\ R_E$", ylabel=r"$y\ /\ R_E$")
    ax.set_aspect("equal")
    ax.set_title(r"1 MeV proton, $L=6$: equatorial projection", fontsize=14)
    idx = np.linspace(1, len(xy) - 1, nframes).astype(int)

    def update(k):
        i = idx[k]
        line.set_data(xy[:i, 0], xy[:i, 1])
        head.set_data(xy[i - 1:i, 0], xy[i - 1:i, 1])
        tlabel.set_text(f"t = {tt[i]:5.0f} s")
        return line, head, tlabel

    ani = animation.FuncAnimation(fig, update, frames=nframes, blit=False)
    ani.save(HERE / "drift_phase.gif", writer=animation.PillowWriter(fps=fps), dpi=150)
    plt.close(fig)


JOBS = dict(lshells=fig_lshells, coords=fig_coords, yee=fig_yee, rodrigues=fig_rodrigues,
            boris=fig_boris, traj=gif_traj, drift=gif_drift)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(JOBS), default=sorted(JOBS))
    ap.add_argument("--recompute", action="store_true")
    v = ap.parse_args()
    cache = HERE / "figure_data.npz"
    D = compute(cache) if (v.recompute or not cache.exists()) else dict(np.load(cache))
    for name in v.only:
        JOBS[name](D)
        print("done:", name)


if __name__ == "__main__":
    main()
