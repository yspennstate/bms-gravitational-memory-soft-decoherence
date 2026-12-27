#!/usr/bin/env python3
"""
Self-contained 65-digit interval-arithmetic (python-flint ARB) and double-precision
spectral/waveform verification + 12 publication-grade vector PDF figures for:
  Sharp Spectral Theory of Christodoulou Gravitational-Wave Memory, BMS
  Soft-Graviton Decoherence Bounds, and Finite-Band Interferometric Observability
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext

try:
    import flint
except ImportError as exc:
    raise RuntimeError(
        "python-flint is required for 65-digit ARB verification; install python-flint before running."
    ) from exc

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.titlesize": 10.3,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.9,
    "ytick.labelsize": 8.9,
    "legend.fontsize": 7.9,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "grid.color": "#555555",
})

PAL = {
    "blue": "#1b4f72",
    "teal": "#117a65",
    "amber": "#b9770e",
    "red": "#922b21",
    "purple": "#5b2c6f",
    "slate": "#34495e",
    "gray": "#7f8c8d",
}

# Physical constants (SI, CODATA 2018 / IAU 2015 exact values)
G_SI = 6.67430e-11
C_SI = 299792458.0
HBAR_SI = 1.054571817e-34
MSUN_SI = 1.98847e30
MPC_SI = 3.085677581491367e22
GM_SUN_OVER_C2 = G_SI * MSUN_SI / (C_SI ** 2)   # ~1476.625 m
GM_SUN_OVER_C3 = G_SI * MSUN_SI / (C_SI ** 3)   # ~4.92549e-6 s
E_PLANCK_J = math.sqrt(HBAR_SI * (C_SI ** 5) / G_SI)
TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))


def set_log_pow10(ax, axis="y"):
    fmt = LogFormatterMathtext(base=10.0)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)


def save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig.savefig(fig_dir / name, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def G_gram_exact(u: np.ndarray | float) -> np.ndarray | float:
    """Exact Christodoulou Gram kernel G(u) = 1/3 - u/6 + u ln u, u = sin^2(gamma/2)."""
    u_arr = np.asarray(u, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ulnu = np.where(u_arr > 0.0, u_arr * np.log(u_arr), 0.0)
    res = (1.0 / 3.0) - (1.0 / 6.0) * u_arr + ulnu
    return float(res) if np.ndim(u) == 0 else res


def H2_bin(u: np.ndarray | float) -> np.ndarray | float:
    u_arr = np.asarray(u, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(u_arr > 0.0, -u_arr * np.log(u_arr), 0.0)
        t2 = np.where(u_arr < 1.0, -(1.0 - u_arr) * np.log(1.0 - u_arr), 0.0)
    res = t1 + t2
    return float(res) if np.ndim(u) == 0 else res


def I_vel_exact(v: np.ndarray | float) -> np.ndarray | float:
    v_arr = np.asarray(v, dtype=float)
    out = np.empty_like(v_arr, dtype=float)
    small = v_arr < 1e-3
    vs = v_arr[small]
    out[small] = (32.0 * math.pi / 15.0) * (vs ** 4) + (64.0 * math.pi / 35.0) * (vs ** 6)
    vl = v_arr[~small]
    out[~small] = 2.0 * math.pi * (8.0 - (16.0 / 3.0) * vl * vl - 8.0 * (1.0 - vl * vl) * np.arctanh(vl) / vl)
    return float(out) if np.ndim(v) == 0 else out


# =============================================================================
# MODULE 1: Theorem 2.1 — Christodoulou Spectral Theory & Sharp Ceilings
# =============================================================================
def run_module1(fig_dir: Path) -> dict:
    flint.ctx.dps = 65

    # 1A: 65-digit ARB verification of J_l := int_{-1}^1 (1+x)(1-x^2) P_l''(x) dx = 4 (l = 2..6),
    # which directly gives the eigenvalues kappa_l = 4 pi / sqrt((l-1)l(l+1)(l+2)).
    def P_l_dd_arb(l: int, x):
        # exact second derivative of Legendre polynomials P_2..P_6
        if l == 2:
            return flint.acb(3)
        if l == 3:
            return 15 * x
        if l == 4:
            return (flint.acb(105) * x * x - 15) / 2
        if l == 5:
            return (flint.acb(315) * (x ** 3) - 105 * x) / 2
        if l == 6:
            return (flint.acb(3465) * (x ** 4) - 1890 * (x ** 2) + 105) / 8
        raise ValueError(l)

    arb_eig_err = 0.0
    for l in range(2, 7):
        jl = flint.acb.integral(lambda z, _, ll=l: (1 + z) * (1 - z * z) * P_l_dd_arb(ll, z), flint.acb(-1), flint.acb(1)).real
        arb_eig_err = max(arb_eig_err, float(abs(jl - flint.arb(4)).upper()))

    # 1B: 65-digit ARB verification of exact telescoping partial sums S_all = 1/3, S_even = 1/4, S_odd = 1/12
    L_tel = 400
    s_all_p = flint.arb(0)
    s_even_p = flint.arb(0)
    s_odd_p = flint.arb(0)
    for l in range(2, L_tel + 1):
        term = flint.arb(2 * l + 1) / (flint.arb(l - 1) * l * (l + 1) * (l + 2))
        s_all_p += term
        if l % 2 == 0:
            s_even_p += term
        else:
            s_odd_p += term
    # Exact closed-form partial sum for S_all up to L: 1/3 - 1/(2 L (L+1)) - 1/(2 (L+1)(L+2)) -> check:
    # sum_{l=2}^L (1/2)[1/((l-1)l) - 1/((l+1)(l+2))] = (1/2)[1/2 + 1/6 - 1/(L(L+1)) - 1/((L+1)(L+2))]
    # = 1/3 - 1/(2 L(L+1)) - 1/(2 (L+1)(L+2))!
    exact_all_L = flint.arb(1) / 3 - flint.arb(1) / (2 * L_tel * (L_tel + 1)) - flint.arb(1) / (2 * (L_tel + 1) * (L_tel + 2))
    # Exact closed-form partial sum for S_even up to L=2K:
    # sum_{k=1}^K (1/2)[(1/(2k-1)-1/(2k+1)) - (1/(2k)-1/(2k+2))] = 1/4 - 1/(2(2K+1)) + 1/(2(2K+2))!
    K_tel = L_tel // 2
    exact_even_L = flint.arb(1) / 4 - flint.arb(1) / (2 * (2 * K_tel + 1)) + flint.arb(1) / (2 * (2 * K_tel + 2))
    exact_odd_L = exact_all_L - exact_even_L
    arb_telescope_err = max(
        float(abs(s_all_p - exact_all_L).upper()),
        float(abs(s_even_p - exact_even_L).upper()),
        float(abs(s_odd_p - exact_odd_L).upper()),
    )

    # 1C: 65-digit ARB verification of exact BBH (2,+-2) efficiency 10801/635040 and Favata profile
    # F_BBH(x) = (5/(32 pi))(1 + 6 x^2 + x^4), normalized E_rad = 1 -> K(F_BBH)(theta) = (1/96) sin^2(theta)(17 + cos^2(theta))
    # L^2 norm squared of (1/96)(1-x^2)(17+x^2) over S^2:
    bbh_l2_int = (2 * flint.arb.pi()) * flint.acb.integral(
        lambda z, _: (((1 - z * z) * (17 + z * z)) / 96) ** 2, flint.acb(-1), flint.acb(1)
    ).real
    # Compare with exact spectral sum 4 pi * (10801 / 635040):
    bbh_l2_exact = 4 * flint.arb.pi() * flint.arb(10801) / flint.arb(635040)
    arb_bbh_err = float(abs(bbh_l2_int - bbh_l2_exact).upper())

    # 1D: 500 random nonnegative radiation measures (general & parity-even) + collimated von Mises-Fisher jets
    # Using exact Gram form: ||K(F)||_{L^2}^2 / (4 pi E_rad^2) = sum_{i,j} w_i w_j G(sin^2(gamma_{ij}/2))!
    rng = np.random.default_rng(202612291)
    gen_ratios = []
    even_ratios = []
    gen_dipoles = []
    even_quads = []

    def eval_discrete_measure(dirs: np.ndarray, weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        dots = np.clip(dirs @ dirs.T, -1.0, 1.0)
        u = 0.5 * (1.0 - dots)
        G_mat = G_gram_exact(u)
        return float(w @ G_mat @ w)

    for i in range(250):
        n_src = int(rng.integers(2, 14))
        pts = rng.standard_normal((n_src, 3))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        # Concentration mixture to sample full range from isotropic to sharp jets
        if i % 3 == 0:
            axis = pts[0]
            spread = float(10.0 ** rng.uniform(-1.5, 0.4))
            pts = axis[None, :] + spread * rng.standard_normal((n_src, 3))
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        wts = rng.exponential(1.0, size=n_src)
        wts /= np.sum(wts)
        val = eval_discrete_measure(pts, wts)
        gen_ratios.append(val)
        gen_dipoles.append(float(np.linalg.norm(wts @ pts)))

        # Parity-even symmetrized measure (dirs U -dirs with half weights)
        pts_ev = np.vstack([pts, -pts])
        wts_ev = 0.5 * np.concatenate([wts, wts])
        val_ev = eval_discrete_measure(pts_ev, wts_ev)
        even_ratios.append(val_ev)
        # Compute quadrupole anisotropy norm ||Q||_F = sqrt(sum_ij (w_k (n_ki n_kj - delta_ij/3))^2)
        Q = (pts_ev.T * wts_ev) @ pts_ev - np.eye(3) / 3.0
        even_quads.append(float(np.linalg.norm(Q, "fro")))

    # Collimated von Mises-Fisher jet F_kappa(theta) = kappa/(4 pi sinh kappa) exp(kappa cos theta)
    # and bipolar even jet F_kappa^even(theta) = kappa/(4 pi sinh kappa) cosh(kappa cos theta)
    kappas = np.geomspace(0.3, 600.0, 36)
    jet_single_eff = []
    jet_bipolar_eff = []
    L_jet = 160
    ls_arr = np.arange(2, L_jet + 1)
    spec_wt = (2 * ls_arr + 1) / ((ls_arr - 1) * ls_arr * (ls_arr + 1) * (ls_arr + 2))
    gl_x, gl_w = np.polynomial.legendre.leggauss(320)
    # Precompute Legendre polynomials P_l(gl_x)
    P_tab = np.zeros((L_jet + 1, len(gl_x)))
    P_tab[0] = 1.0
    P_tab[1] = gl_x
    for l in range(2, L_jet + 1):
        P_tab[l] = ((2 * l - 1) * gl_x * P_tab[l - 1] - (l - 1) * P_tab[l - 2]) / l

    for kap in kappas:
        # shift by kap to avoid overflow and clamp underflow to avoid BLAS subnormal warnings
        arg_s = kap * (gl_x - 1.0)
        w_s = np.where(arg_s > -700.0, np.exp(np.maximum(arg_s, -700.0)), 0.0)
        w_s /= np.dot(gl_w, w_s)  # int_{-1}^1 f(x) dx = 1
        c_single = P_tab[2:] @ (gl_w * w_s)
        jet_single_eff.append(float(np.dot(spec_wt, c_single ** 2)))

        arg_b1 = kap * (gl_x - 1.0)
        arg_b2 = -kap * (gl_x + 1.0)
        w_b = 0.5 * (
            np.where(arg_b1 > -700.0, np.exp(np.maximum(arg_b1, -700.0)), 0.0)
            + np.where(arg_b2 > -700.0, np.exp(np.maximum(arg_b2, -700.0)), 0.0)
        )
        w_b /= np.dot(gl_w, w_b)
        c_bip = P_tab[2:] @ (gl_w * w_b)
        jet_bipolar_eff.append(float(np.dot(spec_wt, c_bip ** 2)))

    # --- Figure 1: Spectral eigenvalues, telescoping Parseval sums, and 500-measure ceilings ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    l_plot = np.arange(2, 25)
    c_all = np.cumsum((2 * l_plot + 1) / ((l_plot - 1) * l_plot * (l_plot + 1) * (l_plot + 2)))
    c_even = np.cumsum(np.where(l_plot % 2 == 0, (2 * l_plot + 1) / ((l_plot - 1) * l_plot * (l_plot + 1) * (l_plot + 2)), 0.0))
    c_odd = np.cumsum(np.where(l_plot % 2 == 1, (2 * l_plot + 1) / ((l_plot - 1) * l_plot * (l_plot + 1) * (l_plot + 2)), 0.0))
    ax.plot(l_plot, c_all, "o-", color=PAL["blue"], ms=3.8, lw=1.8, label=r"All $\ell \geq 2$ partial sum ($\to 1/3$)")
    ax.plot(l_plot, c_even, "s--", color=PAL["teal"], ms=3.6, lw=1.7, label=r"Parity-even $\ell$ partial sum ($\to 1/4$)")
    ax.plot(l_plot, c_odd, "^:", color=PAL["amber"], ms=3.8, lw=1.7, label=r"Parity-odd $\ell$ partial sum ($\to 1/12$)")
    ax.axhline(1.0 / 3.0, color=PAL["blue"], ls=":", lw=1.1)
    ax.axhline(1.0 / 4.0, color=PAL["teal"], ls=":", lw=1.1)
    ax.axhline(1.0 / 12.0, color=PAL["amber"], ls=":", lw=1.1)
    ax.set_xlabel(r"Maximum multipole cutoff $L$")
    ax.set_ylabel(r"Cumulative Parseval weight $\sum_{\ell=2}^L \frac{2\ell+1}{(\ell-1)\ell(\ell+1)(\ell+2)}$")
    ax.set_title(r"(a) Exact Telescoping Christodoulou Parseval Sums")
    ax.set_ylim(0.0, 0.37)
    ax.grid(True)
    ax.legend(loc="center right", frameon=True, edgecolor="black", fontsize=7.8)

    ax = axes[1]
    ax.semilogx(kappas, jet_single_eff, "-", color=PAL["blue"], lw=2.0, label=r"Single collimated jet ($e^{\kappa\cos\theta} \to 1/3$)")
    ax.semilogx(kappas, jet_bipolar_eff, "--", color=PAL["teal"], lw=2.0, label=r"Antipodal zero-recoil jet ($\cosh(\kappa\cos\theta) \to 1/4$)")
    # Overlay random measures mapped to effective x positions for visual distribution
    x_rand_g = np.geomspace(0.4, 300.0, len(gen_ratios))
    ax.scatter(x_rand_g, sorted(gen_ratios), color=PAL["blue"], s=9, alpha=0.45, label=r"250 random general measures ($\leq 1/3$)")
    ax.scatter(x_rand_g, sorted(even_ratios), color=PAL["teal"], marker="x", s=11, alpha=0.55, label=r"250 random parity-even measures ($\leq 1/4$)")
    ax.axhline(1.0 / 3.0, color=PAL["red"], ls="-.", lw=1.2, label=r"Universal ceiling $1/3$ ($64\pi/3$ in $L^2$)")
    ax.axhline(1.0 / 4.0, color="black", ls=":", lw=1.2, label=r"Zero-recoil ceiling $1/4$ ($16\pi$ in $L^2$)")
    ax.axhline(10801.0 / 635040.0, color=PAL["amber"], ls="--", lw=1.3, label=r"Quasi-circular BBH $\frac{10801}{635040} = 0.01701$")
    ax.set_xlabel(r"Jet collimation parameter $\kappa$ (random samples rank-ordered)")
    ax.set_ylabel(r"Normalized $L^2$ memory $\|\mathcal{K}\mathcal{F}\|_{L^2}^2 / (4\pi E_{\mathrm{rad}}^2)$")
    ax.set_title(r"(b) Sharp Universal & Parity-Even Energy-to-Memory Ceilings")
    set_log_pow10(ax, "x")
    ax.set_ylim(-0.01, 0.37)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=6.9)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig01_christodoulou_spectral_ceilings.pdf")

    # --- Figure 2: Angular profiles & BBH quadrupole dominance ---
    th = np.linspace(0.0, math.pi, 300)
    st = np.sin(th)
    ct = np.cos(th)
    h_single = 2.0 * (1.0 + ct)                 # (r / (G E)) |h_mem| = 2(1 + cos theta)
    h_antipodal = 2.0 * np.ones_like(th)        # (r / (G E)) |h_mem| = 2 (constant on S^2 \ {+-z})
    h_cos2 = st ** 2                            # Pure l=2 flux F = (3/(4pi)) cos^2(theta) -> sin^2(theta)
    h_bbh = (1.0 / 24.0) * (st ** 2) * (17.0 + ct * ct)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.plot(np.degrees(th), h_single, color=PAL["red"], lw=2.0, label=r"Single null burst: $2(1+\cos\theta)$ (max $4$)")
    ax.plot(np.degrees(th), h_antipodal, color="black", ls="--", lw=1.7, label=r"Antipodal bursts: $2$ (zero-recoil $L^\infty$ bound)")
    ax.plot(np.degrees(th), h_cos2, color=PAL["teal"], ls="-.", lw=1.8, label=r"Pure $\ell=2$ ($\frac{3}{4\pi}\cos^2\theta$): $\sin^2\theta$")
    ax.plot(np.degrees(th), h_bbh, color=PAL["blue"], lw=2.1, label=r"Quasi-circular BBH: $\frac{1}{24}\sin^2\theta(17+\cos^2\theta)$")
    ax.set_xlabel(r"Inclination angle $\theta$ (degrees)")
    ax.set_ylabel(r"Dimensionless memory strain $(c^4 r / (G E_{\mathrm{rad}}))|h_{\mathrm{mem}}(\theta)|$")
    ax.set_title(r"(a) Exact Angular Memory Strain Profiles on $S^2$")
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.1, 4.35)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.6)

    ax = axes[1]
    ls_bar = np.arange(2, 11)
    w_burst = (2 * ls_bar + 1) / ((ls_bar - 1) * ls_bar * (ls_bar + 1) * (ls_bar + 2))
    w_burst /= (1.0 / 3.0)
    w_antip = np.where(ls_bar % 2 == 0, (2 * ls_bar + 1) / ((ls_bar - 1) * ls_bar * (ls_bar + 1) * (ls_bar + 2)), 0.0)
    w_antip /= (1.0 / 4.0)
    w_bbh = np.zeros_like(ls_bar, dtype=float)
    w_bbh[0] = 10800.0 / 10801.0
    w_bbh[2] = 1.0 / 10801.0
    x_pos = np.arange(len(ls_bar))
    bw = 0.27
    ax.bar(x_pos - bw, np.maximum(w_burst, 1e-6), width=bw, color=PAL["red"], edgecolor="black", lw=0.6, label=r"Single null burst")
    ax.bar(x_pos, np.maximum(w_antip, 1e-6), width=bw, color=PAL["teal"], edgecolor="black", lw=0.6, label=r"Antipodal even bursts")
    ax.bar(x_pos + bw, np.maximum(w_bbh, 1e-6), width=bw, color=PAL["blue"], edgecolor="black", lw=0.6, label=r"Quasi-circular BBH ($\ell=2$: $99.991\%$)")
    ax.set_yscale("log")
    set_log_pow10(ax, "y")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(l) for l in ls_bar])
    ax.set_xlabel(r"Memory multipole $\ell$")
    ax.set_ylabel(r"Fraction of total $L^2(S^2)$ memory energy")
    ax.set_title(r"(b) Multipole Distribution of Nonlinear Memory Energy")
    ax.set_ylim(2e-5, 2.0)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.6)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig02_bbh_angular_profile_efficiency.pdf")

    return {
        "arb_eig_err": arb_eig_err,
        "arb_telescope_err": arb_telescope_err,
        "arb_bbh_err": arb_bbh_err,
        "bbh_eff_over_ceiling": 10801.0 / 211680.0,
        "bbh_l2_share": 10800.0 / 10801.0,
        "max_rand_general": float(max(gen_ratios)),
        "max_rand_even": float(max(even_ratios)),
        "jet_single_k600": float(jet_single_eff[-1]),
        "jet_bipolar_k600": float(jet_bipolar_eff[-1]),
    }


# =============================================================================
# MODULE 2: Theorems 3.1 & 3.2 — Exact Gram Kernel G(gamma) & Spin Memory
# =============================================================================
def run_module2(fig_dir: Path) -> dict:
    flint.ctx.dps = 65

    # 2A: 65-digit ARB verification of exact Gram kernel G(u) = 1/3 - u/6 + u ln u:
    # (1) exact l=0 and l=1 orthogonality integrals
    def G_arb_c(z, _):
        return flint.acb(1) / 3 - z / 6 + z * z.log()

    orth0 = flint.acb.integral(G_arb_c, flint.acb(10) ** (-40), flint.acb(1)).real
    # add analytic tiny tail int_0^eps (1/3 - u/6 + u ln u) du for eps = 1e-40:
    eps_t = flint.arb(10) ** (-40)
    tail0 = eps_t / 3 - (eps_t ** 2) / 12 + (eps_t ** 2) * (eps_t.log() - flint.arb(1) / 2) / 2
    arb_orth0_err = float(abs(orth0 + tail0).upper())

    orth1 = flint.acb.integral(lambda z, _: (1 - 2 * z) * (flint.acb(1) / 3 - z / 6 + z * z.log()), flint.acb(10) ** (-40), flint.acb(1)).real
    arb_orth1_err = float(abs(orth1 + tail0).upper())

    # (2) 65-digit ARB Lambert-W zero crossings of G(u) = 0:
    # u_1 = exp(1/6 + W_{-1}(-e^{-1/6}/3)), u_2 = exp(1/6 + W_0(-e^{-1/6}/3))
    arg_w = -(flint.acb(-1) / 6).exp() / 3
    w_m1 = arg_w.lambertw(-1).real
    w_0 = arg_w.lambertw(0).real
    u1_arb = (flint.arb(1) / 6 + w_m1).exp()
    u2_arb = (flint.arb(1) / 6 + w_0).exp()
    res_u1 = float(abs(flint.arb(1) / 3 - u1_arb / 6 + u1_arb * u1_arb.log()).upper())
    res_u2 = float(abs(flint.arb(1) / 3 - u2_arb / 6 + u2_arb * u2_arb.log()).upper())
    arb_gram_root_err = max(res_u1, res_u2)

    u_min_arb = (flint.arb(-5) / 6).exp()
    g_min_arb = flint.arb(1) / 3 - u_min_arb
    gamma1_deg = math.degrees(2.0 * math.asin(math.sqrt(float(u1_arb))))
    gamma2_deg = math.degrees(2.0 * math.asin(math.sqrt(float(u2_arb))))
    gamma_min_deg = math.degrees(2.0 * math.asin(math.sqrt(float(u_min_arb))))

    # Parity-even root H_2(u) = 1/2:
    u_ev_root = float(optimize.brentq(lambda u: H2_bin(u) - 0.5, 1e-6, 0.5))
    gamma_ev_deg = math.degrees(2.0 * math.asin(math.sqrt(u_ev_root)))

    # (3) Direct 2D sphere quadrature verification of <K(., n1), K(., n2)>_{L^2(S^2)} / (4 pi) == G(sin^2(gamma/2))!
    # Set n1 = z, n2 = (sin gamma, 0, cos gamma).
    # At n = (sin t cos p, sin t sin p, cos t), m_bar = (1/sqrt(2))(theta_hat - i phi_hat):
    # K(n, n') = (n' . m_bar)^2 / (1 - n . n').
    gl_t, wt_t = np.polynomial.legendre.leggauss(96)   # cos(theta) in [-1, 1]
    n_phi = 128
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi
    st = np.sqrt(1.0 - gl_t ** 2)[:, None]
    ct = gl_t[:, None]
    cp = np.cos(phis)[None, :]
    sp = np.sin(phis)[None, :]
    # Unit vectors on S^2: (n_t, n_p, 3)
    n_x, n_y, n_z = st * cp, st * sp, np.broadcast_to(ct, (len(gl_t), n_phi))
    th_x, th_y, th_z = ct * cp, ct * sp, np.broadcast_to(-st, (len(gl_t), n_phi))
    ph_x, ph_y, ph_z = -sp, cp, np.zeros_like(n_z)
    # K1(n) = K(n, z) = (1/2)(1 + cos t) (real)
    K1 = 0.5 * (1.0 + n_z)
    gammas_check = np.deg2rad([15.0, 40.0, 65.0, 90.0, 120.0, 150.0, 170.0])
    quad_vals = []
    quad_errs = []
    for gam in gammas_check:
        sg, cg = math.sin(gam), math.cos(gam)
        dot2 = sg * n_x + cg * n_z
        n2_dot_mbar = (1.0 / math.sqrt(2.0)) * ((sg * th_x + cg * th_z) - 1j * (sg * ph_x))
        K2 = (n2_dot_mbar ** 2) / np.maximum(1.0 - dot2, 1e-14)
        # Inner product int K1 * conj(K2) dOmega / (4 pi)
        ip = np.sum(wt_t[:, None] * dphi * np.real(K1 * np.conj(K2))) / (4.0 * math.pi)
        g_ex = G_gram_exact(math.sin(0.5 * gam) ** 2)
        quad_vals.append(float(ip))
        quad_errs.append(abs(float(ip) - g_ex))
    max_2d_gram_err = float(max(quad_errs))

    # 2B: Spin memory (magnetic-parity) spectral norm = 1/2 & E-B orthogonality across 300 random fields
    rng2 = np.random.default_rng(202612292)
    ls_spin = np.arange(2, 21)
    lam_E = 1.0 / np.sqrt((ls_spin - 1) * ls_spin * (ls_spin + 1) * (ls_spin + 2))
    lam_B = 1.0 / np.sqrt((ls_spin - 1) * (ls_spin + 2))
    spin_ratios = []
    eb_orth_errs = []
    for idx_s in range(300):
        # Random real scalar flux coefficients f_{lm} and magnetic-vector flux coefficients j_{lm} for l=2..10
        n_m = sum(2 * l + 1 for l in range(2, 11))
        l_idx = np.concatenate([np.full(2 * l + 1, l) for l in range(2, 11)])
        j_r = rng2.standard_normal(n_m)
        if idx_s % 3 == 0:
            # Quadrupole-enriched magnetic-vector flux to probe saturation toward 1/2
            boost = float(10.0 ** rng2.uniform(0.3, 2.2))
            j_r[l_idx == 2] *= boost
        s_norm = math.sqrt(float(np.sum((j_r ** 2) / ((l_idx - 1) * (l_idx + 2)))))
        j_norm = math.sqrt(float(np.sum(j_r ** 2)))
        spin_ratios.append(s_norm / j_norm)
        # Check exact E-B orthogonality on S^2 for real axisymmetric E-mode and B-mode:
        # h_E is purely real (+ polarization), h_B is purely imaginary (x polarization) -> Re <h_E, h_B> == 0 identically!
        # More generally for complex spin-2 harmonics with conjugate symmetry a_{l,-m} = (-1)^m conj(a_{l,m}):
        # Re int (h_E) conj(h_B) dOmega = sum_{l,m} Re( h^E_{lm} conj(i h^B_{lm}) ) = 0!
        hE_lm = np.zeros(n_m, dtype=complex)
        hB_lm = np.zeros(n_m, dtype=complex)
        pos = 0
        for l in range(2, 11):
            # build conjugate-symmetric random real-field harmonic coefficients for m = -l..l
            cE = np.zeros(2 * l + 1, dtype=complex)
            cB = np.zeros(2 * l + 1, dtype=complex)
            cE[l] = rng2.standard_normal()
            cB[l] = rng2.standard_normal()
            for m in range(1, l + 1):
                zE = rng2.standard_normal() + 1j * rng2.standard_normal()
                zB = rng2.standard_normal() + 1j * rng2.standard_normal()
                cE[l + m] = zE
                cE[l - m] = ((-1) ** m) * np.conj(zE)
                cB[l + m] = zB
                cB[l - m] = ((-1) ** m) * np.conj(zB)
            hE_lm[pos:pos + 2 * l + 1] = cE / math.sqrt((l - 1) * l * (l + 1) * (l + 2))
            hB_lm[pos:pos + 2 * l + 1] = 1j * cB / math.sqrt((l - 1) * (l + 2))
            pos += 2 * l + 1
        # Exact inner product Re <h_E, h_B>_{L^2(S^2)} (equals (1/2) int C^E_{AB} C^{B,AB} dOmega)
        eb_ip = abs(float(np.real(np.vdot(hE_lm, hB_lm)))) / (np.linalg.norm(hE_lm) * np.linalg.norm(hB_lm))
        eb_orth_errs.append(eb_ip)

    # --- Figure 3: Exact Christodoulou Gram Kernel & Binary-Entropy Decomposition ---
    gam_deg = np.linspace(0.0, 180.0, 361)
    u_g = np.sin(0.5 * np.deg2rad(gam_deg)) ** 2
    G_tot = G_gram_exact(u_g)
    G_ev = 0.25 - 0.5 * H2_bin(u_g)
    G_od = G_tot - G_ev

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.plot(gam_deg, G_tot, color=PAL["blue"], lw=2.2, label=r"$G(\gamma) = \frac{1}{3} - \frac{1}{6}u + u\ln u$")
    ax.plot(gam_deg, G_ev, color=PAL["teal"], ls="--", lw=1.9, label=r"$G_{\mathrm{even}}(\gamma) = \frac{1}{4} - \frac{1}{2}H_2(u)$")
    ax.plot(gam_deg, G_od, color=PAL["amber"], ls="-.", lw=1.7, label=r"$G_{\mathrm{odd}}(\gamma)$ (recoil parity-odd)")
    ax.scatter(np.rad2deg(gammas_check), quad_vals, color="black", s=26, zorder=6, label=r"Direct 2D $S^2$ quadrature check")
    ax.scatter([gamma1_deg, gamma2_deg], [0.0, 0.0], color=PAL["red"], marker="D", s=34, zorder=7,
               label=rf"Lambert-$W$ roots ({gamma1_deg:.1f}$^\circ$, {gamma2_deg:.1f}$^\circ$)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel(r"Burst separation angle $\gamma$ (degrees; $u = \sin^2(\gamma/2)$)")
    ax.set_ylabel(r"Normalized Gram correlation $G(\gamma)$")
    ax.set_title(r"(a) Exact Closed-Form Christodoulou Gram Kernel on $S^2$")
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.145, 0.365)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.3)

    ax = axes[1]
    # Two-burst efficiency map (p^2 + (1-p)^2)/3 + 2 p(1-p) G(gamma) across gamma and p
    g_grid = np.linspace(0.0, 180.0, 181)
    p_grid = np.linspace(0.0, 1.0, 101)
    GG, PP = np.meshgrid(g_grid, p_grid)
    UU = np.sin(0.5 * np.deg2rad(GG)) ** 2
    EFF = ((PP ** 2 + (1.0 - PP) ** 2) / 3.0 + 2.0 * PP * (1.0 - PP) * G_gram_exact(UU)) / (1.0 / 3.0)
    cs = ax.contourf(GG, PP, EFF, levels=np.linspace(0.3, 1.0, 15), cmap="Blues", alpha=0.58)
    cbar = fig.colorbar(cs, ax=ax, pad=0.03)
    cbar.set_label(r"Efficiency $\|h_{\mathrm{mem}}\|_{L^2}^2 / \|h_{\max}\|_{L^2}^2$", color="black")
    cbar.ax.tick_params(colors="black")
    cl = ax.contour(GG, PP, EFF, levels=[0.4, 0.5, 0.6, 0.75, 0.9], colors="black", linewidths=0.8)
    ax.clabel(cl, inline=True, fontsize=7.5, fmt="%.2f", colors="black",
              manual=[(74, 0.37), (105, 0.72), (102, 0.21), (170, 0.50), (132, 0.91)])
    ax.axvline(gamma_min_deg, color=PAL["red"], ls="--", lw=1.2, label=rf"Max cancellation $\gamma_{{\min}}={gamma_min_deg:.1f}^\circ$")
    ax.set_xlabel(r"Burst separation angle $\gamma$ (degrees)")
    ax.set_ylabel(r"Energy fraction $p$ in first burst")
    ax.set_title(r"(b) Constructive vs. Destructive Two-Burst Memory Interference")
    ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=7.7)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig03_gram_kernel_binary_entropy.pdf")

    # --- Figure 4: Spin-memory vs displacement-memory eigenvalues & E-B orthogonality ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.semilogy(ls_spin, lam_B, "s--", color=PAL["teal"], ms=4.5, lw=1.9,
                label=r"Spin memory $\lambda_\ell^B = [(\ell-1)(\ell+2)]^{-1/2}$ ($\max = \frac{1}{2}$)")
    ax.semilogy(ls_spin, lam_E, "o-", color=PAL["blue"], ms=4.5, lw=1.9,
                label=r"Displacement memory $\lambda_\ell^E = [(\ell-1)\ell(\ell+1)(\ell+2)]^{-1/2}$")
    ax.axhline(0.5, color=PAL["red"], ls=":", lw=1.2, label=r"Sharp $L^2$ spin-memory operator norm $1/2$")
    ax.set_xlabel(r"Multipole degree $\ell \geq 2$")
    ax.set_ylabel(r"Spectral singular value")
    ax.set_title(r"(a) Electric- vs. Magnetic-Parity Memory Singular Values")
    set_log_pow10(ax, "y")
    ax.set_ylim(2e-3, 0.85)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.4)

    ax = axes[1]
    ax.hist(spin_ratios, bins=22, color=PAL["teal"], alpha=0.72, edgecolor="black", lw=0.7,
            label=r"300 random divergence-free flux fields ($\ell \in [2,10]$)")
    ax.axvline(0.5, color=PAL["red"], ls="--", lw=1.8, label=r"Exact sharp operator norm ceiling $1/2$")
    ax.set_xlabel(r"Spin-memory $L^2$ ratio $\|\mathcal{S}_{\mathrm{mem}}\|_{L^2} / \|\mathcal{J}^\perp\|_{L^2}$")
    ax.set_ylabel(r"Count")
    ax.set_title("(b) Sharp Spin-Memory Operator Bound (E\u2013B Orthog. $\\leq 10^{-15}$)")
    ax.set_xlim(0.0, 0.54)
    ax.set_ylim(0, 82)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.7)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig04_spin_memory_spectral_orthogonality.pdf")

    return {
        "arb_orth0_err": arb_orth0_err,
        "arb_orth1_err": arb_orth1_err,
        "arb_gram_root_err": arb_gram_root_err,
        "gamma1_deg": gamma1_deg,
        "gamma2_deg": gamma2_deg,
        "gamma_min_deg": gamma_min_deg,
        "g_min": float(g_min_arb),
        "gamma_even_root_deg": gamma_ev_deg,
        "max_2d_gram_err": max_2d_gram_err,
        "max_spin_ratio": float(max(spin_ratios)),
        "max_eb_orth_err": float(max(eb_orth_errs)),
    }


# =============================================================================
# MODULE 3: Theorem 4.1 — BMS Soft-Graviton Decoherence, Frullani IR, & I_vel(v)
# =============================================================================
def run_module3(fig_dir: Path) -> dict:
    flint.ctx.dps = 65

    # 3A: 65-digit ARB verification of exact Frullani IR separation & effective UV timescale tau_eff:
    # 1) Gaussian news w(u) = (2 pi tau^2)^{-1/2} exp(-u^2/(2 tau^2)), |w_hat(omega)|^2 = exp(-omega^2 tau^2)
    #    Exact: int_{w_ir}^inf exp(-w^2)/w dw = (1/2) E_1(w_ir^2) = ln(1/(w_ir * exp(gamma_E/2))) + w_ir^2/2 - ...
    # 2) Lorentzian news w(u) = (1/pi)/(1+u^2), |w_hat(omega)|^2 = exp(-2 omega)
    #    Exact: int_{w_ir}^inf exp(-2w)/w dw = E_1(2 w_ir) = ln(1/(2 w_ir exp(gamma_E))) + 2 w_ir - ...
    # Check Gaussian exact int against Frullani double-integral tau_eff = exp(gamma_E/2) in 65-digit ARB!
    gam_e = flint.arb.const_euler()
    # Direct 65-digit ARB integration of int_{eps}^inf exp(-w^2)/w dw (split at w=1, w=e^t on [ln eps, 0])
    eps_ir = flint.arb(10) ** (-18)
    g_lo = flint.acb.integral(lambda t, _: (-(2 * t).exp()).exp(), flint.acb(eps_ir.log()), flint.acb(0)).real
    g_hi = flint.acb.integral(lambda z, _: (-z * z).exp() / z, flint.acb(1), flint.acb(14)).real
    g_exact = g_lo + g_hi
    g_asymp = (-eps_ir.log()) - gam_e / 2 + (eps_ir ** 2) / 2 - (eps_ir ** 4) / 8
    arb_frullani_gauss_err = float(abs(g_exact - g_asymp).upper())

    # Direct 65-digit ARB verification of exact sech^2 Frullani law:
    # int_{eps}^inf ((pi w / 2) / sinh(pi w / 2))^2 / w dw = int_{t0}^inf t / sinh^2(t) dt
    # = ln(1 / (eps * pi / e)) + (pi^2 / 24) eps^2 + O(eps^4)  (t0 = pi * eps / 2)!
    pi_a = flint.arb.pi()
    t0_s = pi_a * eps_ir / 2
    s_lo = flint.acb.integral(
        lambda u, _: (u.exp() / (u.exp().sinh())) ** 2,
        flint.acb(t0_s.log()), flint.acb(0),
    ).real
    s_hi = flint.acb.integral(
        lambda t, _: t / (t.sinh() ** 2),
        flint.acb(1), flint.acb(85),
    ).real
    s_exact = s_lo + s_hi
    tau_sech2_exact_arb = pi_a / flint.arb(1).exp()
    s_asymp = (-(eps_ir * tau_sech2_exact_arb).log()) + (pi_a ** 2) * (eps_ir ** 2) / 24
    arb_frullani_sech2_err = float(abs(s_exact - s_asymp).upper())

    # Direct check of exact all-velocity integral I_vel(v) in 65-digit ARB at v = 1/2 and v = 9/10!
    arb_ivel_err = 0.0
    for num, den in [(1, 2), (9, 10)]:
        v_a = flint.arb(num) / den
        i_num = (2 * flint.arb.pi()) * (v_a ** 4) * flint.acb.integral(
            lambda z, _, vv=flint.acb(v_a): ((1 - z * z) ** 2) / ((1 - vv * z) ** 2),
            flint.acb(-1), flint.acb(1),
        ).real
        i_ex = (2 * flint.arb.pi()) * (
            flint.arb(8) - (flint.arb(16) / 3) * (v_a ** 2) - 8 * (1 - v_a ** 2) * v_a.atanh() / v_a
        )
        arb_ivel_err = max(arb_ivel_err, float(abs(i_num - i_ex).upper()))

    # Numerical curves of exact int_{w_ir}^inf |w_hat(w)|^2 / w dw across w_ir*tau in [1e-4, 1.0]
    w_ir_grid = np.geomspace(1e-4, 0.5, 45)
    # 1) Gaussian: (1/2) E_1(w_ir^2), tau_eff = exp(gamma_E / 2)
    tau_eff_gauss = math.exp(0.5 * np.euler_gamma)
    J_gauss = 0.5 * special.exp1(w_ir_grid ** 2)
    # 2) sech^2: w(u) = (1/2) sech^2(u), w_hat(w) = (pi w / 2) / sinh(pi w / 2)
    #    Check tau_eff_sech2 numerically from limit as w_ir -> 1e-6:
    def J_sech2_eval(w0: float) -> float:
        val, _ = integrate.quad(
            lambda w: ((0.5 * math.pi * w / math.sinh(0.5 * math.pi * w)) ** 2) / w,
            w0, 40.0, epsabs=1e-13, epsrel=1e-13,
        )
        return float(val)
    J_sech2 = np.array([J_sech2_eval(w0) for w0 in w_ir_grid])
    tau_eff_sech2 = math.exp(-J_sech2_eval(1e-5) - math.log(1e-5))
    # 3) Lorentzian: E_1(2 w_ir), tau_eff = 2 exp(gamma_E)
    tau_eff_lor = 2.0 * math.exp(np.euler_gamma)
    J_lor = special.exp1(2.0 * w_ir_grid)

    # Check Frullani remainder O(w_ir^2) for Gaussian & sech^2 vs O(w_ir) for Lorentzian
    rem_gauss_1e4 = abs(J_gauss[0] - math.log(1.0 / (w_ir_grid[0] * tau_eff_gauss)))
    rem_lor_1e4 = abs(J_lor[0] - math.log(1.0 / (w_ir_grid[0] * tau_eff_lor)))

    # --- Figure 5: Frullani IR separation & Planck-scale memory decoherence ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.semilogx(w_ir_grid, J_gauss, "o-", color=PAL["blue"], ms=3.5, markevery=3, lw=1.9,
                label=rf"Gaussian news ($\tau_{{\mathrm{{eff}}}}/\tau = e^{{\gamma_E/2}} = {tau_eff_gauss:.3f}$)")
    ax.semilogx(w_ir_grid, J_sech2, "s--", color=PAL["teal"], ms=3.5, markevery=3, lw=1.8,
                label=rf"$\mathrm{{sech}}^2$ news ($\tau_{{\mathrm{{eff}}}}/\tau = \pi/e = {math.pi/math.e:.3f}$)")
    ax.semilogx(w_ir_grid, J_lor, "^-.", color=PAL["amber"], ms=3.5, markevery=3, lw=1.8,
                label=rf"Lorentzian news ($\tau_{{\mathrm{{eff}}}}/\tau = 2e^{{\gamma_E}} = {tau_eff_lor:.3f}$)")
    ax.semilogx(w_ir_grid, np.log(1.0 / (w_ir_grid * tau_eff_gauss)), ":", color="black", lw=1.1,
                label=r"Exact Frullani law $\ln(1/(\omega_{\mathrm{IR}}\tau_{\mathrm{eff}}))$")
    ax.set_xlabel(r"Dimensionless IR cutoff $\omega_{\mathrm{IR}}\tau$")
    ax.set_ylabel(r"Soft-graviton spectral integral $\int_{\omega_{\mathrm{IR}}}^\infty |\tilde{w}(\omega)|^2 \omega^{-1}\,d\omega$")
    ax.set_title(r"(a) Exact Frullani Logarithmic IR Separation Across Profiles")
    set_log_pow10(ax, "x")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.5)

    ax = axes[1]
    # Visibility |<Psi_1|Psi_2>| = exp(-0.5 * c * (E_rad/E_Pl)^2 * ln(1/(w_ir tau_eff))) at ln = 20
    e_rat = np.geomspace(0.03, 30.0, 150)
    L_ir = 20.0
    vis_gen = np.exp(-0.5 * (4.0 / (3.0 * math.pi)) * (e_rat ** 2) * L_ir)
    vis_ev = np.exp(-0.5 * (1.0 / math.pi) * (e_rat ** 2) * L_ir)
    vis_bbh = np.exp(-0.5 * (10801.0 / (158760.0 * math.pi)) * (e_rat ** 2) * L_ir)
    ax.semilogx(e_rat, vis_gen, color=PAL["red"], lw=2.0, label=r"Universal ceiling $\frac{4}{3\pi}(E_{\mathrm{rad}}/E_{\mathrm{Pl}})^2$")
    ax.semilogx(e_rat, vis_ev, color=PAL["teal"], ls="--", lw=1.9, label=r"Zero-recoil ceiling $\frac{1}{\pi}(E_{\mathrm{rad}}/E_{\mathrm{Pl}})^2$")
    ax.semilogx(e_rat, vis_bbh, color=PAL["blue"], ls="-.", lw=2.0, label=r"Quasi-circular BBH $\frac{10801}{158760\pi}(E_{\mathrm{rad}}/E_{\mathrm{Pl}})^2$")
    ax.axhline(math.exp(-1.0), color="black", ls=":", lw=1.1, label=r"Decoherence threshold $1/e$ ($\langle N_\Delta, N_\Delta\rangle = 2$)")
    ax.set_xlabel(r"Radiated energy in Planck units $E_{\mathrm{rad}} / E_{\mathrm{Pl}}$")
    ax.set_ylabel(r"Soft-graviton superposition visibility $|\langle\Psi_1|\Psi_2\rangle|$")
    ax.set_title(r"(b) Nonlinear-Memory Decoherence Bounds ($\ln(\omega_{\mathrm{IR}}\tau_{\mathrm{eff}})^{-1} = 20$)")
    set_log_pow10(ax, "x")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.2)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig05_soft_graviton_frullani_ir.pdf")

    # --- Figure 6: Exact all-velocity relativistic linear-memory integral I_vel(v) ---
    v_grid = np.concatenate([np.geomspace(1e-2, 0.9, 60), 1.0 - np.geomspace(1e-1, 1e-4, 40)[1:]])
    iv_vals = I_vel_exact(v_grid)
    iv_nr = (32.0 * math.pi / 15.0) * (v_grid ** 4)
    gam_L = 1.0 / np.sqrt(1.0 - v_grid ** 2)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.loglog(v_grid, iv_vals, color=PAL["blue"], lw=2.2, label=r"Exact relativistic $I_{\mathrm{vel}}(v)$")
    ax.loglog(v_grid, iv_nr, color=PAL["red"], ls="--", lw=1.7, label=r"Non-relativistic quadrupole $\frac{32\pi}{15}(v/c)^4$")
    ax.axhline(16.0 * math.pi / 3.0, color=PAL["teal"], ls=":", lw=1.5,
               label=r"Christodoulou null ceiling $\frac{16\pi}{3} \approx 16.755$")
    ax.set_xlabel(r"Kick velocity $v / c$")
    ax.set_ylabel(r"Angular memory norm $I_{\mathrm{vel}}(v)$")
    ax.set_title(r"(a) Exact All-Velocity Linear-Memory Norm $I_{\mathrm{vel}}(v)$")
    set_log_pow10(ax, "both")
    ax.set_ylim(1e-8, 40.0)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=7.8)

    ax = axes[1]
    # Fixed rest-mass decoherence coefficient vs Lorentz factor gamma_L: (1/(4 pi^2)) * gamma_L^2 * I_vel(v)
    c_mass = (gam_L ** 2) * iv_vals / (4.0 * math.pi ** 2)
    c_asymp = (4.0 / (3.0 * math.pi)) * (gam_L ** 2)
    ax.loglog(gam_L, c_mass, color=PAL["purple"], lw=2.2, label=r"Exact coefficient $\frac{\gamma_L^2}{4\pi^2} I_{\mathrm{vel}}(v)$")
    ax.loglog(gam_L, c_asymp, color=PAL["teal"], ls="--", lw=1.6, label=r"Ultra-relativistic asymptote $\frac{4}{3\pi}\gamma_L^2$")
    ax.set_xlabel(r"Lorentz factor $\gamma_L = (1 - v^2/c^2)^{-1/2}$")
    ax.set_ylabel(r"Decoherence slope per $(M/M_{\mathrm{Pl}})^2 \ln(\omega_{\mathrm{IR}}\tau_{\mathrm{eff}})^{-1}$")
    ax.set_title(r"(b) Fixed-Rest-Mass Relativistic Decoherence Amplification")
    set_log_pow10(ax, "both")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=7.8)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig06_relativistic_linear_decoherence.pdf")

    return {
        "arb_frullani_gauss_err": arb_frullani_gauss_err,
        "arb_frullani_sech2_err": arb_frullani_sech2_err,
        "arb_ivel_err": arb_ivel_err,
        "tau_eff_gauss": tau_eff_gauss,
        "tau_eff_sech2": tau_eff_sech2,
        "tau_eff_sech2_exact_pi_over_e": math.pi / math.e,
        "tau_eff_lor": tau_eff_lor,
        "rem_gauss_1e4": float(rem_gauss_1e4),
        "rem_lor_1e4": float(rem_lor_1e4),
        "ivel_v0999": float(I_vel_exact(0.999)),
        "ivel_ceiling": 16.0 * math.pi / 3.0,
    }


# =============================================================================
# MODULE 4: Theorems 5.1 & 5.2 — Finite-Band SNR Roll-Off & Stacking Bounds
# =============================================================================
def psd_aligo_analytic(f: np.ndarray) -> np.ndarray:
    """Published analytic aLIGO design-sensitivity approximation (Ajith 2011 / standard seismic+thermal+shot)."""
    x = f / 215.0
    s0 = 1.0e-49
    return s0 * ((x ** (-4.14)) - 5.0 * (x ** (-2.0)) + 111.0 * (1.0 - x * x + 0.5 * (x ** 4)) / (1.0 + 0.5 * x * x))


def psd_et_d_analytic(f: np.ndarray) -> np.ndarray:
    """Analytic approximation to Einstein Telescope ET-D sensitivity (Hild et al. 2011 scale, f in [3, 4000] Hz)."""
    x = f / 200.0
    # Steep seismic wall below 4 Hz + thermal/quantum floor ~ 3e-25 Hz^{-1/2} around 100 Hz
    return (1.0e-50) * (0.25 * (f / 8.0) ** (-10.0) + 1.4 * (x ** (-2.5)) + 0.9 + 1.8 * (x ** 2.0))


def psd_lisa_rcl19(f: np.ndarray) -> np.ndarray:
    """Published analytic LISA sky-averaged sensitivity curve (Robson, Cornish, Liu, CQG 2019, eqs. 1, 10-13)."""
    L = 2.5e9
    f_star = 19.09e-3
    P_oms = (1.5e-11) ** 2 * (1.0 + (2.0e-3 / f) ** 4)
    P_acc = (3.0e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8.0e-3) ** 4)
    S_n = (10.0 / (3.0 * L * L)) * (P_oms + 4.0 * P_acc / ((2.0 * math.pi * f) ** 4)) * (1.0 + 0.6 * (f / f_star) ** 2)
    return S_n


def run_module4(fig_dir: Path) -> dict:
    flint.ctx.dps = 65

    # 4A: 65-digit ARB verification of the exact Bernoulli/Bose-Einstein tanh SNR integral:
    # int_{f0}^inf df / sinh^2(pi^2 f tau) == (coth(pi^2 f0 tau) - 1) / (pi^2 tau) = 2 / (pi^2 tau (e^{2 pi^2 f0 tau} - 1))
    arb_bernoulli_err = 0.0
    pi_a = flint.arb.pi()
    for x_num, x_den in [(1, 2), (2, 1), (5, 1)]:
        # Set f0 = x / (2 pi^2), tau = 1 -> pi^2 f0 tau = x / 2
        x_a = flint.arb(x_num) / x_den
        f0_a = x_a / (2 * pi_a * pi_a)
        # Integrate up to f_max = f0 + 12 (tail < 1e-100)
        int_v = flint.acb.integral(
            lambda z, _, pc=flint.acb(pi_a): 1 / ((pc * pc * z).sinh() ** 2),
            flint.acb(f0_a), flint.acb(f0_a + 12),
        ).real
        # Ratio to impulsive 1/(pi^4 f0) = (pi^2) * int_v * (pi^2 f0) -> exact x/(e^x - 1)!
        rat_num = (pi_a ** 4) * f0_a * int_v
        rat_ex = x_a / (x_a.exp() - 1)
        arb_bernoulli_err = max(arb_bernoulli_err, float(abs(rat_num - rat_ex).upper()))

    # Compare tanh, Gaussian erf, and exponential rise attenuation factors on flat noise
    ft_grid = np.geomspace(1e-3, 0.4, 50)
    x_be = 2.0 * (math.pi ** 2) * ft_grid
    att_tanh = x_be / np.expm1(x_be)
    att_gauss = []
    att_exp = []
    for ft in ft_grid:
        # Gaussian step: |Phi_dot_hat(f tau)|^2 = exp(-(2 pi f tau)^2)
        vg, _ = integrate.quad(lambda u: math.exp(-((2.0 * math.pi * u) ** 2)) / (u * u), ft, 5.0, epsabs=1e-13, epsrel=1e-13)
        att_gauss.append(vg * ft)
        # Exponential one-sided step: |Phi_dot_hat(f tau)|^2 = 1 / (1 + (2 pi f tau)^2)
        ve, _ = integrate.quad(lambda u: 1.0 / ((1.0 + (2.0 * math.pi * u) ** 2) * u * u), ft, 500.0, epsabs=1e-13, epsrel=1e-13)
        att_exp.append(ve * ft)
    att_gauss = np.array(att_gauss)
    att_exp = np.array(att_exp)

    # 4B: Coherent vs incoherent stacking exact Le Cam / chi^2 verification + Monte Carlo
    # Exact check of E_{N(0,1)}[e^{-rho^2} cosh^2(rho Y)] == cosh(rho^2) in 65-digit ARB!
    arb_chi2_err = 0.0
    for rho_n in [flint.arb(1) / 5, flint.arb(7) / 10, flint.arb(3) / 2]:
        lhs = ((-rho_n * rho_n).exp() / (2 * pi_a).sqrt()) * flint.acb.integral(
            lambda z, _, r=flint.acb(rho_n): (-(z * z) / 2).exp() * ((r * z).cosh() ** 2),
            flint.acb(-20), flint.acb(20),
        ).real
        rhs = (rho_n * rho_n).cosh()
        arb_chi2_err = max(arb_chi2_err, float(abs(lhs - rhs).upper()))

    # Monte Carlo detection power comparison at single-event rho_0 = 0.25 across N in [10, 800]
    rng4 = np.random.default_rng(202612294)
    rho0 = 0.25
    N_list = [10, 25, 50, 100, 200, 400, 800]
    n_mc = 4000
    tv_bound_list = []
    power_coh_list = []
    power_incoh_ll_list = []
    power_incoh_quad_list = []
    alpha_fa = 0.05
    for N_ev in N_list:
        tv_b = 0.5 * math.sqrt(max(0.0, (math.cosh(rho0 * rho0) ** N_ev) - 1.0))
        tv_bound_list.append(min(1.0, tv_b))
        # Null H0 samples (n_mc, N_ev)
        Y0 = rng4.standard_normal((n_mc, N_ev))
        # Alt H1 samples with random signs s_k in {-1, +1}
        signs = rng4.choice([-1.0, 1.0], size=(n_mc, N_ev))
        Y1 = rng4.standard_normal((n_mc, N_ev)) + rho0 * signs

        # Coherent statistic (knows signs): sum s_k Y_k / sqrt(N)
        t_coh_0 = np.sum(signs * Y0, axis=1) / math.sqrt(N_ev)
        t_coh_1 = np.sum(signs * Y1, axis=1) / math.sqrt(N_ev)
        thr_coh = float(np.quantile(t_coh_0, 1.0 - alpha_fa))
        power_coh_list.append(float(np.mean(t_coh_1 > thr_coh)))

        # Exact incoherent log-likelihood ratio: sum ln cosh(rho0 Y_k)
        # use logaddexp for stability: ln cosh(z) = |z| + log1p(exp(-2|z|)) - ln 2
        def log_cosh(z):
            az = np.abs(z)
            return az + np.log1p(np.exp(-2.0 * az)) - math.log(2.0)

        t_ll_0 = np.sum(log_cosh(rho0 * Y0), axis=1)
        t_ll_1 = np.sum(log_cosh(rho0 * Y1), axis=1)
        thr_ll = float(np.quantile(t_ll_0, 1.0 - alpha_fa))
        power_incoh_ll_list.append(float(np.mean(t_ll_1 > thr_ll)))

        # Locally optimal quadratic statistic: sum (Y_k^2 - 1)
        t_q_0 = np.sum(Y0 * Y0 - 1.0, axis=1)
        t_q_1 = np.sum(Y1 * Y1 - 1.0, axis=1)
        thr_q = float(np.quantile(t_q_0, 1.0 - alpha_fa))
        power_incoh_quad_list.append(float(np.mean(t_q_1 > thr_q)))

    # --- Figure 7: Finite-Band SNR Roll-Off & Mass Scaling ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.semilogx(ft_grid, att_tanh, color=PAL["blue"], lw=2.2,
                label=r"Exact $\tanh$ step: $\frac{x}{e^x - 1}$ ($x = 2\pi^2 f_{\mathrm{low}}\tau$)")
    ax.semilogx(ft_grid, att_gauss, color=PAL["teal"], ls="--", lw=1.9, label=r"Gaussian $\mathrm{erf}$ step")
    ax.semilogx(ft_grid, att_exp, color=PAL["amber"], ls="-.", lw=1.8, label=r"One-sided exponential step")
    ax.axvline(1.0 / (2.0 * math.pi ** 2), color=PAL["red"], ls=":", lw=1.3,
               label=r"Exact knee $f_{\mathrm{low}}\tau = \frac{1}{2\pi^2} \approx 0.0507$")
    ax.set_xlabel(r"Dimensionless cutoff-timescale product $f_{\mathrm{low}}\tau$")
    ax.set_ylabel(r"SNR$^2$ retention factor $\rho_{\mathrm{mem}}^2(\tau) / \rho_{\mathrm{mem}}^2(0)$")
    ax.set_title("(a) Exact Bernoulli/Bose\u2013Einstein Finite-Band Roll-Off")
    set_log_pow10(ax, "x")
    ax.set_ylim(-0.03, 1.06)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, edgecolor="black", fontsize=7.6)

    ax = axes[1]
    # Single-event edge-on BBH memory SNR vs M_tot at fixed D_L = 500 Mpc (eps_rad = 0.048, tau = 20 G M / c^3)
    m_ground = np.geomspace(10.0, 500.0, 45)
    f_al = np.geomspace(15.0, 2000.0, 600)
    s_al = psd_aligo_analytic(f_al)
    f_et = np.geomspace(3.0, 2000.0, 600)
    s_et = psd_et_d_analytic(f_et)

    def bb_snr_curve(masses, f_arr, s_arr, d_mpc, eps_rad=0.048):
        out_s = []
        for M_sol in masses:
            dh = (17.0 / 24.0) * (eps_rad * M_sol * GM_SUN_OVER_C2) / (d_mpc * MPC_SI)
            tau = 20.0 * M_sol * GM_SUN_OVER_C3
            arg = np.clip((math.pi ** 2) * f_arr * tau, 1e-12, 300.0)
            h_tilde_sq = ((dh / (2.0 * math.pi * f_arr)) ** 2) * ((arg / np.sinh(arg)) ** 2)
            snr2 = 4.0 * float(TRAPZ(h_tilde_sq / s_arr, f_arr))
            out_s.append(math.sqrt(max(snr2, 0.0)))
        return np.array(out_s)

    snr_al_m = bb_snr_curve(m_ground, f_al, s_al, 500.0)
    snr_et_m = bb_snr_curve(m_ground, f_et, s_et, 500.0)
    # Impulsive (tau=0) reference for aLIGO to make roll-off visible
    snr_al_imp = np.array([
        math.sqrt(4.0 * float(TRAPZ((((17.0 / 24.0) * (0.048 * M_sol * GM_SUN_OVER_C2) / (500.0 * MPC_SI)) / (2.0 * math.pi * f_al)) ** 2 / s_al, f_al)))
        for M_sol in m_ground
    ])
    ax.loglog(m_ground, snr_et_m, color=PAL["teal"], lw=2.1, label=r"Einstein Telescope (ET-D, $f_{\mathrm{low}}=3\,$Hz)")
    ax.loglog(m_ground, snr_al_m, color=PAL["blue"], lw=2.1, label=r"aLIGO design ($f_{\mathrm{low}}=15\,$Hz, exact $\tanh$ roll-off)")
    ax.loglog(m_ground, snr_al_imp, color=PAL["red"], ls=":", lw=1.6, label=r"aLIGO impulsive limit ($\tau \to 0$, no roll-off)")
    ax.axhline(1.0, color="black", ls="--", lw=0.9)
    ax.set_xlabel(r"Detector-frame total mass $M_{\mathrm{tot}}^{\mathrm{det}}$ ($M_\odot$, at $D_L = 500\,$Mpc, edge-on)")
    ax.set_ylabel(r"Single-event memory matched-filter SNR $\rho_{\mathrm{mem}}$")
    ax.set_title(r"(b) High-Mass Exponential Roll-Off in Ground Detectors")
    set_log_pow10(ax, "both")
    ax.set_ylim(1e-2, 4e2)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.3)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig07_finite_band_snr_rolloff.pdf")

    # --- Figure 8: Coherent vs Incoherent Stacking Sharp Separation ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.semilogx(N_list, power_coh_list, "o-", color=PAL["blue"], ms=4.5, lw=2.0,
                label=r"Coherent stacking (known sign, $N^{1/2}$)")
    ax.semilogx(N_list, power_incoh_ll_list, "s--", color=PAL["teal"], ms=4.5, lw=1.9,
                label=r"Optimal incoherent $\Lambda_{\mathrm{incoh}}$ (unknown sign)")
    ax.semilogx(N_list, power_incoh_quad_list, "^:", color=PAL["amber"], ms=4.5, lw=1.7,
                label=r"Quadratic test $T_{\mathrm{quad}} = \sum (Y_k^2 - 1)$")
    ax.semilogx(N_list, np.minimum(1.0, alpha_fa + np.array(tv_bound_list)), color=PAL["red"], ls="-.", lw=1.8,
                label=r"Exact Le Cam ceiling $\alpha + \frac{1}{2}\sqrt{\cosh(\rho_0^2)^N - 1}$")
    ax.set_xlabel(r"Catalog size $N$ ($\rho_0 = 0.25$, false-alarm rate $\alpha = 0.05$)")
    ax.set_ylabel(r"Detection power $\mathbb{P}_{H_1}(\mathrm{detect})$")
    ax.set_title(r"(a) Exact Le Cam Ceiling vs. Optimal Stacking Tests")
    set_log_pow10(ax, "x")
    ax.set_ylim(0.0, 1.12)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.2)

    ax = axes[1]
    rho_scan = np.geomspace(0.05, 0.8, 80)
    snr_tgt = 3.0
    N_coh_req = (snr_tgt / rho_scan) ** 2
    # Exact quadratic SNR = sqrt(N/2) * rho^2 = snr_tgt -> N_quad = 2 * snr_tgt^2 / rho^4
    N_inc_req = 2.0 * (snr_tgt ** 2) / (rho_scan ** 4)
    # Exact Le Cam TV >= 0.5 lower bound: cosh(rho^2)^N - 1 >= 1 -> N >= ln(2)/ln(cosh(rho^2))
    N_lecam_lb = math.log(2.0) / np.log(np.cosh(rho_scan ** 2))
    ax.loglog(rho_scan, N_coh_req, color=PAL["blue"], lw=2.1, label=r"Coherent $3\sigma$ threshold $N_{\mathrm{coh}} = 9/\rho_0^2$")
    ax.loglog(rho_scan, N_inc_req, color=PAL["teal"], ls="--", lw=2.1, label=r"Incoherent quadratic $3\sigma$: $N_{\mathrm{quad}} = 18/\rho_0^4$")
    ax.loglog(rho_scan, N_lecam_lb, color=PAL["red"], ls=":", lw=1.9, label=r"Le Cam lower floor $\ln 2 / \ln\cosh(\rho_0^2)$ ($\mathrm{TV}\geq 0.5$)")
    ax.set_xlabel(r"Single-event memory SNR $\rho_0$")
    ax.set_ylabel(r"Required catalog size $N$")
    ax.set_title(r"(b) Quadratic Penalty $N_{\mathrm{quad}}/N_{\mathrm{coh}} = 2/\rho_0^2$ ($200\times$ at $\rho_0=0.1$)")
    set_log_pow10(ax, "both")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.3)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig08_coherent_vs_incoherent_stacking.pdf")

    return {
        "arb_bernoulli_err": arb_bernoulli_err,
        "arb_chi2_err": arb_chi2_err,
        "knee_ftau": 1.0 / (2.0 * math.pi ** 2),
        "power_coh_N100": power_coh_list[3],
        "power_incoh_ll_N100": power_incoh_ll_list[3],
        "lecam_upper_N100": min(1.0, alpha_fa + tv_bound_list[3]),
        "lecam_all_valid": bool(all(p <= min(1.0, alpha_fa + tv) + 0.025 for p, tv in zip(power_incoh_ll_list, tv_bound_list))),
    }


# =============================================================================
# MODULE 5: Theorem 6.1 — Hawking Area Ceiling & Multi-Band BBH Confrontation
# =============================================================================
def run_module5(fig_dir: Path) -> dict:
    # Exact Hawking area ceiling for equal-mass Kerr merger with aligned spin chi in [0, 1]:
    # M_f >= (M_tot / 2) * sqrt(1 + sqrt(1 - chi^2)) -> eps_max(chi) = 1 - 0.5 * sqrt(1 + sqrt(1 - chi^2))
    # More generally for symmetric mass ratio eta = q/(1+q)^2 with equal spin chi:
    # A_1 + A_2 = 8 pi (M_1^2 + M_2^2)(1 + sqrt(1-chi^2)) <= 16 pi M_f^2
    # => M_f / M_tot >= sqrt((1 - 2 eta)(1 + sqrt(1-chi^2)) / 2)
    def eps_hawking(eta: np.ndarray | float, chi: np.ndarray | float):
        return 1.0 - np.sqrt(0.5 * (1.0 - 2.0 * eta) * (1.0 + np.sqrt(1.0 - chi * chi)))

    # Published benchmark parameters (Abbott et al. 2016 PRL 116 061102; Abbott et al. 2020 PRL 125 101102; SMBBH LISA reference)
    f_al = np.geomspace(15.0, 2000.0, 800)
    s_al = psd_aligo_analytic(f_al)
    f_et = np.geomspace(3.0, 2000.0, 800)
    s_et = psd_et_d_analytic(f_et)
    f_li = np.geomspace(1e-4, 0.5, 800)
    s_li = psd_lisa_rcl19(f_li)

    def event_metrics(name: str, m_src: float, e_src: float, d_mpc: float, z: float, f_arr, s_arr):
        m_det = (1.0 + z) * m_src
        e_det = (1.0 + z) * e_src
        dh_edge = (17.0 / 24.0) * (e_det * GM_SUN_OVER_C2) / (d_mpc * MPC_SI)
        dh_ceil = 4.0 * (e_det * GM_SUN_OVER_C2) / (d_mpc * MPC_SI)
        tau_s = 20.0 * (m_det - e_det) * GM_SUN_OVER_C3
        arg = np.clip((math.pi ** 2) * f_arr * tau_s, 1e-12, 300.0)
        h_tilde_sq = ((dh_edge / (2.0 * math.pi * f_arr)) ** 2) * ((arg / np.sinh(arg)) ** 2)
        snr_exact = math.sqrt(4.0 * float(TRAPZ(h_tilde_sq / s_arr, f_arr)))
        snr_imp = math.sqrt(4.0 * float(TRAPZ(((dh_edge / (2.0 * math.pi * f_arr)) ** 2) / s_arr, f_arr)))
        return {
            "name": name,
            "z": z,
            "M_src_Msun": m_src,
            "E_src_Msun": e_src,
            "M_det_Msun": m_det,
            "E_det_Msun": e_det,
            "D_L_Mpc": d_mpc,
            "dh_edge_on": dh_edge,
            "dh_universal_ceil": dh_ceil,
            "tau_ms": tau_s * 1e3,
            "f_knee_Hz": 1.0 / (2.0 * math.pi ** 2 * tau_s),
            "snr_exact": snr_exact,
            "snr_impulsive": snr_imp,
            "rolloff_ratio": snr_exact / snr_imp if snr_imp > 0 else 0.0,
        }

    # Published source-frame masses & redshifts (Abbott et al. 2016: z=0.09; Abbott et al. 2020: z=0.82; LISA SMBBH: z=1.0)
    ev_gw150914_al = event_metrics("GW150914 (aLIGO)", 65.0, 3.0, 410.0, 0.09, f_al, s_al)
    ev_gw150914_et = event_metrics("GW150914 (ET-D)", 65.0, 3.0, 410.0, 0.09, f_et, s_et)
    ev_gw190521_al = event_metrics("GW190521 (aLIGO)", 150.0, 7.6, 5300.0, 0.82, f_al, s_al)
    ev_gw190521_et = event_metrics("GW190521 (ET-D)", 150.0, 7.6, 5300.0, 0.82, f_et, s_et)
    ev_smbbh_lisa = event_metrics("SMBBH 1e6 Msun z=1 (LISA)", 1.0e6, 5.0e4, 6600.0, 1.0, f_li, s_li)

    # --- Figure 9: Hawking Area Thermodynamic Ceiling vs BBH Mergers ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    chi_g = np.linspace(0.0, 0.9999, 200)
    for q_val, lbl, col, ls in [
        (1.0, r"Equal mass $q=1$ ($\eta=1/4$)", PAL["blue"], "-"),
        (0.5, r"Mass ratio $q=1/2$ ($\eta=2/9$)", PAL["teal"], "--"),
        (0.2, r"Mass ratio $q=1/5$ ($\eta=5/36$)", PAL["amber"], "-."),
    ]:
        eta_v = q_val / ((1.0 + q_val) ** 2)
        ax.plot(chi_g, eps_hawking(eta_v, chi_g), color=col, ls=ls, lw=2.0, label=lbl)
    ax.axhline(1.0 - 1.0 / math.sqrt(2.0), color="black", ls=":", lw=1.1, label=r"Schwarzschild ceiling $1 - 2^{-1/2} = 0.293$")
    ax.axhline(0.048, color=PAL["red"], ls=":", lw=1.2, label=r"Typical non-spinning BBH $\varepsilon_{\mathrm{rad}} \approx 0.048$")
    ax.set_xlabel(r"Initial dimensionless black-hole spin $\chi = a/M$")
    ax.set_ylabel(r"Hawking area ceiling $\varepsilon_{\max} = E_{\mathrm{rad}}^{\max} / M_{\mathrm{tot}}$")
    ax.set_title(r"(a) Hawking Area Bound on Radiated Energy Fraction")
    ax.set_ylim(0.0, 0.54)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.5)

    ax = axes[1]
    # Dimensionless L^2 memory ceiling ||c^2 D_L h_mem / (G M_tot)||_{L^2} / sqrt(4 pi)
    # = sqrt(16/3) * eps_max (universal burst), sqrt(4) * eps_max (zero-recoil), sqrt(16 * 10801/635040) * eps (BBH)
    rms_univ = math.sqrt(16.0 / 3.0) * eps_hawking(0.25, chi_g)
    rms_even = 2.0 * eps_hawking(0.25, chi_g)
    rms_bbh_ceil = math.sqrt(16.0 * 10801.0 / 635040.0) * eps_hawking(0.25, chi_g)
    rms_gw15 = math.sqrt(16.0 * 10801.0 / 635040.0) * (3.0 / 65.0)
    rms_gw19 = math.sqrt(16.0 * 10801.0 / 635040.0) * (7.6 / 150.0)
    ax.semilogy(chi_g, rms_univ, color=PAL["red"], lw=2.0, label=r"Universal thermodynamic ceiling $\sqrt{16/3}\,\varepsilon_{\max}$")
    ax.semilogy(chi_g, rms_even, color=PAL["teal"], ls="--", lw=1.9, label=r"Zero-recoil ceiling $2\,\varepsilon_{\max}$")
    ax.semilogy(chi_g, rms_bbh_ceil, color=PAL["blue"], ls="-.", lw=1.9, label=r"Quasi-circular BBH ceiling ($\sqrt{16\cdot\frac{10801}{635040}}\,\varepsilon_{\max}$)")
    ax.scatter([0.05, 0.70], [rms_gw15, rms_gw19], color="black", s=45, zorder=6, label=r"Published GW150914 & GW190521 estimates")
    ax.annotate("GW150914", (0.05, rms_gw15), xytext=(0.14, rms_gw15 * 0.55), fontsize=8.0, color="black",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.annotate("GW190521", (0.70, rms_gw19), xytext=(0.56, rms_gw19 * 0.45), fontsize=8.0, color="black",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.set_xlabel(r"Initial black-hole spin $\chi$")
    ax.set_ylabel(r"Sky-RMS memory $(c^2 D_L / (G M_{\mathrm{tot}}^{\mathrm{det}}))\|h_{\mathrm{mem}}\|_{\mathrm{rms}}$")
    ax.set_title(r"(b) Thermodynamic Memory Ceilings vs. Published BBH Mergers")
    set_log_pow10(ax, "y")
    ax.set_ylim(5e-3, 18.0)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.2)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig09_thermodynamic_hawking_memory_ceiling.pdf")

    # --- Figure 10: Multi-Band Characteristic Strain & Observability Contours ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    ax.loglog(f_li, np.sqrt(f_li * s_li), color=PAL["purple"], lw=2.0, label="LISA $\\sqrt{f S_n(f)}$ (Robson\u2013Cornish\u2013Liu 2019)")
    ax.loglog(f_et, np.sqrt(f_et * s_et), color=PAL["teal"], lw=2.0, label=r"Einstein Telescope ET-D $\sqrt{f S_n(f)}$")
    ax.loglog(f_al, np.sqrt(f_al * s_al), color=PAL["blue"], lw=2.0, label=r"aLIGO design $\sqrt{f S_n(f)}$")

    def char_strain_mem(f_a, dh, tau_s):
        arg = np.clip((math.pi ** 2) * f_a * tau_s, 1e-12, 300.0)
        return 2.0 * f_a * (dh / (2.0 * math.pi * f_a)) * (arg / np.sinh(arg))

    ax.loglog(f_li, char_strain_mem(f_li, ev_smbbh_lisa["dh_edge_on"], ev_smbbh_lisa["tau_ms"] * 1e-3),
              color=PAL["purple"], ls="--", lw=1.7, label=r"SMBBH $10^6 M_\odot^{\mathrm{src}}$ ($z=1$, edge-on)")
    ax.loglog(f_et, char_strain_mem(f_et, ev_gw150914_et["dh_edge_on"], ev_gw150914_et["tau_ms"] * 1e-3),
              color=PAL["red"], ls="-.", lw=1.8, label=r"GW150914 ($z=0.09, 410\,$Mpc, edge-on)")
    ax.loglog(f_et, char_strain_mem(f_et, ev_gw190521_et["dh_edge_on"], ev_gw190521_et["tau_ms"] * 1e-3),
              color=PAL["amber"], ls=":", lw=2.0, label=r"GW190521 ($z=0.82, 5.3\,$Gpc, edge-on)")
    ax.set_xlabel(r"Frequency $f$ (Hz)")
    ax.set_ylabel(r"Characteristic strain $h_c(f) = 2f|\tilde{h}_{\mathrm{mem}}(f)|$ or $\sqrt{f S_n(f)}$")
    ax.set_title(r"(a) Multi-Band Memory Spectra & Roll-Off Knees")
    set_log_pow10(ax, "both")
    ax.set_xlim(1e-4, 2e3)
    ax.set_ylim(1e-25, 2e-17)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=6.6)

    ax = axes[1]
    # Exact horizon distance D_L(M_tot) for single-event memory SNR = 1 and SNR = 5 across LISA, ET-D, aLIGO
    def horizon_dist_mpc(masses, f_arr, s_arr, snr_tgt=5.0, eps_rad=0.048):
        dists = []
        for M_sol in masses:
            dh_1mpc = (17.0 / 24.0) * (eps_rad * M_sol * GM_SUN_OVER_C2) / MPC_SI
            tau = 20.0 * (1.0 - eps_rad) * M_sol * GM_SUN_OVER_C3
            arg = np.clip((math.pi ** 2) * f_arr * tau, 1e-12, 300.0)
            h_sq = ((dh_1mpc / (2.0 * math.pi * f_arr)) ** 2) * ((arg / np.sinh(arg)) ** 2)
            snr_1mpc = math.sqrt(4.0 * float(TRAPZ(h_sq / s_arr, f_arr)))
            dists.append(snr_1mpc / snr_tgt)
        return np.array(dists)

    m_al_g = np.geomspace(10.0, 400.0, 40)
    m_et_g = np.geomspace(10.0, 2000.0, 45)
    m_li_g = np.geomspace(3e4, 3e7, 45)
    ax.loglog(m_al_g, horizon_dist_mpc(m_al_g, f_al, s_al, 1.0), color=PAL["blue"], lw=2.0, label=r"aLIGO ($\rho_{\mathrm{mem}}=1$ horizon)")
    ax.loglog(m_et_g, horizon_dist_mpc(m_et_g, f_et, s_et, 5.0), color=PAL["teal"], lw=2.0, label=r"ET-D ($\rho_{\mathrm{mem}}=5$ detection horizon)")
    ax.loglog(m_li_g, horizon_dist_mpc(m_li_g, f_li, s_li, 5.0), color=PAL["purple"], lw=2.0, label=r"LISA ($\rho_{\mathrm{mem}}=5$ detection horizon)")
    ax.scatter([ev_gw150914_al["M_det_Msun"], ev_gw190521_al["M_det_Msun"], ev_smbbh_lisa["M_det_Msun"]], [410.0, 5300.0, 6600.0], color=PAL["red"], s=42, zorder=6, label=r"Benchmark events (GW150914, GW190521, $z=1$)")
    ax.set_xlabel(r"Detector-frame total mass $M_{\mathrm{tot}}^{\mathrm{det}} = (1+z)M_{\mathrm{tot}}^{\mathrm{src}}$ ($M_\odot$, edge-on)")
    ax.set_ylabel(r"Memory detection horizon distance $D_L$ (Mpc)")
    ax.set_title(r"(b) Single-Event Memory Horizon Across Three Bands")
    set_log_pow10(ax, "both")
    ax.set_ylim(10.0, 2e6)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.0)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig10_multiband_detector_observability.pdf")

    # --- Figure 11: Soft-Graviton Decoherence Phase Landscape ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    T_ratio = np.geomspace(1e1, 1e40, 160)  # T_obs / tau_eff = 1/(w_ir tau_eff)
    ln_T = np.log(T_ratio)
    # Threshold <N, N> = 2 (visibility = 1/e): c * (E/E_Pl)^2 * ln_T = 2 -> E/E_Pl = sqrt(2 / (c * ln_T))
    e_thr_gen = np.sqrt(2.0 / ((4.0 / (3.0 * math.pi)) * ln_T))
    e_thr_ev = np.sqrt(2.0 / ((1.0 / math.pi) * ln_T))
    e_thr_bbh = np.sqrt(2.0 / ((10801.0 / (158760.0 * math.pi)) * ln_T))
    ax.loglog(T_ratio, e_thr_gen, color=PAL["red"], lw=2.0, label=r"Universal ceiling ($4/(3\pi)$)")
    ax.loglog(T_ratio, e_thr_ev, color=PAL["teal"], ls="--", lw=1.9, label=r"Zero-recoil ceiling ($1/\pi$)")
    ax.loglog(T_ratio, e_thr_bbh, color=PAL["blue"], ls="-.", lw=2.0, label=r"Quasi-circular BBH ($\frac{10801}{158760\pi}$)")
    ax.fill_between(T_ratio, e_thr_gen, 20.0, color=PAL["red"], alpha=0.09, label=r"Gravitationally decohered ($|\langle\Psi_1|\Psi_2\rangle| < e^{-1}$)")
    ax.set_xlabel(r"Observation-to-rise ratio $1 / (\omega_{\mathrm{IR}}\tau_{\mathrm{eff}})$")
    ax.set_ylabel(r"Threshold radiated energy $E_{\mathrm{rad}} / E_{\mathrm{Pl}}$")
    ax.set_title(r"(a) BMS Soft-Graviton Decoherence Phase Boundary")
    set_log_pow10(ax, "both")
    ax.set_ylim(0.1, 12.0)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.3)

    ax = axes[1]
    v_c = np.geomspace(1e-2, 0.995, 120)
    # Ratio of linear-memory decoherence (at fixed energy E = gamma M) to universal null ceiling (16 pi / 3):
    lin_over_null = I_vel_exact(v_c) / (16.0 * math.pi / 3.0)
    ax.loglog(v_c, lin_over_null, color=PAL["blue"], lw=2.2, label=r"Linear-to-null ratio $I_{\mathrm{vel}}(v) / (\frac{16\pi}{3})$")
    ax.loglog(v_c, 0.4 * (v_c ** 4), color=PAL["red"], ls="--", lw=1.6, label=r"Non-relativistic scaling $\frac{2}{5}(v/c)^4$")
    ax.axhline(1.0, color="black", ls=":", lw=1.2, label=r"Christodoulou null limit ($v \to c$)")
    ax.axhline(10801.0 / 211680.0, color=PAL["amber"], ls="-.", lw=1.5, label=r"Quasi-circular BBH ratio $\frac{10801}{211680} = 0.0510$")
    ax.set_xlabel(r"Superposed body velocity $v / c$ (fixed total energy $E = \gamma_L M c^2$)")
    ax.set_ylabel(r"Decoherence efficiency relative to null ceiling")
    ax.set_title(r"(b) Linear vs. Nonlinear Memory Decoherence Efficiency")
    set_log_pow10(ax, "both")
    ax.set_ylim(1e-9, 2.5)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=7.4)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig11_soft_decoherence_landscape.pdf")

    return {
        "hawking_schwarzschild_eps_max": 1.0 - 1.0 / math.sqrt(2.0),
        "hawking_extremal_kerr_eps_max": 0.5,
        "GW150914_aLIGO": ev_gw150914_al,
        "GW150914_ET": ev_gw150914_et,
        "GW190521_aLIGO": ev_gw190521_al,
        "GW190521_ET": ev_gw190521_et,
        "SMBBH_LISA": ev_smbbh_lisa,
    }


# =============================================================================
# FIGURE 12: Verification Precision Summary
# =============================================================================
def make_fig12(fig_dir: Path, summary: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(9.4, 4.4))
    entries = [
        ("Thm 3.1: Direct 2D $S^2$ Gram quadrature (float64)", max(summary["module2_gram_spin"]["max_2d_gram_err"], 2.22e-16), PAL["blue"]),
        ("Thm 3.2: Electric\u2013magnetic $E$-$B$ orthogonality (float64)", max(summary["module2_gram_spin"]["max_eb_orth_err"], 2.22e-16), PAL["teal"]),
        ("Lem 2.1 / Thm 2.2: ARB eigenvalues $J_\\ell = 4$ ($\\ell=2..6$, 65-dig)", max(summary["module1_spectral"]["arb_eig_err"], 1e-64), PAL["red"]),
        ("Thm 2.2: ARB telescoping Parseval sums (65-dig)", max(summary["module1_spectral"]["arb_telescope_err"], 1e-64), PAL["red"]),
        ("Thm 2.2: ARB BBH $L^2$ Favata identity (65-dig)", max(summary["module1_spectral"]["arb_bbh_err"], 1e-64), PAL["red"]),
        ("Thm 3.1: ARB Gram $G(u)$ $\\ell=0,1$ orthog. (65-dig)", max(summary["module2_gram_spin"]["arb_orth0_err"], summary["module2_gram_spin"]["arb_orth1_err"], 1e-64), PAL["red"]),
        ("Thm 3.1: ARB Lambert-$W$ roots $G(u_{1,2})=0$ (65-dig)", max(summary["module2_gram_spin"]["arb_gram_root_err"], 1e-64), PAL["red"]),
        ("Thm 4.1: ARB Frullani IR & $I_{\\mathrm{vel}}(v)$ (65-dig)", max(summary["module3_decoherence"]["arb_frullani_gauss_err"], summary["module3_decoherence"]["arb_frullani_sech2_err"], summary["module3_decoherence"]["arb_ivel_err"], 1e-64), PAL["red"]),
        ("Thm 5.1: ARB Bernoulli $\\tanh$ SNR integral (65-dig)", max(summary["module4_snr_stacking"]["arb_bernoulli_err"], 1e-64), PAL["red"]),
        ("Thm 5.2: ARB Le Cam $\\cosh(\\rho^2)$ moment (65-dig)", max(summary["module4_snr_stacking"]["arb_chi2_err"], 1e-64), PAL["red"]),
    ]
    labels = [e[0] for e in entries]
    neg_log = [-math.log10(e[1]) for e in entries]
    cols = [e[2] for e in entries]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, neg_log, color=cols, edgecolor="black", linewidth=0.75, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.invert_yaxis()
    ax.axvline(15.65, color="black", ls="--", lw=1.0, label="IEEE-754 float64 ceiling (~15.6 digits)")
    ax.axvline(55.0, color=PAL["red"], ls=":", lw=1.2, label="65-digit python-flint ARB verification floor (55 digits)")
    ax.set_xlabel(r"Verified decimal digits $-\log_{10}(\mathrm{error})$")
    ax.set_title(r"Verification Precision: Float64 Checks vs. 65-Digit ARB")
    ax.set_xlim(0.0, 68.0)
    ax.grid(True, axis="x")
    ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.9)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig12_verification_precision_summary.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & plot BMS gravitational-wave memory & soft-decoherence theorems.")
    parser.add_argument("--out-dir", type=str, default=".", help="Project root")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    fig_dir = out_dir / "tex" / "figures"
    data_dir = out_dir / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    res1 = run_module1(fig_dir)
    res2 = run_module2(fig_dir)
    res3 = run_module3(fig_dir)
    res4 = run_module4(fig_dir)
    res5 = run_module5(fig_dir)

    summary = {
        "has_flint_arb": True,
        "runtime_seconds": round(time.time() - t0, 3),
        "module1_spectral": res1,
        "module2_gram_spin": res2,
        "module3_decoherence": res3,
        "module4_snr_stacking": res4,
        "module5_observability": res5,
    }
    make_fig12(fig_dir, summary)
    summary["runtime_seconds"] = round(time.time() - t0, 3)
    print(json.dumps(summary, indent=2), flush=True)

    # Strict assertions across all 5 modules
    assert res1["arb_eig_err"] < 1e-58
    assert res1["arb_telescope_err"] < 1e-58
    assert res1["arb_bbh_err"] < 1e-58
    assert res1["max_rand_general"] <= (1.0 / 3.0) + 1e-12
    assert res1["max_rand_even"] <= 0.25 + 1e-12
    assert res1["jet_single_k600"] > 0.315 and res1["jet_bipolar_k600"] > 0.235
    assert res2["arb_orth0_err"] < 1e-58 and res2["arb_orth1_err"] < 1e-58
    assert res2["arb_gram_root_err"] < 1e-58
    assert res2["max_2d_gram_err"] < 1e-3
    assert res2["max_spin_ratio"] <= 0.5 + 1e-12
    assert res2["max_spin_ratio"] > 0.49
    assert res2["max_eb_orth_err"] < 1e-14
    assert res3["arb_frullani_gauss_err"] < 1e-55
    assert res3["arb_frullani_sech2_err"] < 1e-55
    assert abs(res3["tau_eff_sech2"] - math.pi / math.e) < 1e-8
    assert res3["arb_ivel_err"] < 1e-58
    assert res3["rem_gauss_1e4"] < 1e-7
    assert res4["arb_bernoulli_err"] < 1e-58
    assert res4["arb_chi2_err"] < 1e-58
    assert res4["lecam_all_valid"]
    assert res5["GW150914_ET"]["snr_exact"] > res5["GW150914_aLIGO"]["snr_exact"]
    assert res5["GW190521_aLIGO"]["rolloff_ratio"] < 0.35

    with open(data_dir / "verification_summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)

    print(f"ALL 5 BMS MEMORY THEOREMS VERIFIED & 12 VECTOR PDF FIGURES GENERATED IN {summary['runtime_seconds']:.2f} s.")


if __name__ == "__main__":
    main()
