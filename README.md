# Sharp Spectral Theory of Christodoulou Gravitational-Wave Memory, BMS Soft-Graviton Decoherence, and Finite-Band Interferometric Observability

**Zenodo Preprint:** DOI [10.5281/zenodo.25697216](https://doi.org/10.5281/zenodo.25697216) — [Zenodo Record 25697216](https://zenodo.org/record/25697216)

**Author:** Yitzchak Shmalo
**Affiliations:** Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; Axia (BRAG Research Partnership).

## Overview

This repository contains the LaTeX source, compiled PDF, $65$-digit `python-flint` ARB interval-arithmetic and double-precision verification script, machine-readable numerical outputs, and all $12$ vector PDF figures for the paper *Sharp Spectral Theory of Christodoulou Gravitational-Wave Memory, BMS Soft-Graviton Decoherence, and Finite-Band Interferometric Observability*.

### Main Results (1 Lemma, 7 Theorems)

- **Lemma 2.1:** Exact zonal Legendre-derivative identity $J_\ell = \int_{-1}^1 (1+x)(1-x^2) P_\ell''(x)\,dx = 4$ for every $\ell \ge 2$.
- **Theorem 2.2:** Exact spectral diagonalization of the Christodoulou integral operator $\mathcal{K} Y_{\ell m} = \kappa_\ell \, {}_{-2}Y_{\ell m}$ ($\kappa_\ell = 4\pi[(\ell-1)\ell(\ell+1)(\ell+2)]^{-1/2}$), exact telescoping Parseval sums ($1/3$, $1/4$, $1/12$), sharp $L^2(S^2)$ energy-to-memory ceilings $64\pi/3$ (universal) and $16\pi$ (parity-even / zero-recoil), and exact quasi-circular BBH efficiency $10801/211680 \approx 5.1025\%$ ($\ell=2$ share $10800/10801 \approx 99.9907\%$).
- **Theorem 3.1:** Exact closed-form Christodoulou Gram kernel $G(\gamma) = \frac{1}{3} - \frac{1}{6}u + u\ln u$ ($u=\sin^2(\gamma/2)$), parity-even binary Shannon entropy duality $G_{\mathrm{even}}(\gamma) = \frac{1}{4} - \frac{1}{2}H_2(u)$, unique global minimum at $\gamma_{\min} \approx 82.484^\circ$, and exact Lambert-$W$ destructive-interference roots $\gamma_1 \approx 49.317^\circ$, $\gamma_2 \approx 121.789^\circ$.
- **Theorem 3.2:** Exact magnetic-parity spin-memory singular values $\lambda_\ell^B = [(\ell-1)(\ell+2)]^{-1/2}$, sharp $L^2$ operator norm $1/2$ (attained iff purely quadrupolar), and exact $L^2$ electric--magnetic orthogonality.
- **Theorem 4.1:** Exact Frullani infrared--ultraviolet separation with closed-form effective timescales $\tau_{\mathrm{eff}}/\tau \in \{e^{\gamma_E/2}, \pi/e, 2e^{\gamma_E}\}$, sharp Planck-scale nonlinear-memory decoherence ceilings ($\frac{4}{3\pi}$, $\frac{1}{\pi}$, $\frac{10801}{158760\pi}$), and exact all-velocity relativistic linear-memory angular norm $I_{\mathrm{vel}}(\beta)$.
- **Theorem 5.1:** Exact Bernoulli/Bose--Einstein finite-band matched-filter SNR roll-off $\rho_{\mathrm{mem,flat}}^2(\tau)/\rho_{\mathrm{mem,flat}}^2(0) = x/(e^x-1)$ ($x = 2\pi^2 f_{\mathrm{low}}\tau$, knee $f_{\mathrm{low}}\tau = 1/(2\pi^2) \approx 0.05066$).
- **Theorem 5.2:** Exact Le Cam $\chi^2$ divergence $\prod \cosh(\rho_k^2) - 1$ for sign-unresolved catalog stacking, unconditional $N_{\mathrm{incoh}} \ge 2\ln(1+4\delta^2)/\rho_0^4$ sample-size floor, and matching quadratic statistic $T_{\mathrm{quad}}$.
- **Theorem 6.1:** Thermodynamic Hawking area-theorem ceilings on binary black-hole memory benchmarked against published GW150914, GW190521, and $10^6\,M_\odot$ $z=1$ LISA merger scales.

## Repository Contents

- `tex/main.tex` — LaTeX manuscript source with linked table of notation.
- [`tex/main.pdf`](tex/main.pdf) — Compiled PDF manuscript.
- `tex/figures/fig01_*.pdf` through `fig12_*.pdf` — All 12 vector PDF figures.
- `code/verify_and_plot.py` — Self-contained verification and figure generation script (requires `numpy`, `scipy`, `matplotlib`, and `python-flint`).
- `data/verification_summary.json` — Machine-readable double-precision and 65-digit ARB verification summary.
- `data/verified_refs.json` — Crossref-verified metadata for all 48 external bibliographic references.

## Reproducing the Figures and Verification

```bash
python3 code/verify_and_plot.py --out-dir .
```

| Figure | File | Verified Content |
| :--- | :--- | :--- |
| Figure 1 | `tex/figures/fig01_christodoulou_spectral_ceilings.pdf` | Telescoping Parseval sums and universal/parity-even ceilings (Theorem 2.2) |
| Figure 2 | `tex/figures/fig02_bbh_angular_profile_efficiency.pdf` | Angular memory profiles and multipole energy fractions (Theorem 2.2) |
| Figure 3 | `tex/figures/fig03_gram_kernel_binary_entropy.pdf` | Closed-form Gram kernel, binary entropy, and two-burst interference (Theorem 3.1) |
| Figure 4 | `tex/figures/fig04_spin_memory_spectral_orthogonality.pdf` | Spin-memory singular values and $E$--$B$ orthogonality (Theorem 3.2) |
| Figure 5 | `tex/figures/fig05_soft_graviton_frullani_ir.pdf` | Exact Frullani IR separation and Planck-scale visibility bounds (Theorem 4.1) |
| Figure 6 | `tex/figures/fig06_relativistic_linear_decoherence.pdf` | Exact all-velocity linear-memory norm $I_{\mathrm{vel}}(\beta)$ (Theorem 4.1) |
| Figure 7 | `tex/figures/fig07_finite_band_snr_rolloff.pdf` | Bernoulli/Bose--Einstein finite-band SNR roll-off and high-mass cutoff (Theorem 5.1) |
| Figure 8 | `tex/figures/fig08_coherent_vs_incoherent_stacking.pdf` | Coherent vs. incoherent stacking power and Le Cam ceiling (Theorem 5.2) |
| Figure 9 | `tex/figures/fig09_thermodynamic_hawking_memory_ceiling.pdf` | Hawking area ceilings vs. GW150914 and GW190521 estimates (Theorem 6.1) |
| Figure 10 | `tex/figures/fig10_multiband_detector_observability.pdf` | Multi-band memory spectra and aLIGO/ET-D/LISA detection horizons (Theorems 5.1, 6.1) |
| Figure 11 | `tex/figures/fig11_soft_decoherence_landscape.pdf` | Soft-graviton decoherence phase boundary and linear/nonlinear ratio (Theorem 4.1) |
| Figure 12 | `tex/figures/fig12_verification_precision_summary.pdf` | Float64 checks vs. 65-digit `python-flint` ARB verification summary |

## Method

Built within the Math Brain research program (`https://github.com/yspennstate/math-brain-public`).
