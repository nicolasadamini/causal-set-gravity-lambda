# Structure-Coupled Everpresent Λ, DESI DR2 Likelihood Fits, Kerr Horizon Geometry, and Real-Time Lorentzian Suppression of Kleitman–Rothschild Dust in 4D Causal Set Gravity

**Author:** Nicolas Adamini  
**Paper PDF:** [`paper/causal-set-gravity-lambda.pdf`](paper/causal-set-gravity-lambda.pdf)  
**LaTeX Source:** [`paper/main.tex`](paper/main.tex)

## Overview

This repository provides the manuscript and complete 12-study C99 / CLASS / Python 3 reproduction suite investigating three core gravitational and cosmological challenges in 4D Causal Set Theory: the CMB-versus-today squeeze on Everpresent $\Lambda$ (with a first-principles Weyl curvature derivation, exact **DESI DR2 + Planck 2018** fits, full-covariance **Pantheon+ / Union3 / DES-Dovekie + eBOSS $f\sigma_8$** MCMC confrontation, and real **CLASS v3.4.5** 2,508-multipole CMB + lensing verification), real-time Lorentzian phase cancellation of Kleitman–Rothschild (KR) 3-layer dust, and 3+1D rotating Kerr black hole geometry and horizon entropy.

### Key Verified Results

| Benchmark | Script | Headline Result |
| :--- | :--- | :--- |
| **Structure-Coupled Everpresent $\Lambda$** | `src/everpresent_lambda_v3.c` | 50k-universe gauntlet: Models A/B/C fail (`0.000%–0.042%`), while Structure-Coupled OU **Model D2** jumps $>150\times$ to `6.33%–6.70%`, quiets CMB to `1.3–1.9e-6`, lands in the DESI DR2 thawing quadrant (`<w0> = -0.95, <wa> = -0.51`), and predicts 3%–7% softening at $z = 0.5\text{–}1.0$. |
| **First-Principles Weyl-BD Derivation** | `src/weyl_bd_structure_coupling.c` | Exact GR identity $\mathcal{W}(z) = \langle C^2\rangle/H^4 = 12\,\Omega_m(z)^2\sigma^2(z)$ vanishes to `1.99e-6` at CMB, peaks at $z \approx 0.8\text{–}1.0$ (`1.80`), and declines today (`0.78`); 3+1D CRN causal-set sprinklings confirm exact Weyl-activated link-flip variance (`RMS/sqrt(E) = 1650`, `<0.2%`) and tidal link shear (`Q_link ~ E`). |
| **Exact DESI DR2 + Planck 2018 Fit** | `src/desi_dr2_planck_fit.c` | Exact 16-point correlated likelihood fit: strictly positive **Zero-Knob Weyl-BD** ($\mathcal{W}_c \equiv 1$, $k=3$, zero extra parameters!) achieves **$\Delta\chi^2 = \Delta\mathrm{AIC} = \Delta\mathrm{BIC} = -3.47$**, beating both flat $\Lambda$CDM and 5-parameter CPL $w_0 w_a$CDM ($\Delta\mathrm{BIC} = -2.41$) on Bayesian BIC and crossing $w_{\mathrm{eff}} = -1$ at $z \approx 0.7$ with zero phantom fields; removing GR's $\Omega_m^2$ factor destroys the fit ($\Delta\mathrm{BIC} = +2.47$). |
| **4D Lorentzian vs. KR Dust** | `src/lorentzian_vs_kr_dust.c` | 200k exact transitive uniform posets vs. 40k 4D Minkowski sprinklings: unsmeared 4D BD ($\varepsilon=1.00, N=12$) has $3.5\times$ wider KR spread (`47.26` vs `13.56`) and **$18.3\times$ Lorentzian suppression** (`|Z_KR/Z_Mink| = 0.0547` at $\beta = 0.80$). |
| **2D Background-Free BD MCMC** | `src/cset_gravity_mcmc.c` | Reproduces Surya's quantum-gravity phase transition (`C_V = 4.358` at $\beta_c = 1.40$) and dynamical resistance to 1D singular core collapse (`R_core: 0.811 -> 0.492`). |
| **Zero-GHY Kerr–Vaidya Diamonds** | `src/kerr_vaidya_hyperboloid.c` | Strictly null-bounded 3+1D curved diamonds (`0.00%` wall hits) remain trace-free ($R_{\mathrm{BD}} \approx 0$ within $0.9\sigma$) deep inside Kerr–Vaidya up to $K\ell^4 = 0.70$. |
| **Rotating Kerr Dou–Sorkin Entropy** | `src/kerr_horizon_entropy_v3.c` | Exact horizon molecules track the 40% area contraction of spinning Kerr black holes ($\chi = 0 \to 0.98$ at fixed $M$), matching $S = A/(4\ell_P^2)$ at natural $\ell_{\mathrm{CS}}/\ell_P = 0.32\text{–}0.56$. |
| **Observational & Lab Scorecard** | `src/exp5_signatures.py` | Spin-dependent Kerr GW echo ratios ($r_-/r_+$), cold-atom swerving bounds ($k_{\mathrm{swerve}} < 3.54\times 10^{-47}\text{ GeV}^3$), and tabletop BMV entanglement ($S = 2.024 > 2$). |
| **Multi-Core 4D Lorentzian Scaling ($N=10\text{–}64$)** | `src/lorentzian_kr_scaling_multicore.c` | 8-core audit ($>3\text{M}$ posets): smeared ($\varepsilon=0.25$) unrestricted suppression accelerates to `12.5x` (`0.0798` at $N=22$, $\mathrm{Var}_{\mathrm{KR}} \sim N^{3.04}$); discovers the **unsmeared $N \approx 42$ turnover** ($m_{\mathrm{KR}} = N/8 > 3$) proving continuum smearing is structurally essential, while showing Gaussian variance alone cannot beat $0.173\,N^2$ KR entropy at $N \to \infty$. |
| **3-SN Full-Cov Multi-Probe MCMC** | `src/multiprobe_boltzmann_weyl_bd.c` | Full `STAT+SYS` confrontation across **Pantheon+ (1,590 SNe)**, **Union3 (2,087 SNe)**, **DES-Dovekie (1,820 SNe)**, **DESI DR2**, **Planck 2018**, and **eBOSS $f\sigma_8$**: falsifies naive cluster-scale $R=8\,h^{-1}\text{ Mpc}$ ($\mathcal{W}_c=1$); physical $L_*$ galaxy-halo scale $R=1.0\,h^{-1}\text{ Mpc}$ ($\mathcal{W}_{c,\mathrm{eff}} = 0.1125, k=3$) wins BIC across all 3 SN surveys ($\Delta\mathrm{BIC} = -3.71, -5.85, \mathbf{-6.10}$, beating CPL by $10.0$ BIC pts on DES-Dovekie!); free-$\mathcal{W}_c$ ($k=4$) beats $\Lambda$CDM on AIC everywhere and CPL on BIC on Pantheon+ & DES-Dovekie, while Control fails everywhere. |
| **Real CLASS v3.4.5 Full CMB + Lensing** | `scripts/run_class_weyl_bd.sh` | Clean patch (`scripts/class_weyl_bd.patch`) on official CLASS v3.4.5 (2,508 multipoles, HyRec 2020, Halofit, PPF): confirms $\sigma_8$ to `0.2%`, proves Weyl-BD is **$8\times$ closer to Planck TT** ($\Delta\chi^2_{\mathrm{CV}} = 0.683$ vs CPL `5.462`) and **$13\times$ cleaner on CMB lensing $C_\ell^{\phi\phi}$** (`+0.24%` vs CPL `+3.12%`). |
| **Pure GR Kretschmann–Weyl (`Halofit` & `HMcode`)** | `src/halofit_kretschmann_weyl_test.c` | Eliminates $\mathcal{W}_c$ entirely via exact 4D GR $f_{\mathrm{GR}} = \langle C^2\rangle_{\mathrm{NL}}/(K_{\mathrm{FRW}} + \langle C^2\rangle_{\mathrm{NL}})$: beats flat $\Lambda$CDM on all 4 datasets across $k_{\max} = 2\text{–}25\,h/\text{Mpc}$; at the baryon Jeans scale ($3.0\,h/\text{Mpc}$), hits **$\Delta\chi^2 = -4.19$ (BAO+CMB), $-6.98$ (Pantheon+), $-9.49/-9.83$ (Union3), $-9.66/-9.74$ (DES-Dovekie, $>3.1\sigma$)**, beating CPL on **both AIC and BIC** across every dataset even at $k=4$, with `CLASS` TT $4.8\times$ cleaner than CPL (`1.145` vs `5.462`, low-$\ell$ ISW `-0.08%`)! |

## Quickstart Reproduction

Requirements: any C99 compiler (`cc`, `clang`, or `gcc`) and `python3` (standard library only, zero `pip` packages).

```bash
./scripts/fetch_sn_data.sh      # Optional: downloads official Pantheon+, Union3 & DES-Dovekie covariances
./reproduce.sh                  # Runs all 10 C99/Python benchmarks
./scripts/run_class_weyl_bd.sh  # Optional: builds official CLASS v3.4+ with Weyl-BD patch for 2508-multipole CMB/lensing
```

Or via `Makefile`:

```bash
make reproduce   # Compile and run all 10 benchmarks, writing logs to results/
make pdf         # Rebuild paper/causal-set-gravity-lambda.pdf via xelatex
```

Exact reference outputs from the paper are archived in [`results/`](results/).

## Citation

```bibtex
@misc{adamini2026gravity_lambda_cst,
  author       = {Nicolas Adamini},
  title        = {Structure-Coupled Everpresent Lambda, DESI DR2 Likelihood Fits, Kerr Horizon Geometry, and Real-Time Lorentzian Suppression of Kleitman-Rothschild Dust in 4D Causal Set Gravity},
  year         = {2026},
  howpublished = {\url{https://github.com/nicolasadamini/causal-set-gravity-lambda}}
}
```

## License

Code is released under the **MIT License**; manuscript text and PDF are released under **CC BY 4.0**. See [`LICENSE`](LICENSE).
