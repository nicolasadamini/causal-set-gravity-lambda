# Structure-Coupled Everpresent Λ, DESI DR2 Likelihood Fits, Kerr Horizon Geometry, and Real-Time Lorentzian Suppression of Kleitman–Rothschild Dust in 4D Causal Set Gravity

**Author:** Nicolas Adamini  
**Paper PDF:** [`paper/causal-set-gravity-lambda.pdf`](paper/causal-set-gravity-lambda.pdf)  
**LaTeX Source:** [`paper/main.tex`](paper/main.tex)

## Overview

This repository provides the manuscript and complete 29-study C99 / CLASS / Cobaya / Python 3 reproduction suite investigating core gravitational and cosmological challenges in 4D Causal Set Theory: the CMB-versus-today squeeze on Everpresent $\Lambda$ (with a first-principles Weyl curvature derivation, exact **DESI DR2 + Planck 2018** fits, full-covariance **Pantheon+ / Union3 / DES-Dovekie + eBOSS $f\sigma_8$** tests, an **11,000-sample official Cobaya 3.6.2 + patched CLASS v3.4.5 full Boltzmann MCMC**, self-consistent live Halofit closure, Starobinsky-Weyl inflation, and **fixed-$N$ Unimodular $\Lambda$ vacuum-energy cancellation**), non-perturbative 4D spacetime emergence via a **zero-target-dimension pair-weighted Conformal-RG action** ($d_{\mathrm{eff}} = 4.00$ up to $N=256$ with emergent 3D spatial metric), **real-time Lorentzian $\exp(iS/\hbar)$ stationary-phase selection of 4D Minkowski**, **zero-potential dynamical Hasse-action attraction** between pinned defect chains (`-3.32 sigma`), **live discrete spin-2 graviton propagation ($c_{\mathrm{GW}}/c = 1.016$)** directly on random 4D Hasse links, and pure-poset 4D Schwarzschild/Kerr black hole horizon trapping, geodesics, and exact Dou-Sorkin area law.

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
| **Official Cobaya 3.6.2 + CLASS MCMC (11k samples)** | `scripts/run_cobaya_batch.sh` | Full Boltzmann MCMC across 6 official collaboration likelihoods (`Planck lowl TT/EE + highl plik + lensing + DESI DR2 + DES-Dovekie`): zero-extra-parameter Kretschmann-Weyl-BD achieves **$\Delta\chi^2 = \Delta\mathrm{AIC} = \Delta\mathrm{BIC} = -10.56$ ($3.25\sigma$)** vs $\Lambda$CDM, beats CPL in posterior mean by `-1.51`, beats CPL on AIC (`-3.38`), and crushes CPL on BIC (**`-14.94`**). |
| **Live Halofit Closure & 4-for-4 Official SN Sweep** | `src/action11_closure_and_3sn.py` | Self-consistent live `CLASS Halofit` closure shifts $H(z)$ by $\le 0.214\%$ ($z \le 2.5$); 4-for-4 official Cobaya sweep wins BIC over CPL by **`-12.36` (no-SN)**, **`-15.99` (Pantheon+)**, **`-11.53` (Union3)**, and **`-15.46` (DES-Dovekie)**; Starobinsky-Weyl inflation fixes $M_S = 2.98\times 10^{13}\text{ GeV}$, $n_s = 0.9651\text{–}0.9663$, $r = 0.0033\text{–}0.0035$. |
| **Pure-Poset 4D Horizon, Area Law & Geodesics** | `src/causal_set_bh_geodesics.c`, `src/test_9b1_horizon.c` | Exact Painlevé-Gullstrand ($\sqrt{-g}\equiv 1$) 4D Schwarzschild posets: **100% interior horizon trapping** (`0/46` escape inside $r<r_s$, `400/400` outside), exact Bekenstein-Hawking area law $N_{\mathrm{DS}} \propto r_s^{\mathbf{2.020}}\,\rho^{\mathbf{0.494}}$ ($N_{\mathrm{DS}}/(A/\ell_P^2) = 51.8 \pm 0.4$), $7.5\sigma$ Shapiro delay & $+2.7\sigma$ curved timelike arch. |
| **4D Starobinsky-Weyl $R+R^2$ PT ($N = 32\to 128$)** | `src/action14_final_proof.c` | 24-replica Parallel Tempering on unconstrained posets: pure local $R+R^2$ builds a **super-extensive `73x` energy barrier** destroying the KR 3-layer crystal (vs linear BD collapse to `Lmax=3, N1=N2=0`), achieves 3-way `COLD/EMPTY/HOT` ergodicity ($N=32\text{–}64$) & positive same-layer spatial locality (`+0.11–0.21`), while honestly identifying a 5-layer thin-slab scaling plateau ($\alpha = 0.119$). |
| **Scale-Invariant Conformal-RG & $N=256$ Metric Audits** | `src/action16_rg_scale_pt.c`, `src/action17_n256_metric.c`, `src/action19_weyl_shear_metric.c` | Progressive refinement from Starobinsky-Weyl thin-slab plateau to smooth pair-weighted Conformal-RG + 32-replica PT (`swp = 45%–65%`), discovering that pure pair-weighted `c=0` matches exact 4D `r_cone = +0.319` (`+0.321` exact) and `3D-var = 47.2%` (`46.8%` exact) at $N=128$. |
| **Pure 2-Term Zero-Target 4D Emergence ($N = 64 \to 256$)** | `src/action21_pw_rg_n256.c`, `src/action23_hotkr_melt_n256.c` | Pure 2-term zero-target-dimension pair-weighted Conformal-RG across $N = 64 \to 256$ (32 replicas): exact **$d_{\mathrm{eff}} = 4.00$** ($\alpha = +0.2503$), $N=256$ interval spectrum `0.57/0.14/0.07` (vs `0.56/0.15/0.08`), emergent 3D MDS closes `93%` of 1D-var, `76%` of 3D-var, and `69%` of 3D-Stress gaps; honestly diagnoses true first-order $\Delta F \propto N^2$ KR barrier at $N \ge 192$. |
| **Zero-Potential Dynamical Hasse Attraction (Seam #1)** | `src/action26_dynamical_backreaction.c` | Pure dynamical Hasse-action relaxation around pinned defect chains ($N=128$, 16-replica PT, ZERO $1/r$ potential put in): boundary-free iso-radius ring control (10 paired seeds) yields spontaneous attractive binding energy `Delta E = -14.14 +/- 4.26` (`-3.32 sigma`, `c_EH=0`) and `-17.61 +/- 5.70` (`-3.09 sigma`, `c_EH=-0.25`). |
| **Unimodular Fixed-$N$ $\Lambda$ & Low-Entropy 4D Big Bang (Seam #4)** | `src/action29_unimodular_lambda_seam4.py` | Fixed-$N$ unimodular cancels $M_{\mathrm{Pl}}^4$ identically; `Sp(4)`/`EW`/`QCD` phase-transition steps stay subdominant; 1,000-universe MC falsifies naive epoch-by-epoch $H^2(z)$ Sorkin walks (`0.0%` CMB) and selects Global-Volume Unimodular + Weyl-BD (`100%` BBN/CMB); exact $\beta_c = \frac{\ln 2}{4 c_{\mathrm{KR}}} = 0.4951$ suppresses KR by $10^{-563}$ ($N=64$) to $10^{-137,547}$ ($N=1{,}000$). |
| **Real-Time Lorentzian $\exp(iS/\hbar)$ Path Integral (Seam #2A)** | `src/action30_lorentzian_path_integral.c` | Exact exhaustive Lorentzian sum over all `130,023` labeled posets on $N=6$ (OEIS A001035) + exhaustive 1-link stationary-phase test at $N=64, 128$: **4D Minkowski is the unique Lorentzian saddle** (coherence `0.9506` / `0.8034`) vs 3D (`0.661` / `0.611`), 2D (`0.235` / `0.394`), Random 5-Layer Slab (`0.178`, `4.5x` canceled), and KR (`0.364`, `2.2x` canceled). |
| **Live Discrete Spin-2 Gravitons on 4D Causal Sets & $N=192$ H-PT (Seam #2B)** | `src/action31a_causal_spin2_graviton.py`, `src/action31b_multicanonical_kr_n192.c` | Johnston's exact 4D Hasse-link propagator (`3,200` events, `172,266` links, zero lattice) propagates spin-2 $+/\times$ wavepackets at **$c_{\mathrm{GW}}/c = 1.0159$** (`1.59%` from exact GR) with machine-exact trace-free, helicity-decoupled, light-cone confinement; 100k-event 4D BD dispersion hits $c_{\mathrm{GW}}/c = 0.924 \pm 0.104$ (`0.73 sigma`); 32-replica H-PT at $N=192$ equilibrates `COLD 4D` (`lam=0`) while honestly documenting the single-link `HOT KR` ergodicity bottleneck. |

## Quickstart Reproduction

Requirements: any C99 compiler (`cc`, `clang`, or `gcc`, with OpenMP for multi-core C studies) and `python3` (`numpy`/`scipy` for Python scripts).

```bash
./scripts/fetch_sn_data.sh      # Optional: downloads official Pantheon+, Union3 & DES-Dovekie covariances
./reproduce.sh                  # Runs all 24 standalone C99/Python benchmarks
./scripts/run_class_weyl_bd.sh  # Optional: builds official CLASS v3.4+ with Weyl-BD patch for 2508-multipole CMB/lensing
```

Or via `Makefile`:

```bash
make reproduce   # Compile and run all standalone benchmarks, writing logs to results/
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
