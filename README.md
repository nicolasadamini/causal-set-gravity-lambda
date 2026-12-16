# Structure-Coupled Everpresent Λ, Kerr Horizon Geometry, and Real-Time Lorentzian Suppression of Kleitman–Rothschild Dust in 4D Causal Set Gravity

**Author:** Nicolas Adamini  
**Paper PDF:** [`paper/causal-set-gravity-lambda.pdf`](paper/causal-set-gravity-lambda.pdf)  
**LaTeX Source:** [`paper/main.tex`](paper/main.tex)

## Overview

This repository provides the manuscript and complete, dependency-free C99 / Python 3 reproduction suite investigating three core gravitational and cosmological challenges in 4D Causal Set Theory: the CMB-versus-today squeeze on Everpresent $\Lambda$, real-time Lorentzian phase cancellation of Kleitman–Rothschild (KR) 3-layer dust, and 3+1D rotating Kerr black hole geometry and horizon entropy.

### Key Verified Results

| Benchmark | Script | Headline Result |
| :--- | :--- | :--- |
| **Structure-Coupled Everpresent $\Lambda$** | `src/everpresent_lambda_v3.c` | 50k-universe gauntlet: Models A/B/C fail (`0.000%–0.042%`), while Structure-Coupled OU **Model D2** jumps $>150\times$ to `6.33%–6.70%`, quiets CMB to `1.3–1.9e-6`, lands in the DESI DR2 thawing quadrant (`<w0> = -0.95, <wa> = -0.51`), and predicts 3%–7% softening at $z = 0.5\text{–}1.0$. |
| **4D Lorentzian vs. KR Dust** | `src/lorentzian_vs_kr_dust.c` | 200k exact transitive uniform posets vs. 40k 4D Minkowski sprinklings: unsmeared 4D BD ($\varepsilon=1.00, N=12$) has $3.5\times$ wider KR spread (`47.26` vs `13.56`) and **$18.3\times$ Lorentzian suppression** (`|Z_KR/Z_Mink| = 0.0547` at $\beta = 0.80$). |
| **2D Background-Free BD MCMC** | `src/cset_gravity_mcmc.c` | Reproduces Surya's quantum-gravity phase transition (`C_V = 4.358` at $\beta_c = 1.40$) and dynamical resistance to 1D singular core collapse (`R_core: 0.811 -> 0.492`). |
| **Zero-GHY Kerr–Vaidya Diamonds** | `src/kerr_vaidya_hyperboloid.c` | Strictly null-bounded 3+1D curved diamonds (`0.00%` wall hits) remain trace-free ($R_{\mathrm{BD}} \approx 0$ within $0.9\sigma$) deep inside Kerr–Vaidya up to $K\ell^4 = 0.70$. |
| **Rotating Kerr Dou–Sorkin Entropy** | `src/kerr_horizon_entropy_v3.c` | Exact horizon molecules track the 40% area contraction of spinning Kerr black holes ($\chi = 0 \to 0.98$ at fixed $M$), matching $S = A/(4\ell_P^2)$ at natural $\ell_{\mathrm{CS}}/\ell_P = 0.32\text{–}0.56$. |
| **Observational & Lab Scorecard** | `src/exp5_signatures.py` | Spin-dependent Kerr GW echo ratios ($r_-/r_+$), cold-atom swerving bounds ($k_{\mathrm{swerve}} < 3.54\times 10^{-47}\text{ GeV}^3$), and tabletop BMV entanglement ($S = 2.024 > 2$). |

## Quickstart Reproduction

Requirements: any C99 compiler (`cc`, `clang`, or `gcc`) and `python3` (standard library only, zero `pip` packages).

```bash
./reproduce.sh
```

Or via `Makefile`:

```bash
make reproduce   # Compile and run all 6 benchmarks, writing logs to results/
make pdf         # Rebuild paper/causal-set-gravity-lambda.pdf via xelatex
```

Exact reference outputs from the paper are archived in [`results/`](results/).

## Citation

```bibtex
@misc{adamini2026gravity_lambda_cst,
  author       = {Nicolas Adamini},
  title        = {Structure-Coupled Everpresent Lambda, Kerr Horizon Geometry, and Real-Time Lorentzian Suppression of Kleitman-Rothschild Dust in 4D Causal Set Gravity},
  year         = {2026},
  howpublished = {\url{https://github.com/nicolasadamini/causal-set-gravity-lambda}}
}
```

## License

Code is released under the **MIT License**; manuscript text and PDF are released under **CC BY 4.0**. See [`LICENSE`](LICENSE).
