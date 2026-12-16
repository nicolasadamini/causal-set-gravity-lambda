#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CC="${CC:-cc}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$ROOT/bin" "$ROOT/results"

echo "=== [1/10] Structure-Coupled Everpresent Lambda (5-Model 50k-Universe Gauntlet) ==="
"$CC" -O3 "$ROOT/src/everpresent_lambda_v3.c" -lm -o "$ROOT/bin/everpresent_lambda_v3"
"$ROOT/bin/everpresent_lambda_v3" | tee "$ROOT/results/01_everpresent_lambda_v3.txt"

echo "=== [2/10] Real-Time 4D Lorentzian Interference vs. Unrestricted KR 3-Layer Dust ==="
"$CC" -O3 "$ROOT/src/lorentzian_vs_kr_dust.c" -lm -o "$ROOT/bin/lorentzian_vs_kr_dust"
"$ROOT/bin/lorentzian_vs_kr_dust" | tee "$ROOT/results/02_lorentzian_vs_kr_dust.txt"

echo "=== [3/10] Background-Free 2D Benincasa-Dowker Quantum Gravity MCMC ==="
"$CC" -O3 "$ROOT/src/cset_gravity_mcmc.c" -lm -o "$ROOT/bin/cset_gravity_mcmc"
"$ROOT/bin/cset_gravity_mcmc" | tee "$ROOT/results/03_cset_gravity_mcmc.txt"

echo "=== [4/10] 3+1D Kerr-Vaidya Hyperboloid Zero-GHY Diamond Verification ==="
"$CC" -O3 "$ROOT/src/kerr_vaidya_hyperboloid.c" -lm -o "$ROOT/bin/kerr_vaidya_hyperboloid"
"$ROOT/bin/kerr_vaidya_hyperboloid" | tee "$ROOT/results/04_kerr_vaidya_hyperboloid.txt"

echo "=== [5/10] Exact Dou-Sorkin Kerr Horizon Entropy S = A/4 Across Spins ==="
"$CC" -O3 "$ROOT/src/kerr_horizon_entropy_v3.c" -lm -o "$ROOT/bin/kerr_horizon_entropy_v3"
"$ROOT/bin/kerr_horizon_entropy_v3" | tee "$ROOT/results/05_kerr_horizon_entropy_v3.txt"

echo "=== [6/10] Observational & Tabletop Signatures (Kerr Echoes, Cold Atoms, BMV) ==="
"$PYTHON" "$ROOT/src/exp5_signatures.py" | tee "$ROOT/results/06_exp5_signatures.txt"

echo "=== [7/10] First-Principles 3+1D Causal-Set Derivation of Weyl Structure Coupling ==="
"$CC" -O3 "$ROOT/src/weyl_bd_structure_coupling.c" -lm -o "$ROOT/bin/weyl_bd_structure_coupling"
"$ROOT/bin/weyl_bd_structure_coupling" | tee "$ROOT/results/07_weyl_bd_structure_coupling.txt"

echo "=== [8/10] Exact DESI DR2 (2025) BAO + Planck 2018 CMB Likelihood Fit & Bayesian Evidence ==="
"$CC" -O3 "$ROOT/src/desi_dr2_planck_fit.c" -lm -o "$ROOT/bin/desi_dr2_planck_fit"
"$ROOT/bin/desi_dr2_planck_fit" | tee "$ROOT/results/08_desi_dr2_planck_fit.txt"

echo "=== [9/10] Multi-Core 4D Lorentzian KR Scaling Law up to N = 64 (8 CPU Threads) ==="
"$CC" -O3 -pthread "$ROOT/src/lorentzian_kr_scaling_multicore.c" -lm -o "$ROOT/bin/lorentzian_kr_scaling_multicore"
"$ROOT/bin/lorentzian_kr_scaling_multicore" | tee "$ROOT/results/09_lorentzian_kr_scaling_multicore.txt"

echo "=== [10/10] Full Multi-Probe Cosmology & Linear Perturbation MCMC (DESI DR2 + Planck + SNe + eBOSS) ==="
"$CC" -O3 -pthread "$ROOT/src/multiprobe_boltzmann_weyl_bd.c" -lm -o "$ROOT/bin/multiprobe_boltzmann_weyl_bd"
if [ -d "$ROOT/cosmo_data/pantheon" ] && [ -d "$ROOT/cosmo_data/des5yr" ]; then
  "$ROOT/bin/multiprobe_boltzmann_weyl_bd" "$ROOT/cosmo_data" | tee "$ROOT/results/10_multiprobe_boltzmann_weyl_bd.txt"
else
  echo "(Note: Run ./scripts/fetch_sn_data.sh first to include unbinned Pantheon+ 1590 & DES-Dovekie 1820 SNe)"
  "$ROOT/bin/multiprobe_boltzmann_weyl_bd" "$ROOT/cosmo_data"
fi

echo "=== ALL 10 BENCHMARKS COMPLETED SUCCESSFULLY ==="
