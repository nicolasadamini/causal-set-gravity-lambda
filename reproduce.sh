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

echo "=== [11/14] Pure-Poset 4D Causal-Set Gravity MC (Henson-Surya) ==="
"$CC" -O3 "$ROOT/src/causal_set_4d_bd_mc.c" -lm -o "$ROOT/bin/causal_set_4d_bd_mc"
"$ROOT/bin/causal_set_4d_bd_mc" | tee "$ROOT/results/15_causal_set_4d_bd_mc.txt"

echo "=== [12/14] Pure-Poset 4D Schwarzschild PG Horizon Trapping (Test 9B-1) ==="
"$CC" -O3 "$ROOT/src/test_9b1_horizon.c" -lm -o "$ROOT/bin/test_9b1_horizon"
"$ROOT/bin/test_9b1_horizon" | tee "$ROOT/results/17_test_9b1_horizon.txt"

echo "=== [13/14] Pure-Poset 4D PG Dou-Sorkin Area Law & Curved Geodesics ==="
"$CC" -O3 "$ROOT/src/causal_set_bh_geodesics.c" -lm -o "$ROOT/bin/causal_set_bh_geodesics"
"$ROOT/bin/causal_set_bh_geodesics" | tee "$ROOT/results/16_causal_set_bh_geodesics.txt"

echo "=== [14/24] 4D Starobinsky-Weyl R+R^2 24-Replica Parallel Tempering (N=32..128) ==="
"$CC" -O3 "$ROOT/src/action14_final_proof.c" -lm -o "$ROOT/bin/action14_final_proof"
"$ROOT/bin/action14_final_proof" | tee "$ROOT/results/19_action14_4d_starobinsky_weyl_pt.txt"

# Detect OpenMP flags cleanly on macOS (Homebrew libomp) vs Linux/GCC
OMP_FLAGS="-fopenmp"
if [ "$(uname -s)" = "Darwin" ] && [ -d "/opt/homebrew/opt/libomp" ]; then
  OMP_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp"
fi

echo "=== [15/24] Scale-Invariant Conformal-RG 4D Causal-Set PT ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action16_rg_scale_pt.c" -lm -o "$ROOT/bin/action16_rg_scale_pt"
"$ROOT/bin/action16_rg_scale_pt" | tee "$ROOT/results/20_action16_rg_scale_pt.txt"

echo "=== [16/24] N=64..256 Metric Audit (16-Replica PT) ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action17_n256_metric.c" -lm -o "$ROOT/bin/action17_n256_metric"
"$ROOT/bin/action17_n256_metric" | tee "$ROOT/results/21_action17_n256_metric.txt"

echo "=== [17/24] Pair-Weighted Conformal-RG & Weyl Shear A/B Metric Audit ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action19_weyl_shear_metric.c" -lm -o "$ROOT/bin/action19_weyl_shear_metric"
"$ROOT/bin/action19_weyl_shear_metric" | tee "$ROOT/results/22_action19_weyl_shear_metric.txt"

echo "=== [18/24] Pure 2-Term Zero-Target Pair-Weighted Conformal-RG (N=64..256, d_eff=4.00) ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action21_pw_rg_n256.c" -lm -o "$ROOT/bin/action21_pw_rg_n256"
"$ROOT/bin/action21_pw_rg_n256" | tee "$ROOT/results/23_action21_pw_rg_n256.txt"

echo "=== [19/24] Independent-Seed N=192/256 Reproduction & First-Order KR Barrier Audit ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action23_hotkr_melt_n256.c" -lm -o "$ROOT/bin/action23_hotkr_melt_n256"
"$ROOT/bin/action23_hotkr_melt_n256" | tee "$ROOT/results/24_action23_hotkr_melt_n256.txt"

echo "=== [20/24] Zero-Potential Dynamical Hasse-Action Attraction (Seam #1) ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action26_dynamical_backreaction.c" -lm -o "$ROOT/bin/action26_dynamical_backreaction"
"$ROOT/bin/action26_dynamical_backreaction" | tee "$ROOT/results/25_action26_dynamical_backreaction.txt"

echo "=== [21/24] Unimodular Fixed-N Lambda Cancellation & Low-Entropy 4D Big Bang (Seam #4) ==="
"$PYTHON" "$ROOT/src/action29_unimodular_lambda_seam4.py" | tee "$ROOT/results/26_action29_unimodular_lambda_seam4.txt"

echo "=== [22/24] Real-Time Lorentzian exp(iS/hbar) Path Integral & 4D Saddle Selection (Seam #2A) ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action30_lorentzian_path_integral.c" -lm -o "$ROOT/bin/action30_lorentzian_path_integral"
"$ROOT/bin/action30_lorentzian_path_integral" | tee "$ROOT/results/27_action30_lorentzian_path_integral.txt"

echo "=== [23/24] Live Discrete Spin-2 Graviton Propagation on 4D Poisson Causal Sets (Seam #2B) ==="
"$PYTHON" "$ROOT/src/action31a_causal_spin2_graviton.py" | tee "$ROOT/results/28_action31a_causal_spin2_graviton.txt"

echo "=== [24/24] 32-Replica Hamiltonian-PT Audit of N=192 First-Order KR Barrier (Seam #2B) ==="
"$CC" -O3 $OMP_FLAGS "$ROOT/src/action31b_multicanonical_kr_n192.c" -lm -o "$ROOT/bin/action31b_multicanonical_kr_n192"
"$ROOT/bin/action31b_multicanonical_kr_n192" | tee "$ROOT/results/29_action31b_multicanonical_kr_n192.txt"

echo "=== ALL 24 STANDALONE BENCHMARKS COMPLETED SUCCESSFULLY ==="
echo "(For CLASS v3.4.5 & Cobaya 3.6.2 full Boltzmann MCMC, run ./scripts/run_class_weyl_bd.sh and ./scripts/run_cobaya_batch.sh)"
