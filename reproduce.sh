#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CC="${CC:-cc}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$ROOT/bin" "$ROOT/results"

echo "=== [1/6] Structure-Coupled Everpresent Lambda (5-Model 50k-Universe Gauntlet) ==="
"$CC" -O3 "$ROOT/src/everpresent_lambda_v3.c" -lm -o "$ROOT/bin/everpresent_lambda_v3"
"$ROOT/bin/everpresent_lambda_v3" | tee "$ROOT/results/01_everpresent_lambda_v3.txt"

echo "=== [2/6] Real-Time 4D Lorentzian Interference vs. Unrestricted KR 3-Layer Dust ==="
"$CC" -O3 "$ROOT/src/lorentzian_vs_kr_dust.c" -lm -o "$ROOT/bin/lorentzian_vs_kr_dust"
"$ROOT/bin/lorentzian_vs_kr_dust" | tee "$ROOT/results/02_lorentzian_vs_kr_dust.txt"

echo "=== [3/6] Background-Free 2D Benincasa-Dowker Quantum Gravity MCMC ==="
"$CC" -O3 "$ROOT/src/cset_gravity_mcmc.c" -lm -o "$ROOT/bin/cset_gravity_mcmc"
"$ROOT/bin/cset_gravity_mcmc" | tee "$ROOT/results/03_cset_gravity_mcmc.txt"

echo "=== [4/6] 3+1D Kerr-Vaidya Hyperboloid Zero-GHY Diamond Verification ==="
"$CC" -O3 "$ROOT/src/kerr_vaidya_hyperboloid.c" -lm -o "$ROOT/bin/kerr_vaidya_hyperboloid"
"$ROOT/bin/kerr_vaidya_hyperboloid" | tee "$ROOT/results/04_kerr_vaidya_hyperboloid.txt"

echo "=== [5/6] Exact Dou-Sorkin Kerr Horizon Entropy S = A/4 Across Spins ==="
"$CC" -O3 "$ROOT/src/kerr_horizon_entropy_v3.c" -lm -o "$ROOT/bin/kerr_horizon_entropy_v3"
"$ROOT/bin/kerr_horizon_entropy_v3" | tee "$ROOT/results/05_kerr_horizon_entropy_v3.txt"

echo "=== [6/6] Observational & Tabletop Signatures (Kerr Echoes, Cold Atoms, BMV) ==="
"$PYTHON" "$ROOT/src/exp5_signatures.py" | tee "$ROOT/results/06_exp5_signatures.txt"

echo "=== ALL 6 BENCHMARKS COMPLETED SUCCESSFULLY ==="
