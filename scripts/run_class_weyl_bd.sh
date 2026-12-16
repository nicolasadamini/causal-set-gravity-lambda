#!/usr/bin/env bash
# Reproduce the full 2,508-multipole CLASS v3.4+ Boltzmann CMB (TT/TE/EE/lensing)
# audit comparing Flat LCDM, 1-Param Weyl-BD Sat (W_c = 0.118), and CPL w0waCDM.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$ROOT/class_work}"
mkdir -p "$WORK"

if [ ! -d "$WORK/class_public/.git" ]; then
  git clone --depth 1 https://github.com/lesgourg/class_public.git "$WORK/class_public"
  git -C "$WORK/class_public" apply "$ROOT/scripts/class_weyl_bd.patch"
fi

echo "Building CLASS with Weyl-BD dark-energy hook..."
make -C "$WORK/class_public" -j4 CC="${CC:-cc}" CXX="${CXX:-c++}" OMPFLAG="" class

mkdir -p "$WORK/out"
make_ini() {
  local name=$1 extra=$2 omc=$3 ob=$4
  cat > "$WORK/out/${name}.ini" <<EOF
output = tCl,pCl,lCl,mPk
lensing = yes
l_max_scalars = 2508
P_k_max_h/Mpc = 10.0
non linear = halofit
100*theta_s = 1.04110
omega_b = ${ob}
omega_cdm = ${omc}
N_ur = 2.0328
N_ncdm = 1
m_ncdm = 0.06
A_s = 2.1005e-9
n_s = 0.9649
tau_reio = 0.0544
${extra}
overwrite_root = yes
root = ${WORK}/out/${name}_
EOF
}

make_ini lcdm "" 0.11834 0.02247
make_ini weyl_bd "Omega_Lambda = 0.0
fluid_equation_of_state = CLP
w0_fld = 0.1179
wa_fld = -999.0
use_ppf = yes
cs2_fld = 1.0" 0.11827 0.02235
make_ini cpl "Omega_Lambda = 0.0
fluid_equation_of_state = CLP
w0_fld = -0.818
wa_fld = -0.680
use_ppf = yes
cs2_fld = 1.0" 0.11980 0.02237

for m in lcdm weyl_bd cpl; do
  "$WORK/class_public/class" "$WORK/out/${m}.ini" > /dev/null
done

echo "Done! Output spectra written to $WORK/out/*__cl_lensed.dat"
