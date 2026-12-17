#!/usr/bin/env bash
# run_batch.sh — Run one resumable Cobaya MCMC batch for a given model & SN dataset!
# Usage: ./run_batch.sh <model: lcdm|weyl_bd_gr|cpl> <sn: desdovekie|union3|pantheonplus> <add_samples>
set -euo pipefail
MODEL="${1:-weyl_bd_gr}"
SN="${2:-desdovekie}"
ADD_SAMPLES="${3:-500}"

BASE="/Users/nicolasadamini/.gemini/antigravity/brain/93e3fffb-79ce-4513-aa9f-6dd68bb3e384/scratch/cobaya_mcmc"
VENV="$BASE/venv"
CFG="$BASE/configs/${MODEL}_planck_desi_${SN}.yaml"
CHAIN_PREFIX="$BASE/chains/${MODEL}_planck_desi_${SN}"

# Count existing samples across chain files if resuming, then bump max_samples by ADD_SAMPLES
CUR_SAMPLES=0
if [ -f "${CHAIN_PREFIX}.1.txt" ]; then
    CUR_SAMPLES=$("$VENV/bin/python" -c "
import glob
n = 0
for fn in sorted(glob.glob('${CHAIN_PREFIX}.*.txt')):
    with open(fn) as f:
        n += sum(1 for line in f if line.strip() and not line.startswith('#'))
print(n)
")
fi
TARGET=$((CUR_SAMPLES + ADD_SAMPLES))
echo "=== COBAYA BATCH: model=${MODEL}, sn=${SN}, existing=${CUR_SAMPLES}, adding=+${ADD_SAMPLES} -> target=${TARGET} ==="

"$VENV/bin/python" -c "
import yaml
with open('${CFG}') as f: d = yaml.safe_load(f)
d['sampler']['mcmc']['max_samples'] = int(${TARGET})
with open('${CFG}', 'w') as f: yaml.safe_dump(d, f, sort_keys=False)
"

if [ -f "${CHAIN_PREFIX}.checkpoint" ]; then
    "$VENV/bin/cobaya-run" --resume "${CFG}"
else
    "$VENV/bin/cobaya-run" "${CFG}"
fi
