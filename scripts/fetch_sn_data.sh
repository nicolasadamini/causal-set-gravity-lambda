#!/usr/bin/env bash
# Fetch official unbinned full-covariance Type Ia Supernova datasets
# (Pantheon+ Brout et al. 2022 & DES-SN5YR / DES-Dovekie recalibrated release)
# directly from their official GitHub repositories for exact reproduction.
set -euo pipefail

DEST="${1:-./cosmo_data}"
mkdir -p "$DEST/pantheon" "$DEST/des5yr" "$DEST/union3"

echo "Downloading official Pantheon+ (Brout et al. 2022)..."
curl -fsSL "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat" \
  -o "$DEST/pantheon/Pantheon+SH0ES.dat"
curl -fsSL "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov" \
  -o "$DEST/pantheon/Pantheon+SH0ES_STAT+SYS.cov"

echo "Downloading official Union3 (Rubin et al. 2023)..."
curl -fsSL "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/Union3/lcparam_full.txt" \
  -o "$DEST/union3/lcparam_full.txt"
curl -fsSL "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/Union3/mag_covmat.txt" \
  -o "$DEST/union3/mag_covmat.txt"

echo "Downloading official DES-SN5YR / DES-Dovekie (recalibrated release)..."
curl -fsSL "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv" \
  -o "$DEST/des5yr/DES-Dovekie_HD.csv"
curl -fsSL "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/STAT%2BSYS.npz" \
  -o "$DEST/des5yr/STAT+SYS.npz"

echo "Unpacking DES-Dovekie exact upper-triangular inverse covariance (Python stdlib only)..."
python3 - "$DEST/des5yr/STAT+SYS.npz" "$DEST/des5yr/invcov_upper.f32" <<'EOF'
import sys, zipfile, struct
src, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as zf:
    def read_npy(name):
        raw = zf.read(name)
        ver = raw[6]
        hlen = struct.unpack("<H", raw[8:10])[0] if ver == 1 else struct.unpack("<I", raw[8:12])[0]
        hstart = 10 if ver == 1 else 12
        return raw[hstart + hlen:]
    nsn = struct.unpack("<q", read_npy("nsn.npy"))[0]
    cov_bytes = read_npy("cov.npy")
    assert len(cov_bytes) == 4 * (nsn * (nsn + 1) // 2)
    with open(out, "wb") as f:
        f.write(struct.pack("<q", nsn))
        f.write(cov_bytes)
print(f"Ready: DES-Dovekie nsn={nsn}, Pantheon+ downloaded to {out}")
EOF
