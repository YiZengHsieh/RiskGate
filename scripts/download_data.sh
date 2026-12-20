#!/usr/bin/env bash
# Downloads the annotation files used by RiskGate (no raw ECG signals are needed).
# Usage: bash scripts/download_data.sh [DATA_DIR]
set -euo pipefail
D="${1:-data}"
S3=https://physionet-open.s3.amazonaws.com
mkdir -p "$D/apnea-ecg" "$D/afdb" "$D/nslkdd"
APNEA="a01 a02 a03 a04 a05 a06 a07 a08 a09 a10 a11 a12 a13 a14 a15 a16 a17 a18 a19 a20 b01 b02 b03 b04 b05 c01 c02 c03 c04 c05 c06 c07 c08 c09 c10"
for i in $(seq -w 1 35); do APNEA="$APNEA x$i"; done
for r in $APNEA; do
  for ext in qrs apn hea; do
    f="$D/apnea-ecg/$r.$ext"; [ -s "$f" ] || curl -sfL -o "$f" "$S3/apnea-ecg/1.0.0/$r.$ext"
  done
done
for r in $(curl -sfL "$S3/afdb/1.0.0/RECORDS"); do
  for ext in atr qrs hea; do
    f="$D/afdb/$r.$ext"; [ -s "$f" ] || curl -sfL -o "$f" "$S3/afdb/1.0.0/$r.$ext" || true
  done
done
GH=https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master
for f in KDDTrain+.txt KDDTest+.txt; do
  [ -s "$D/nslkdd/$f" ] || curl -sfL -o "$D/nslkdd/$f" "$GH/$f"
done
echo "done: $(ls "$D"/apnea-ecg | wc -l) apnea files, $(ls "$D"/afdb | wc -l) afdb files"
