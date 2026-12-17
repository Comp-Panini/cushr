#!/bin/bash
#----------------------------------------------------------------------
# results/ item 8: K=48 and K=64 with the cap-64 merge unrolled, before/after.
#   before = cushr_batched          (shipped: cap-64 loops not unrolled)
#   after  = cushr_batched_unroll64 (-DCUSHR_UNROLL64=32)
# Compare us_per_sent_k3 (merge). Register/spill counts from -Xptxas -v are
# printed first so the occupancy trade is on record next to the timing.
#
#   cd cushr_gpu && sbatch paper/unroll.slurm
#----------------------------------------------------------------------
#SBATCH -J paper_unroll
#SBATCH -o paper_unroll.o%j
#SBATCH -e paper_unroll.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00

source paper/common.sh
need "$DATA" "$MODEL"
provenance
build cushr_batched cushr_batched_unroll64

echo "==== registers / spills per kernel (ptxas) ===="
for U in 1 32; do
    echo "-- CUSHR_UNROLL64=$U"
    nvcc -std=c++17 -O2 -arch=sm_80 -I. -DCUSHR_UNROLL64=$U -Xptxas -v \
        -c kbest_merge_warp.cu -o /dev/null 2>&1 | grep -E "kbest_merge_level|registers|spill"
done
echo

for BIN in cushr_batched cushr_batched_unroll64; do
    echo "==== $BIN ===="
    ./$BIN "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
        --K 32,48,64 --batch -1 --check 2000 --repeat "$REPEAT" \
        --csv "$OUT/unroll_${BIN}.csv" --tag "$BIN"
done
