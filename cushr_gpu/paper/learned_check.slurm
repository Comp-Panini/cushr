#!/bin/bash
#----------------------------------------------------------------------
# results/ item 3, correctness half: score and count mismatches against the
# C++ TopKDecoder on EVERY sentence, and recall@K, with the 92.76 model.
# The CPU decoder runs once per K over all 119,503 sentences, so this is
# CPU-bound; split K across jobs if needed:
#   cd cushr_gpu && sbatch paper/learned_check.slurm                       # all K
#   KCHK=1,16,32,64 sbatch --export=ALL paper/learned_check.slurm          # paper K only
# Recall at K=32 and K=64 (asked for explicitly) come from this job.
#----------------------------------------------------------------------
#SBATCH -J paper_check
#SBATCH -o paper_check.o%j
#SBATCH -e paper_check.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00

source paper/common.sh
KCHK="${KCHK:-32,64,$KALL}"     # the two that matter first, then the rest
need "$DATA" "$MODEL"
provenance
build cushr_batched

# One process per K so a timeout still leaves every finished K on disk.
IFS=, read -ra KS <<< "$KCHK"
declare -A seen
for K in "${KS[@]}"; do
    [ -n "${seen[$K]:-}" ] && continue; seen[$K]=1
    echo "==== K=$K check ALL ===="
    ./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
        --K "$K" --batch -1 --check -1 \
        --csv "$OUT/learned_check_K${K}.csv" --tag "learned_92.76_check"
done
