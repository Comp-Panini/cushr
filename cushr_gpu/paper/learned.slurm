#!/bin/bash
#----------------------------------------------------------------------
# results/ item 3 (HIGHEST PRIORITY): throughput with the 92.76 model's weights
# at every K from 1 to 64. Replaces k4_bench_C (which used the 91.52 model).
#   scoring (us_per_sent_k4), merge (us_per_sent_k3), sentences/s
#   (sent_per_sec_kernel), launches, peak GPU memory. Median of $REPEAT.
# Mismatches and recall are in learned_check.slurm (the CPU oracle is
# the expensive part and runs separately).
#
#   cd cushr_gpu && sbatch paper/learned.slurm
#----------------------------------------------------------------------
#SBATCH -J paper_learned
#SBATCH -o paper_learned.o%j
#SBATCH -e paper_learned.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00

source paper/common.sh
need "$DATA" "$MODEL"
provenance
build cushr_batched cushr_score_tests
./cushr_score_tests

echo "==== smoke: 2,000 sentences checked against the C++ decoder at K=32 ===="
./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
    --K 32 --batch -1 --check 2000 --csv "$OUT/learned_smoke.csv" --tag smoke

echo "==== every K, whole corpus, K4 twopass on the device ===="
./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
    --K "$KALL" --batch -1 --check 0 --repeat "$REPEAT" \
    --csv "$OUT/learned_allK.csv" --tag "learned_92.76"

echo "==== end-to-end decoder stages at K=32 (load/prep/upload/rebuild) ===="
./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
    --K 32 --batch -1 --check 0 --rebuild --repeat "$REPEAT" \
    --csv "$OUT/learned_k32_stages.csv" --tag "learned_92.76_stages"

cat "$OUT/learned_allK.csv"
