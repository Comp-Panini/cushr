#!/bin/bash
#----------------------------------------------------------------------
# results/ item 6: batch-size sweep with LEARNED scoring (92.76 model), K=32,
# from 256 sentences to the whole corpus. The old sweep (hand-tuned weights)
# peaked at batch 65,536, 1.58x the whole-corpus number, so 464,995 is likely
# not the best learned-scoring number either.
#
#   cd cushr_gpu && sbatch paper/batch_sweep.slurm
#----------------------------------------------------------------------
#SBATCH -J paper_bsweep
#SBATCH -o paper_bsweep.o%j
#SBATCH -e paper_bsweep.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00

source paper/common.sh
need "$DATA" "$MODEL"
provenance
build cushr_batched

for B in 256 1024 4096 8192 16384 32768 65536 -1; do
    echo "==== batch $B ===="
    ./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
        --K 32 --batch "$B" --check 0 --repeat "$REPEAT" \
        --csv "$OUT/batch_sweep_b${B}.csv" --tag "bsweep_b${B}"
done
