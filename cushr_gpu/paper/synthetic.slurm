#!/bin/bash
#----------------------------------------------------------------------
# results/ item 1: synthetic graphs, six families x K = 1, 16, 32, 64.
#   graphs/s (sent_per_sec_kernel), scoring and merge time per graph
#   (us_per_sent_k4 / us_per_sent_k3), merge launches (n_launches), peak GPU
#   memory (peak_gpu_MB), and score/count mismatches against the C++
#   TopKDecoder on EVERY graph (--check -1; both must be 0).
# Families are defined in bench_common.cuh (chain, ladder, fan, skip, lattice,
# random). Node features are random; edges are scored by the 92.76 model's
# biaffine, so scoring cost is realistic.
#
#   cd cushr_gpu && sbatch paper/synthetic.slurm
#   GRAPHS=50000 NODES=100 sbatch --export=ALL paper/synthetic.slurm   # bigger
#----------------------------------------------------------------------
#SBATCH -J paper_synth
#SBATCH -o paper_synth.o%j
#SBATCH -e paper_synth.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00

source paper/common.sh
GRAPHS="${GRAPHS:-20000}"
NODES="${NODES:-40}"          # ~ the real mean of 37.6 nodes per sentence
need "$MODEL"
provenance
build cushr_batched

for T in chain ladder fan skip lattice random; do
    echo "==== synthetic $T: $GRAPHS graphs x ~$NODES nodes ===="
    ./cushr_batched - --synthetic "$T" --syn-graphs "$GRAPHS" --syn-nodes "$NODES" \
        --scorer biaffine --model "$MODEL" --k4 twopass \
        --K 1,16,32,64 --batch -1 --check -1 --repeat "$REPEAT" \
        --csv "$OUT/synthetic_${T}.csv" --tag "synthetic_${T}_n${NODES}"
done
