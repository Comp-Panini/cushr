#!/bin/bash
#----------------------------------------------------------------------
# results/ item 5: Nsight Compute profile of the merge kernel over the WHOLE
# corpus at K=32 -- every kbest_merge_level launch, final kernel, final
# lattice, 92.76 model. The old profiles covered only the first 200 of 3,139
# launches at --batch 1024 on the old lattice.
# results/collect.py reduces the raw CSV to: average and peak achieved
# occupancy, SM / L1 / DRAM throughput, top stall reasons, time per launch.
#
#   cd cushr_gpu && sbatch paper/ncu_k32.slurm
#----------------------------------------------------------------------
#SBATCH -J paper_ncu
#SBATCH -o paper_ncu.o%j
#SBATCH -e paper_ncu.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00

source paper/common.sh
need "$DATA" "$MODEL"
provenance
ncu --version | tail -n 1
build cushr_batched

REP="$OUT/ncu_merge_K32_full"
# --batch -1: the configuration whose throughput is quoted. --repeat 1: ncu
# replays each kernel itself; the driver's own timings are meaningless here.
ncu --set full \
    --kernel-name-base demangled \
    --kernel-name "regex:kbest_merge_level" \
    -o "$REP" -f \
    ./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 twopass \
        --K 32 --batch -1 --check 0 --repeat 1

ncu --import "$REP.ncu-rep" --csv --page raw > "$REP.csv"
wc -l "$REP.csv"
