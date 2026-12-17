#!/bin/bash
#----------------------------------------------------------------------
# results/ item 2: per-sentence vs batched decoding on the FINAL lattice
# (78,847,461 edges), every K from 1 to 64. Replaces kbest_bench.csv /
# batched_bench.csv, which used the old 61.1M-edge lattice.
#
# Both drivers score edges on the host with the same model and upload them,
# so loop/kernel time is the merge alone on both sides (batched: --k4 host).
#
# MODE picks the per-sentence loop timer (run both; each is a separate job
# because the per-sentence sweep is ~4 h at 3 repeats):
#   legacy  : the July definition (per-level H2D copy + event sync inside the
#             loop). Reproduces how the 455x was measured.
#   matched : level lists uploaded once, launches back to back, one sync per
#             sentence -- the same thing cushr_batched's loop timer covers.
#   batched : the batched side (fast; run once).
#
#   cd cushr_gpu
#   MODE=batched sbatch --export=ALL paper/persent_vs_batched.slurm
#   MODE=legacy  sbatch --export=ALL paper/persent_vs_batched.slurm
#   MODE=matched sbatch --export=ALL paper/persent_vs_batched.slurm
#----------------------------------------------------------------------
#SBATCH -J paper_persent
#SBATCH -o paper_persent.o%j
#SBATCH -e paper_persent.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 10:00:00

source paper/common.sh
MODE="${MODE:-batched}"
need "$DATA" "$MODEL"
provenance

case "$MODE" in
  batched)
    build cushr_batched
    ./cushr_batched "$DATA" --scorer biaffine --model "$MODEL" --k4 host \
        --K "$KALL" --batch -1 --check 0 --repeat "$REPEAT" \
        --csv "$OUT/batched_allK.csv" --tag "batched_host"
    ;;
  legacy|matched)
    build cushr_kbest
    # smoke: the per-sentence driver still agrees with the C++ decoder
    ./cushr_kbest "$DATA" --scorer biaffine --model "$MODEL" --K 1,32,64 \
        --limit 2000 --check 1 --loop-timer "$MODE" \
        --csv "$OUT/persent_${MODE}_smoke.csv" --tag smoke
    ./cushr_kbest "$DATA" --scorer biaffine --model "$MODEL" --K "$KALL" \
        --limit -1 --check 0 --repeat "$REPEAT" --loop-timer "$MODE" \
        --csv "$OUT/persent_${MODE}_allK.csv" --tag "persent_${MODE}"
    ;;
  *) echo "MODE must be batched|legacy|matched"; exit 1 ;;
esac
