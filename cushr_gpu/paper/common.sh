# Sourced by every cushr_gpu/paper/*.slurm job. Submit those jobs FROM cushr_gpu/:
#     cd cushr_gpu && sbatch paper/learned.slurm
# so $SLURM_SUBMIT_DIR is cushr_gpu/ and `make` finds the Makefile.
#
# Every path is overridable at submit time:
#     DATA=/path/x.npz MODEL=../cushr_train/y.bin sbatch --export=ALL paper/learned.slurm

set -euo pipefail

module purge
module load cuda

cd "$SLURM_SUBMIT_DIR"

# --- inputs -----------------------------------------------------------------
# The 92.76 model (cuSHR-seg) on ITS OWN materialized lattice. Not g95_ctx_mat:
# 96 of the 192 feature columns are the char-BiLSTM output, which is specific
# to the model that produced them. Same graph (78,847,461 edges) either way.
#   local copy: data/g95_seg_ex4200.npz (3.8 GB) -> stage it to /work first.
DATA="${DATA:-/work/11503/njhavar/ls6/cushr/data/g95_seg_ex4200.npz}"
# CSB3 export of model95_seg_ex4200.npz:
#   cd ../cushr_train && python export_weights.py --model model95_seg_ex4200.npz --bin model95_seg.bin
MODEL="${MODEL:-../cushr_train/model95_seg.bin}"
OUT="${OUT:-../results/new}"
REPEAT="${REPEAT:-3}"
KALL="${KALL:-$(seq -s, 1 64)}"          # every K from 1 to 64
mkdir -p "$OUT"

need() { for f in "$@"; do [ -e "$f" ] || { echo "MISSING: $f"; exit 1; }; echo "  ok  $f"; done; }

# --- provenance: printed into the .o log of every job -----------------------
provenance() {
    echo "==== provenance ===="
    echo "date:     $(date -Is)"
    echo "host:     $(hostname)"
    echo "job:      ${SLURM_JOB_ID:-none}"
    echo "commit:   $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "dirty:    $(git status --porcelain -- .. 2>/dev/null | wc -l) changed files"
    echo "repeats:  $REPEAT (timings = median, min/max in CSV)"
    echo "data:     $DATA"
    echo "model:    $MODEL"
    nvcc --version | tail -n 2
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    nvidia-smi | sed -n '3p'          # the "CUDA Version" banner line
    echo
}

build() {
    echo "==== build ===="
    # No `make clean`: other jobs share this directory. The sources changed,
    # so make rebuilds anything stale; GIT_COMMIT is stamped at compile time.
    make "$@"
    echo
}
