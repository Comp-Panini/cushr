#!/bin/bash
#----------------------------------------------------------------------
# results/ item 4: end-to-end wall clock on SIGHUM 4,200 for
#   base      cuSHR-seg alone               (PM must reproduce 92.76)
#   rerank    cuSHR-seg + its 3 rerankers   (PM must reproduce 93.43)
#   ensemble  seg + attn, 3 rerankers each  (PM must reproduce 94.43)
# Stages: load, encode, upload, score, merge, path rebuild, rerank; total time,
# sentences/s, peak GPU memory. $REPEAT cold-start repeats of each (separate
# processes); results/collect.py takes the median.
#
# Encode is timed by train.py --bench-encode (rebuilds the encoder from the
# finished checkpoint with the exact training args, encodes only the 4,200
# test sentences, saves nothing). Needs on the cluster, in cushr_train/:
#   cache95_ngrams80/, cache95_seg_ex4200/, cache95_lattice_attn_char_s0/,
#   model95_seg_ex4200.npz(.ckpt), model95_lattice_attn_char_s0.npz(.ckpt),
#   the six segrr_*.pt rerankers, ../data/cushr_data_g95.npz,
#   ../data/sentence_index_g95.json, ../data/form_vocabulary.txt
#
#   cd cushr_gpu && sbatch paper/e2e.slurm
#----------------------------------------------------------------------
#SBATCH -J paper_e2e
#SBATCH -o paper_e2e.o%j
#SBATCH -e paper_e2e.e%j
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00

source paper/common.sh
module reset >/dev/null 2>&1; module load cuda   # TACC defaults incl. python3/3.9.7 (venv needs libpython3.9)
DEVICE="${DEVICE:-cuda}"
PY="${PY:-${SCRATCH:-$PWD}/attn_venv/bin/python}"
[ -x "$PY" ] || { echo "no venv python at $PY (see cushr_train/train_attn.slurm)"; exit 1; }
OUTABS="$(cd "$OUT" && pwd)"
provenance
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

cd ../cushr_train
need cache95_ngrams80 cache95_seg_ex4200 cache95_lattice_attn_char_s0 \
     model95_seg_ex4200.npz.ckpt model95_lattice_attn_char_s0.npz.ckpt

$PY bench_e2e.py --mode base --write-ids "$OUTABS/sighum_ids.json"

# Identical to the recorded training args (log95_*.json "args") apart from
# --resume / --bench-encode; --log goes to /tmp so nothing in the repo moves.
COMMON="--cache ./cache95_ngrams80 --learned hybrid_tag --word-dropout 0.1 --epochs 8
        --seed 0 --splits-override splits95_ex4200.json --cost surface
        --gold-target surface --select-by surface_pm --surface-raw ../data/cushr_data_g95.npz
        --resume --device $DEVICE --bench-encode $OUTABS/sighum_ids.json"

for r in $(seq 0 $((REPEAT - 1))); do
    $PY train.py $COMMON --encoder char_bilstm --out model95_seg_ex4200.npz \
        --log /tmp/bench_seg_$$.json --bench-encode-out "$OUTABS/e2e_encode_seg_r$r.json"
    $PY train.py $COMMON --encoder lattice_attn_char --out model95_lattice_attn_char_s0.npz \
        --log /tmp/bench_attn_$$.json --bench-encode-out "$OUTABS/e2e_encode_attn_r$r.json"

    $PY bench_e2e.py --mode base --device "$DEVICE" \
        --encode-json "$OUTABS/e2e_encode_seg_r$r.json" \
        --json-out "$OUTABS/e2e_base_r$r.json"
    $PY bench_e2e.py --mode rerank --device "$DEVICE" \
        --encode-json "$OUTABS/e2e_encode_seg_r$r.json" \
        --json-out "$OUTABS/e2e_rerank_r$r.json"
    $PY bench_e2e.py --mode ensemble --device "$DEVICE" \
        --encode-json "$OUTABS/e2e_encode_seg_r$r.json" "$OUTABS/e2e_encode_attn_r$r.json" \
        --json-out "$OUTABS/e2e_ensemble_r$r.json"
done
