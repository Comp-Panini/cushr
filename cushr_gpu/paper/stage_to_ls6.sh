#!/usr/bin/env bash
#----------------------------------------------------------------------
# Copy everything the cushr_gpu/paper/*.slurm jobs need from this laptop to
# Lonestar6. Run it in Git Bash, from anywhere:
#
#   bash cushr_gpu/paper/stage_to_ls6.sh --dry-run   # show what's there / what would be sent
#   bash cushr_gpu/paper/stage_to_ls6.sh             # send what's missing/different + the code
#
# Options:
#   --dry-run   only compare local vs remote sizes; send nothing (1 login)
#   --no-code   don't send the changed source files, only data/models
#   --code-only send only the changed source files, no data/models
#               (cache95_seg_ex4200 is faster to rebuild on Lonestar6 from
#               data/g95_seg_ex4200.npz with prepare.py than to copy)
#   --force     resend every data file, even ones whose size already matches
#
# Uses at most two ssh logins (two MFA prompts): one to compare sizes, one tar
# stream that sends everything and re-checks sizes on arrival. Files are only
# sent when missing on Lonestar6 or a different size there; the 3.8 GB lattice
# and the 1.8 + 3.6 GB caches are skipped if already staged.
#
# Before overwriting any source file on Lonestar6 it saves the old versions in
#   $REMOTE/.stage_backup/code_<timestamp>.tar
# and strips Windows line endings from the .slurm/.sh/Makefile files it sends
# (sbatch rejects CRLF scripts).
#
# Override the target with env vars, e.g.
#   REMOTE=/work/11503/njhavar/ls6/cushr LS6_USER=njhavar bash cushr_gpu/paper/stage_to_ls6.sh
#----------------------------------------------------------------------
set -euo pipefail

LS6_USER="${LS6_USER:-njhavar}"
LS6_HOST="${LS6_HOST:-ls6.tacc.utexas.edu}"
REMOTE="${REMOTE:-/work/11503/njhavar/ls6/cushr}"    # repo root on Lonestar6
DEST="$LS6_USER@$LS6_HOST"

DRY=0; CODE_ON=1; FORCE=0; CODE_ONLY=0
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        --code-only) CODE_ONLY=1 ;;
        --no-code) CODE_ON=0 ;;
        --force)   FORCE=1 ;;
        *) echo "unknown option: $a"; exit 2 ;;
    esac
done

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

# --- what to send (paths relative to the repo root) -------------------------
# Source files changed or added for the paper runs. Always sent unless --no-code.
CODE=(
    cushr_gpu/Makefile
    cushr_gpu/bench_common.cuh
    cushr_gpu/host_driver_batched.cu
    cushr_gpu/host_driver_kbest.cu
    cushr_gpu/kbest_merge_warp.cu
    cushr_gpu/paper
    cushr_train/train.py
    cushr_train/bench_e2e.py
    cushr_train/eval_union.slurm
)
# Data/models. Sent only when missing or a different size on Lonestar6.
DATA=(
    # items 1,2,3,5,6,8: the 92.76 model's lattice and weights
    data/g95_seg_ex4200.npz
    cushr_train/model95_seg.bin
    # item 4 (e2e): models, checkpoints, rerankers, caches, test set
    cushr_train/model95_seg_ex4200.npz
    cushr_train/model95_seg_ex4200.npz.ckpt
    cushr_train/model95_lattice_attn_char_s0.npz
    cushr_train/model95_lattice_attn_char_s0.npz.ckpt
    cushr_train/segrr_k16_featseq_loss_s0.pt
    cushr_train/segrr_k16_featseq_loss_s1.pt
    cushr_train/segrr_k16_featseq_loss_s2.pt
    cushr_train/segrr_lattice_attn_char_s0_s0.pt
    cushr_train/segrr_lattice_attn_char_s0_s1.pt
    cushr_train/segrr_lattice_attn_char_s0_s2.pt
    cushr_train/splits95_ex4200.json
    cushr_train/sighum_test_4200.tsv
    data/cushr_data_g95.npz
    data/sentence_index_g95.json
    data/form_vocabulary.txt
    cushr_train/cache95_ngrams80
    cushr_train/cache95_seg_ex4200
)
# Needed by e2e.slurm but not on this laptop: must already be on Lonestar6.
REMOTE_ONLY=(
    cushr_train/cache95_lattice_attn_char_s0
)

# Prints "<path> <bytes>" or "<path> MISSING". Directory size = sum of file
# sizes, so it compares equal across Windows and Linux.
sizes() {
    local p
    for p in "$@"; do
        if [ -d "$p" ]; then
            echo "$p $(find "$p" -type f -printf '%s\n' | awk '{s+=$1} END{print s+0}')"
        elif [ -f "$p" ]; then
            echo "$p $(stat -c %s "$p")"
        else
            echo "$p MISSING"
        fi
    done
}

human() { awk -v b="$1" 'BEGIN{split("B KB MB GB TB",u); i=1; while (b>=1024 && i<5) {b/=1024; i++}; printf "%.1f %s", b, u[i]}'; }

# --- local sizes ------------------------------------------------------------
echo "== local ($REPO)"
declare -A LOCAL
while read -r p s; do
    LOCAL[$p]=$s
    if [ "$s" = MISSING ]; then
        echo "  MISSING locally: $p  (OneDrive may not have synced it)"; exit 1
    fi
done < <(sizes "${DATA[@]}")
echo "  all ${#DATA[@]} data paths present"

# --- remote sizes (login 1) -------------------------------------------------
echo "== remote ($DEST:$REMOTE)  -- login 1 of 2"
REMOTE_OUT="$(ssh "$DEST" "mkdir -p '$REMOTE' && cd '$REMOTE' && $(declare -f sizes); sizes ${DATA[*]} ${REMOTE_ONLY[*]}")"
declare -A RSIZE
while read -r p s; do RSIZE[$p]=$s; done <<< "$REMOTE_OUT"

SEND=(); TOTAL=0
printf '  %-52s %12s %12s  %s\n' path local remote action
for p in "${DATA[@]}"; do
    l="${LOCAL[$p]}"; r="${RSIZE[$p]:-MISSING}"
    if [ "$CODE_ONLY" = 1 ]; then
        act=skip
    elif [ "$FORCE" = 1 ] || [ "$r" != "$l" ]; then
        act=SEND; SEND+=("$p"); TOTAL=$((TOTAL + l))
    else
        act=ok
    fi
    printf '  %-52s %12s %12s  %s\n' "$p" "$(human "$l")" "$([ "$r" = MISSING ] && echo MISSING || human "$r")" "$act"
done
for p in "${REMOTE_ONLY[@]}"; do
    r="${RSIZE[$p]:-MISSING}"
    if [ "$r" = MISSING ]; then
        echo "  WARNING: $p is not on Lonestar6 and not on this laptop."
        echo "           e2e.slurm (item 4) needs it. Rebuild only the cache on Lonestar6"
        echo "           (NOT STAGE=eval: that also retrains and overwrites the rerankers):"
        echo "             cd $REMOTE/cushr_train && ls -la ../data/g95_lattice_attn_char_s0.npz"
        echo "             \$SCRATCH/attn_venv/bin/python prepare.py --npz ../data/g95_lattice_attn_char_s0.npz \\"
        echo "                 --cache ./cache95_lattice_attn_char_s0"
        echo "           (run it in an idev session or a short sbatch job, not on the login node)"
    else
        echo "  ok  $p ($(human "$r")) already on Lonestar6"
    fi
done

if [ "$CODE_ON" = 1 ]; then
    SEND+=("${CODE[@]}")
    echo "  + source files: ${CODE[*]}"
fi
echo "== to send: ${#SEND[@]} paths, ~$(human "$TOTAL") of data"

if [ "$DRY" = 1 ]; then echo "(dry run: nothing sent)"; exit 0; fi
if [ "${#SEND[@]}" = 0 ]; then echo "nothing to send"; exit 0; fi

# --- send (login 2) ---------------------------------------------------------
# On arrival: back up the source files about to be overwritten, untar, strip
# CRLF from scripts, then print sizes so we can verify.
STAMP="$(date +%Y%m%d_%H%M%S)"
RCMD="set -e; cd '$REMOTE'; mkdir -p .stage_backup"
if [ "$CODE_ON" = 1 ]; then
    RCMD+="; ex=(); for f in ${CODE[*]}; do [ -e \"\$f\" ] && ex+=(\"\$f\"); done"
    RCMD+="; [ \${#ex[@]} -gt 0 ] && tar cf .stage_backup/code_$STAMP.tar \"\${ex[@]}\" && echo \"  backed up \${#ex[@]} source paths to $REMOTE/.stage_backup/code_$STAMP.tar\" || true"
fi
RCMD+="; tar xf -"
if [ "$CODE_ON" = 1 ]; then
    RCMD+="; find ${CODE[*]} -type f \\( -name '*.slurm' -o -name '*.sh' -o -name Makefile \\) -exec sed -i 's/\\r\$//' {} +"
    RCMD+="; chmod +x cushr_gpu/paper/*.sh 2>/dev/null || true"
fi
RCMD+="; $(declare -f sizes); echo __SIZES__; sizes ${SEND[*]}"

echo "== sending  -- login 2 of 2  (one dot per ~100 MB)"
VERIFY="$(tar cf - --checkpoint=10000 --checkpoint-action=dot "${SEND[@]}" | ssh "$DEST" "bash -c $(printf '%q' "$RCMD")")"
echo
echo "$VERIFY" | sed -n '1,/__SIZES__/p' | grep -v __SIZES__ || true

# --- verify -----------------------------------------------------------------
echo "== verify"
BAD=0
while read -r p s; do
    [ -n "${LOCAL[$p]+x}" ] || continue          # code paths: not size-checked
    if [ "$s" = "${LOCAL[$p]}" ]; then
        echo "  ok   $p ($(human "$s"))"
    else
        echo "  BAD  $p local=${LOCAL[$p]} remote=$s"; BAD=1
    fi
done < <(echo "$VERIFY" | sed -n '/__SIZES__/,$p' | grep -v __SIZES__)

if [ "$BAD" = 1 ]; then echo "some files differ: re-run this script"; exit 1; fi
cat <<EOF
done. On Lonestar6:
  cd $REMOTE/cushr_gpu
  sbatch paper/learned.slurm        # priority order is in results/README.md
EOF
