# results/ item 7: two more training seeds for both base models

Every existing base model is seed 0. This produces seeds 1 and 2 for cuSHR-seg
(`char_bilstm`) and cuSHR-attn (`lattice_attn_char`). For each model it gives
PM and word F1 alone, with its rerankers, and as an ensemble, plus the mean
and standard deviation over seeds 0, 1 and 2.

**Caveat: seed 0 of cuSHR-seg was trained on CPU; these runs are on an A100.**
Seed variance and device variance are therefore mixed for seg. To remove that,
also retrain seed 0 on the GPU (`SEED=0`, which writes the new tag
`char_bilstm_s0`) and report all three GPU seeds.

All commands run from `cushr_train/`, in order. Each `train` run takes about
40–60 min on an A100. Each `eval` run is prepare + base eval + rerank data +
3 rerankers, about 1–2 h.

```bash
cd cushr_train
for ENC in char_bilstm lattice_attn_char; do
  for SEED in 1 2; do
    sbatch --export=ALL,STAGE=train,ENC=$ENC,SEED=$SEED train_attn.slurm
  done
done
# after each train job finishes (TAG = ${ENC}_s${SEED}):
sbatch --export=ALL,STAGE=eval,TAG=char_bilstm_s1 train_attn.slurm
sbatch --export=ALL,STAGE=eval,TAG=char_bilstm_s2 train_attn.slurm
sbatch --export=ALL,STAGE=eval,TAG=lattice_attn_char_s1 train_attn.slurm
sbatch --export=ALL,STAGE=eval,TAG=lattice_attn_char_s2 train_attn.slurm
```

The eval stage writes:
- `eval_<TAG>_base.json`: base PM and F1
- `eval_<TAG>_rerank_s{0,1,2}.json`: each reranker

Then run the ensemble for each seed pair. Set the variables in the shell, not
in `--export=`, because the reranker lists contain spaces:

```bash
for S in 1 2; do
  CACHE_SEG=./cache95_char_bilstm_s$S MODEL_SEG=model95_char_bilstm_s$S.npz \
  CACHE_ATT=./cache95_lattice_attn_char_s$S MODEL_ATT=model95_lattice_attn_char_s$S.npz \
  RR_SEG="segrr_char_bilstm_s${S}_s0.pt segrr_char_bilstm_s${S}_s1.pt segrr_char_bilstm_s${S}_s2.pt" \
  RR_ATT="segrr_lattice_attn_char_s${S}_s0.pt segrr_lattice_attn_char_s${S}_s1.pt segrr_lattice_attn_char_s${S}_s2.pt" \
  OUT_TAG=sighum_k16_seed$S \
  sbatch --export=ALL eval_union.slurm
done
```

Copy these outputs to `results/new/seeds/`; `collect.py` builds the mean ± std
table from them:
- `eval_char_bilstm_s{1,2}_*.json`
- `eval_lattice_attn_char_s{1,2}_*.json`
- `eval_union_sighum_k16_seed{1,2}.json`

Seed 0 comes from the existing files.

The ensemble recipe (K=16, 3 rerankers per model, equal weight) stays fixed.
Do not change it for seeds 1 and 2.
