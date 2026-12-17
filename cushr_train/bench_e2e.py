#!/usr/bin/env python3
"""End-to-end wall-clock of the SIGHUM-4,200 pipeline, per stage (results/ item 4).

Times the SAME code path that produced the published accuracy numbers
(eval_union.model_probs, eval_surface's scoring) with a timer around every
stage, and re-scores the output so the timing run is also an accuracy check:
a mode whose PM does not reproduce its published value is timing the wrong
thing, and the script says so.

Modes
  base      cuSHR-seg alone, top-1 (K=1)                 -> PM 92.76
  rerank    cuSHR-seg, K=16 beam + its 3 rerankers       -> PM 93.43
  ensemble  cuSHR-seg + cuSHR-attn, 3 rerankers each     -> PM 94.43

Stages (seconds, summed over all sentences)
  load      open the cache(s), read the base model and rerankers, the raw npz,
            index and vocabulary
  encode    char-BiLSTM / lattice-attention encoder -> node vectors. Measured by
            train.py --bench-encode (it needs the training-time model
            construction) and folded in with --encode-json; reported as NA
            without it
  upload    collate a batch and move it to the device
  score     biaffine edge scoring
  merge     k-best (or Viterbi, K=1) over the lattice
  rebuild   walk the back-pointers to word sequences, dedup segmentations
  rerank    reranker forward passes + per-beam softmax
  combine   the sum-rule pick (ensemble only)

Repeats: run the script N times as separate processes (cold load each time) and
take the median; results/collect.py does that from the JSON files.

  python bench_e2e.py --mode ensemble --device cuda \
      --encode-json bench_encode_seg.json bench_encode_attn.json \
      --json-out ../results/new/e2e_ensemble_r0.json
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from dataset import LatticeStore, collate
from model import BiaffineEdgeScorer
from train import batches, to_torch
from kbest import kbest, predicted_nodes_k
import surface_cands as SC
from eval_union import load_forms, load_ranker, score

SEG = dict(cache="./cache95_seg_ex4200", model="model95_seg_ex4200.npz",
           rerank=["segrr_k16_featseq_loss_s0.pt", "segrr_k16_featseq_loss_s1.pt",
                   "segrr_k16_featseq_loss_s2.pt"])
ATT = dict(cache="./cache95_lattice_attn_char_s0", model="model95_lattice_attn_char_s0.npz",
           rerank=["segrr_lattice_attn_char_s0_s0.pt", "segrr_lattice_attn_char_s0_s1.pt",
                   "segrr_lattice_attn_char_s0_s2.pt"])
EXPECTED_PM = {"base": 92.76, "rerank": 93.43, "ensemble": 94.43}


class Clock:
    """Accumulates wall time per stage; syncs the GPU so device work is not
    billed to whichever stage happens to block next."""

    def __init__(self, dev):
        self.t = {}
        self.cuda = dev.type == "cuda"

    def __call__(self, stage):
        clock = self

        class _S:
            def __enter__(self):
                if clock.cuda:
                    torch.cuda.synchronize()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                if clock.cuda:
                    torch.cuda.synchronize()
                clock.t[stage] = clock.t.get(stage, 0.0) + time.perf_counter() - self.t0
        return _S()


@torch.no_grad()
def run_model(spec, sids, k, raw, forms, dev, clk, use_rerank, batch_size):
    """eval_union.model_probs with a timer around each stage.
    -> {sid: {word tuple: prob}} (or {sid: {top1 tuple: 1.0}} without rerank)."""
    with clk("load"):
        raw_fid = raw["node_form_id"]
        char_start = raw["node_char_start"]
        r_morph = np.asarray(raw["node_features"]).ravel().astype(np.int64)
        r_lemma = np.asarray(raw["node_lemma_id"]).ravel().astype(np.int64)
        rankers = ([load_ranker(p, forms, raw_fid) for p in spec["rerank"]]
                   if use_rerank else [])
        m = np.load(spec["model"])
        net = BiaffineEdgeScorer(int(m["feat_dim"]), int(m["hidden"])).to(dev)
        net.src_proj.weight.data = torch.as_tensor(m["src_proj"], device=dev)
        net.dst_proj.weight.data = torch.as_tensor(m["dst_proj"], device=dev)
        net.bias.data = torch.as_tensor(np.asarray(m["bias"]).reshape(1), device=dev)
        net.eval()
        store = LatticeStore(spec["cache"])

    out = {}
    for chunk in batches(sids, batch_size, shuffle=False):
        with clk("upload"):
            b = collate(store, chunk)
            t = to_torch(b, dev)
        with clk("score"):
            w_edge = net(t["feats"], t["src"], t["dst"], t.get("ids"), t)
        with clk("merge"):
            ke, km, ksc, kv = kbest(t, w_edge, k)
        with clk("rebuild"):
            kb = predicted_nodes_k(t, ke, km, kv)
            ksc = ksc.cpu()
            gn = np.asarray(b["global_node"])
            cand = []
            for i, s in enumerate(chunk):
                seqs, scs = SC.sentence_candidates(
                    kb[i], ksc[i], gn, char_start, raw_fid, forms, k, True)
                cand.append((int(s), seqs, scs))
        for s, seqs, scs in cand:
            if not seqs:
                out[s] = {}
                continue
            if not rankers:
                key = tuple(w for w in (forms[raw_fid[x]] for x in seqs[0]) if w)
                out[s] = {key: 1.0}
                continue
            with clk("rerank"):
                T = max(1, max(len(q) for q in seqs))
                mo = np.zeros((len(seqs), T), dtype=np.int64)
                le = np.zeros_like(mo)
                ln = np.ones(len(seqs), dtype=np.int64)
                for j, q in enumerate(seqs):
                    if q:
                        mo[j, :len(q)] = r_morph[q]
                        le[j, :len(q)] = r_lemma[q]
                        ln[j] = len(q)
                base = torch.as_tensor(np.asarray(scs, np.float32))
                acc = None
                for r, form_ix, seg in rankers:
                    fo = None
                    if form_ix is not None:
                        fo = np.zeros_like(mo)
                        for j, q in enumerate(seqs):
                            if q:
                                fo[j, :len(q)] = form_ix[q]
                    sc = r(torch.as_tensor(mo), torch.as_tensor(le),
                           torch.as_tensor(ln), base,
                           form=torch.as_tensor(fo) if fo is not None else None,
                           feats=(torch.as_tensor(seg.feats(seqs, scs, raw_fid))
                                  if seg is not None else None))
                    p = torch.softmax(sc.reshape(-1), dim=0)
                    acc = p if acc is None else acc + p
                p = (acc / len(rankers)).numpy()
                d = {}
                for q, pp in zip(seqs, p):
                    key = tuple(w for w in (forms[raw_fid[x]] for x in q) if w)
                    d[key] = max(d.get(key, 0.0), float(pp))
                out[s] = d
    del store
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def peak_rss_MB():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024.0 if sys.platform != "darwin" else r / 2**20
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "rerank", "ensemble"], required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--k", type=int, default=16, help="beam for rerank/ensemble (base: 1)")
    ap.add_argument("--batch-size", type=int, default=128,
                    help="sentences per decode batch (eval_union uses 128)")
    ap.add_argument("--tsv", default="sighum_test_4200.tsv")
    ap.add_argument("--index", default="../data/sentence_index_g95.json")
    ap.add_argument("--raw", default="../data/cushr_data_g95.npz")
    ap.add_argument("--vocab", default="../data/form_vocabulary.txt")
    ap.add_argument("--encode-json", nargs="*", default=[],
                    help="train.py --bench-encode outputs to fold in (one per base model)")
    ap.add_argument("--write-ids", default="",
                    help="only write the SIGHUM sentence ids (train.py --bench-encode "
                         "input) to this file and exit")
    ap.add_argument("--json-out", required=False, default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    t_total0 = time.perf_counter()
    dev = torch.device(args.device)
    clk = Clock(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with clk("load"):
        rows = list(csv.DictReader(open(args.tsv, encoding="utf-8-sig"), delimiter="\t"))
        index = json.load(open(args.index))
        pos = {s: i for i, s in enumerate(index)}
        pairs = [(pos[r["DCS-ID"].strip()], r["output"].split())
                 for r in rows if r["DCS-ID"].strip() in pos]
        ref = dict(pairs)
        sids = np.asarray([s for s, _ in pairs], dtype=np.int64)
        if args.write_ids:
            json.dump([int(s) for s in sids], open(args.write_ids, "w"))
            print(f"wrote {len(sids):,} ids to {args.write_ids}")
            return
        forms = load_forms(args.vocab)
        raw = np.load(args.raw)
        st = LatticeStore(SEG["cache"])
        has_gold = (st.gold_off[1:] - st.gold_off[:-1]) > 0
        del st

    use_rr = args.mode != "base"
    k = 1 if args.mode == "base" else args.k
    A = run_model(SEG, sids, k, raw, forms, dev, clk, use_rr, args.batch_size)
    B = (run_model(ATT, sids, k, raw, forms, dev, clk, use_rr, args.batch_size)
         if args.mode == "ensemble" else None)

    with clk("combine"):
        pick = {}
        for s in sorted(ref):
            a = A.get(s, {})
            if B is None:
                pick[s] = list(max(a, key=a.get)) if a else []
                continue
            b = B.get(s, {})
            keys = list(dict.fromkeys(list(a) + list(b)))
            if not keys:
                pick[s] = []
                continue
            comb = {key: (a.get(key, 0.0) + b.get(key, 0.0)) / 2 for key in keys}
            pick[s] = list(max(comb, key=comb.get))
    t_total = time.perf_counter() - t_total0

    acc = score(f"bench_e2e {args.mode}", pick, ref, has_gold, index)
    exp = EXPECTED_PM[args.mode]
    ok = abs(acc["pm"] - exp) < 0.005
    print(f"\nPM {acc['pm']:.2f} vs published {exp:.2f}: "
          f"{'REPRODUCED' if ok else 'DOES NOT MATCH -- timing the wrong pipeline?'}")

    enc = [json.load(open(p)) for p in args.encode_json]
    encode_s = sum(e["encode_s"] for e in enc) if enc else None
    stages = {s: clk.t.get(s, 0.0) for s in
              ["load", "upload", "score", "merge", "rebuild", "rerank", "combine"]}
    stages["encode"] = encode_s
    stages["encode_load"] = sum(e["load_s"] for e in enc) if enc else None
    n = len(sids)
    total_with_enc = t_total + (encode_s or 0.0) + (stages["encode_load"] or 0.0)
    res = {
        "mode": args.mode, "k": k, "n_sentences": n, "device": str(dev),
        "batch_size": args.batch_size,
        "stages_s": stages,
        "total_s_decode_pipeline": t_total,
        "total_s_with_encode": total_with_enc if enc else None,
        "sent_per_s_decode_pipeline": n / t_total,
        "sent_per_s_with_encode": (n / total_with_enc) if enc else None,
        "peak_cuda_MB": (torch.cuda.max_memory_allocated() / 2**20
                         if dev.type == "cuda" else None),
        "peak_cuda_MB_encode": max((e.get("peak_cuda_MB") or 0) for e in enc) if enc else None,
        "peak_rss_MB": peak_rss_MB(),
        "pm": acc["pm"], "f1_macro": acc["f1_macro"], "pm_reproduced": ok,
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "git_commit": git_commit(), "host": platform.node(), "tag": args.tag,
    }
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "stages_s"}, indent=1))
    print("stages (s):", {s: (round(v, 3) if v is not None else None)
                          for s, v in stages.items()})
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        json.dump(res, open(args.json_out, "w"), indent=1)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
