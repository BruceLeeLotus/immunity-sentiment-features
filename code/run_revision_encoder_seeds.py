# -*- coding: utf-8 -*-
"""Revision A (encoder rows): five-seed 64-token fine-tuning, same recipe as
run_strong_baselines.py, seed as the only changed knob.

Usage: python run_revision_encoder_seeds.py MacBERT,ERNIE-3.0
Writes revision_enc_<model>_s<seed>_pred_spc.npy / _results.json.
Resume-safe: existing result files are skipped.
"""
import os
import sys
import json
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from run_strong_baselines import (BASE, DEVICE, MODELS, BS, LR, EPOCHS, WD,
                                  WEIBO_SUB, EXT_SUB, TD, load, metrics, boot_ci)

MAXL = 64
SEEDS = [42, 7, 2024, 1, 13]


def tag_of(key, seed):
    return f"revision_enc_{key.replace('-', '').replace('.', '')}_s{seed}"


def run(key, seed):
    tag = tag_of(key, seed)
    rp = os.path.join(BASE, f"{tag}_results.json")
    if os.path.exists(rp):
        print(f"[skip] {tag}", flush=True)
        return

    torch.manual_seed(seed)
    np.random.seed(seed)
    repo = MODELS[key]
    print(f"=== {key} seed={seed} max_len={MAXL} device={DEVICE} ===", flush=True)
    train, std, spc = load()
    tk = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForSequenceClassification.from_pretrained(repo, num_labels=2).to(DEVICE)

    g = torch.Generator()
    g.manual_seed(seed)
    dl_tr = DataLoader(TD(train.text.tolist(), train.label.values.tolist(), tk, MAXL),
                       batch_size=BS, shuffle=True, drop_last=True, generator=g)
    dl_sd = DataLoader(TD(std.text.tolist(), std.label.values.tolist(), tk, MAXL), batch_size=128)
    dl_sp = DataLoader(TD(spc.text.tolist(), spc.label.values.tolist(), tk, MAXL), batch_size=128)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    wu = max(1, len(dl_tr) // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / wu, 1.0))

    model.train()
    T0 = time.time()
    for ep in range(EPOCHS):
        tot, nb = 0.0, 0
        for e, y in dl_tr:
            e = {k: v.to(DEVICE) for k, v in e.items()}
            y = y.to(DEVICE)
            out = model(**e, labels=y)
            opt.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += out.loss.item()
            nb += 1
        print(f"  [{tag}] ep{ep} loss={tot/nb:.4f} {time.time()-T0:.0f}s", flush=True)

    model.eval()

    def infer(dl):
        ps, prs = [], []
        with torch.no_grad():
            for e, _ in dl:
                e = {k: v.to(DEVICE) for k, v in e.items()}
                lg = model(**e).logits
                prs.extend(torch.softmax(lg, -1)[:, 1].cpu().tolist())
                ps.extend(lg.argmax(-1).cpu().tolist())
        return np.array(ps), np.array(prs)

    p_sd, _ = infer(dl_sd)
    p_sp, r_sp = infer(dl_sp)
    y_sd, y_sp = std.label.values, spc.label.values
    m_w = spc.subtype.isin(WEIBO_SUB).values
    m_e = spc.subtype.isin(EXT_SUB).values

    res = {"model": key, "repo": repo,
           "config": {"max_length": MAXL, "epochs": EPOCHS, "lr": LR, "batch": BS,
                      "device": DEVICE, "seed": seed},
           "std": metrics(y_sd, p_sd),
           "spc": metrics(y_sp, p_sp, r_sp),
           "weibo": metrics(y_sp[m_w], p_sp[m_w], r_sp[m_w]),
           "ext": metrics(y_sp[m_e], p_sp[m_e], r_sp[m_e]),
           "runtime_s": round(time.time() - T0, 1)}

    np.save(os.path.join(BASE, f"{tag}_pred_spc.npy"), p_sp)
    np.save(os.path.join(BASE, f"{tag}_pred_std.npy"), p_sd)
    np.save(os.path.join(BASE, f"{tag}_prob_spc.npy"), r_sp)
    json.dump(res, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[done] {tag} weibo={res['weibo']['acc']} std={res['std']['acc']} "
          f"ext={res['ext']['acc']} {res['runtime_s']}s", flush=True)


if __name__ == "__main__":
    keys = sys.argv[1].split(",")
    for k in keys:
        for s in SEEDS:
            run(k, s)
