# -*- coding: utf-8 -*-
"""
128-token BERT 表征探针（Neurocomputing 修改稿新增，2026-12-11）

训练配置与 major7_20261126/train_token_limit.py 的 bert128 完全一致
（bert-base-chinese，1 epoch，batch 32，lr 2e-5，max_len 128，seed 42）。
训练后取 [CLS]（pooler_output），做两个线性探针：
  (a) 预测“是否含九种负极括号表情之一”（训练集 2,000 条标准测试上拟合，
      在 4,003 条去模板微博块上评估，另报 5 折交叉验证）；
  (b) 预测“是否含任意括号标记”（在 4,453 条微博块内做 5 折交叉验证）。
输出 neuro_cls_probe.json。
"""
import json, os, random, sys, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "my_dataset")
MODEL = "bert-base-chinese"
MAXLEN = 128
SEED = 42

NEG9 = ["[衰]", "[抓狂]", "[泪]", "[怒骂]", "[失望]", "[怒]", "[悲伤]", "[伤心]", "[晕]"]


class DS(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.texts, self.labels, self.tok, self.max_len = texts, labels, tok, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len)
        enc["labels"] = int(self.labels[i])
        return enc


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def cls_and_logits(model, texts, tok, dev, bs=64):
    model.eval()
    feats, logits = [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        base = model.bert(**enc)
        pooled = base.pooler_output
        logits.append(model.classifier(model.dropout(pooled)).float().cpu().numpy())
        feats.append(pooled.float().cpu().numpy())
    return np.concatenate(feats, 0), np.concatenate(logits, 0)


def met(y, p, s=None):
    r = dict(n=int(len(y)), acc=round(accuracy_score(y, p) * 100, 2),
             bacc=round(balanced_accuracy_score(y, p) * 100, 2))
    if s is not None and len(set(y)) > 1:
        r["auc"] = round(float(roc_auc_score(y, s)), 4)
    return r


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.__version__, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    set_seed(SEED)
    tr = pd.read_csv(os.path.join(DATA, "train_standard.csv"))
    te = pd.read_csv(os.path.join(DATA, "test_standard.csv"))
    sp = pd.read_csv(os.path.join(DATA, "test_special.csv"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(dev)
    coll = DataCollatorWithPadding(tok, padding="longest")

    dl = DataLoader(DS(tr.text.astype(str).tolist(), tr.label.tolist(), tok, MAXLEN),
                    batch_size=32, shuffle=True, collate_fn=coll, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total = len(dl); warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    t0 = time.time(); step = 0
    model.train()
    for batch in dl:
        batch = {k: v.to(dev) for k, v in batch.items()}
        out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(); step += 1
        if step % 200 == 0:
            print(f"step {step}/{total} loss {out.loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    train_seconds = time.time() - t0
    print("trained", round(train_seconds, 1), "s", flush=True)

    H_tr, L_tr = cls_and_logits(model, tr.text.astype(str).tolist(), tok, dev)
    H_std, L_std = cls_and_logits(model, te.text.astype(str).tolist(), tok, dev)
    H_spc, L_spc = cls_and_logits(model, sp.text.astype(str).tolist(), tok, dev)

    y_sp = sp.label.values
    st = sp.subtype.fillna("").tolist()
    m_w = np.array([s in {"irony", "pos_surface", "netslang", "irony_pos", "netslang_pos", "synthetic_irony"} for s in st])
    m_tpl = np.array([s == "synthetic_irony" for s in st])
    m_np = m_w & ~m_tpl
    p_sp = L_spc.argmax(1); p_std = L_std.argmax(1)

    # 探针目标
    neg9 = lambda s: np.array([int(any(k in t for k in NEG9)) for t in s])
    t_tr = neg9(tr.text.astype(str)); t_std = neg9(te.text.astype(str)); t_sp = neg9(sp.text.astype(str))
    anybr = lambda s: np.array([int("[" in t) for t in s])
    b_sp = anybr(sp.text.astype(str))

    # (a) 九表情线索：标准测试拟合 → 微博块评估
    lr = LogisticRegression(max_iter=5000, C=1.0)
    lr.fit(H_std, t_std)
    pr_sp = lr.predict(H_spc); sc_sp = lr.predict_proba(H_spc)[:, 1]
    pr_tr = lr.predict(H_tr)
    probe_a = dict(fit="2,000 standard-test records", eval_weibo_notpl=met(t_sp[m_np], pr_sp[m_np], sc_sp[m_np]),
                   eval_weibo_all=met(t_sp[m_w], pr_sp[m_w], sc_sp[m_w]),
                   eval_template=met(t_sp[m_tpl], pr_sp[m_tpl], sc_sp[m_tpl]),
                   train_self=met(t_tr, pr_tr), base_rate_weibo_notpl=round(float(t_sp[m_np].mean()) * 100, 2))

    # (a') 九表情线索：训练集 5 折交叉验证 + 交叉拟合到标准测试
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_pred = cross_val_predict(LogisticRegression(max_iter=5000), H_tr, t_tr, cv=cv, method="predict")
    lr2 = LogisticRegression(max_iter=5000).fit(H_tr, t_tr)
    probe_a_cv = dict(cv_train=met(t_tr, cv_pred),
                      std=met(t_std, lr2.predict(H_std), lr2.predict_proba(H_std)[:, 1]))

    # (b) 任意括号标记：微博块内 5 折交叉验证
    cv_pred_b = cross_val_predict(LogisticRegression(max_iter=5000), H_spc[m_w], b_sp[m_w], cv=cv, method="predict")
    probe_b = dict(target="任何括号标记", cv_weibo=met(b_sp[m_w], cv_pred_b),
                   positive_share=round(float(b_sp[m_w].mean()) * 100, 2))

    out = dict(model=MODEL, max_len=MAXLEN, epochs=1, seed=SEED, train_seconds=round(train_seconds, 1),
               device=dev, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None,
               sanity=dict(standard=met(te.label.values, p_std), weibo_notpl=met(y_sp[m_np], p_sp[m_np]),
                           template=met(y_sp[m_tpl], p_sp[m_tpl])),
               probe_a_neg9=probe_a, probe_a_neg9_cv=probe_a_cv, probe_b_anybracket=probe_b,
               note="[CLS]=pooler_output；探针为 L2 逻辑回归（C=1）；目标为括号线索而非语义")
    json.dump(out, open(os.path.join(HERE, "neuro_cls_probe.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
