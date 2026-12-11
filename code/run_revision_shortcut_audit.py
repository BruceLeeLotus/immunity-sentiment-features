# -*- coding: utf-8 -*-
"""Revision B1: bracketed-token / emoticon shortcut audit.

Recomputed on this paper's own split (train_standard / test_standard /
test_special) with the definitions used in the earlier revision
(EMO = \[[^\[\]]{1,12}\], NEG9, emoticon-only LR).  Nothing is copied from the
other paper's report; only the token patterns are shared, and every number
below comes from a fit/evaluation on these files.

Writes revision_shortcut_audit.json.
"""
import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "my_dataset")
train = pd.read_csv(os.path.join(D, "train_standard.csv"))
std = pd.read_csv(os.path.join(D, "test_standard.csv"))
spc = pd.read_csv(os.path.join(D, "test_special.csv"))
for d in (train, std, spc):
    d["text"] = d["text"].astype(str)

EMO = re.compile(r"\[[^\[\]]{1,12}\]")
NEG9 = ["[衰]", "[抓狂]", "[泪]", "[怒骂]", "[失望]", "[怒]", "[悲伤]", "[伤心]", "[晕]"]
POSM = ["[哈哈]", "[嘻嘻]", "[偷笑]", "[鼓掌]", "[good]", "[赞]", "[爱你]",
        "[太开心]", "[笑眼]", "[可爱]"]
NEGM = ["[泪]", "[抓狂]", "[怒]", "[衰]", "[悲伤]", "[汗]", "[晕]", "[白眼]", "[吐]", "[伤心]"]

m_weibo = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony",
                            "netslang", "netslang_pos"]).values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
m_syn = (spc.subtype == "synthetic_irony").values
m_real = m_weibo & ~m_syn


def met(y, p):
    return dict(n=int(len(y)),
                acc=round(float(accuracy_score(y, p)) * 100, 2),
                bacc=round(float(balanced_accuracy_score(y, p)) * 100, 2),
                mf1=round(float(f1_score(y, p, average="macro")) * 100, 2))


out = {"definitions": {"bracket_pattern": r"\[[^\[\]]{1,12}\]", "neg9": NEG9,
                       "pos10": POSM, "neg10": NEGM}}

# --- prevalence -----------------------------------------------------------
prev = {}
for name, df in (("train", train), ("std", std)):
    has = df.text.map(lambda t: bool(EMO.search(t)))
    prev[name] = dict(n=int(len(df)), with_token=int(has.sum()),
                      share=round(float(has.mean()) * 100, 2),
                      label_rate_with=round(float(df.label[has].mean()) * 100, 2) if has.any() else None,
                      label_rate_without=round(float(df.label[~has].mean()) * 100, 2))
for name, mask in (("weibo", m_weibo), ("real", m_real), ("synthetic", m_syn), ("external", m_ext)):
    df = spc[mask]
    has = df.text.map(lambda t: bool(EMO.search(t)))
    prev[name] = dict(n=int(len(df)), with_token=int(has.sum()),
                      share=round(float(has.mean()) * 100, 2),
                      label_rate_with=round(float(df.label[has].mean()) * 100, 2) if has.any() else None,
                      label_rate_without=round(float(df.label[~has].mean()) * 100, 2))
out["prevalence"] = prev

cnt = {}
for t in pd.concat([train.text, std.text, spc.text]):
    for tok in EMO.findall(t):
        cnt[tok] = cnt.get(tok, 0) + 1
out["vocabulary"] = dict(n_types=len(cnt), n_tokens=int(sum(cnt.values())),
                         top10=sorted(cnt.items(), key=lambda kv: -kv[1])[:10])

# --- emoticon-only classifier --------------------------------------------
vec = CountVectorizer(token_pattern=r"\[[^\[\]]{1,12}\]", lowercase=False, binary=True)
Xtr = vec.fit_transform(train.text)
Xst = vec.transform(std.text)
Xsp = vec.transform(spc.text)
clf = LogisticRegression(max_iter=2000).fit(Xtr, train.label.values)
ps, pp = clf.predict(Xst), clf.predict(Xsp)
out["emoticon_only_lr"] = dict(
    vocab_size=int(len(vec.vocabulary_)),
    std=met(std.label.values, ps),
    weibo=met(spc.label.values[m_weibo], pp[m_weibo]),
    real=met(spc.label.values[m_real], pp[m_real]),
    synthetic=met(spc.label.values[m_syn], pp[m_syn]),
    external=met(spc.label.values[m_ext], pp[m_ext]),
)

# --- NEG9 rule ------------------------------------------------------------
def rule_neg9(t):
    return 0 if any(m in t for m in NEG9) else 1


def rule_pol(t):
    p = sum(t.count(x) for x in POSM)
    n = sum(t.count(x) for x in NEGM)
    return 1 if p > n else 0


for name, fn in (("neg9_rule", rule_neg9), ("posneg_emoticon_rule", rule_pol)):
    pr = spc.text.map(fn).values
    out[name] = dict(
        std=met(std.label.values, std.text.map(fn).values),
        weibo=met(spc.label.values[m_weibo], pr[m_weibo]),
        real=met(spc.label.values[m_real], pr[m_real]),
        synthetic=met(spc.label.values[m_syn], pr[m_syn]),
        external=met(spc.label.values[m_ext], pr[m_ext]),
    )

# --- token availability as a function of length --------------------------
first_pos = spc.text.map(lambda t: (EMO.search(t).start() if EMO.search(t) else -1)).values
out["position_in_special"] = dict(
    share_none=round(float((first_pos < 0).mean()) * 100, 2),
    share_first_ge60=round(float((first_pos >= 60).mean()) * 100, 2),
    share_first_ge64=round(float((first_pos >= 64).mean()) * 100, 2),
)

path = os.path.join(BASE, "revision_shortcut_audit.json")
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
print("written", path)
