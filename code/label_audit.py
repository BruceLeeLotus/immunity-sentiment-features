# -*- coding: utf-8 -*-
"""Astra 清单 04/05/08 的轻量核查：标签来源、括号词表、重复与重叠。"""
import os, re, json, collections
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
D = os.path.join(BASE, "my_dataset")
train = pd.read_csv(os.path.join(D, "train_standard.csv"))
std = pd.read_csv(os.path.join(D, "test_standard.csv"))
spc = pd.read_csv(os.path.join(D, "test_special.csv"))
for d in (train, std, spc):
    d["text"] = d["text"].astype(str)

NEG9 = ["[衰]", "[抓狂]", "[泪]", "[怒骂]", "[失望]", "[怒]", "[悲伤]", "[伤心]", "[晕]"]
IRONIC = ["[微笑]", "[呵呵]", "[doge]", "[哼]", "[白眼]", "[挖鼻]", "[允悲]"]
EMO = re.compile(r"\[[^\[\]]{1,12}\]")
def strip_emo(s):
    return re.sub(r"\s+", "", EMO.sub("", s))

out = {}
def rule_stats(df, name):
    h = df.text.apply(lambda t: any(m in t for m in NEG9))
    pred = (~h).astype(int)
    out[name] = dict(
        n=int(len(df)),
        rule_acc=round(float((pred == df.label).mean() * 100), 2),
        neg_recall=round(float(h[df.label == 0].mean() * 100), 2),
        pos_fp=round(float(h[df.label == 1].mean() * 100), 2),
        no_marker_n=int((~h).sum()),
        no_marker_pos_rate=round(float(df.label[~h].mean() * 100), 2),
        neg_n=int((df.label == 0).sum()),
        neg_with_marker=int((h & (df.label == 0)).sum()),
    )
rule_stats(train, "train")
rule_stats(std, "std")
m_w = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]).values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
rule_stats(spc[m_w], "weibo")
rule_stats(spc[m_ext], "ext")
out["marker_overlap_ironic_neg9"] = sorted(set(IRONIC) & set(NEG9))

# 括号词表构成
cnt = collections.Counter()
for t in pd.concat([train.text, std.text, spc.text]):
    cnt.update(EMO.findall(t))
types = list(cnt)
non_emo = {"[转发]", "[图片]", "[视频]", "[音乐]", "[电影]", "[电话]", "[汽车]", "[大巴]",
           "[电视机]", "[手机]", "[照相机]", "[音乐盒]", "[实习]", "[档案]", "[微博益起来]",
           "[扫描全能王]", "[进度播报2]", "[录制直播]", "[高速交通广播 节目预告]"}
out["bracket_tokens"] = dict(
    n_types=len(types),
    n_tokens=sum(cnt.values()),
    n_types_with_question_mark=sum("?" in t for t in types),
    n_non_emoticon_types=sum(t in non_emo for t in types),
    non_emoticon_examples=[t for t in types if t in non_emo][:12],
    top10=[t for t, _ in cnt.most_common(10)],
)

def dup_block(df, name):
    raw = df.text
    emo = df.text.map(strip_emo)
    o = {}
    for tag, s in [("raw", raw), ("emo", emo)]:
        vc = s.value_counts()
        dup_rows = int(vc[vc > 1].sum()) if len(vc) else 0
        conf = df.assign(k=s).groupby("k").label.nunique()
        o[tag] = dict(n=int(len(df)), unique=int(s.nunique()), dup_rows=dup_rows,
                      label_conflict_keys=int((conf > 1).sum()),
                      overlap_train=int(s.isin(set(train.text if tag == "raw" else train.text.map(strip_emo))).sum()),
                      overlap_std=int(s.isin(set(std.text if tag == "raw" else std.text.map(strip_emo))).sum()))
    out[name] = o

m_notpl = m_w & (spc.subtype != "synthetic_irony").values
dup_block(spc[m_notpl], "dup_notpl")
dup_block(spc[m_w], "dup_weibo")
dup_block(std, "dup_std")
dup_block(train, "dup_train")

out["external"] = dict(n=int(m_ext.sum()), neg=int((spc.label.values[m_ext] == 0).sum()),
                       pos=int((spc.label.values[m_ext] == 1).sum()),
                       const_acc=round(float((spc.label.values[m_ext] == 0).mean() * 100), 2))
out["note"] = "NEG9 为事后描述性集合，用于核查标签可分性，不代表原始标签文档"

with open(os.path.join(HERE, "label_audit.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
