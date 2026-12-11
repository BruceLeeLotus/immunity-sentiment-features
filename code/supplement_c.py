# -*- coding: utf-8 -*-
"""补充证据 C：表情符可分类性、截断位置、编码器模板句去除后的近似准确率、外域预测分布"""
import os, re, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
OUT = HERE
train = pd.read_csv(os.path.join(BASE, "my_dataset", "train_standard.csv"))
std = pd.read_csv(os.path.join(BASE, "my_dataset", "test_standard.csv"))
spc = pd.read_csv(os.path.join(BASE, "my_dataset", "test_special.csv"))
EMO = re.compile(r"\[[^\[\]]{1,12}\]")
rep = {}

def first_emo_pos(s):
    m = EMO.search(str(s))
    return m.start() if m else -1

for nm, df in [("train", train), ("std", std), ("special", spc)]:
    pos = df.text.map(first_emo_pos).values
    rep.setdefault("first_emoticon_char", {})[nm] = dict(
        share_no_emoticon=round(float((pos < 0).mean()) * 100, 2),
        share_first_ge60=round(float(((pos >= 60)).mean()) * 100, 2),
        share_first_ge64=round(float(((pos >= 64)).mean()) * 100, 2),
        median_pos=int(np.median(pos[pos >= 0])) if (pos >= 0).any() else None)

# 纯表情符指示变量分类器
vec = CountVectorizer(token_pattern=r"\[[^\[\]]{1,12}\]", lowercase=False, binary=True)
Xtr = vec.fit_transform(train.text.astype(str))
Xst = vec.transform(std.text.astype(str)); Xsp = vec.transform(spc.text.astype(str))
rep["emoticon_vocab_size"] = int(len(vec.vocabulary_))
clf = LogisticRegression(max_iter=2000).fit(Xtr, train.label.values)
def met(y, p): return dict(acc=round(accuracy_score(y, p) * 100, 2), bacc=round(balanced_accuracy_score(y, p) * 100, 2),
                           mf1=round(f1_score(y, p, average="macro") * 100, 2))
m_w = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]).values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
m_np = m_w & (spc.subtype != "synthetic_irony").values
ps = clf.predict(Xst); pp = clf.predict(Xsp)
rep["emoticon_only_classifier"] = dict(std=met(std.label.values, ps), weibo=met(spc.label.values[m_w], pp[m_w]),
                                        weibo_notpl=met(spc.label.values[m_np], pp[m_np]),
                                        ext=met(spc.label.values[m_ext], pp[m_ext]))
# 最简规则：正向表情符集合 vs 负向表情符集合
POSM = {"[哈哈]", "[嘻嘻]", "[偷笑]", "[鼓掌]", "[good]", "[赞]", "[爱你]", "[太开心]", "[笑眼]", "[可爱]"}
NEGM = {"[泪]", "[抓狂]", "[怒]", "[衰]", "[悲伤]", "[汗]", "[晕]", "[白眼]", "[吐]", "[伤心]"}
def rule(t):
    s = str(t); p = sum(s.count(x) for x in POSM); n = sum(s.count(x) for x in NEGM)
    return 1 if p > n else 0
rep["emoticon_rule"] = dict(std=met(std.label.values, std.text.map(rule).values),
                            weibo=met(spc.label.values[m_w], spc.text.map(rule).values[m_w]),
                            weibo_notpl=met(spc.label.values[m_np], spc.text.map(rule).values[m_np]))

# 编码器去掉模板句后的近似准确率（由论文报告的逐子类准确率按样本数加权）
counts = {"irony": 1868, "pos_surface": 1200, "netslang": 271, "irony_pos": 500, "netslang_pos": 164}
base_sub = {"base": {"irony": 93.47, "pos_surface": 63.42, "netslang": 95.57, "irony_pos": 97.00, "netslang_pos": 96.95}}
enc = {
 "BERT": {"irony": 84.64, "pos_surface": 71.50, "netslang": 91.88, "irony_pos": 91.00, "netslang_pos": 87.20},
}
rep["encoder_weibo_notpl_approx"] = {k: round(sum(v[s] * counts[s] for s in counts) / sum(counts.values()), 2)
                                     for k, v in enc.items()}

# 外域预测分布：免疫模型对 1321 条的预测
p_ext_load = np.load(os.path.join(BASE, "immune_v3_pred_spc.npy"))[m_ext]
rep["ext_predicted_positive_count"] = int(p_ext_load.sum())
rep["ext_n"] = int(len(p_ext_load))

with open(os.path.join(OUT, "supplement_c.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
print(json.dumps(rep, ensure_ascii=False, indent=1))
