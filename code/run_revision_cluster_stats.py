# -*- coding: utf-8 -*-
"""Post-hoc: standard-test means, cluster bootstrap, and duplicate structure."""
import os, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
d = json.load(open("revision_real_subset_results.json", encoding="utf-8"))
runs = d["runs"]
out = {"std": {}, "gap": {}}
for arm in ("D_new", "A_base"):
    v = np.array([r["std"]["acc"] for r in runs[arm]])
    out["std"][arm] = dict(mean=round(float(v.mean()), 2), sd=round(float(v.std(ddof=0)), 2),
                           per_seed=[round(float(x), 2) for x in v])

spc = pd.read_csv("my_dataset/test_special.csv")
y = spc.label.values
sub = spc.subtype.values
W = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony",
                      "netslang", "netslang_pos"]).values
R = W & (sub != "synthetic_irony")
S = (sub == "synthetic_irony")
npz = np.load("revision_real_subset_preds.npz")

# duplicate/cluster structure
txt = spc.text.astype(str).values
for name, m in (("real", R), ("all", W)):
    _, inv = np.unique(txt[m], return_inverse=True)
    sizes = np.bincount(inv)
    out.setdefault("clusters", {})[name] = dict(
        n_items=int(m.sum()), n_clusters=int(len(sizes)),
        n_singletons=int((sizes == 1).sum()), max_cluster=int(sizes.max()),
        n_in_multi=int(sizes[sizes > 1].sum()))

rng = np.random.RandomState(42)


def cluster_boot(mask, n=5000):
    t = txt[mask]
    yy = y[mask]
    p1 = npz["D_new_42"][mask]
    p2 = npz["A_base_42"][mask]
    _, inv = np.unique(t, return_inverse=True)
    k = inv.max() + 1
    idx_by = [np.where(inv == i)[0] for i in range(k)]
    vals = np.empty(n)
    for b in range(n):
        pick = rng.randint(0, k, k)
        sel = np.concatenate([idx_by[i] for i in pick])
        vals[b] = ((p1[sel] == yy[sel]).mean() - (p2[sel] == yy[sel]).mean()) * 100
    return [round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)]


out["gap"]["real_cluster_ci"] = cluster_boot(R)
out["gap"]["all_cluster_ci"] = cluster_boot(W)
json.dump(out, open("revision_cluster_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
