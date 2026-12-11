"""Inter-annotator agreement for the Major 2 annotation sample.

Handles one, two or more annotators honestly:
  - one file  -> descriptive counts only; iaa = null; reason = "single annotation"
  - two files -> Cohen's kappa (3-class and binary excluding 'cannot tell')
  - 3+ files  -> Fleiss' kappa, plus mean pairwise Cohen's kappa

Usage:
  python kappa.py --key sample_key.csv --annotations a.csv b.csv --out iaa_results.json
"""
import argparse, itertools, json, os
import numpy as np
import pandas as pd

LABELS = [0, 1, 2]


def read_ann(path):
    d = pd.read_csv(path)
    for c in ("row_id", "irony_label", "sentiment_label"):
        if c not in d.columns:
            raise ValueError(f"{path}: missing column {c}")
    d = d[["row_id", "irony_label", "sentiment_label"]].copy()
    for c in ("irony_label", "sentiment_label"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["row_id"]).astype({"row_id": int})


def cohen_kappa(a, b):
    a = np.asarray(a); b = np.asarray(b)
    ok = ~(pd.isna(a) | pd.isna(b))
    a, b = a[ok].astype(int), b[ok].astype(int)
    n = len(a)
    if n == 0:
        return None, 0
    po = float((a == b).mean())
    pe = 0.0
    for c in LABELS:
        pe += float((a == c).mean()) * float((b == c).mean())
    if pe >= 1.0:
        return None, n
    return (po - pe) / (1 - pe), n


def fleiss_kappa(mat):
    # mat: rows = items, cols = categories, counts of raters
    mat = np.asarray(mat, dtype=float)
    n_items, n_cat = mat.shape
    n_rat = mat.sum(1)
    if np.any(n_rat < 2) or np.all(mat.sum(0) == 0):
        return None
    P = ((mat ** 2).sum(1) - n_rat) / (n_rat * (n_rat - 1))
    Pbar = P.mean()
    pj = mat.sum(0) / mat.sum()
    Pe = (pj ** 2).sum()
    return None if Pe >= 1 else (Pbar - Pe) / (1 - Pe)


def boot_ci(a, b, n_boot=1000, seed=20261126):
    rng = np.random.default_rng(seed)
    a = np.asarray(a); b = np.asarray(b)
    ok = ~(pd.isna(a) | pd.isna(b))
    a, b = a[ok], b[ok]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        k, _ = cohen_kappa(a[idx], b[idx])
        if k is not None:
            vals.append(k)
    if not vals:
        return [None, None]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def binary(d, col):
    x = d[col].copy()
    x = x.where(x.isin([0, 1]))
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--annotations", nargs="+", required=True)
    ap.add_argument("--out", default="iaa_results.json")
    args = ap.parse_args()

    key = pd.read_csv(args.key)
    anns = [read_ann(p) for p in args.annotations]
    names = [os.path.basename(p) for p in args.annotations]
    merged = key[["row_id", "subtype", "stratum"]].copy()
    for i, d in enumerate(anns):
        d = d.rename(columns={"irony_label": f"i{i}", "sentiment_label": f"s{i}"})
        merged = merged.merge(d, on="row_id", how="left")

    out = {"n_sample": int(len(key)), "annotators": names, "n_annotators": len(anns),
           "iaa": None, "reason": None, "per_subtype": {}, "descriptives": {}}

    if len(anns) == 1:
        out["reason"] = "single annotation; IAA is not computable and no second annotator is reported"
        for col, name in (("i0", "irony"), ("s0", "sentiment")):
            out["descriptives"][name] = {str(k): int(v) for k, v in merged[col].value_counts(dropna=True).sort_index().items()}
        for st, g in merged.groupby("subtype"):
            out["per_subtype"][st] = {"n": int(len(g)),
                                      "irony_counts": {str(k): int(v) for k, v in g.i0.value_counts(dropna=True).sort_index().items()},
                                      "sentiment_counts": {str(k): int(v) for k, v in g.s0.value_counts(dropna=True).sort_index().items()}}
    else:
        cols_i = [f"i{i}" for i in range(len(anns))]
        cols_s = [f"s{i}" for i in range(len(anns))]
        pairs = list(itertools.combinations(range(len(anns)), 2))
        out["pairwise"] = {}
        for x, y in pairs:
            ki, ni = cohen_kappa(merged[cols_i[x]], merged[cols_i[y]])
            ks, _ = cohen_kappa(merged[cols_s[x]], merged[cols_s[y]])
            out["pairwise"][f"{names[x]}__{names[y]}"] = {"irony_kappa": None if ki is None else round(float(ki), 3),
                                                          "irony_n": int(ni), "sentiment_kappa": None if ks is None else round(float(ks), 3)}
        if len(anns) == 2:
            ki, ni = cohen_kappa(merged[cols_i[0]], merged[cols_i[1]])
            ks, ns = cohen_kappa(merged[cols_s[0]], merged[cols_s[1]])
            kbi, nbi = cohen_kappa(binary(merged, cols_i[0]), binary(merged, cols_i[1]))
            kbs, nbs = cohen_kappa(binary(merged, cols_s[0]), binary(merged, cols_s[1]))
            out["iaa"] = {"method": "Cohen", "irony_kappa": None if ki is None else round(float(ki), 3),
                          "irony_kappa_ci95": boot_ci(merged[cols_i[0]], merged[cols_i[1]]), "irony_n": int(ni),
                          "irony_binary_kappa": None if kbi is None else round(float(kbi), 3), "irony_binary_n": int(nbi),
                          "sentiment_kappa": None if ks is None else round(float(ks), 3),
                          "sentiment_kappa_ci95": boot_ci(merged[cols_s[0]], merged[cols_s[1]]), "sentiment_n": int(ns),
                          "sentiment_binary_kappa": None if kbs is None else round(float(kbs), 3), "sentiment_binary_n": int(nbs)}
        else:
            mat_i = np.zeros((len(merged), len(LABELS)))
            mat_s = np.zeros((len(merged), len(LABELS)))
            for r in range(len(merged)):
                for c in cols_i:
                    v = merged.at[r, c]
                    if v in LABELS:
                        mat_i[r, int(v)] += 1
                for c in cols_s:
                    v = merged.at[r, c]
                    if v in LABELS:
                        mat_s[r, int(v)] += 1
            out["iaa"] = {"method": "Fleiss", "irony_kappa": None if fleiss_kappa(mat_i) is None else round(float(fleiss_kappa(mat_i)), 3),
                          "sentiment_kappa": None if fleiss_kappa(mat_s) is None else round(float(fleiss_kappa(mat_s)), 3)}

        # per-subtype, pairwise Cohen for 2 annotators; otherwise agreement rate only
        for st, g in merged.groupby("subtype"):
            rec = {"n": int(len(g))}
            if len(anns) == 2:
                ki, ni = cohen_kappa(g[cols_i[0]], g[cols_i[1]])
                ks, _ = cohen_kappa(g[cols_s[0]], g[cols_s[1]])
                rec["irony_kappa"] = None if ki is None else round(float(ki), 3)
                rec["irony_n"] = int(ni)
                rec["sentiment_kappa"] = None if ks is None else round(float(ks), 3)
            else:
                for c in cols_i:
                    rec[f"irony_counts_{c}"] = {str(k): int(v) for k, v in g[c].value_counts(dropna=True).sort_index().items()}
            out["per_subtype"][st] = rec

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
