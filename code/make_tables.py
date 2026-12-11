"""Aggregate Major 7 results and emit LaTeX rows (numbers are not typed by hand)."""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(BASE, "results")
MS = r"c:\Users\user\Desktop\免疫算法\论文1_老算法_IPM\02_返修_20261125"


def met(y, p):
    return dict(n=int(len(y)), acc=round(float(accuracy_score(y, p)) * 100, 2),
                bacc=round(float(balanced_accuracy_score(y, p)) * 100, 2),
                macro_f1=round(float(f1_score(y, p, average="macro", zero_division=0)) * 100, 2),
                pred_pos=int(np.sum(p)))


def ms(vals):
    a = np.array(vals, dtype=float)
    return f"{a.mean():.2f} $\\pm$ {a.std(ddof=1):.2f}" if len(a) > 1 else f"{a[0]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=MS)
    args = ap.parse_args()
    clean = pd.read_csv(os.path.join(BASE, "ext_clean_ironic.csv"))
    rid = clean.special_row_id.values
    y_clean = clean.label.values

    out = {"token": {}, "irony": {}}
    for tag in ("bert64", "bert128", "bert64_gpu", "bert128_gpu"):
        p = os.path.join(R, f"{tag}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            pred = np.load(os.path.join(R, f"{tag}_special.npy"))
            d["clean_irony"] = met(y_clean, pred[rid])
            out["token"][tag] = d

    seeds = sorted(glob.glob(os.path.join(R, "irony_seed*.json")))
    rows = [json.load(open(p, encoding="utf-8")) for p in seeds]
    bert = [r["bert"] for r in rows if "bert" in r]
    if rows:
        const = met(y_clean, np.zeros(len(y_clean), dtype=int))
        out["irony"] = {"n": int(len(y_clean)), "label_counts": clean.label.value_counts().to_dict(),
                        "constant_negative": const, "tfidf_lr": rows[0]["tfidf_lr"],
                        "released": rows[0]["released"], "bert_seeds": [b["seed"] for b in bert],
                        "bert_mean_sd": {"acc": ms([b["acc"] for b in bert]) if bert else None,
                                         "bacc": ms([b["bacc"] for b in bert]) if bert else None,
                                         "macro_f1": ms([b["macro_f1"] for b in bert]) if bert else None,
                                         "pred_pos": ms([b["pred_pos"] for b in bert]) if bert else None},
                        "bert_runs": bert}
    with open(os.path.join(R, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

    lines = []
    if "bert64_gpu" in out["token"] and "bert128_gpu" in out["token"]:
        for tag, name in (("bert64_gpu", "BERT-base, 64 tokens"), ("bert128_gpu", "BERT-base, 128 tokens")):
            d = out["token"][tag]
            lines.append(f"{name} & {d['standard']['acc']:.2f} & {d['standard']['bacc']:.2f} & "
                         f"{d['weibo_no_template']['acc']:.2f} & {d['weibo_no_template']['bacc']:.2f} & "
                         f"{d['external']['acc']:.2f} & {d['clean_irony']['acc']:.2f} & {d['clean_irony']['bacc']:.2f} \\\\")
    token_tex = "\n".join(lines)
    if out["irony"]:
        d = out["irony"]; c = d["constant_negative"]
        b = d["released"]["base_gbdt"]; im = d["released"]["immune_gbdt"]
        t = d["tfidf_lr"]; bb = d["bert_mean_sd"]
        irony_tex = "\n".join([
            f"Constant negative & {c['acc']:.2f} & {c['bacc']:.2f} & {c['macro_f1']:.2f} & {c['pred_pos']} \\\\",
            f"Base GBDT & {b['acc']:.2f} & {b['bacc']:.2f} & {b['macro_f1']:.2f} & {b['pred_pos']} \\\\",
            f"Immunity GBDT & {im['acc']:.2f} & {im['bacc']:.2f} & {im['macro_f1']:.2f} & {im['pred_pos']} \\\\",
            f"TF-IDF + LR, irony-trained & {t['acc']:.2f} & {t['bacc']:.2f} & {t['macro_f1']:.2f} & {t['pred_pos']} \\\\",
            f"BERT-base, irony-trained & {bb['acc']} & {bb['bacc']} & {bb['macro_f1']} & {bb['pred_pos']} \\\\"])
    else:
        irony_tex = ""

    # CPU vs CUDA device check, both at 64 tokens with identical hyperparameters
    dev_tex = ""
    cpu_p = os.path.join(R, "bert64.json")
    gpu_p = os.path.join(R, "bert64_gpu.json")
    if os.path.exists(cpu_p) and os.path.exists(gpu_p):
        cpu_d = out["token"]["bert64"]
        gpu_d = out["token"]["bert64_gpu"]
        rowsp = []
        for label, key, fld in (("Standard acc.", "standard", "acc"),
                                ("Standard bal. acc.", "standard", "bacc"),
                                ("Weibo no-template acc.", "weibo_no_template", "acc"),
                                ("Weibo no-template bal. acc.", "weibo_no_template", "bacc"),
                                ("External acc.", "external", "acc"),
                                ("Clean irony acc. (239)", "clean_irony", "acc"),
                                ("Clean irony bal. acc.", "clean_irony", "bacc")):
            c = cpu_d[key][fld]; g = gpu_d[key][fld]
            rowsp.append(f"{label} & {c:.2f} & {g:.2f} & {g - c:+.2f} \\\\")
        rowsp.append(f"Training time (s) & {cpu_d['train_seconds']:.0f} & {gpu_d['train_seconds']:.0f} & "
                     f"{gpu_d['train_seconds'] - cpu_d['train_seconds']:+.0f} \\\\")
        dev_tex = "\n".join(rowsp)
        out["device_check"] = {"cpu_seconds": cpu_d["train_seconds"], "gpu_seconds": gpu_d["train_seconds"],
                               "speedup": round(cpu_d["train_seconds"] / gpu_d["train_seconds"], 1),
                               "gpu": gpu_d.get("gpu"), "torch_gpu": gpu_d.get("torch")}
        with open(os.path.join(R, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    os.makedirs(args.outdir, exist_ok=True)
    for fn, body in (("tables_token.tex", token_tex), ("tables_irony.tex", irony_tex),
                     ("tables_device.tex", dev_tex)):
        with open(os.path.join(args.outdir, fn), "w", encoding="utf-8") as f:
            f.write("% auto-generated by make_tables.py; do not edit by hand\n" + body + "\n")
    with open(os.path.join(R, "tables_generated.tex"), "w", encoding="utf-8") as f:
        f.write("% auto-generated\n%% TOKEN\n" + token_tex + "\n%% IRONY\n" + irony_tex + "\n")
    print("wrote", os.path.join(args.outdir, "tables_token.tex"), "and tables_irony.tex")


if __name__ == "__main__":
    main()
