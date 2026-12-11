"""Build the leakage-free external irony evaluation subset.

The manuscript's external block (n=1,321) pools the train, validation and test
splits of the YiMeng-SYSU irony subset. Training an irony-specific model on the
train/validation portion would therefore leak into that block. This script keeps
only the test-split ironic posts (n=239) and maps each to its row in
test_special.csv, so the irony model and the released predictions can be
compared on identical rows.
"""
import hashlib, json, os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(BASE, ".."))
DS = os.path.join(WS, "datasets")
SP = os.path.join(WS, "my_dataset", "test_special.csv")

test = pd.read_csv(os.path.join(DS, "sarcasm_test.csv"))
test = test[test.sub_type.isin(["Negative_Ironic", "Positive_Ironic"])].reset_index(drop=True)
sp = pd.read_csv(SP)
ext = sp[sp.subtype.isin(["sarcasm_neg", "sarcasm_pos"])].copy()

# Match on exact text inside the corresponding external subtype.
rows, misses = [], 0
used = set()
for _, r in test.iterrows():
    want = "sarcasm_neg" if r.sub_type == "Negative_Ironic" else "sarcasm_pos"
    cand = ext[(ext.subtype == want) & (ext.text.astype(str) == str(r.text))]
    cand = cand[~cand.index.isin(used)]
    if len(cand) == 0:
        misses += 1
        continue
    idx = int(cand.index[0])
    used.add(idx)
    rows.append({"text": str(r.text), "label": int(r.label), "source_subtype": r.sub_type,
                 "sarcasm_test_row": int(_), "special_row_id": idx})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(BASE, "ext_clean_ironic.csv"), index=False, encoding="utf-8-sig")
manifest = {"n_test_ironic": int(len(test)), "n_mapped": int(len(out)), "n_missed": int(misses),
            "special_rows": int(len(ext)), "mapped_special_row_min": int(out.special_row_id.min()),
            "mapped_special_row_max": int(out.special_row_id.max()),
            "label_counts": out.label.value_counts().to_dict(),
            "sarcasm_test_sha1": hashlib.sha1(open(os.path.join(DS, "sarcasm_test.csv"), "rb").read()).hexdigest()}
with open(os.path.join(BASE, "ext_clean_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(json.dumps(manifest, ensure_ascii=False, indent=2))
