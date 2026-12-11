# -*- coding: utf-8 -*-
"""
回收前核验：检查标注表是否可进入 kappa.py。
用法：
  python check_sheets.py --sheet annotation_sheet.csv --annotations annotation_A.csv annotation_B.csv

检查项：
  1. 列名是否齐全（order, row_id, text, irony_label, sentiment_label, confidence）
  2. 数据行数是否为 220
  3. row_id 是否与盲标表一一对应；是否有重复、缺失、额外行
  4. order 顺序是否被改动（排序/插入）
  5. row_id 是否为整数（7.0、7 均可识别；7.5 报错）
  6. irony_label / sentiment_label 是否只含 0/1/2，confidence 是否只含 1/2/3
  7. 判定列是否有空值（空值必须退回标注人，不代填）
  8. text 是否被修改
全部通过时退出码 0；任何一项失败退出码 1，并列出具体行号（CSV 行号，表头为第 1 行）。
"""
import argparse
import sys

import pandas as pd

EXPECTED = ["order", "row_id", "text", "irony_label", "sentiment_label", "confidence"]
LABELS = {"0", "1", "2"}
CONF = {"1", "2", "3"}


def read_csv_keep(path):
    # utf-8-sig 兼容 Excel 的 BOM；dtype=str 保留原始写法，便于发现 7.0 / 空格 / 空值
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)


def check(path, base):
    errs, warns = [], []
    try:
        d = read_csv_keep(path)
    except Exception as e:
        return [f"无法读取：{e}"], []

    miss = [c for c in EXPECTED if c not in d.columns]
    if miss:
        return [f"缺少列：{miss}"], []

    n = len(d)
    if n != len(base):
        errs.append(f"数据行数为 {n}，应为 {len(base)}")

    # row_id
    rid = d["row_id"].str.strip()
    if not rid.str.fullmatch(r"\d+(\.0+)?").all():
        bad = d.loc[~rid.str.fullmatch(r"\d+(\.0+)?"), "row_id"].head(5).tolist()
        errs.append(f"row_id 含非整数：{bad}")
    rid_int = pd.to_numeric(rid, errors="coerce")
    base_ids = base["row_id"].astype(int).tolist()
    dup = rid_int[rid_int.duplicated()].dropna().astype(int).unique().tolist()
    if dup:
        errs.append(f"row_id 重复：{dup[:10]}")
    got = set(rid_int.dropna().astype(int).tolist())
    missing = sorted(set(base_ids) - got)
    extra = sorted(got - set(base_ids))
    if missing:
        errs.append(f"缺少 row_id（漏标/删行）：{missing[:10]}")
    if extra:
        errs.append(f"多出 row_id（插行/改 id）：{extra[:10]}")

    # order
    if "order" in d.columns:
        try:
            o = pd.to_numeric(d["order"].str.strip(), errors="coerce")
            ob = pd.to_numeric(base["order"].str.strip(), errors="coerce")
            if not o.reset_index(drop=True).equals(ob.reset_index(drop=True)):
                errs.append("order 列顺序与盲标表不一致（可能被排序或插入）")
        except Exception:
            errs.append("order 列不是数字")

    # labels / confidence
    for col in ("irony_label", "sentiment_label"):
        v = d[col].str.strip()
        blank = v == ""
        if blank.any():
            errs.append(f"{col} 有 {int(blank.sum())} 个空值（CSV 行：{_rows(d, blank)}）")
        bad = ~v.isin(LABELS) & ~blank
        if bad.any():
            errs.append(f"{col} 含 0/1/2 之外的值（CSV 行：{_rows(d, bad)}）")
    vc = d["confidence"].str.strip()
    blankc = vc == ""
    if blankc.any():
        errs.append(f"confidence 有 {int(blankc.sum())} 个空值（CSV 行：{_rows(d, blankc)}）")
    badc = ~vc.isin(CONF) & ~blankc
    if badc.any():
        errs.append(f"confidence 含 1/2/3 之外的值（CSV 行：{_rows(d, badc)}）")

    # text unchanged
    if n == len(base) and not missing and not extra:
        m = pd.DataFrame({"row_id": rid_int.astype("Int64"), "text": d["text"]}).merge(
            pd.DataFrame({"row_id": base["row_id"].astype(int), "text_base": base["text"]}), on="row_id", how="left")
        diff = m["text"].fillna("") != m["text_base"].fillna("")
        if diff.any():
            errs.append(f"text 被修改（CSV 行：{_rows(d, diff.reindex(d.index, fill_value=False))}）")

    return errs, warns


def _rows(d, mask):
    # CSV 行号 = DataFrame 索引 + 2（表头为第 1 行）
    idx = d.index[mask].tolist()[:10]
    return [i + 2 for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True, help="原始盲标表 annotation_sheet.csv")
    ap.add_argument("--annotations", nargs="+", required=True, help="回收的标注表，可多个")
    a = ap.parse_args()
    base = read_csv_keep(a.sheet)

    failed = False
    for p in a.annotations:
        errs, _ = check(p, base)
        print(f"\n=== {p} ===")
        if errs:
            failed = True
            print("不通过：")
            for e in errs:
                print("  -", e)
        else:
            print("通过：220 行、row_id 与顺序一致、判定值与 confidence 合法、text 未改动")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
