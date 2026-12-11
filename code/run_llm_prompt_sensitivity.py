# -*- coding: utf-8 -*-
"""
LLM 提示模板敏感性（M7 残余）
同一模型 Qwen2.5-1.5B-Instruct、同一批样本，比较 3 种零样本提示与 3 种四样本提示。
评估块与主表一致：标准测试集(2000)、特殊测试集(5774)、微博衍生(4453)、外部反讽(1321)、
以及 239 条干净反讽（major7_20261126/ext_clean_ironic.csv 的 special_row_id）。
生成：贪心（do_sample=False，温度记为 0.0），max_new_tokens=6，输入截断 512。
输出：llm_prompt_sensitivity.json + 每个条件的预测数组。
用法：python run_llm_prompt_sensitivity.py
"""
import os
import sys
import json
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef)

import warnings
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIBO_SUB = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]
EXT_SUB = ["sarcasm_neg", "sarcasm_pos"]

SYS_IRONY = ("你是一位中文社交媒体情感分析专家。请判断文本中说话人表达的**真实**情感倾向。"
             "注意：文本可能使用反讽、阴阳怪气、谐音、网络流行语、表面夸奖实则贬低等表达方式，"
             "请依据说话人的真实态度判断，而不是字面含义。")
SYS_PLAIN = "你是一位中文情感分析助手，请判断文本的情感倾向。"
SYS_READER = "请阅读下面的中文社交媒体帖子，判断发帖人真正想表达的情感。"

P1 = "文本：{t}\n\n只回答“正面”或“负面”两个词之一，不要解释。"
P2 = "判断下面这条社交媒体文本的情感倾向。\n文本：{t}\n只回答“正面”或“负面”，不要解释。"
P3 = "帖子：{t}\n\n问题：发帖人的真实情感是正面还是负面？\n直接给出一个词：正面 或 负面。"

D1 = [
    ("这服务真是太好了，等了三个小时终于有人理我", "负面"),
    ("呵呵，真是谢谢你了，帮了个大忙", "负面"),
    ("东西不错，物流也快，下次还来", "正面"),
    ("看着一般，用起来是真香，强烈推荐", "正面"),
]
D2 = [
    ("排了两小时队，菜品一般，服务也冷淡", "负面"),
    ("不到一天就坏了，客服还让我自己修", "负面"),
    ("包装很仔细，用了一周没有任何问题", "正面"),
    ("价格实惠，效果比预期好，会回购", "正面"),
]

CONDS = [
    dict(id="z1", mode="zeroshot", sys=SYS_IRONY, prompt=P1, shots=D1, note="default zero-shot"),
    dict(id="z2", mode="zeroshot", sys=SYS_PLAIN, prompt=P2, shots=D1, note="plain instruction"),
    dict(id="z3", mode="zeroshot", sys=SYS_READER, prompt=P3, shots=D1, note="reader-perspective wording"),
    dict(id="f1", mode="fewshot", sys=SYS_IRONY, prompt=P1, shots=D1, note="default four-shot"),
    dict(id="f2", mode="fewshot", sys=SYS_PLAIN, prompt=P2, shots=D1, note="plain instruction, same demos"),
    dict(id="f3", mode="fewshot", sys=SYS_READER, prompt=P3, shots=D2, note="reader wording, different demos"),
]


def load():
    sd = pd.read_csv(os.path.join(BASE, "my_dataset", "test_standard.csv"))
    sp = pd.read_csv(os.path.join(BASE, "my_dataset", "test_special.csv"))
    for d in (sd, sp):
        d["text"] = d["text"].astype(str)
    return sd, sp


def parse(o):
    o = o.strip().split("\n")[0]
    i_pos, i_neg = o.find("正面"), o.find("负面")
    if i_pos < 0 and i_neg < 0:
        return -1
    if i_neg < 0:
        return 1
    if i_pos < 0:
        return 0
    return 0 if i_neg < i_pos else 1


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    return dict(n=int(len(y)), acc=round(accuracy_score(y, p) * 100, 2),
                bacc=round(balanced_accuracy_score(y, p) * 100, 2),
                mf1=round(f1_score(y, p, average="macro") * 100, 2),
                mcc=round(matthews_corrcoef(y, p), 4),
                rec_pos=round(100.0 * tp / max(tp + fn, 1), 2),
                rec_neg=round(100.0 * tn / max(tn + fp, 1), 2),
                pred_pos=int((p == 1).sum()))


def main():
    sd, sp = load()
    cl = pd.read_csv(os.path.join(BASE, "major7_20261126", "ext_clean_ironic.csv"))
    y_sd, y_sp = sd.label.values, sp.label.values
    m_w = sp.subtype.isin(WEIBO_SUB).values
    m_e = sp.subtype.isin(EXT_SUB).values
    rid = cl.special_row_id.values
    y_cl = y_sp[rid]

    print(f"=== prompt sensitivity | {REPO} | device={DEVICE} | torch={torch.__version__} ===", flush=True)
    tk = AutoTokenizer.from_pretrained(REPO, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=torch.float16).to(DEVICE)
    model.eval()

    def build(text, c):
        msgs = [{"role": "system", "content": c["sys"]}]
        if c["mode"] == "fewshot":
            for t, lab in c["shots"]:
                msgs.append({"role": "user", "content": c["prompt"].format(t=t)})
                msgs.append({"role": "assistant", "content": lab})
        msgs.append({"role": "user", "content": c["prompt"].format(t=text)})
        return tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    all_out = []
    for c in CONDS:
        def infer(texts):
            bs = 32 if c["mode"] == "fewshot" else 64
            preds = np.empty(len(texts), dtype=int)
            T0 = time.time()
            s = 0
            while s < len(texts):
                chunk = texts[s:s + bs]
                enc = tk([build(t, c) for t in chunk], return_tensors="pt", padding=True,
                         truncation=True, max_length=512).to(DEVICE)
                try:
                    with torch.no_grad():
                        out = model.generate(**enc, max_new_tokens=6, do_sample=False,
                                             pad_token_id=tk.pad_token_id or tk.eos_token_id)
                except torch.cuda.OutOfMemoryError:
                    del enc
                    torch.cuda.empty_cache()
                    if bs <= 1:
                        raise
                    bs = max(1, bs // 2)
                    print(f"  [OOM] batch -> {bs}", flush=True)
                    continue
                gen = out[:, enc["input_ids"].shape[1]:]
                for i, g in enumerate(gen):
                    preds[s + i] = parse(tk.decode(g, skip_special_tokens=True))
                s += len(chunk)
                del enc, out, gen
            return preds, round(time.time() - T0, 1)

        T0 = time.time()
        p_sd, t_sd = infer(sd.text.tolist())
        p_sp, t_sp = infer(sp.text.tolist())
        bad = int((p_sd == -1).sum() + (p_sp == -1).sum())
        p_sd = np.where(p_sd == -1, 0, p_sd)
        p_sp = np.where(p_sp == -1, 0, p_sp)

        p_cl = p_sp[rid]
        res = dict(
            id=c["id"], mode=c["mode"], note=c["note"],
            system_prompt=c["sys"], user_prompt=c["prompt"],
            demonstrations=(c["shots"] if c["mode"] == "fewshot" else []),
            temperature=0.0, do_sample=False, max_new_tokens=6, max_input_tokens=512,
            device=DEVICE, torch=torch.__version__, repo=REPO,
            n_std=int(len(sd)), n_spc=int(len(sp)), n_clean_irony=int(len(rid)),
            unparseable=bad, runtime_s=round(time.time() - T0, 1),
            infer_s_std=t_sd, infer_s_spc=t_sp,
            std=metrics(y_sd, p_sd), spc=metrics(y_sp, p_sp),
            weibo=metrics(y_sp[m_w], p_sp[m_w]), ext=metrics(y_sp[m_e], p_sp[m_e]),
            clean_irony=metrics(y_cl, p_cl),
        )
        all_out.append(res)
        np.save(os.path.join(BASE, f"llm_prompt_{c['id']}_pred_std.npy"), p_sd)
        np.save(os.path.join(BASE, f"llm_prompt_{c['id']}_pred_spc.npy"), p_sp)
        print(json.dumps({k: res[k] for k in ("id", "std", "weibo", "ext", "clean_irony",
                                              "unparseable", "runtime_s")},
                         ensure_ascii=False), flush=True)

    json.dump(all_out, open(os.path.join(BASE, "llm_prompt_sensitivity.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved llm_prompt_sensitivity.json", flush=True)


if __name__ == "__main__":
    main()
