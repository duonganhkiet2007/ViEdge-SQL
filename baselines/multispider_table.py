"""EN -> VI drop on MultiSpider-VI dev for several models, and the difference of the drops (fine-tuned vs base).

Conditions (Spider's English databases):
  OmniSQL-7B / Qwen2.5-Coder-7B: same OmniSQL prompt, greedy, English schema; EN = Spider dev English question
  (run <prefix>_ms_en_greedy), VI = MultiSpider-VI question (<prefix>_ms_viq_greedy).
  ViEdge-SQL (Qwen3.5-9B, Maj@7): EN = this group's Kaggle run on English Spider (English question, English natural
  names, English Spider-train few-shot pool; bird_viedge/scripts/run_spider.py), VI = Phong's MultiSpider-VI run
  (Vietnamese question, MultiSpider Vietnamese natural names, Vietnamese pool); runs viedge_ms_{en,viq}_maj7.
For each model: EX EN, EX VI, drop = VI - EN with McNemar (exact) and a 95% CI from a cluster bootstrap over
databases (20 db_id, resampled with replacement, 10 000 draws, seed 20261207): questions of one database are not
independent, so the per-question McNemar p is optimistic. Last line of each block: difference of the drops
(first model minus second), same bootstrap (paired: one draw of databases for both models).
Blocks: all 1034; without value_translated (the Vietnamese question lost a value the SQL needs).

Usage (from VIR2/): ../.venv/bin/python code/multispider_table.py
Reads Ket_Qua/eval/<run>_<system>_msdev/per_question.csv, writes Ket_Qua/BANG_MULTISPIDER.md.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parents[1] / "Ket_Qua"
GREEDY = {"en": "ms_en_greedy", "vi": "ms_viq_greedy"}
SYSTEMS = [("OmniSQL-7B (SFT)", "omnisql", "omnisql7b", GREEDY),
           ("Qwen2.5-Coder-7B-Instruct (gốc)", "qwencoder7b", "qwen25coder7b", GREEDY),
           ("ViEdge-SQL (Qwen3.5-9B, Maj@7)", "viedge", "qwen35", {"en": "ms_en_maj7", "vi": "ms_viq_maj7"})]
CONDS = ("en", "vi")
DID = ("OmniSQL-7B (SFT)", "Qwen2.5-Coder-7B-Instruct (gốc)")   # difference of drops: fine-tuned vs its base
B, SEED = 10_000, 20261207


def read(prefix, run, system):
    f = OUT / "eval" / f"{prefix}_{run}_{system}_msdev" / "per_question.csv"
    return {int(r["i"]): r for r in csv.DictReader(open(f, encoding="utf-8"))} if f.exists() else None


def fmt(x, sign=False):
    s = f"{abs(x):.2f}".replace(".", ",")
    return (("+" if x >= 0 else "−") + s) if sign else s


def main():
    data = {}
    for label, prefix, system, runs in SYSTEMS:
        d = {c: read(prefix, runs[c], system) for c in CONDS}
        if all(d.values()):
            data[label] = d
    if not data:
        raise SystemExit("no scored runs yet")
    any_run = next(iter(next(iter(data.values())).values()))
    L = ["# MultiSpider-VI dev: điểm tụt khi đổi câu hỏi EN → VI", "",
         "OmniSQL-7B và Qwen2.5-Coder: cùng prompt OmniSQL, greedy, cùng CSDL và tên bảng/cột tiếng Anh của Spider; "
         "chỉ đổi ngôn ngữ câu hỏi (Spider dev gốc ↔ bản dịch MultiSpider-VI). Spider dev không nằm trong dữ liệu "
         "huấn luyện của OmniSQL. ViEdge-SQL (Qwen3.5-9B, bỏ phiếu 7 ứng viên): EN = toàn bộ thiết lập tiếng Anh "
         "(câu hỏi, tên tự nhiên của bảng/cột, kho ví dụ few-shot Spider train), VI = lần chạy MultiSpider-VI của nhóm "
         "(câu hỏi, tên tự nhiên và kho ví dụ tiếng Việt); tên gốc trong CSDL vẫn là tiếng Anh ở cả hai. "
         "Chấm: code/eval_ex_multispider.py. KTC 95%: bootstrap theo CSDL (20 CSDL, 10 000 lần).", ""]
    rng = np.random.default_rng(SEED)
    dbs_all = sorted({r["db_id"] for r in any_run.values()})
    draws = rng.integers(0, len(dbs_all), size=(B, len(dbs_all)))
    for title, keep_fn in [("Toàn bộ", lambda r: True),
                           ("Bỏ các câu có giá trị bị dịch", lambda r: r["value_group"] != "value_translated")]:
        keep = [i for i, r in sorted(any_run.items()) if keep_fn(r)]
        by_db = {db: [i for i in keep if any_run[i]["db_id"] == db] for db in dbs_all}
        L += [f"## {title} (n = {len(keep)})", "",
              "| Mô hình | EX EN | EX VI | Tụt VI − EN | KTC 95% (bootstrap CSDL) | Chỉ EN đúng / chỉ VI đúng | p (McNemar) | ValidSQL EN / VI |",
              "|---|---|---|---|---|---|---|---|"]
        boot = {}
        for label, d in data.items():
            m = {c: np.array([d[c][i]["match"] == "True" for i in keep]) for c in CONDS}
            pos = {i: k for k, i in enumerate(keep)}
            ex = {c: 100 * m[c].mean() for c in CONDS}
            ok = {c: 100 * np.mean([d[c][i]["pred_ok"] == "True" for i in keep]) for c in CONDS}
            only_en = int((m["en"] & ~m["vi"]).sum())
            only_vi = int((m["vi"] & ~m["en"]).sum())
            p = binomtest(only_en, only_en + only_vi, 0.5).pvalue if only_en + only_vi else 1.0
            # cluster bootstrap: per database sums, then resample databases
            s_en = np.array([m["en"][[pos[i] for i in by_db[db]]].sum() for db in dbs_all], float)
            s_vi = np.array([m["vi"][[pos[i] for i in by_db[db]]].sum() for db in dbs_all], float)
            n_db = np.array([len(by_db[db]) for db in dbs_all], float)
            drop = 100 * (s_vi[draws].sum(1) - s_en[draws].sum(1)) / n_db[draws].sum(1)
            boot[label] = drop
            lo, hi = np.percentile(drop, [2.5, 97.5])
            L.append(f"| {label} | {fmt(ex['en'])} | {fmt(ex['vi'])} | **{fmt(ex['vi'] - ex['en'], True)}** | "
                     f"[{fmt(lo, True)}; {fmt(hi, True)}] | {only_en} / {only_vi} | "
                     f"{'< 0,001' if p < 0.001 else fmt(p)} | {fmt(ok['en'])} / {fmt(ok['vi'])} |")
        if all(l in boot for l in DID):
            (l1, b1), (l2, b2) = ((l, boot[l]) for l in DID)
            diff = b1 - b2
            m1 = {c: np.mean([data[l1][c][i]["match"] == "True" for i in keep]) for c in CONDS}
            m2 = {c: np.mean([data[l2][c][i]["match"] == "True" for i in keep]) for c in CONDS}
            point = 100 * ((m1["vi"] - m1["en"]) - (m2["vi"] - m2["en"]))
            lo, hi = np.percentile(diff, [2.5, 97.5])
            L += ["", f"Chênh lệch mức tụt ({l1.split(' (')[0]} − {l2.split(' (')[0]}): **{fmt(point, True)}** điểm, "
                  f"KTC 95% [{fmt(lo, True)}; {fmt(hi, True)}] (âm = mô hình SFT tụt nhiều hơn)."]
        L.append("")
    g = {v: sum(r["value_group"] == v for r in any_run.values())
         for v in ("no_string_value", "value_kept", "value_translated")}
    L += [f"Nhóm giá trị: không có chuỗi {g['no_string_value']}, giữ nguyên {g['value_kept']}, "
          f"bị dịch {g['value_translated']} (giá trị có trong câu EN nhưng mất trong câu VI, ví dụ 'France' → \"nước Pháp\")."]
    dst = OUT / "BANG_MULTISPIDER.md"
    dst.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
