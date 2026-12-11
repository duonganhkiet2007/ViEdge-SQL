"""How much the score moves when the question changes language or gets noisy (same model, same questions).

Rows = one input condition of the SAME system, scored question by question on the SAME counted questions
(ViText2SQL test after eval_ex.py's exclusions, minus questions whose English Spider gold does not run, so every
column has the same n). Columns: EX, ValidSQL, change vs the clean Vietnamese input, McNemar (exact, two-sided)
on the paired questions. A second block repeats EN vs VI on the questions that come from Spider dev only
(not in Spider train, so not seen in English by models trained on Spider train, OmniSQL included).

Usage (from VIR2/): ../.venv/bin/python code/shift_table.py [--system omnisql7b] [--split test]
Reads Ket_Qua/eval/<run>_<system>_<split>/per_question.csv, writes Ket_Qua/BANG_DO_THAY_DOI.md.
"""
import argparse
import csv
from pathlib import Path

from scipy.stats import binomtest

OUT = Path(__file__).resolve().parents[1] / "Ket_Qua"
CONDS = [  # (label, run name without the model prefix)
    ("Tiếng Anh sạch (Spider gốc)", "en_greedy"),
    ("Câu hỏi VI + tên bảng/cột EN (CSDL Spider gốc)", "viq_en_greedy"),
    ("Tiếng Việt sạch (ViText2SQL)", "greedy"),
    ("Tiếng Việt bẩn: bỏ dấu", "nodau_greedy"),
    ("Tiếng Việt bẩn: viết tắt / teencode", "viettat_greedy"),
    ("Tiếng Việt bẩn: gõ lỗi", "golo_greedy"),
    # v2 noise (code/noise_vi.py v2, rates from DataMate train questions); v2 nodau == v1 nodau (row above)
    ("v2 dấu lẫn lộn (mỗi từ mất dấu p = 0,5)", "v2daulon_greedy"),
    ("v2 viết tắt (bnhiu, đc, vs, trc, sl, sp …)", "v2viettat_greedy"),
    ("v2 teencode (z, nhìu, kó, kua, cko, wán …)", "v2teencode_greedy"),
    ("v2 địa phương (Nam / Trung / Bắc)", "v2diaphuong_greedy"),
    ("v2 văn nói (câu mở/đóng, list/check, viết thường)", "v2vannoi_greedy"),
    ("v2 gõ lỗi (1–2 từ / câu)", "v2golo_greedy"),
    ("**v2 trộn theo phân bố train (mix)**", "v2mix_greedy"),
]
BASE = "greedy"
SYSTEMS = {"omnisql7b": "omnisql", "qwen25coder7b": "qwencoder7b"}   # eval tag -> run-name prefix


def read(run, system, split):
    f = OUT / "eval" / f"{SYSTEMS[system]}_{run}_{system}_{split}" / "per_question.csv"
    if not f.exists():
        return None
    return {int(r["i"]): r for r in csv.DictReader(open(f, encoding="utf-8")) if r["counted"] == "True"}


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


def block(title, data, keep):
    base = data[BASE]
    L = [f"### {title} (n = {len(keep)})", "",
         "| Đầu vào | EX (%) | ValidSQL (%) | Thay đổi EX so với VI sạch | Chỉ VI sạch đúng / chỉ đầu vào này đúng | p (McNemar) |",
         "|---|---|---|---|---|---|"]
    b_ex = 100 * sum(base[i]["match"] == "True" for i in keep) / len(keep)
    for label, run in CONDS:
        d = data.get(run)
        if d is None:
            L.append(f"| {label} | chưa chạy | | | | |")
            continue
        ex = 100 * sum(d[i]["match"] == "True" for i in keep) / len(keep)
        ok = 100 * sum(d[i]["pred_ok"] == "True" for i in keep) / len(keep)
        if run == BASE:
            L.append(f"| **{label}** | **{fmt(ex)}** | {fmt(ok)} | (mốc) | | |")
            continue
        only_b = sum(base[i]["match"] == "True" and d[i]["match"] != "True" for i in keep)
        only_d = sum(d[i]["match"] == "True" and base[i]["match"] != "True" for i in keep)
        p = binomtest(only_b, only_b + only_d, 0.5).pvalue if only_b + only_d else 1.0
        sign = "+" if ex - b_ex >= 0 else "−"
        L.append(f"| {label} | {fmt(ex)} | {fmt(ok)} | {sign}{fmt(abs(ex - b_ex))} | {only_b} / {only_d} | "
                 f"{'< 0,001' if p < 0.001 else fmt(p)} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="omnisql7b", choices=list(SYSTEMS))
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    data = {run: read(run, a.system, a.split) for _, run in CONDS}
    data = {k: v for k, v in data.items() if v is not None}
    keep = sorted(set.intersection(*(set(v) for v in data.values())))
    en = data.get("en_greedy")
    if en:   # drop questions whose English gold does not execute (Spider's own error), for every column
        keep = [i for i in keep if en[i]["gold_ok"] == "True"]
    L = [f"# Đo mức thay đổi điểm: {a.system}, ViText2SQL {a.split}", "",
         "Cùng mô hình, cùng câu hỏi, chỉ đổi đầu vào. Chấm EX như mọi baseline (code/eval_ex.py; bản tiếng Anh: "
         "code/eval_ex_en.py trên CSDL Spider gốc). Câu nhiễu: code/noise_vi_v1.py (bỏ dấu, viết tắt, gõ lỗi) và code/noise_vi.py v2 (các dòng v2).", ""]
    L += block("Toàn bộ tập test", data, keep)
    no_tr = [i for i in keep if data[BASE][i]["value_group"] != "value_translated"]
    L += block("Bỏ các câu có giá trị bị dịch (chỉ còn khác ngôn ngữ, giá trị trong câu khớp CSDL)", data, no_tr)
    if en:
        dev_only = [i for i in keep if en[i]["spider_file"] == "dev.json"]
        L += block("Chỉ các câu gốc từ Spider dev (mô hình chưa thấy khi huấn luyện)", data, dev_only)
        L += ["Ghi chú: phần lớn câu test của ViText2SQL lấy từ Spider train. OmniSQL được huấn luyện trên Spider "
              "train, nên điểm tiếng Anh ở bảng trên có thể cao hơn thực tế do mô hình đã thấy câu hỏi. Bảng dưới chỉ "
              "dùng câu từ Spider dev nên sạch hơn, nhưng n nhỏ.", ""]
    dst = OUT / ("BANG_DO_THAY_DOI.md" if a.system == "omnisql7b" else f"BANG_DO_THAY_DOI_{a.system}.md")
    dst.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
