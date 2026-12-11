"""Table 1 of the ViEdge-SQL paper with ONE scorer for every row: the team scorer (code/eval_ex_phong.py), all 954 dev /
1908 test questions. Reads Ket_Qua/eval_phong/<run>_<split>/summary.json (old numbers: Ket_Qua/eval/, this repo's
scorer on 952 / 1902) and writes Ket_Qua/BANG_1_SCORER_PHONG.md.

Usage (from VIR2/): python3 code/table1_phong.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "Ket_Qua"
ROWS = [  # label, run in eval_phong, run in eval (old scorer) or None, value printed in the paper (dev, test)
    ("Zero-shot (Qwen3.5-9B)", "zeroshot", "zeroshot_qwen35", ("63.13", "65.25")),
    ("ViR² (Qwen3.5-9B)", "vir2", "vir2_qwen35", ("68.80", "66.19")),
    ("CoT + Maj@7 (Qwen3.5-9B)", "cot_sc7_v12", "cot_sc7_v12_qwen35", ("69.64", "71.19")),
    ("MAC-SQL (Qwen3.5-9B)", "macsql", "macsql_qwen35", ("68.07", "75.08")),
    ("OmniSQL-7B (fine-tuned)", "omnisql_greedy", "omnisql_greedy_omnisql7b", ("73.42", "73.13")),
    ("Gemini 3.1 Flash Lite + DAIL-SQL (API)", "gemini_flash_lite", None, ("88.17", "86.90")),
    ("ViEdge-SQL + Qwen3.5-9B (Ours)", "viedge_maj7", "viedge_maj7_qwen35", ("85.85", "87.42")),
]


def get(d, run, split):
    f = OUT / d / f"{run}_{split}" / "summary.json"
    return json.load(open(f, encoding="utf-8")) if f.exists() else None


def cell(s, key="EX"):
    if not s:
        return "—"
    return f"{s[key]:.2f}".replace(".", ",") + (f" ({s['ex_count']})" if key == "EX" and "ex_count" in s else "")


def main():
    L = ["# Bảng 1 chấm lại bằng một scorer duy nhất (scorer của nhóm ViEdge-SQL)", "",
         "Scorer: dail_sql_vi/src/evaluator.py của Phong (dùng nguyên, qua code/eval_ex_phong.py): đủ 954 câu dev / "
         "1.908 câu test, gold và CSDL tiếng Việt của bản dựng của nhóm, timeout 3 s, giữ nguyên DISTINCT, so tập kết "
         "quả (có thứ tự nếu gold có ORDER BY), làm tròn số 4 chữ số, cho phép hoán vị cột ≤ 6 cột. Dự đoán của các "
         "baseline được đưa qua Preparer của repo này rồi đổi tên bảng/cột sang bản dựng của nhóm theo vị trí "
         "(kiểm tra: gold của repo này sau khi đổi tên đạt 954/954 dev, 1.893/1.908 test; 15 câu test còn lại do hai "
         "bản dựng dịch gold khác nhau).", "",
         "| Phương pháp | Dev EX (số câu đúng) | Test EX (số câu đúng) | ValidSQL dev / test | Số trong bài (dev / test) | Scorer cũ, 952 / 1.902 (dev / test) |",
         "|---|---|---|---|---|---|"]
    for label, run, old, paper in ROWS:
        d, t = get("eval_phong", run, "dev"), get("eval_phong", run, "test")
        od, ot = (get("eval", old, "dev"), get("eval", old, "test")) if old else (None, None)
        L.append(f"| {label} | {cell(d)} | {cell(t)} | {cell(d, 'ValidSQL')} / {cell(t, 'ValidSQL')} | "
                 f"{paper[0].replace('.', ',')} / {paper[1].replace('.', ',')} | "
                 f"{cell(od).split(' ')[0]} / {cell(ot).split(' ')[0]} |")
    L += ["", "Ghi chú:",
          "- Gemini dev: không có file dự đoán dev nào trên máy (chỉ có lần chạy test M5, 1658/1908); số 88,17 trong bài "
          "không ra được từ 954 câu.",
          "- CoT + Maj@7 là lần chạy cot_sc7_v12 (86 câu bị timeout trong lần chạy đó chưa được chạy lại).",
          "- Khác biệt chính giữa hai scorer: scorer cũ bỏ DISTINCT ở cả hai vế (mặc định của test-suite-sql-eval), "
          "scorer của nhóm giữ nguyên."]
    dst = OUT / "BANG_1_SCORER_PHONG.md"
    dst.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
