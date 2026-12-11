"""Collect EX of every baseline run into one Markdown table: Ket_Qua/BANG_BASELINE.md.

Reads Ket_Qua/eval/<run>_<model>_<split>[_keepdistinct]/summary.json (model = qwen35, or omnisql7b for omnisql_*). random_s1..s3 are folded into one
"Random few-shot" row: mean ± sample std over the seeds found (the seeds are listed).
Usage (from VIR2/): ../.venv/bin/python code/make_table.py
"""
import csv
import json
import statistics

from scipy.stats import binomtest

from common import OUT

ROWS = [("zeroshot", "Zero-shot"), ("random", "Random few-shot (K=3)"), ("dicl", "DICL (K=3)"),
        ("cot", "CoT zero-shot"), ("cot_4k", "CoT zero-shot, câu bị cắt chạy lại với max_tokens 4096"),
        ("vir2", "ViR² (K=3)"),
        ("omnisql_greedy", "OmniSQL-7B, greedy (model, prompt và cách giải mã của OmniSQL)"),
        ("macsql", "MAC-SQL (Selector → Decomposer → Refiner, chế độ Spider)"),
        ("cot_sc7", "CoT + bỏ phiếu theo kết quả thực thi (7 mẫu, temperature 0,7, max_tokens 4096)"),
        ("viedge_dc_greedy", "ViEdge-SQL, chỉ nhánh dc_greedy + Self-Refine (dự đoán của nhóm, chấm lại)"),
        ("viedge_maj7", "ViEdge-SQL (phương pháp đề xuất, Maj@7; dự đoán của nhóm, chấm lại)")]
HARD = ["easy", "medium", "hard", "extra"]


def tag(run):
    """Model tag in the eval folder name."""
    return "omnisql7b" if run.startswith("omnisql") else "qwen35"


def summary(run, split, suffix=""):
    p = OUT / "eval" / f"{run}_{tag(run)}_{split}{suffix}" / "summary.json"
    return json.load(open(p)) if p.exists() else None


def n_cut(run, split):
    p = OUT / "kaggle" / run / f"responses_{split}.jsonl"
    if not p.exists():
        return None
    v = OUT / "pred" / run / f"votes_{split}.json"     # self-consistency runs: the sample the vote picked
    pick = {x["i"]: x["pick"] for x in json.load(open(v))} if v.exists() else {}
    n = 0
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            n += r.get("finish_reason") == "length" or (r.get("finish_reasons") or [None] * 8)[pick.get(r["i"], 0)] == "length"
    return n


def cell(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"


def runs_of(key):
    if key != "random":
        return [key]
    return sorted(p.name.split("_qwen35_")[0] for p in (OUT / "eval").glob("random_s*_qwen35_dev"))


PAIRS = [("vir2", "dicl"), ("vir2", "random_s1"), ("vir2", "zeroshot"), ("vir2", "cot"),
         ("dicl", "random_s1"), ("cot", "zeroshot"), ("vir2", "cot_4k"),
         ("dicl", "cot_4k"), ("omnisql_greedy", "vir2"), ("omnisql_greedy", "dicl"), ("omnisql_greedy", "cot_4k"),
         ("macsql", "vir2"), ("macsql", "dicl"), ("macsql", "cot_4k"), ("omnisql_greedy", "macsql"),
         ("cot_sc7", "cot_4k"), ("cot_sc7", "vir2"), ("cot_sc7", "dicl"), ("macsql", "cot_sc7"), ("omnisql_greedy", "cot_sc7"),
         ("viedge_maj7", "omnisql_greedy"), ("viedge_maj7", "macsql"), ("viedge_maj7", "cot_sc7"), ("viedge_maj7", "vir2"),
         ("viedge_maj7", "viedge_dc_greedy")]
NAME = dict(ROWS, random_s1="Random seed 1")


def correct(run, split):
    p = OUT / "eval" / f"{run}_{tag(run)}_{split}" / "per_question.csv"
    if not p.exists():
        return None
    return {r["i"]: r["match"] == "True" for r in csv.DictReader(open(p, encoding="utf-8")) if r["counted"] == "True"}


def mcnemar():
    L = ["", "## So sánh từng cặp (McNemar chính xác, ghép theo từng câu, luật mặc định)", "",
         "Mỗi ô: số câu chỉ A đúng / số câu chỉ B đúng, rồi p (hai phía). p < 0,05 mới nên nói A khác B.", "",
         "| A | B | dev | test |", "|---|---|---|---|"]
    for a, b in PAIRS:
        cells = []
        for s in ("dev", "test"):
            A, B = correct(a, s), correct(b, s)
            if A is None or B is None:
                cells.append("–")
                continue
            na = sum(A[i] and not B[i] for i in A)
            nb = sum(B[i] and not A[i] for i in A)
            cells.append(f"{na} / {nb}, p = {binomtest(na, na + nb, 0.5).pvalue:.3f}")
        L.append(f"| {NAME.get(a, a)} | {NAME.get(b, b)} | {cells[0]} | {cells[1]} |")
    return L


def main():
    L = ["# EX của các baseline trên ViText2SQL (database dựng lại)", "",
         "Qwen3.5-9B, vLLM 0.33.0, T4×2 fp16, temperature 0.1, max_tokens 2000, thinking tắt, prompt và cách "
         "chọn ví dụ của ViPERSQL (commit 7a72ca2) giữ nguyên. Chấm bằng `code/eval_ex.py`, luật mặc định "
         "(bỏ DISTINCT; loại 2 câu dev có đáp án lỗi và 6 câu test mơ hồ: n = 952 / 1.902). "
         "Random: trung bình ± độ lệch chuẩn qua các seed.", "",
         "Riêng dòng OmniSQL-7B: model seeklhy/OmniSQL-7B, prompt dựng bằng `process_dataset.py` của OmniSQL (toàn bộ "
         "schema, giá trị mẫu + giá trị tìm bằng BM25), greedy (temperature 0, max_tokens 2048), fp16; SQL lấy từ khối "
         "```sql cuối như `infer.py` của họ. Cùng câu hỏi, cùng database, cùng bộ chấm.", "",
         "| Phương pháp | EX dev | EX test | ValidSQL dev | ValidSQL test | EX dev giữ DISTINCT | EX test giữ DISTINCT | bị cắt vì max_tokens (dev / test) |",
         "|---|---|---|---|---|---|---|---|"]
    detail = ["", "## EX test theo độ khó và theo nhóm giá trị", "",
              "| Phương pháp | easy | medium | hard | extra | giá trị giữ nguyên | giá trị bị dịch | không có giá trị chuỗi |",
              "|---|---|---|---|---|---|---|---|"]
    for key, name in ROWS:
        runs = runs_of(key)
        S = {(r, s, x): summary(r, s, x) for r in runs for s in ("dev", "test") for x in ("", "_keepdistinct")}
        if not any(S.values()):
            continue
        label = name + (f" (seed {', '.join(r[-1] for r in runs)})" if key == "random" else "")
        g = lambda s, x, f: cell([f(S[(r, s, x)]) if S[(r, s, x)] else None for r in runs])
        L.append(f"| {label} | {g('dev', '', lambda d: d['EX'])} | {g('test', '', lambda d: d['EX'])} | "
                 f"{g('dev', '', lambda d: d['ValidSQL'])} | {g('test', '', lambda d: d['ValidSQL'])} | "
                 f"{g('dev', '_keepdistinct', lambda d: d['EX'])} | {g('test', '_keepdistinct', lambda d: d['EX'])} | "
                 f"{sum(n_cut(r, 'dev') or 0 for r in runs)} / {sum(n_cut(r, 'test') or 0 for r in runs)} |")
        hv = [g("test", "", lambda d, h=h: d["EX_by_hardness"][h]["EX"]) for h in HARD]
        vv = [g("test", "", lambda d, v=v: d["EX_by_value_group"][v]["EX"])
              for v in ("value_kept", "value_translated", "no_string_value")]
        detail.append(f"| {label} | " + " | ".join(hv + vv) + " |")
    out = OUT / "BANG_BASELINE.md"
    out.write_text("\n".join(L + detail + mcnemar()) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
