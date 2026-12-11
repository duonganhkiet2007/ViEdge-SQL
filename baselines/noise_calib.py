"""Measure how users type, for code/noise_vi.py v2, on the Zalo AI DataMate TRAIN questions only.

Source: Data_BTC/train/questions.jsonl (3,000 questions the organisers wrote to imitate shop owners asking a data
assistant). public_test is the DataMate paper's test set: this script refuses any path under public_test.
Writes Ket_Qua/noise/v2/calib_train.json:
  forms       per "<table>:<full form>" (table = viettat | teencode): n = occurrences of the full form or one of its
              variants in train questions that use that style at all, p = share of them written as a variant,
              variants = counts per variant. Full forms are matched without diacritics (a "bao nhieu" typed
              without marks is still the full form).
  openings / closings   counts of each chat opening / closing phrase; p_opening_only, p_both (among questions
              with one), p_final_q_after_closing.
  p_lower_start, p_no_final_punct, p_english_form   train rates.
  rates       share of train questions showing each phenomenon.
  profiles    for each train question, the phenomena it shows (drives "mix").
Detection is by word lists and simple patterns (listed below); a phenomenon the lists miss counts as absent.

Usage (from VIR2/): ../.venv/bin/python code/noise_calib.py [--questions .../Data_BTC/train/questions.jsonl]
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_vi import CALIB, ENGLISH, REGION_LEX, TEENCODE, VIETTAT, strip_marks  # noqa: E402

DEFAULT_Q = Path("/data/work/kietda/local/Zalo AI/Data_Zalo/Data_BTC/train/questions.jsonl")
OPENINGS = ["ê", "alo", "e ơi", "em ơi", "chị ơi", "anh ơi", "bé ơi", "ad ơi", "shop ơi", "nhờ xíu", "nhờ xíu nha",
            "cho mình hỏi", "cho hỏi", "cho em hỏi", "cho tôi hỏi", "check giùm", "check jùm", "check gium",
            "xem giúp", "xem giùm", "coi giùm", "hỏi chút", "ủa", "ơi", "giúp mình", "cko mik hỏi", "mik hỏi xíu"]
CLOSINGS = ["nha", "nhé", "nè", "z", "vậy", "ạ", "ha", "hả", "hen", "nghen", "nhỉ", "nhi", "ta", "á", "thế",
            "thanks", "thanks e", "thanks e nha", "nha e", "nhé e", "z nè", "z nhỉ", "z ta", "vậy nhỉ", "vậy ta",
            "đi", "luôn", "giùm", "giúp", "giùm mình", "giúp mình", "nhen", "dzạ", "zị", "zạ"]   # not "không": a plain yes/no question
REGION_EXTRA = ["tiềng", "đơng", "gồi", "nượt", "báng", "bìn", "ngừi", "nhứt", "hông", "hổng", "bữa nay", "bữa qua"]
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")


def marked(w):
    return any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", w)) or "đ" in w.lower()


def has(text, forms):
    return any(re.search(rf"(?<!\w){re.escape(f)}(?!\w)", text) for f in forms)


def count(text, form):
    return len(re.findall(rf"(?<!\w){re.escape(form)}(?!\w)", text))


def masked(text, form, entries, on_stripped):
    """text with the longer entries that contain the form (or one of its variants) as a word blanked out, so that
    'nhiu' in 'bao nhiu' is not counted for 'nhiều'"""
    own = {strip_marks(form)} | {strip_marks(v) for v in entries.get(form, [])}
    for g in sorted({x for k, vs in entries.items() for x in [k, *vs]}, key=len, reverse=True):
        ws = strip_marks(g).split()
        if len(ws) > 1 and own & set(ws) and g != form and g not in entries.get(form, []):
            text = re.sub(rf"(?<!\w){re.escape(strip_marks(g) if on_stripped else g)}(?!\w)", " ", text)
    return text


def telex_leftover(words, syllables):
    """a word typed in Telex that the IME did not convert: 'dduwowcj', 'vaayj', 'bans' (= bán), 'laf' (= là)"""
    for w in words:
        lw = w.lower()
        if re.search(r"(aa|ee|oo|aw|ow|uw|dd)", lw) and re.fullmatch(r"[a-z]+", lw):
            return True
        if len(lw) >= 3 and lw[-1] in "sfrxj" and lw[:-1] in syllables and lw not in syllables:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(DEFAULT_Q))
    a = ap.parse_args()
    if "public_test" in a.questions:
        sys.exit("public_test is the DataMate paper's test set: calibrate on train only")
    Q = [unicodedata.normalize("NFC", json.loads(l)["question"]).strip() for l in open(a.questions, encoding="utf-8")]
    low = [q.lower() for q in Q]
    syllables = {strip_marks(w).lower() for q in Q for w in re.findall(r"[^\W\d_]+", q) if marked(w)}
    variants_of = {name: {v for vs in tab.values() for v in vs} for name, tab in (("viettat", VIETTAT), ("teencode", TEENCODE))}
    region_forms = {v for tab in REGION_LEX.values() for vs in tab.values() for v in vs} | set(REGION_EXTRA)

    profiles = []
    for q, lq in zip(Q, low):
        words = re.findall(r"[^\W\d_]+", q)
        m = sum(marked(w) for w in words)
        core = EMOJI.sub("", lq).strip().rstrip("?.!").strip()
        p = dict(
            nodau=len(words) >= 3 and m == 0,
            daulon=len(words) >= 3 and 0 < m / len(words) < 0.35,
            viettat=has(lq, variants_of["viettat"]),
            teencode=has(lq, variants_of["teencode"]),
            diaphuong=has(lq, region_forms - {"vô", "nha", "sao"}),     # forms that are also standard are ignored
            vannoi=any(re.match(rf"{re.escape(o)}(?!\w)", lq) for o in OPENINGS)
            or any(re.search(rf"(?<!\w){re.escape(c)}$", core) for c in CLOSINGS),
            tienganh=has(lq, set(ENGLISH.values()) | {"top", "size", "bill", "ship", "max", "min", "list", "show"}),
            golo=telex_leftover(words, syllables) or bool(re.search(r"([^\W\d_])\1\1|(?<![^\W\d_])([^\W\d_]*?)([aeiouy])\3(?![^\W\d_])", lq)),
            lower=q[:1].isalpha() and q[:1].islower(),
            nopunct=not re.search(r"[?.!]\s*$", EMOJI.sub("", q).rstrip()),
        )
        profiles.append({k: True for k, v in p.items() if v})

    forms = {}
    entries = {}
    for tab in (VIETTAT, TEENCODE):
        for k, vs in tab.items():
            entries.setdefault(k, []).extend(vs)
    for name, tab in (("viettat", VIETTAT), ("teencode", TEENCODE)):
        styled = [lq for lq, pr in zip(low, profiles) if pr.get(name)]
        for form, vs in tab.items():
            vc = {v: sum(count(masked(t, form, entries, False), v) for t in styled) for v in vs}
            full = sum(count(masked(strip_marks(t), form, entries, True), strip_marks(form)) for t in styled)
            n = full + sum(vc.values())
            forms[f"{name}:{form}"] = dict(n=n, p=round(sum(vc.values()) / n, 3) if n else None, variants=vc)

    vn = [lq for lq, pr in zip(low, profiles) if pr.get("vannoi")]
    op = Counter()
    cl = Counter()
    n_op = n_cl = n_both = n_cl_q = 0
    for lq in vn:
        o = max((o for o in OPENINGS if re.match(rf"{re.escape(o)}(?!\w)", lq)), key=len, default=None)
        core = EMOJI.sub("", lq).strip()
        c = max((c for c in CLOSINGS if re.search(rf"(?<!\w){re.escape(c)}$", core.rstrip("?.!").strip())), key=len, default=None)
        if o:
            op[o] += 1
        if c:
            cl[c] += 1
            n_cl_q += core.endswith("?")
        n_op += bool(o) and not c
        n_cl += bool(c) and not o
        n_both += bool(o and c)
    tot = max(1, n_op + n_cl + n_both)
    eng = [lq for lq, pr in zip(low, profiles) if pr.get("tienganh")]
    e_var = sum(count(t, v) for t in eng for v in ENGLISH.values())
    e_full = sum(count(strip_marks(t), strip_marks(f)) for t in eng for f in ENGLISH)
    keys = ["nodau", "daulon", "viettat", "teencode", "diaphuong", "vannoi", "tienganh", "golo", "lower", "nopunct"]
    out = dict(
        source=str(a.questions), n=len(Q),
        rates={k: round(sum(bool(p.get(k)) for p in profiles) / len(Q), 4) for k in keys},
        clean_share=round(sum(not any(p.get(k) for k in keys[:8]) for p in profiles) / len(Q), 4),
        forms=forms, openings=dict(op.most_common()), closings=dict(cl.most_common()),
        p_opening_only=round(n_op / tot, 3), p_both=round(n_both / tot, 3), p_closing_only=round(n_cl / tot, 3),
        p_final_q_after_closing=round(n_cl_q / max(1, n_cl + n_both), 3),
        p_lower_start=round(sum(bool(p.get("lower")) for p in profiles) / len(Q), 3),
        p_no_final_punct=round(sum(bool(p.get("nopunct")) for p in profiles) / len(Q), 3),
        p_english_form=round(e_var / max(1, e_var + e_full), 3),
        p_english_in_chat=round(sum(bool(p.get("tienganh")) for p in profiles if p.get("vannoi"))
                                / max(1, sum(bool(p.get("vannoi")) for p in profiles)), 3),
        profiles=profiles,
    )
    CALIB.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(CALIB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    show = {k: v for k, v in out.items() if k != "profiles"}
    show["forms"] = {k: (v["n"], v["p"]) for k, v in forms.items() if v["n"]}
    print(json.dumps(show, ensure_ascii=False, indent=1))
    print("->", CALIB)


if __name__ == "__main__":
    main()
