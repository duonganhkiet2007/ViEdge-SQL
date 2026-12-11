"""[v1, frozen 2026-12-07: the noise behind Ket_Qua/BANG_DO_THAY_DOI.md; superseded by code/noise_vi.py v2]
Make noisy ("dirty") copies of the Vietnamese ViText2SQL questions, one file per noise type.

Input : ViPERSQL std-level questions (== VinAI syllable level), the text every baseline gets.
Output: Ket_Qua/noise/<type>/<split>.jsonl  {"i", "db_id", "question" (clean), "noisy", "n_words", "n_changed"}
        + Ket_Qua/noise/<type>/<split>.stats.json
Deterministic: random.Random(f"{type}-{split}-{i}").

Types (each alone, so the drop can be attributed to one kind of noise):
  nodau    no diacritics at all, the whole question, values included ("đ" -> "d"): typing without a Vietnamese IME.
  viettat  chat style: abbreviations / teencode from a fixed list (each occurrence replaced with p = 0.8),
           everything outside quoted values lower-cased, final "." / "?" dropped.
  golo     typing mistakes: each word outside quoted values (letters only, >= 2 chars) is hit with p = 0.15 by one of
           drop its diacritics (35%), wrong tone mark (25%), raw Telex left in (15%: "người" -> "nguowif"),
           keyboard slip: swap / repeat / drop one letter (25%).
Quoted values (' ... ' in the question) are left untouched by viettat and golo, so only the wording changes.

Usage (from VIR2/): ../.venv/bin/python code/noise_vi.py [--types nodau viettat golo] [--splits test]
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, vit_split  # noqa: E402

TONES = {"̀": "f", "́": "s", "̉": "r", "̃": "x", "̣": "j"}   # huyền sắc hỏi ngã nặng
MODS = {"̂": None, "̆": "w", "̛": "w"}                               # â ê ô / ă / ơ ư
TELEX_MOD = {"â": "aa", "ê": "ee", "ô": "oo", "ă": "aw", "ơ": "ow", "ư": "uw"}

# viettat: phrase -> abbreviation (longest phrases first); all common in Vietnamese chat / office messages
ABBR = [
    ("số điện thoại", "sđt"), ("bao nhiêu", "bn"), ("số lượng", "sl"), ("danh sách", "ds"), ("thông tin", "tt"),
    ("trung bình", "tb"), ("lớn nhất", "max"), ("nhỏ nhất", "min"), ("cao nhất", "max"), ("thấp nhất", "min"),
    ("khách hàng", "kh"), ("nhân viên", "nv"), ("sinh viên", "sv"), ("giáo viên", "gv"), ("giảng viên", "gv"),
    ("học sinh", "hs"), ("sản phẩm", "sp"), ("thành phố", "tp"), ("công ty", "cty"), ("hiển thị", "show"),
    ("liệt kê", "list"), ("không", "ko"), ("được", "đc"), ("với", "vs"), ("người", "ng"), ("những", "nhg"),
    ("nhiều", "nhìu"), ("trong", "trg"), ("biết", "bít"), ("gì", "j"), ("vậy", "v"), ("rồi", "r"), ("một", "1"),
    ("hai", "2"), ("và", "&"), ("hoặc", "or"), ("tổng số", "tổng"),
]
P_ABBR, P_TYPO = 0.8, 0.15
QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")


def strip_marks(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", s.replace("đ", "d").replace("Đ", "D"))


def segments(q):
    """[(is_quoted, text)]"""
    out, last = [], 0
    for m in QUOTED.finditer(q):
        out.append((False, q[last:m.start()]))
        out.append((True, m.group(0)))
        last = m.end()
    out.append((False, q[last:]))
    return [s for s in out if s[1]]


def n_words(q):
    return len([w for w in q.split() if any(c.isalpha() for c in w)])


# ---------------------------------------------------------------- types
def nodau(q, rng):
    return strip_marks(q)


def viettat(q, rng):
    out = []
    for quoted, text in segments(q):
        if quoted:
            out.append(text)
            continue
        t = text.lower()
        for phrase, ab in ABBR:
            t = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", lambda m: ab if rng.random() < P_ABBR else m.group(0), t)
        out.append(t)
    q = "".join(out).rstrip()
    q = re.sub(r"\s*[.?]$", "", q)
    return q


def wrong_tone(w, rng):
    d = unicodedata.normalize("NFD", w)
    have = [c for c in d if c in TONES]
    if not have:
        return None
    new = rng.choice([t for t in TONES if t != have[0]] + [""])   # "" = tone dropped
    return unicodedata.normalize("NFC", d.replace(have[0], new, 1))


def raw_telex(w, rng):
    d = unicodedata.normalize("NFD", w)
    if not any(c in TONES or c in MODS for c in d) and "đ" not in w.lower():
        return None
    tone = next((TONES[c] for c in d if c in TONES), "")
    d = "".join(c for c in d if c not in TONES)
    for k, v in TELEX_MOD.items():
        d = d.replace(k, v)
    d = d.replace("đ", "dd").replace("Đ", "Dd")
    return unicodedata.normalize("NFC", d) + tone


def slip(w, rng):
    if len(w) < 3:
        return None
    k = rng.randrange(len(w) - 1)
    kind = rng.choice(["swap", "repeat", "drop"])
    if kind == "swap":
        return w[:k] + w[k + 1] + w[k] + w[k + 2:]
    if kind == "repeat":
        return w[:k + 1] + w[k] + w[k + 1:]
    return w[:k] + w[k + 1:]


def golo(q, rng):
    out = []
    for quoted, text in segments(q):
        if quoted:
            out.append(text)
            continue
        toks = re.split(r"(\s+)", text)
        for j, w in enumerate(toks):
            if len(w) < 2 or not w.isalpha() or rng.random() >= P_TYPO:
                continue
            r = rng.random()
            order = ([strip_marks] if r < .35 else [wrong_tone] if r < .60 else [raw_telex] if r < .75 else [slip])
            order += [slip]                       # fallback when the chosen one does not apply (no marks)
            for f in order:
                new = f(w) if f is strip_marks else f(w, rng)
                if new and new != w:
                    toks[j] = new
                    break
        out.append("".join(toks))
    return "".join(out)


TYPES = {"nodau": nodau, "viettat": viettat, "golo": golo}


def changed(a, b):
    """words of the clean question that are not kept as such in the noisy one (multiset difference)."""
    from collections import Counter
    return sum((Counter(a.split()) - Counter(b.split())).values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=list(TYPES), choices=list(TYPES))
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    a = ap.parse_args()
    for t in a.types:
        d = OUT / "noise" / t
        d.mkdir(parents=True, exist_ok=True)
        for split in a.splits:
            rows = []
            for i, x in enumerate(vit_split(split, "std")):
                q = unicodedata.normalize("NFC", x["question"])
                noisy = TYPES[t](q, random.Random(f"{t}-{split}-{i}"))
                rows.append(dict(i=i, db_id=x["db_id"], question=q, noisy=noisy, n_words=n_words(q),
                                 n_changed=changed(q, noisy)))
            with open(d / f"{split}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            st = dict(type=t, split=split, n=len(rows),
                      questions_changed=sum(r["noisy"] != r["question"] for r in rows),
                      words_changed_pct=round(100 * sum(r["n_changed"] for r in rows)
                                              / max(1, sum(len(r["question"].split()) for r in rows)), 1))
            json.dump(st, open(d / f"{split}.stats.json", "w"), indent=1)
            print(st)
            for r in rows[:3]:
                print("   ", r["question"], "\n -> ", r["noisy"])


if __name__ == "__main__":
    main()
