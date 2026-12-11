"""v2 (2026-12-07): noisy ("dirty") copies of the Vietnamese ViText2SQL questions, modelled on how Vietnamese users
type questions to a data assistant. v1 (code/noise_vi_v1.py) is kept unchanged: it produced Ket_Qua/BANG_DO_THAY_DOI.md.

Rates come from code/noise_calib.py, measured on the 3,000 TRAIN questions of the Zalo AI DataMate organisers
(Data_BTC/train, written by the organisers to imitate shop owners; never public_test). Read from
Ket_Qua/noise/v2/calib_train.json: per-occurrence probabilities of each abbreviation / teencode form, the weights of
the opening and closing chat phrases, the share of lower-case starts and of missing final punctuation, and the
3,000 per-question profiles (which phenomena co-occur) that drive "mix".

Types (one file each; every type except mix changes every question it can):
  nodau     no diacritics at all, values included ("đ" -> "d"). 25.8% of train questions are typed like this.
  daulon    diacritics on some words only: each word loses its marks with p = DAULON_P (mixed typing).
  viettat   abbreviations: bao nhiêu -> bnhiu/bn, được -> đc/dc, trước -> trc, trong -> trog, không -> ko, ...
  teencode  chat spellings: mình -> mik, vậy -> z, của -> kủa, có -> kó, cho -> cko, quán -> wán, nhiều -> nhìu, ...
  diaphuong regional speech, one region per question (seeded):
              Nam   lexical hông/hổng, nhứt, ngừi, bữa nay, dzậy, dìa, nghen; written pronunciation: final n -> ng
                    (tiền -> tiềng), v -> d (vui -> dui), r -> g (rồi -> gồi), hỏi/ngã merged;
              Trung lexical ni (này), mô (đâu), răng (sao), rứa (vậy), chừ (bây giờ), chi (gì), tê (kia); hỏi/ngã merged;
              Bắc   written pronunciation: l <-> n (lượt -> nượt), tr -> ch, s -> x, r -> d.
            Train has almost no regional forms (0.2%), so these lists and rates are set by hand from the standard
            description of Vietnamese dialects (e.g. Hoàng Thị Châu, Phương ngữ học tiếng Việt, 2004), not measured.
  vannoi    chat register: an opening ("ê", "e ơi", "nhờ xíu", "check giùm", ...) and/or closing ("nha", "z",
            "nhỉ", "ạ", ...) phrase with the train weights, English words for a few verbs (liệt kê -> list,
            hiển thị -> show, kiểm tra -> check), lower case start and no final "?" / "." at the train rates.
  golo      typing mistakes, 1 word per question (2 words with p = 0.3): Telex left unconverted ("được" ->
            "dduwowcj", the most frequent kind in train), keyboard slip (swap / repeat / drop a letter), two words
            run together, wrong tone mark.
  mix       each question gets the profile (set of phenomena) of a train question drawn at random, then the
            transforms above for the phenomena in that profile; a train question with no noise leaves the question
            clean. This is the realistic condition: phenomena co-occur as they do in train.
Quoted values (' ... ' in the question) are only touched by nodau / daulon (users who type without marks do it
there too), so the other types change only the wording.

Output: Ket_Qua/noise/v2/<type>/<split>.jsonl {"i", "db_id", "question" (clean), "noisy", "n_words", "n_changed",
        "profile" (mix) or "region" (diaphuong)} + <split>.stats.json.
Deterministic: random.Random(f"v2-{type}-{split}-{i}").
Usage (from VIR2/): ../.venv/bin/python code/noise_calib.py   (once)
                    ../.venv/bin/python code/noise_vi.py [--types ...] [--splits test]
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, vit_split  # noqa: E402

NOISE = OUT / "noise" / "v2"
CALIB = NOISE / "calib_train.json"
QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
TONES = {"̀": "f", "́": "s", "̉": "r", "̃": "x", "̣": "j"}   # huyền sắc hỏi ngã nặng
TELEX_MOD = {"â": "aa", "ê": "ee", "ô": "oo", "ă": "aw", "ơ": "ow", "ư": "uw", "đ": "dd"}

# ---------------------------------------------------------------- word lists (form -> variants)
# The probability that one occurrence is replaced, and the choice among variants, come from calib_train.json
# (key = the full form); forms never seen in train use the median rate of the forms that were.
VIETTAT = {
    "bao nhiêu": ["bnhiu", "bn", "bao nhiu"], "doanh thu": ["dthu"], "được": ["đc", "dc"], "không": ["ko", "k"],
    "với": ["vs"], "trước": ["trc"], "trong": ["trog", "trg"], "hôm nay": ["hnay"], "hôm qua": ["hqua"],
    "đơn hàng": ["đh"], "số lượng": ["sl"], "sản phẩm": ["sp"], "nhà cung cấp": ["ncc"], "trung bình": ["tb"],
    "danh sách": ["ds"], "thông tin": ["tt"], "khách hàng": ["kh"], "nhân viên": ["nv"], "sinh viên": ["sv"],
    "giáo viên": ["gv"], "giảng viên": ["gv"], "học sinh": ["hs"], "thành phố": ["tp"], "công ty": ["cty"],
    "số điện thoại": ["sđt"], "người": ["ng"], "những": ["nhg"], "rồi": ["r"],
}
TEENCODE = {
    "mình": ["mik", "mk"], "vậy": ["z", "zậy", "v"], "nhiều": ["nhìu", "nhiu"], "giùm": ["jùm", "gium"],
    "giúp": ["júp", "dúp"], "biết": ["bít"], "muốn": ["mún"], "cho": ["cko"], "có": ["kó"], "của": ["kủa", "kua"],
    "các": ["kác", "kac"], "quán": ["wán", "wan"], "quá": ["wá"], "vào": ["zô"], "về": ["zìa"], "gì": ["j"],
    "thôi": ["thui"], "luôn": ["lun"], "nhất": ["nhut"], "không": ["hok", "k"], "rồi": ["rùi"],
}
REGION_LEX = {
    "Nam": {"không": ["hông", "hổng"], "nhất": ["nhứt"], "người": ["ngừi"], "hôm nay": ["bữa nay"],
            "hôm qua": ["bữa qua"], "vậy": ["dzậy", "zị"], "về": ["dìa"], "vào": ["vô"], "nhé": ["nghen", "nha"],
            "như thế nào": ["ra sao"], "thế nào": ["sao"]},
    "Trung": {"này": ["ni"], "đâu": ["mô"], "sao": ["răng"], "vậy": ["rứa"], "bây giờ": ["chừ"], "gì": ["chi"],
              "kia": ["tê"], "thế nào": ["răng"], "như thế nào": ["răng"]},
    "Bắc": {},
}
P_REGION_LEX, P_REGION_PHON = 0.8, 0.25
P_UNSEEN = 0.5   # hand-set: forms whose variants never occur in train (mik, cko, kó, kủa, wán, trog, ...), single types only
DAULON_P = 0.5
ENGLISH = {"liệt kê": "list", "hiển thị": "show", "kiểm tra": "check", "cho biết": "check", "đếm": "count"}


# ---------------------------------------------------------------- helpers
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


def on_text(q, fn):
    """apply fn to the unquoted parts only"""
    return "".join(t if quoted else fn(t) for quoted, t in segments(q))


def match_case(src, new):
    return new[:1].upper() + new[1:] if src[:1].isupper() else new


def substitute(text, table, rng, prob):
    """replace each occurrence of a form (whole words, case-insensitive) with p = prob(form); longest forms first"""
    for form in sorted(table, key=len, reverse=True):
        variants = table[form]
        if not variants:
            continue
        p, weights = prob(form)

        def rep(m):
            if rng.random() >= p:
                return m.group(0)
            return match_case(m.group(0), rng.choices(variants, weights=[weights.get(v, 1) for v in variants])[0])
        text = re.sub(rf"(?<!\w){re.escape(form)}(?!\w)", rep, text, flags=re.IGNORECASE)
    return text


def n_words(q):
    return len([w for w in q.split() if any(c.isalpha() for c in w)])


def changed(a, b):
    """words of the clean question not kept as such in the noisy one (multiset difference)"""
    return sum((Counter(a.split()) - Counter(b.split())).values())


# ---------------------------------------------------------------- word-level edits
def telex(w):
    d = unicodedata.normalize("NFD", w)
    tone = next((TONES[c] for c in d if c in TONES), "")
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES))
    raw = "".join(TELEX_MOD.get(c, TELEX_MOD.get(c.lower(), c)) for c in base)
    return raw + tone if raw + tone != w else None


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


def wrong_tone(w, rng):
    d = unicodedata.normalize("NFD", w)
    have = [c for c in d if c in TONES]
    if not have:
        return None
    new = rng.choice([t for t in TONES if t != have[0]])
    return unicodedata.normalize("NFC", d.replace(have[0], new, 1))


def hoi_nga(w):
    d = unicodedata.normalize("NFD", w)
    if "̃" in d:
        return unicodedata.normalize("NFC", d.replace("̃", "̉"))
    if "̉" in d:
        return unicodedata.normalize("NFC", d.replace("̉", "̃"))
    return None


def phon(w, region, rng):
    """written regional pronunciation of one syllable, or None"""
    lw = w.lower()
    opts = []
    if region == "Nam":
        if re.search(r"[^\Wg]n$", strip_marks(lw)) and not lw.endswith("nh"):
            opts.append(w + "g")                                       # tiền -> tiềng, đơn -> đơng
        if lw.startswith("v"):
            opts.append(match_case(w, "d" + w[1:]))                    # vui -> dui
        if lw.startswith("r"):
            opts.append(match_case(w, "g" + w[1:]))                    # rồi -> gồi
        if hoi_nga(w):
            opts.append(hoi_nga(w))
    elif region == "Trung":
        if hoi_nga(w):
            opts.append(hoi_nga(w))
    elif region == "Bắc":
        if lw.startswith("l"):
            opts.append(match_case(w, "n" + w[1:]))                    # lượt -> nượt
        elif lw.startswith("n") and not lw.startswith(("nh", "ng")):
            opts.append(match_case(w, "l" + w[1:]))                    # nào -> lào
        if lw.startswith("tr"):
            opts.append(match_case(w, "ch" + w[2:]))
        if lw.startswith("s"):
            opts.append(match_case(w, "x" + w[1:]))
        if lw.startswith("r"):
            opts.append(match_case(w, "d" + w[1:]))
    return rng.choice(opts) if opts else None


# ---------------------------------------------------------------- types
class Noiser:
    def __init__(self, calib):
        self.c = calib
        rates = [v["p"] for v in calib["forms"].values() if v["n"] >= 5 and v["p"]]
        self.default_p = sorted(rates)[len(rates) // 2] if rates else 0.5

    def prob(self, table, form, strict=False):
        """(p, variant weights). Variants seen in train: the train rate. Never seen: in the single types P_UNSEEN
        (hand-set, so that every form of the list is exercised); in mix (strict) 0 when the form is frequent in
        train styled questions (n >= 5: users there do not write it that way), else the median train rate."""
        f = self.c["forms"].get(f"{table}:{form}")
        if f and f["n"] >= 5 and sum(f["variants"].values()):
            return f["p"], f["variants"]
        if strict:
            return (0.0 if f and f["n"] >= 5 else self.default_p), {}
        return P_UNSEEN, {}

    def force(self, q, fn, rng, tries=8):
        """run fn until the question changes (a type should change every question it can)"""
        out = q
        for _ in range(tries):
            out = fn(q, rng)
            if out != q:
                return out
        return out

    # each returns the noisy question
    def nodau(self, q, rng):
        return strip_marks(q)

    def daulon(self, q, rng):
        def f(q, rng):
            return re.sub(r"[^\W\d_]+", lambda m: strip_marks(m.group(0)) if rng.random() < DAULON_P else m.group(0), q)
        return self.force(q, f, rng)

    def viettat(self, q, rng, force=True):
        f = lambda q, rng: on_text(q, lambda t: substitute(t, VIETTAT, rng,
                                                           lambda form: self.prob("viettat", form, strict=not force)))
        return self.force(q, f, rng) if force else f(q, rng)

    def teencode(self, q, rng, force=True):
        f = lambda q, rng: on_text(q, lambda t: substitute(t, TEENCODE, rng,
                                                           lambda form: self.prob("teencode", form, strict=not force)))
        return self.force(q, f, rng) if force else f(q, rng)

    def diaphuong(self, q, rng, region=None, force=True):
        region = region or rng.choice(sorted(REGION_LEX))

        def f(q, rng):
            def part(t):
                t = substitute(t, REGION_LEX[region], rng, lambda form: (P_REGION_LEX, {}))
                return re.sub(r"[^\W\d_]+", lambda m: (phon(m.group(0), region, rng) or m.group(0))
                              if rng.random() < P_REGION_PHON else m.group(0), t)
            return on_text(q, part)
        return (self.force(q, f, rng) if force else f(q, rng)), region

    def vannoi(self, q, rng, english=None, open_close=True, lower=None, nopunct=None):
        c = self.c
        if english is None:
            english = rng.random() < c["p_english_in_chat"]
        q = on_text(q, lambda t: substitute(t, {k: [v] for k, v in ENGLISH.items()}, rng,
                                            lambda form: (c["p_english_form"], {}))) if english else q
        if open_close:
            pre, suf = c["openings"], c["closings"]
            r = rng.random()
            use_pre = r < c["p_opening_only"] + c["p_both"]
            use_suf = r >= c["p_opening_only"]
            q = q.strip()
            if use_suf:
                q = re.sub(r"\s*[.?]$", "", q) + " " + rng.choices(list(suf), weights=list(suf.values()))[0]
                if rng.random() < c["p_final_q_after_closing"]:
                    q += " ?"
            if use_pre:
                q = rng.choices(list(pre), weights=list(pre.values()))[0] + ", " + q[:1].lower() + q[1:]
        if lower if lower is not None else rng.random() < c["p_lower_start"]:
            q = q[:1].lower() + q[1:]
        if nopunct if nopunct is not None else rng.random() < c["p_no_final_punct"]:
            q = re.sub(r"\s*[.?]$", "", q.rstrip())
        return q

    def golo(self, q, rng):
        n_err = 2 if rng.random() < 0.3 else 1
        for _ in range(n_err):
            q = self.force(q, self._one_typo, rng)
        return q

    def _one_typo(self, q, rng):
        for _ in range(1):
            segs = segments(q)
            cands = [(k, m) for k, (quoted, t) in enumerate(segs) if not quoted
                     for m in re.finditer(r"[^\W\d_]{2,}", t)]
            if not cands:
                return q
            k, m = rng.choice(cands)
            w, kind = m.group(0), rng.choices(["telex", "slip", "join", "tone"], weights=[0.5, 0.3, 0.1, 0.1])[0]
            t = segs[k][1]
            if kind == "join":
                j = t.find(" ", m.end())
                new_t = t[:j] + t[j + 1:] if j == m.end() else None
            else:
                new_w = telex(w) if kind == "telex" else slip(w, rng) if kind == "slip" else wrong_tone(w, rng)
                new_w = new_w or slip(w, rng)
                new_t = t[:m.start()] + new_w + t[m.end():] if new_w else None
            if new_t:
                segs[k] = (False, new_t)
            q = "".join(t for _, t in segs)
        return q

    def mix(self, q, rng):
        prof = rng.choice(self.c["profiles"])       # a train question's set of phenomena
        if prof.get("vannoi") or prof.get("tienganh"):
            q = self.vannoi(q, rng, english=bool(prof.get("tienganh")), open_close=bool(prof.get("vannoi")),
                            lower=False, nopunct=False)
        if prof.get("viettat"):
            q = self.viettat(q, rng, force=False)
        if prof.get("teencode"):
            q = self.teencode(q, rng, force=False)
        if prof.get("diaphuong"):
            q, _ = self.diaphuong(q, rng, force=False)
        if prof.get("golo"):
            q = self.golo(q, rng)
        if prof.get("nodau"):
            q = self.nodau(q, rng)
        elif prof.get("daulon"):
            q = self.daulon(q, rng)
        if prof.get("lower"):
            q = q[:1].lower() + q[1:]
        if prof.get("nopunct"):
            q = re.sub(r"\s*[.?]$", "", q.rstrip())
        return q, prof


TYPES = ["nodau", "daulon", "viettat", "teencode", "diaphuong", "vannoi", "golo", "mix"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=TYPES, choices=TYPES)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--show", type=int, default=4)
    a = ap.parse_args()
    if not CALIB.exists():
        sys.exit(f"{CALIB} missing: run code/noise_calib.py first")
    nz = Noiser(json.load(open(CALIB, encoding="utf-8")))
    for t in a.types:
        d = NOISE / t
        d.mkdir(parents=True, exist_ok=True)
        for split in a.splits:
            rows = []
            for i, x in enumerate(vit_split(split, "std")):
                q = unicodedata.normalize("NFC", x["question"]).strip()
                rng = random.Random(f"v2-{t}-{split}-{i}")
                extra = {}
                if t == "mix":
                    noisy, extra["profile"] = nz.mix(q, rng)
                elif t == "diaphuong":
                    noisy, extra["region"] = nz.diaphuong(q, rng)
                else:
                    noisy = getattr(nz, t)(q, rng)
                rows.append(dict(i=i, db_id=x["db_id"], question=q, noisy=noisy, n_words=n_words(q),
                                 n_changed=changed(q, noisy), **extra))
            with open(d / f"{split}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            st = dict(version="v2", type=t, split=split, n=len(rows),
                      questions_changed=sum(r["noisy"] != r["question"] for r in rows),
                      words_changed_pct=round(100 * sum(r["n_changed"] for r in rows)
                                              / max(1, sum(len(r["question"].split()) for r in rows)), 1))
            if t == "diaphuong":
                st["regions"] = dict(Counter(r["region"] for r in rows))
            json.dump(st, open(d / f"{split}.stats.json", "w"), indent=1, ensure_ascii=False)
            print(st)
            for r in random.Random(0).sample(rows, a.show):
                print("   ", r["question"], "\n -> ", r["noisy"], "  ", r.get("region", ""))


if __name__ == "__main__":
    main()
