"""
Cross-lingual Value Retrieval (Vietnamese Question <-> English/Numeric SQLite Cell Values)
for ViText2SQL.
Strictly zero data leakage: bilingual value cues are induced ONLY from train.json!
"""
import math
import pickle
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from src.schema_linking import VI_SCHEMA_STOPWORDS, norm_vi_text, strip_accents, tokenize_vi_syllables

VI_QUESTION_STOPWORDS = VI_SCHEMA_STOPWORDS | {
    "cho", "biết", "hiển", "thị", "tìm", "liệt", "kê", "những", "nào", "ai", "đâu",
    "khi", "gì", "sắp", "xếp", "thứ", "tự", "tăng", "giảm", "dần", "trung", "bình",
    "tổng", "cộng", "lớn", "nhỏ", "cao", "thấp", "ít", "nhiều", "bằng", "khác",
}


class CrossLingualValueRetriever:
    def __init__(
        self,
        processed_dir: Path,
        tables_by_id: Dict[str, dict],
        train_items: List[dict],
        embedder=None,
    ):
        self.processed_dir = Path(processed_dir)
        self.db_dir = self.processed_dir / "database"
        self.tables_by_id = tables_by_id
        self.embedder = embedder

        self.db_values: Dict[str, Dict[Tuple[int, int], List[str]]] = {}
        self.db_inv_index: Dict[str, Dict[str, List[Tuple[int, int, str]]]] = {}
        self.vi2en_lexicon: Dict[str, List[Tuple[str, float]]] = {}
        self._categorical_embs: Dict[str, Tuple[np.ndarray, List[Tuple[int, int, str]]]] = {}
        self._q_emb_cache: Dict[str, np.ndarray] = {}

        self._load_or_build_db_values()
        self._build_inverted_index()
        self._build_train_bilingual_lexicon(train_items)

    def _build_inverted_index(self):
        """Build O(1) hash lookup from lowercase value / word tokens to (t_idx, c_idx, raw_val)."""
        for db_id, col_map in self.db_values.items():
            inv = defaultdict(list)
            for (t_idx, c_idx), vals in col_map.items():
                n_vals = len(vals)
                for v in vals:
                    v_low = v.lower().strip()
                    if not v_low:
                        continue
                    if len(v_low) > 1 or n_vals <= 5:
                        inv[v_low].append((t_idx, c_idx, v))
            self.db_inv_index[db_id] = dict(inv)

    def _load_or_build_db_values(self):
        cache_path = self.processed_dir / "db_value_index.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                self.db_values = pickle.load(f)
            return

        for db_id, db in self.tables_by_id.items():
            db_path = self.db_dir / db_id / f"{db_id}.sqlite"
            if not db_path.exists():
                continue
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            col_map = {}
            for c_idx in range(1, len(db["column_names_original"])):
                c_type = db["column_types"][c_idx]
                if c_type not in ("text", "others", "boolean", "time"):
                    continue
                t_idx, c_name = db["column_names_original"][c_idx]
                t_name = db["table_names_original"][t_idx]
                try:
                    cur.execute(
                        f'SELECT DISTINCT "{c_name}" FROM "{t_name}" '
                        f'WHERE "{c_name}" IS NOT NULL AND "{c_name}" != "" LIMIT 500'
                    )
                    vals = []
                    for (v,) in cur.fetchall():
                        sv = str(v).strip()
                        if 0 < len(sv) <= 80:
                            vals.append(sv)
                    if vals:
                        col_map[(t_idx, c_idx)] = vals
                except Exception:
                    continue
            conn.close()
            self.db_values[db_id] = col_map

        with open(cache_path, "wb") as f:
            pickle.dump(self.db_values, f)

    def _build_train_bilingual_lexicon(self, train_items: List[dict]):
        """
        Induce (Vietnamese n-gram -> English literal value) associations ONLY from train.json
        using PMI-weighted co-occurrence. Zero access to dev or test!
        """
        vi_counts = Counter()
        en_counts = Counter()
        pair_counts = Counter()
        n_docs = 0

        for item in train_items:
            lits = re.findall(r'"([^"]+)"|\'([^\']+)\'', item["query"])
            en_vals = set()
            for a, b in lits:
                v = (a or b).strip().strip("%")
                if 1 <= len(v) <= 40 and not v.isdigit():
                    en_vals.add(v.lower())
            if not en_vals:
                continue

            n_docs += 1
            q_toks = [
                t for t in tokenize_vi_syllables(item["question"])
                if re.match(r"^[a-zA-Zà-ỹ]+$", t) and t not in VI_QUESTION_STOPWORDS
            ]
            ngrams = set(q_toks)
            for i in range(len(q_toks) - 1):
                ngrams.add(f"{q_toks[i]} {q_toks[i+1]}")

            for ng in ngrams:
                vi_counts[ng] += 1
                for ev in en_vals:
                    pair_counts[(ng, ev)] += 1
            for ev in en_vals:
                en_counts[ev] += 1

        lex = defaultdict(list)
        for (ng, ev), c_pair in pair_counts.items():
            if c_pair < 2:
                continue
            p_cond = c_pair / vi_counts[ng]
            pmi = math.log((c_pair * max(1, n_docs)) / (vi_counts[ng] * en_counts[ev]))
            score = p_cond * pmi
            if p_cond >= 0.15 and pmi >= 1.5:
                lex[ng].append((ev, round(score, 3)))

        for ng in lex:
            lex[ng].sort(key=lambda x: -x[1])
            self.vi2en_lexicon[ng] = lex[ng][:5]

    def _get_categorical_embs(self, db_id: str):
        if self.embedder is None:
            return None
        if db_id in self._categorical_embs:
            return self._categorical_embs[db_id]

        col_map = self.db_values.get(db_id, {})
        texts = []
        meta = []
        for (t_idx, c_idx), vals in col_map.items():
            # Focus dense cross-lingual matching on categorical/short-list columns (<= 60 unique values)
            if len(vals) <= 60:
                raw_c = self.tables_by_id[db_id]["column_names_raw_vi"][c_idx][1]
                for v in vals:
                    texts.append(f"passage: {raw_c} = {v}")
                    meta.append((t_idx, c_idx, v))

        if not texts:
            self._categorical_embs[db_id] = None
            return None

        embs = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self._categorical_embs[db_id] = (embs, meta)
        return self._categorical_embs[db_id]

    def retrieve(self, db_id: str, question: str, use_dense: bool = True) -> dict:
        """
        Retrieve matching cell values from <db_id>.sqlite for a Vietnamese question.
        Returns:
          - col_values: Dict[(t_idx, c_idx), List[str]] (top matched values per column)
          - matched_hints: List[Tuple[int, int, str, float]] sorted by relevance
          - value_spans: List[Tuple[int, int]] token spans in question matched to values
        """
        col_map = self.db_values.get(db_id, {})
        if not col_map:
            return {"col_values": {}, "matched_hints": [], "value_spans": []}

        q_norm = norm_vi_text(question)
        q_noacc = strip_accents(q_norm)
        q_toks = tokenize_vi_syllables(question)

        # Extract explicit quoted strings in question (e.g. ' Đặt hàng ' or 'Moulin')
        quoted_raw = [
            (a or b).strip()
            for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
            if (a or b).strip()
        ]

        # Candidate English strings suggested by Train Bilingual Lexicon
        lex_en_targets: Dict[str, Tuple[float, Tuple[int, int]]] = {}
        for i, tok in enumerate(q_toks):
            if tok in self.vi2en_lexicon:
                for ev, sc in self.vi2en_lexicon[tok]:
                    if ev not in lex_en_targets or sc > lex_en_targets[ev][0]:
                        lex_en_targets[ev] = (sc, (i, i + 1))
            if i + 1 < len(q_toks):
                bg = f"{tok} {q_toks[i+1]}"
                if bg in self.vi2en_lexicon:
                    for ev, sc in self.vi2en_lexicon[bg]:
                        if ev not in lex_en_targets or sc > lex_en_targets[ev][0]:
                            lex_en_targets[ev] = (sc, (i, i + 2))

        scored_hits: Dict[Tuple[int, int, str], float] = {}
        value_spans: List[Tuple[int, int]] = []
        inv = self.db_inv_index.get(db_id, {})

        # 1. O(1) Inverted Hash Lookup for Direct N-grams (1..4 words), Quoted Spans, and Bilingual Lexicon
        q_noacc_toks = [strip_accents(t) for t in q_toks]
        n_toks = len(q_noacc_toks)
        for length in range(1, min(5, n_toks + 1)):
            for s_i in range(0, n_toks - length + 1):
                cand = " ".join(q_noacc_toks[s_i : s_i + length])
                if len(cand) >= 2 and cand in inv:
                    for t_idx, c_idx, v in inv[cand]:
                        scored_hits[(t_idx, c_idx, v)] = max(scored_hits.get((t_idx, c_idx, v), 0.0), 5.0)
                    value_spans.append((s_i, s_i + length))

        # (b) Quoted span exact or substring match
        if quoted_raw:
            for qr in quoted_raw:
                qr_low = qr.lower()
                if qr_low in inv:
                    for t_idx, c_idx, v in inv[qr_low]:
                        scored_hits[(t_idx, c_idx, v)] = max(scored_hits.get((t_idx, c_idx, v), 0.0), 5.5)
                elif len(qr_low) >= 3:
                    for v_low, entries in inv.items():
                        if qr_low in v_low or (len(v_low) >= 3 and v_low in qr_low):
                            for t_idx, c_idx, v in entries:
                                scored_hits[(t_idx, c_idx, v)] = max(scored_hits.get((t_idx, c_idx, v), 0.0), 5.2)

        # (c) Train Bilingual Lexicon O(1) lookup
        for ev, (sc, sp) in lex_en_targets.items():
            if ev in inv:
                for t_idx, c_idx, v in inv[ev]:
                    scored_hits[(t_idx, c_idx, v)] = max(scored_hits.get((t_idx, c_idx, v), 0.0), 3.5 + min(1.5, sc))
                value_spans.append(sp)

        # 2. Cross-lingual Dense Embedding Match on Categorical Columns (catches unseen translations like 'Đặt hàng' -> 'Order')
        cat_idx = self._get_categorical_embs(db_id) if use_dense else None
        if cat_idx is not None:
            embs, meta = cat_idx
            queries = [question] + quoted_raw
            missing = [q for q in queries if q not in self._q_emb_cache]
            if missing:
                new_embs = self.embedder.encode(
                    [f"query: {q}" for q in missing], normalize_embeddings=True, show_progress_bar=False
                )
                for q, e in zip(missing, new_embs):
                    self._q_emb_cache[q] = e
            q_embs = np.stack([self._q_emb_cache[q] for q in queries], axis=0)
            sims = np.max(np.dot(embs, q_embs.T), axis=1)
            top_indices = np.argsort(-sims)[:8]
            for idx_k in top_indices:
                sim = float(sims[idx_k])
                if sim >= 0.81:
                    t_idx, c_idx, v = meta[idx_k]
                    scored_hits[(t_idx, c_idx, v)] = max(scored_hits.get((t_idx, c_idx, v), 0.0), sim * 4.0)

        # Group top values per column + also attach 1-2 sibling enum values for small categorical columns
        ranked = sorted(scored_hits.items(), key=lambda x: -x[1])
        col_values: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        matched_hints = []

        for (t_idx, c_idx, v), sc in ranked[:10]:
            if len(col_values[(t_idx, c_idx)]) < 3 and v not in col_values[(t_idx, c_idx)]:
                col_values[(t_idx, c_idx)].append(v)
                matched_hints.append((t_idx, c_idx, v, round(sc, 2)))

        # For binary/small enum columns that got hit (e.g. giới_tính), include up to 1 other enum value for clarity
        for (t_idx, c_idx), v_list in list(col_values.items()):
            all_v = col_map.get((t_idx, c_idx), [])
            if 1 < len(all_v) <= 4:
                for ov in all_v:
                    if ov not in v_list and len(v_list) < 3:
                        v_list.append(ov)

        return {
            "col_values": dict(col_values),
            "matched_hints": matched_hints,
            "value_spans": value_spans,
        }
