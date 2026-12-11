"""
Vietnamese Schema Linking & Question Masking for ViText2SQL (DAIL-SQL adaptation).
Combines:
1. Vietnamese syllable n-gram exact & partial matching (with tone normalization & accent-stripped fallback).
2. Dense semantic column scoring (multilingual-e5-base on CPU).
3. Foreign-key Steiner closure to preserve multi-hop JOIN paths.
4. Question Masking (<mask> for schema spans, <unk> for value/number spans) for DAIL example selection.
"""
import re
import unicodedata
from collections import deque
from typing import Dict, List, Set, Tuple

import numpy as np

# Uninformative single syllables in Vietnamese schema names that should NOT trigger standalone partial matches
VI_SCHEMA_STOPWORDS = {
    "id", "mã", "số", "tên", "loại", "ngày", "năm", "tháng", "của", "các", "có", "cho",
    "trong", "với", "là", "và", "hoặc", "hay", "không", "tất", "cả", "bao", "nhiêu",
    "mỗi", "từng", "theo", "từ", "đến", "trên", "dưới", "hơn", "nhất", "lượng", "chi",
    "tiết", "thông", "tin", "danh", "sách", "bảng", "cột", "một", "hai", "ba", "người",
}


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def norm_vi_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower().strip())
    # Standardize common tone placement variants (khoá/khóa, hoà/hòa, thuỷ/thủy, etc.)
    repl = {
        "óa": "oá", "òa": "oà", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
        "óe": "oé", "òe": "oè", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
        "úy": "uý", "ùy": "uỳ", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    return s


def tokenize_vi_syllables(text: str) -> List[str]:
    text = norm_vi_text(text)
    # Split punctuation cleanly while keeping words/numbers intact
    toks = re.findall(r'"[^"]*"|\'[^\']*\'|\d+(?:\.\d+)?|[a-zA-Z0-9_à-ỹ]+|[^\s\w]', text)
    return [t for t in toks if t.strip()]


def fk_steiner_closure(seed_tables: Set[int], canon_db: dict) -> Set[int]:
    """Ensure all seed tables are connected through shortest paths on the FK graph."""
    n_tabs = len(canon_db["table_names_original"])
    if len(seed_tables) <= 1 or n_tabs <= 2:
        return set(seed_tables)

    adj = {i: set() for i in range(n_tabs)}
    cols = canon_db["column_names_original"]
    for c1, c2 in canon_db["foreign_keys"]:
        t1, t2 = cols[c1][0], cols[c2][0]
        if t1 != t2 and t1 >= 0 and t2 >= 0:
            adj[t1].add(t2)
            adj[t2].add(t1)

    closed = set(seed_tables)
    seed_list = sorted(seed_tables)

    def shortest_path(src: int, dst: int) -> List[int]:
        q = deque([[src]])
        visited = {src}
        while q:
            path = q.popleft()
            u = path[-1]
            if u == dst:
                return path
            for v in sorted(adj[u]):
                if v not in visited:
                    visited.add(v)
                    q.append(path + [v])
        return []

    for i in range(len(seed_list)):
        for j in range(i + 1, len(seed_list)):
            p = shortest_path(seed_list[i], seed_list[j])
            closed.update(p)
    return closed


class VietnameseSchemaLinker:
    def __init__(self, tables_by_id: Dict[str, dict], embedder=None):
        self.tables_by_id = tables_by_id
        self.embedder = embedder  # Optional SentenceTransformer (e.g. multilingual-e5-base)
        self._db_Lex = {}
        self._db_dense = {}
        self._q_emb_cache: Dict[str, np.ndarray] = {}
        self._prepare_lexical()

    def prewarm_queries(self, questions: List[str]):
        if self.embedder is None:
            return
        missing = [q for q in set(questions) if q not in self._q_emb_cache]
        if missing:
            embs = self.embedder.encode(
                [f"query: {q}" for q in missing],
                normalize_embeddings=True,
                batch_size=128,
                show_progress_bar=False,
            )
            for q, e in zip(missing, embs):
                self._q_emb_cache[q] = e

    def _prepare_lexical(self):
        for db_id, db in self.tables_by_id.items():
            tab_phrases = []
            for t_idx, raw_t in enumerate(db["table_names_raw_vi"]):
                toks = tokenize_vi_syllables(raw_t)
                tab_phrases.append((t_idx, toks, [strip_accents(x) for x in toks]))

            col_phrases = []
            for c_idx in range(1, len(db["column_names_raw_vi"])):
                t_idx, raw_c = db["column_names_raw_vi"][c_idx]
                toks = tokenize_vi_syllables(raw_c)
                # Also strip leading 'id '/'mã '/'tên '/'số ' core concept for high-recall partial match
                core_toks = [t for t in toks if t not in VI_SCHEMA_STOPWORDS]
                col_phrases.append((c_idx, t_idx, toks, [strip_accents(x) for x in toks], core_toks))

            self._db_Lex[db_id] = (tab_phrases, col_phrases)

    def _get_dense_index(self, db_id: str):
        if self.embedder is None:
            return None
        if db_id in self._db_dense:
            return self._db_dense[db_id]
        db = self.tables_by_id[db_id]
        passages = []
        meta = []
        for c_idx in range(1, len(db["column_names_raw_vi"])):
            t_idx, raw_c = db["column_names_raw_vi"][c_idx]
            raw_t = db["table_names_raw_vi"][t_idx]
            en_c = db.get("column_names_en", db["column_names_original"])[c_idx][1]
            passages.append(f"passage: bảng {raw_t} , cột {raw_c} ({en_c})")
            meta.append((t_idx, c_idx))
        embs = self.embedder.encode(passages, normalize_embeddings=True, show_progress_bar=False)
        self._db_dense[db_id] = (embs, meta)
        return self._db_dense[db_id]

    def link(
        self,
        db_id: str,
        question: str,
        external_value_spans: List[Tuple[int, int]] = None,
        value_matched_cols: Set[Tuple[int, int]] = None,
        use_dense: bool = True,
    ) -> dict:
        """
        Perform Vietnamese schema linking + question masking.
        Returns:
          - q_toks: list of normalized syllables
          - linked_tables: sorted list of relevant table indices (with FK closure)
          - linked_cols: list of (t_idx, c_idx) top relevant columns
          - masked_question: question with schema -> <mask> and values/numbers -> <unk>
        """
        db = self.tables_by_id[db_id]
        tab_phrases, col_phrases = self._db_Lex[db_id]
        q_toks = tokenize_vi_syllables(question)
        q_noacc = [strip_accents(t) for t in q_toks]
        n = len(q_toks)

        # 1. Detect value/number/quoted spans for <unk>
        val_token_ids = set()
        for i, tok in enumerate(q_toks):
            if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
                val_token_ids.add(i)
            elif re.match(r"^\d+(?:\.\d+)?$", tok):
                val_token_ids.add(i)
        if external_value_spans:
            for s, e in external_value_spans:
                for i in range(max(0, s), min(n, e)):
                    val_token_ids.add(i)

        # 2. Exact & Partial N-gram Schema Matching (longest span first)
        candidate_spans = []  # (score, length, start, end, kind, t_idx, c_idx)
        for length in range(min(6, n), 0, -1):
            for start in range(0, n - length + 1):
                end = start + length
                span = q_toks[start:end]
                # Skip punctuation or pure stopwords
                if any(not re.match(r"^[a-zA-Z0-9_à-ỹ]+$", w) for w in span):
                    continue
                if all(w in VI_SCHEMA_STOPWORDS for w in span):
                    continue
                span_noacc = q_noacc[start:end]

                # Match tables
                for t_idx, t_toks, t_noacc in tab_phrases:
                    if span == t_toks:
                        candidate_spans.append((4.0, length, start, end, "TEM", t_idx, -1))
                    elif length >= 2 and span_noacc == t_noacc:
                        candidate_spans.append((3.5, length, start, end, "TEM_NOACC", t_idx, -1))
                    elif length >= 2 and self._is_subseq(span, t_toks):
                        candidate_spans.append((2.5, length, start, end, "TPM", t_idx, -1))

                # Match columns
                for c_idx, t_idx, c_toks, c_noacc, core_toks in col_phrases:
                    if span == c_toks:
                        candidate_spans.append((4.0, length, start, end, "CEM", t_idx, c_idx))
                    elif length >= 2 and span_noacc == c_noacc:
                        candidate_spans.append((3.5, length, start, end, "CEM_NOACC", t_idx, c_idx))
                    elif core_toks and len(core_toks) >= 1 and span == core_toks and len(span[0]) >= 3:
                        candidate_spans.append((2.8, length, start, end, "CCORE", t_idx, c_idx))
                    elif length >= 2 and self._is_subseq(span, c_toks):
                        candidate_spans.append((2.2, length, start, end, "CPM", t_idx, c_idx))

        # Sort by priority score & span length
        candidate_spans.sort(key=lambda x: (-x[0], -x[1], x[2]))

        schema_mask_ids = set()
        matched_tables = set()
        col_scores = {}  # (t_idx, c_idx) -> score

        for score, length, start, end, kind, t_idx, c_idx in candidate_spans:
            # Record table/col relevance even if overlapping, if score is strong
            if score >= 2.5:
                matched_tables.add(t_idx)
                if c_idx > 0:
                    col_scores[(t_idx, c_idx)] = max(col_scores.get((t_idx, c_idx), 0.0), score)
            # Non-overlapping mask assignment for question masking
            if not any(i in schema_mask_ids or i in val_token_ids for i in range(start, end)):
                if score >= 2.5:
                    for i in range(start, end):
                        schema_mask_ids.add(i)
                    matched_tables.add(t_idx)
                    if c_idx > 0:
                        col_scores[(t_idx, c_idx)] = max(col_scores.get((t_idx, c_idx), 0.0), score)

        # Include tables/cols from cell-value matches
        if value_matched_cols:
            for t_idx, c_idx in value_matched_cols:
                matched_tables.add(t_idx)
                col_scores[(t_idx, c_idx)] = max(col_scores.get((t_idx, c_idx), 0.0), 3.2)

        # 3. Dense Semantic Boost (helps synonyms like "trẻ tuổi nhất" -> cột "tuổi", "lương" -> "mức_lương")
        dense_idx = self._get_dense_index(db_id) if use_dense else None
        if dense_idx is not None:
            col_embs, meta = dense_idx
            if question in self._q_emb_cache:
                q_emb = self._q_emb_cache[question]
            else:
                q_emb = self.embedder.encode([f"query: {question}"], normalize_embeddings=True, show_progress_bar=False)[0]
                self._q_emb_cache[question] = q_emb
            sims = np.dot(col_embs, q_emb)
            top_k_idx = np.argsort(-sims)[:6]
            for idx_k in top_k_idx:
                sim = float(sims[idx_k])
                if sim >= 0.80 or (not matched_tables and sim >= 0.72):
                    t_idx, c_idx = meta[idx_k]
                    matched_tables.add(t_idx)
                    col_scores[(t_idx, c_idx)] = max(col_scores.get((t_idx, c_idx), 0.0), sim * 3.0)

        if not matched_tables:
            matched_tables = set(range(len(db["table_names_original"])))

        # 4. FK Steiner Closure so multi-table JOIN chains stay connected
        linked_tables = sorted(fk_steiner_closure(matched_tables, db))

        # Ranked linked columns
        ranked_cols = sorted(col_scores.items(), key=lambda x: -x[1])
        linked_cols = [k for k, _ in ranked_cols[:12]]

        # 5. Construct Masked Question (collapse consecutive <mask> or <unk> tokens cleanly)
        masked_toks = []
        for i, tok in enumerate(q_toks):
            if i in val_token_ids:
                tag = "<unk>"
            elif i in schema_mask_ids:
                tag = "<mask>"
            else:
                tag = tok
            if tag in ("<mask>", "<unk>") and masked_toks and masked_toks[-1] == tag:
                continue
            masked_toks.append(tag)

        return {
            "q_toks": q_toks,
            "linked_tables": linked_tables,
            "linked_cols": linked_cols,
            "masked_question": " ".join(masked_toks),
        }

    @staticmethod
    def _is_subseq(sub: List[str], full: List[str]) -> bool:
        L = len(sub)
        for i in range(len(full) - L + 1):
            if full[i : i + L] == sub:
                return True
        return False
