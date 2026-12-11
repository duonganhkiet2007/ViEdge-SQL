"""
New 5-Step Zero-LLM Preprocessing Pipeline for Vietnamese Text-to-SQL (Option 2):
  Step 1 (Offline): Extract DB metadata & M-Schema base (PK, FK, types, 3 sample values, concise VN descriptions).
  Step 2 (Offline): Build Column Index (BAAI/bge-m3) + 2-channel Value Index (BM25 accented/unaccented + BGE-M3 semantic).
  Step 3 (Online, no BartPho): Light tone/whitespace cleanup + Python/Regex [Hint] for numeric units & bounds.
  Step 4 (Online): 2-channel Value Grounding (BM25 + Normalized LCS accented/unaccented; BGE-M3 semantic >= 0.48).
  Step 5 & 6 (Online): Column Retrieval (Top-K BGE-M3 U Value-matched -> S_ret) + Adaptive M-Schema at 90-column threshold
                       (Soft Selection < 90 cols; Safe Hard Pruning + FK BFS >= 90 cols) + BGE-M3 DAIL 5-shot selection.
"""
import collections
import json
import pickle
import re
import sqlite3
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from src.dail_pipeline import jaccard_similarity, sql2skeleton
from src.schema_linking import (
    VI_SCHEMA_STOPWORDS,
    fk_steiner_closure,
    norm_vi_text,
    strip_accents,
    tokenize_vi_syllables,
)

# Stopwords excluded from standalone lexical/semantic value queries
VAL_QUERY_STOPWORDS = VI_SCHEMA_STOPWORDS | {
    "cho", "biết", "hiển", "thị", "tìm", "liệt", "kê", "những", "nào", "ai", "đâu",
    "khi", "gì", "sắp", "xếp", "thứ", "tự", "tăng", "giảm", "dần", "trung", "bình",
    "tổng", "cộng", "lớn", "nhỏ", "cao", "thấp", "ít", "nhiều", "bằng", "khác",
    "tất", "cả", "bao", "nhiêu", "được", "đã", "đang", "sẽ", "của", "về", "tại",
    "ở", "là", "có", "không", "và", "hoặc", "hay", "nhất", "theo", "từng", "mỗi",
}


def normalized_lcs(a: str, b: str) -> float:
    """Normalized Longest Common Subsequence similarity in [0, 1]."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    m, n = len(a), len(b)
    if m > 64 or n > 64:
        a, b = a[:64], b[:64]
        m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for ch_a in a:
        curr = [0] * (n + 1)
        for j, ch_b in enumerate(b, 1):
            if ch_a == ch_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return (2.0 * prev[n]) / (m + n)


def extract_regex_hints(question: str) -> List[str]:
    """
    Step 3 (Online, Python/Regex, no BartPho):
    Extract explicit numeric unit conversions and comparison bound hints from Vietnamese question.
    """
    q_low = norm_vi_text(question)
    hints = []

    # Numeric units: triệu / tỷ / nghìn
    for m in re.finditer(r"\b(\d+(?:[.,]\d+)?)\s*(tỷ|tỉ|triệu|nghìn|ngàn)\b", q_low):
        num_str = m.group(1).replace(",", ".")
        unit = m.group(2)
        mult = {"tỷ": 1_000_000_000, "tỉ": 1_000_000_000, "triệu": 1_000_000, "nghìn": 1_000, "ngàn": 1_000}[unit]
        try:
            val = float(num_str) * mult
            val_fmt = str(int(val)) if val.is_integer() else f"{val:.2f}"
            hints.append(f'"{m.group(0)}" = {val_fmt}')
        except Exception:
            pass

    # Explicit bound operators in Vietnamese
    bound_rules = [
        (r"\b(?:ít nhất|tối thiểu|từ)\s+(\d+(?:[.,]\d+)?)\b(?:\s+trở lên)?", ">="),
        (r"\b(?:nhiều nhất|tối đa|không quá|không vượt quá)\s+(\d+(?:[.,]\d+)?)\b", "<="),
        (r"\b(?:nhiều hơn|lớn hơn|cao hơn|trên|quá|hơn)\s+(\d+(?:[.,]\d+)?)\b", ">"),
        (r"\b(?:ít hơn|nhỏ hơn|thấp hơn|dưới|bé hơn)\s+(\d+(?:[.,]\d+)?)\b", "<"),
    ]
    seen_b = set()
    for pat, op in bound_rules:
        for m in re.finditer(pat, q_low):
            phrase = m.group(0).strip()
            num = m.group(1).replace(",", ".")
            sig = (op, num)
            if sig not in seen_b:
                seen_b.add(sig)
                hints.append(f'"{phrase}" => {op} {num}')

    return hints[:5]


def _make_col_description(raw_vi: str, en_name: str, col_type: str) -> str:
    """Concise Vietnamese description only when English/abbreviated name adds clarity."""
    r_clean = raw_vi.strip().lower()
    e_clean = en_name.strip().lower().replace("_", " ")
    if r_clean == e_clean:
        return ""
    # Provide compact disambiguation for short/coded column names (e.g., id, mã, loại, trạng thái)
    if len(r_clean.split()) <= 2 or any(k in r_clean for k in ("id", "mã", "loại", "trạng thái", "tỷ lệ")):
        return f"{raw_vi} ({en_name})"
    return raw_vi


class MSchemaPreprocessor:
    def __init__(
        self,
        processed_dir: Path,
        tables_by_id: Dict[str, dict],
        train_items: List[dict],
        embedder,
        col_prune_threshold: int = 90,
        sem_val_threshold: float = 0.48,
        skeleton_threshold: float = 0.85,
        index_subdir: str = "bge_m3_indices",
        v3_mode: bool = False,
        db_dir: Optional[Path] = None,
        idx_dir: Optional[Path] = None,
        col_desc_map: Optional[Dict[str, Dict[Tuple[str, str], str]]] = None,
        quote_identifiers: bool = False,
        index_db_ids: Optional[Set[str]] = None,
        train_index_file: str = "bge_m3_train_dail_index.pkl",
    ):
        self.processed_dir = Path(processed_dir)
        # BIRD: databases live outside processed_dir (dev_databases/<db>/<db>.sqlite) and the
        # index dir must be writable (Kaggle /kaggle/input is read-only).
        self.db_dir = Path(db_dir) if db_dir else self.processed_dir / "database"
        self.idx_dir = Path(idx_dir) if idx_dir else self.processed_dir / index_subdir
        self.idx_dir.mkdir(parents=True, exist_ok=True)
        self.v3_mode = v3_mode
        # BIRD: {db_id: {(table_lower, column_lower): description}} from database_description/*.csv
        self.col_desc_map = col_desc_map or {}
        # BIRD: wrap identifiers that are not plain [A-Za-z0-9_] in backticks when printing the schema
        self.quote_identifiers = quote_identifiers
        # BIRD: build metadata / column / value indices only for these DBs (the few-shot pool DBs are
        # present in tables_by_id only so their questions can be masked; their .sqlite files are not needed).
        self.index_db_ids = set(index_db_ids) if index_db_ids else None
        # BIRD: one index dir shared by the EN and VI few-shot pools, so the train index file is named per pool.
        self.train_index_file = train_index_file

        self.tables_by_id = tables_by_id
        self.train_items = train_items
        self.embedder = embedder
        self.col_prune_threshold = col_prune_threshold
        self.sem_val_threshold = sem_val_threshold
        self.skeleton_threshold = skeleton_threshold

        # Step 1: Offline Metadata & M-Schema Base
        self.meta_by_db: Dict[str, dict] = self._load_or_build_metadata()

        # Step 2: Offline Column Index + 2-Channel Value Index (BM25 + BGE-M3)
        self.col_index: Dict[str, dict] = self._load_or_build_column_index()
        self.val_index: Dict[str, dict] = self._load_or_build_value_index()

        # Offline DAIL Train Index (BGE-M3 Masked Questions + Gold SQL Skeletons)
        self.train_masked_questions, self.train_skeletons, self.train_embeddings = (
            self._load_or_build_train_dail_index()
        )

        self._q_emb_cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # STEP 1 (OFFLINE): Metadata & M-Schema Base
    # ------------------------------------------------------------------
    def _load_or_build_metadata(self) -> Dict[str, dict]:
        meta_path = self.idx_dir / "mschema_meta.json"
        if meta_path.exists():
            return json.load(open(meta_path, encoding="utf-8"))

        print("[Offline Step 1] Extracting M-Schema metadata (types, PK, FK, 3 sample values) for 166 DBs...", flush=True)
        meta_by_db = {}
        for db_id, db in self.tables_by_id.items():
            if self.index_db_ids is not None and db_id not in self.index_db_ids:
                continue
            db_path = self.db_dir / db_id / f"{db_id}.sqlite"
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
            cur = conn.cursor()

            pk_set = set(db["primary_keys"])
            fk_list = []
            cols_orig = db["column_names_original"]
            tabs_orig = db["table_names_original"]
            for src_c, tgt_c in db["foreign_keys"]:
                st, sc = cols_orig[src_c]
                tt, tc = cols_orig[tgt_c]
                fk_list.append([st, src_c, tt, tgt_c])

            tables_meta = []
            total_cols = 0
            for t_idx, t_name in enumerate(tabs_orig):
                raw_t = db["table_names_raw_vi"][t_idx]
                cur.execute(f'PRAGMA table_info("{t_name}")')
                pragma_types = {r[1].lower(): (r[2] or "TEXT").upper() for r in cur.fetchall()}

                t_cols = []
                for c_idx in range(1, len(cols_orig)):
                    ti, c_name = cols_orig[c_idx]
                    if ti != t_idx:
                        continue
                    total_cols += 1
                    raw_c = db["column_names_raw_vi"][c_idx][1]
                    en_c = db.get("column_names_en", cols_orig)[c_idx][1]
                    c_type = pragma_types.get(c_name.lower(), db["column_types"][c_idx].upper())
                    desc = _make_col_description(raw_c, en_c, c_type)
                    ext_desc = self.col_desc_map.get(db_id, {}).get((t_name.lower(), c_name.lower()))
                    if ext_desc:
                        desc = ext_desc

                    # 3 representative sample values (truncated to <= 40 chars)
                    samples = []
                    try:
                        cur.execute(
                            f'SELECT DISTINCT "{c_name}" FROM "{t_name}" '
                            f'WHERE "{c_name}" IS NOT NULL AND CAST("{c_name}" AS TEXT) != "" LIMIT 3'
                        )
                        for (v,) in cur.fetchall():
                            sv = str(v).strip()
                            if len(sv) > 40:
                                sv = sv[:37] + "..."
                            samples.append(sv)
                    except Exception:
                        pass

                    t_cols.append(
                        {
                            "col_idx": c_idx,
                            "name": c_name,
                            "raw_vi": raw_c,
                            "en_name": en_c,
                            "type": c_type,
                            "coarse_type": db["column_types"][c_idx],
                            "is_pk": c_idx in pk_set,
                            "desc": desc,
                            "samples": samples,
                        }
                    )
                tables_meta.append(
                    {
                        "table_idx": t_idx,
                        "name": t_name,
                        "raw_vi": raw_t,
                        "columns": t_cols,
                    }
                )
            conn.close()
            meta_by_db[db_id] = {
                "db_id": db_id,
                "num_tables": len(tables_meta),
                "num_cols": total_cols,
                "tables": tables_meta,
                "foreign_keys": fk_list,
            }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_by_db, f, ensure_ascii=False, indent=2)
        return meta_by_db

    # ------------------------------------------------------------------
    # STEP 2A (OFFLINE): Column Index (BAAI/bge-m3)
    # ------------------------------------------------------------------
    def _load_or_build_column_index(self) -> Dict[str, dict]:
        idx_path = self.idx_dir / "bge_m3_col_index.pkl"
        if idx_path.exists():
            with open(idx_path, "rb") as f:
                return pickle.load(f)

        print("[Offline Step 2A] Building BGE-M3 Column Index across all 4,503 columns...", flush=True)
        all_texts = []
        all_refs = []  # (db_id, t_idx, c_idx)
        for db_id, meta in self.meta_by_db.items():
            for tab in meta["tables"]:
                for col in tab["columns"]:
                    sample_str = ", ".join(col["samples"][:3])
                    desc_str = col["desc"] or col["raw_vi"]
                    if self.v3_mode:
                        txt = f"bảng {tab['raw_vi']}, cột {col['raw_vi']}: {desc_str}"
                    else:
                        txt = f"bảng {tab['raw_vi']}, cột {col['raw_vi']} ({col['type']}): {desc_str}"
                    if sample_str:
                        txt += f" | mẫu: [{sample_str}]"
                    all_texts.append(txt)
                    all_refs.append((db_id, tab["table_idx"], col["col_idx"]))

        embs = self.embedder.encode(
            all_texts, normalize_embeddings=True, batch_size=128, show_progress_bar=False
        )
        by_db = defaultdict(lambda: {"meta": [], "embs": []})
        for (db_id, t_idx, c_idx), emb in zip(all_refs, embs):
            by_db[db_id]["meta"].append((t_idx, c_idx))
            by_db[db_id]["embs"].append(emb)

        out = {}
        for db_id, d in by_db.items():
            out[db_id] = {"meta": d["meta"], "embs": np.asarray(d["embs"], dtype=np.float32)}

        with open(idx_path, "wb") as f:
            pickle.dump(out, f)
        return out

    # ------------------------------------------------------------------
    # STEP 2B (OFFLINE): 2-Channel Value Index (BM25 + BGE-M3)
    # ------------------------------------------------------------------
    @staticmethod
    def _bm25_tokens(s: str, strip_acc: bool = False) -> List[str]:
        s2 = strip_accents(norm_vi_text(s)) if strip_acc else norm_vi_text(s)
        toks = re.findall(r"[a-z0-9à-ỹ]+", s2)
        return toks if toks else [s2]

    def _load_or_build_value_index(self) -> Dict[str, dict]:
        idx_path = self.idx_dir / "bge_m3_val_index.pkl"
        if idx_path.exists():
            with open(idx_path, "rb") as f:
                return pickle.load(f)

        print("[Offline Step 2B] Building 2-Channel Value Index (BM25 accented/unaccented + BGE-M3)...", flush=True)
        val_index = {}
        sem_texts = []
        sem_refs = []  # (db_id, t_idx, c_idx, val_str)

        for db_id, meta in self.meta_by_db.items():
            db_path = self.db_dir / db_id / f"{db_id}.sqlite"
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
            cur = conn.cursor()

            entries = []  # (t_idx, c_idx, raw_val, norm_acc, norm_noacc, col_cardinality)
            corpus_acc = []
            corpus_noacc = []
            col_all_vals = {}

            for tab in meta["tables"]:
                t_idx = tab["table_idx"]
                t_name = tab["name"]
                for col in tab["columns"]:
                    if col["coarse_type"] not in ("text", "others", "boolean", "time"):
                        continue
                    c_idx = col["col_idx"]
                    c_name = col["name"]
                    try:
                        cur.execute(
                            f'SELECT DISTINCT "{c_name}" FROM "{t_name}" '
                            f'WHERE "{c_name}" IS NOT NULL AND CAST("{c_name}" AS TEXT) != "" LIMIT 500'
                        )
                        vals = []
                        for (v,) in cur.fetchall():
                            sv = str(v).strip()
                            if 0 < len(sv) <= 80:
                                vals.append(sv)
                    except Exception:
                        vals = []
                    if not vals:
                        continue

                    col_all_vals[(t_idx, c_idx)] = vals
                    card = len(vals)
                    for sv in vals:
                        v_acc = norm_vi_text(sv)
                        v_noacc = strip_accents(v_acc)
                        entries.append((t_idx, c_idx, sv, v_acc, v_noacc, card))
                        corpus_acc.append(self._bm25_tokens(sv, strip_acc=False))
                        corpus_noacc.append(self._bm25_tokens(sv, strip_acc=True))

                        # Semantic BGE-M3 channel: categorical/low-cardinality columns (<= 150 unique vals, len <= 50)
                        if card <= 150 and len(sv) <= 50:
                            if self.v3_mode and len(sv) >= 3 and not sv.isdigit():
                                # V3: pure value embedding avoids column-name dilution (keeps cos('Giáo sư','Professor')~0.81)
                                sem_texts.append(sv)
                            else:
                                sem_texts.append(f"{col['raw_vi']}: {sv}")
                            sem_refs.append((db_id, t_idx, c_idx, sv))

            conn.close()
            bm25_acc = BM25Okapi(corpus_acc) if corpus_acc else None
            bm25_noacc = BM25Okapi(corpus_noacc) if corpus_noacc else None
            val_index[db_id] = {
                "entries": entries,
                "bm25_acc": bm25_acc,
                "bm25_noacc": bm25_noacc,
                "col_all_vals": col_all_vals,
                "sem_meta": [],
                "sem_embs": None,
            }

        print(f"  Encoding {len(sem_texts)} categorical cell values with BGE-M3...", flush=True)
        if sem_texts:
            sem_embs = self.embedder.encode(
                sem_texts, normalize_embeddings=True, batch_size=256, show_progress_bar=False
            )
            grouped = defaultdict(lambda: {"meta": [], "embs": []})
            for (db_id, t_idx, c_idx, sv), emb in zip(sem_refs, sem_embs):
                grouped[db_id]["meta"].append((t_idx, c_idx, sv))
                grouped[db_id]["embs"].append(emb)
            for db_id, g in grouped.items():
                val_index[db_id]["sem_meta"] = g["meta"]
                val_index[db_id]["sem_embs"] = np.asarray(g["embs"], dtype=np.float32)

        with open(idx_path, "wb") as f:
            pickle.dump(val_index, f)
        return val_index

    # ------------------------------------------------------------------
    # OFFLINE DAIL TRAIN INDEX (BGE-M3 Masked Questions + SQL Skeletons)
    # ------------------------------------------------------------------
    def _quick_mask_question(self, db_id: str, question: str) -> str:
        """Fast lexical schema + number/quote masking for 6,831 train items (consistent with test)."""
        db = self.tables_by_id[db_id]
        q_toks = tokenize_vi_syllables(question)
        q_noacc = [strip_accents(t) for t in q_toks]
        n = len(q_toks)

        val_ids = set()
        for i, tok in enumerate(q_toks):
            if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
                val_ids.add(i)
            elif re.match(r"^\d+(?:\.\d+)?$", tok):
                val_ids.add(i)

        schema_phrases = set()
        for rt in db["table_names_raw_vi"]:
            schema_phrases.add(tuple(tokenize_vi_syllables(rt)))
        for _, rc in db["column_names_raw_vi"][1:]:
            schema_phrases.add(tuple(tokenize_vi_syllables(rc)))
        schema_noacc = {tuple(strip_accents(x) for x in p) for p in schema_phrases}

        schema_ids = set()
        for length in range(min(6, n), 0, -1):
            for s in range(0, n - length + 1):
                e = s + length
                if any(i in schema_ids or i in val_ids for i in range(s, e)):
                    continue
                span = tuple(q_toks[s:e])
                if all(w in VI_SCHEMA_STOPWORDS for w in span):
                    continue
                if span in schema_phrases or (length >= 2 and tuple(q_noacc[s:e]) in schema_noacc):
                    for i in range(s, e):
                        schema_ids.add(i)

        out = []
        for i, tok in enumerate(q_toks):
            tag = "<unk>" if i in val_ids else ("<mask>" if i in schema_ids else tok)
            if tag in ("<mask>", "<unk>") and out and out[-1] == tag:
                continue
            out.append(tag)
        return " ".join(out)

    def _load_or_build_train_dail_index(self):
        idx_path = self.idx_dir / self.train_index_file
        if idx_path.exists():
            with open(idx_path, "rb") as f:
                d = pickle.load(f)
            return d["masked_questions"], d["skeletons"], d["embeddings"]

        print("[Offline DAIL] Encoding 6,831 Train Masked Questions with BGE-M3...", flush=True)
        masked_qs = [self._quick_mask_question(it["db_id"], it["question"]) for it in self.train_items]
        skeletons = [sql2skeleton(it["query"], self.tables_by_id[it["db_id"]]) for it in self.train_items]
        embs = self.embedder.encode(
            masked_qs, normalize_embeddings=True, batch_size=128, show_progress_bar=False
        ).astype(np.float32)

        with open(idx_path, "wb") as f:
            pickle.dump({"masked_questions": masked_qs, "skeletons": skeletons, "embeddings": embs}, f)
        return masked_qs, skeletons, embs

    def prewarm_queries(self, texts: List[str]):
        missing = [t for t in set(texts) if t not in self._q_emb_cache]
        if missing:
            embs = self.embedder.encode(
                missing, normalize_embeddings=True, batch_size=128, show_progress_bar=False
            )
            for t, e in zip(missing, embs):
                self._q_emb_cache[t] = e.astype(np.float32)

    def _encode_cached(self, text: str) -> np.ndarray:
        if text not in self._q_emb_cache:
            self._q_emb_cache[text] = self.embedder.encode(
                [text], normalize_embeddings=True, show_progress_bar=False
            )[0].astype(np.float32)
        return self._q_emb_cache[text]

    # ------------------------------------------------------------------
    # STEP 4 (ONLINE): 2-Channel Value Grounding (BM25+LCS & BGE-M3)
    # ------------------------------------------------------------------
    def ground_values(self, db_id: str, question: str) -> Tuple[Dict[Tuple[int, int], List[str]], List[Tuple[int, int, str, float]]]:
        vidx = self.val_index.get(db_id)
        if not vidx or not vidx["entries"]:
            return {}, []

        entries = vidx["entries"]
        bm25_acc = vidx["bm25_acc"]
        bm25_noacc = vidx["bm25_noacc"]

        q_toks = tokenize_vi_syllables(question)
        quoted = [
            (a or b).strip()
            for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
            if (a or b).strip()
        ]

        # Build informative n-grams (1..4 words) + quoted spans
        ngrams_acc = []
        ngrams_noacc = []
        seen_ng = set()
        for qr in quoted:
            qa = norm_vi_text(qr)
            if qa not in seen_ng:
                seen_ng.add(qa)
                ngrams_acc.append((qa, True))
                ngrams_noacc.append((strip_accents(qa), True))

        clean_toks = [t for t in q_toks if re.match(r"^[a-zA-Z0-9_à-ỹ]+$", t)]
        n_ct = len(clean_toks)
        for length in range(1, min(5, n_ct + 1)):
            for i in range(0, n_ct - length + 1):
                span = clean_toks[i : i + length]
                if all(w in VAL_QUERY_STOPWORDS for w in span):
                    continue
                if length == 1 and (len(span[0]) < 2 or span[0].isdigit()):
                    continue
                ng = " ".join(span)
                if ng not in seen_ng:
                    seen_ng.add(ng)
                    ngrams_acc.append((ng, False))
                    ngrams_noacc.append((strip_accents(ng), False))

        scored_hits: Dict[Tuple[int, int, str], float] = {}

        # --- Channel 1: Lexical (BM25 pre-filter + Normalized LCS accented & unaccented) ---
        cand_ids = set()
        q_bm25_acc = self._bm25_tokens(question, strip_acc=False)
        q_bm25_noacc = self._bm25_tokens(question, strip_acc=True)
        if bm25_acc is not None:
            sc_a = bm25_acc.get_scores(q_bm25_acc)
            top_a = np.argsort(-sc_a)[:25]
            for idx in top_a:
                if sc_a[idx] > 0:
                    cand_ids.add(int(idx))
        if bm25_noacc is not None:
            sc_n = bm25_noacc.get_scores(q_bm25_noacc)
            top_n = np.argsort(-sc_n)[:25]
            for idx in top_n:
                if sc_n[idx] > 0:
                    cand_ids.add(int(idx))

        for idx in cand_ids:
            t_idx, c_idx, raw_v, v_acc, v_noacc, card = entries[idx]
            if len(v_noacc) <= 1 and card > 5:
                continue
            best_lcs = 0.0
            for (ng_a, is_q), (ng_n, _) in zip(ngrams_acc, ngrams_noacc):
                # Prefer accented match (weight 1.0), fallback unaccented (weight 0.94)
                l_acc = normalized_lcs(ng_a, v_acc)
                l_noacc = normalized_lcs(ng_n, v_noacc) * 0.94
                # Substring boost for quoted phrases (e.g. 'Moulin' in 'Moulin Rouge')
                if is_q and len(ng_n) >= 3 and (ng_n in v_noacc or v_noacc in ng_n):
                    l_acc = max(l_acc, 0.92)
                s = max(l_acc, l_noacc)
                if s > best_lcs:
                    best_lcs = s
            # Strict lexical threshold so random partial word overlaps don't pollute
            if best_lcs >= 0.78:
                scored_hits[(t_idx, c_idx, raw_v)] = max(
                    scored_hits.get((t_idx, c_idx, raw_v), 0.0), 1.0 + best_lcs
                )

        # --- Channel 2: Semantic (BGE-M3 on categorical Value Index, threshold >= 0.48) ---
        sem_embs = vidx.get("sem_embs")
        sem_meta = vidx.get("sem_meta")
        if sem_embs is not None and len(sem_meta) > 0:
            # Query with full question + quoted spans + informative 2-3 word phrases first, then 1-word
            sem_queries = [question] + quoted
            if self.v3_mode:
                multi_grams = [ng_a for ng_a, is_q in ngrams_acc if not is_q and 2 <= len(ng_a.split()) <= 3]
                uni_grams = [ng_a for ng_a, is_q in ngrams_acc if not is_q and len(ng_a.split()) == 1]
                for ng_a in multi_grams + uni_grams:
                    if len(sem_queries) >= 20:
                        break
                    sem_queries.append(ng_a)
            else:
                for ng_a, is_q in ngrams_acc:
                    if not is_q and len(ng_a.split()) <= 2 and len(sem_queries) < 12:
                        sem_queries.append(ng_a)
            self.prewarm_queries(sem_queries)
            q_mat = np.stack([self._encode_cached(q) for q in sem_queries], axis=0)
            sims = np.max(np.dot(sem_embs, q_mat.T), axis=1)
            top_k = np.argsort(-sims)[:10]
            for idx_k in top_k:
                sim = float(sims[idx_k])
                if sim >= self.sem_val_threshold:
                    t_idx, c_idx, raw_v = sem_meta[idx_k]
                    scored_hits[(t_idx, c_idx, raw_v)] = max(
                        scored_hits.get((t_idx, c_idx, raw_v), 0.0), sim
                    )

        ranked = sorted(scored_hits.items(), key=lambda x: -x[1])
        col_values: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        matched_hints = []
        for (t_idx, c_idx, raw_v), sc in ranked[:12]:
            if len(col_values[(t_idx, c_idx)]) < 3 and raw_v not in col_values[(t_idx, c_idx)]:
                col_values[(t_idx, c_idx)].append(raw_v)
                matched_hints.append((t_idx, c_idx, raw_v, round(sc, 3)))

        # For binary/tiny enum cols (2..4 values), include sibling values so model sees exact enum set
        for (t_idx, c_idx), v_list in list(col_values.items()):
            all_v = vidx["col_all_vals"].get((t_idx, c_idx), [])
            if 1 < len(all_v) <= 4:
                for ov in all_v:
                    if ov not in v_list and len(v_list) < 3:
                        v_list.append(ov)

        return dict(col_values), matched_hints

    # ------------------------------------------------------------------
    # STEP 5 & 6 (ONLINE): Column Retrieval S_ret + Adaptive M-Schema (90-col threshold)
    # ------------------------------------------------------------------
    def retrieve_columns(
        self,
        db_id: str,
        question: str,
        value_matched_cols: Set[Tuple[int, int]],
        top_k: int,
    ) -> Set[Tuple[int, int]]:
        cidx = self.col_index[db_id]
        q_emb = self._encode_cached(question)
        sims = np.dot(cidx["embs"], q_emb)
        order = np.argsort(-sims)[:top_k]
        s_ret = set(value_matched_cols)
        for idx in order:
            s_ret.add(cidx["meta"][int(idx)])
        return s_ret

    def format_adaptive_mschema(
        self,
        db_id: str,
        s_ret: Set[Tuple[int, int]],
        col_values: Dict[Tuple[int, int], List[str]],
    ) -> str:
        """
        Adaptive M-Schema branching at 90 columns:
        - < 90 cols (Soft Selection): keep 100% tables/columns/types/PK/FK;
          expand VN description + 3 sample/matched values ONLY for columns in S_ret.
        - >= 90 cols (Safe Hard Pruning): keep S_ret columns + FK-graph BFS bridge tables & PK/FK cols.
        """
        meta = self.meta_by_db[db_id]
        db = self.tables_by_id[db_id]
        is_large = meta["num_cols"] >= self.col_prune_threshold

        keep_tables: Set[int]
        keep_cols: Set[Tuple[int, int]]

        if not is_large:
            keep_tables = set(range(meta["num_tables"]))
            keep_cols = {(t["table_idx"], c["col_idx"]) for t in meta["tables"] for c in t["columns"]}
        else:
            seed_tables = {ti for ti, _ in s_ret}
            if not seed_tables:
                seed_tables = set(range(meta["num_tables"]))
            keep_tables = fk_steiner_closure(seed_tables, db)
            keep_cols = set(s_ret)
            # Always keep all PKs and FKs of kept tables to prevent broken JOINs
            for t in meta["tables"]:
                if t["table_idx"] in keep_tables:
                    for c in t["columns"]:
                        if c["is_pk"]:
                            keep_cols.add((t["table_idx"], c["col_idx"]))
            for st, sc, tt, tc in meta["foreign_keys"]:
                if st in keep_tables and tt in keep_tables:
                    keep_cols.add((st, sc))
                    keep_cols.add((tt, tc))

        qi = self.qident
        lines = [f"【DB_ID】 {db_id}", "【Schema】"]
        for t in meta["tables"]:
            t_idx = t["table_idx"]
            if t_idx not in keep_tables:
                continue
            lines.append(f"# Table: {qi(t['name'])}")
            col_strs = []
            for c in t["columns"]:
                c_idx = c["col_idx"]
                if (t_idx, c_idx) not in keep_cols:
                    continue
                in_sret = (t_idx, c_idx) in s_ret
                all_v = self.val_index.get(db_id, {}).get("col_all_vals", {}).get((t_idx, c_idx), [])
                is_small_enum = (not is_large) and self.v3_mode and (1 < len(all_v) <= 5)
                parts = [f"{qi(c['name'])}:{c['type']}"]
                if c["is_pk"]:
                    parts.append("Primary Key")
                if in_sret or is_small_enum:
                    if c["desc"] and c["desc"] != c["name"]:
                        parts.append(c["desc"])
                    vals_to_show = col_values.get((t_idx, c_idx)) or (all_v[:3] if is_small_enum else c["samples"][:3])
                    if vals_to_show:
                        v_fmt = ", ".join(f'"{v}"' for v in vals_to_show[:3])
                        parts.append(f"Examples: [{v_fmt}]")
                col_strs.append("  (" + ", ".join(parts) + ")")
            lines.append("[\n" + ",\n".join(col_strs) + "\n]")

        # Foreign keys among kept tables
        fk_lines = []
        tabs_orig = db["table_names_original"]
        cols_orig = db["column_names_original"]
        for st, sc, tt, tc in meta["foreign_keys"]:
            if st in keep_tables and tt in keep_tables:
                fk_lines.append(
                    f"{qi(tabs_orig[st])}.{qi(cols_orig[sc][1])} = {qi(tabs_orig[tt])}.{qi(cols_orig[tc][1])}"
                )
        if fk_lines:
            lines.append("【Foreign keys】")
            lines.extend(fk_lines)

        return "\n".join(lines)

    def qident(self, name: str) -> str:
        """BIRD: backtick identifiers with spaces/parentheses/hyphens so the model copies a valid form."""
        if self.quote_identifiers and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            return f"`{name}`"
        return name

    def format_adaptive_ddl(
        self,
        db_id: str,
        s_ret: Set[Tuple[int, int]],
        col_values: Dict[Tuple[int, int], List[str]],
    ) -> str:
        """
        Adaptive CREATE TABLE DDL branching at 90 columns (exact same selection logic as M-Schema):
        - < 90 cols (Soft Selection): keep 100% tables/columns/types/PK/FK;
          attach inline SQL comments (-- desc | Examples: [...]) ONLY for columns in S_ret.
        - >= 90 cols (Safe Hard Pruning): keep S_ret columns + FK-graph BFS bridge tables & PK/FK cols.
        """
        meta = self.meta_by_db[db_id]
        db = self.tables_by_id[db_id]
        is_large = meta["num_cols"] >= self.col_prune_threshold

        if not is_large:
            keep_tables = set(range(meta["num_tables"]))
            keep_cols = {(t["table_idx"], c["col_idx"]) for t in meta["tables"] for c in t["columns"]}
        else:
            seed_tables = {ti for ti, _ in s_ret}
            if not seed_tables:
                seed_tables = set(range(meta["num_tables"]))
            keep_tables = fk_steiner_closure(seed_tables, db)
            keep_cols = set(s_ret)
            for t in meta["tables"]:
                if t["table_idx"] in keep_tables:
                    for c in t["columns"]:
                        if c["is_pk"]:
                            keep_cols.add((t["table_idx"], c["col_idx"]))
            for st, sc, tt, tc in meta["foreign_keys"]:
                if st in keep_tables and tt in keep_tables:
                    keep_cols.add((st, sc))
                    keep_cols.add((tt, tc))

        tabs_orig = db["table_names_original"]
        cols_orig = db["column_names_original"]
        fks_by_table = defaultdict(list)
        for st, sc, tt, tc in meta["foreign_keys"]:
            if st in keep_tables and tt in keep_tables:
                fks_by_table[st].append((cols_orig[sc][1], tabs_orig[tt], cols_orig[tc][1]))

        ddl_blocks = []
        for t in meta["tables"]:
            t_idx = t["table_idx"]
            if t_idx not in keep_tables:
                continue
            pks = [c["name"] for c in t["columns"] if c["is_pk"] and (t_idx, c["col_idx"]) in keep_cols]
            body_lines = []
            for c in t["columns"]:
                c_idx = c["col_idx"]
                if (t_idx, c_idx) not in keep_cols:
                    continue
                col_def = f"    {c['name']} {c['type']}"
                if len(pks) == 1 and c["is_pk"]:
                    col_def += " PRIMARY KEY"
                comment_parts = []
                if (t_idx, c_idx) in s_ret:
                    if c["desc"] and c["desc"] != c["name"]:
                        comment_parts.append(c["desc"])
                    vals_to_show = col_values.get((t_idx, c_idx)) or c["samples"][:3]
                    if vals_to_show:
                        v_fmt = ", ".join(f'"{v}"' for v in vals_to_show[:3])
                        comment_parts.append(f"Examples: [{v_fmt}]")
                body_lines.append((col_def, " | ".join(comment_parts)))

            if len(pks) > 1:
                body_lines.append((f"    PRIMARY KEY ({', '.join(pks)})", ""))
            for src_col, tgt_tab, tgt_col in fks_by_table.get(t_idx, []):
                body_lines.append((f"    FOREIGN KEY ({src_col}) REFERENCES {tgt_tab}({tgt_col})", ""))

            rendered = [f"CREATE TABLE {t['name']} ("]
            for i, (line_sql, comment) in enumerate(body_lines):
                comma = "," if i < len(body_lines) - 1 else ""
                if comment:
                    rendered.append(f"{line_sql}{comma} -- {comment}")
                else:
                    rendered.append(f"{line_sql}{comma}")
            rendered.append(");")
            ddl_blocks.append("\n".join(rendered))

        return "\n\n".join(ddl_blocks)

    # ------------------------------------------------------------------
    # BGE-M3 DAIL 5-SHOT EXAMPLE SELECTION (OPTION 2)
    # ------------------------------------------------------------------
    def select_dail_examples_bge(
        self,
        db_id: str,
        question: str,
        k: int = 5,
        pre_sql: Optional[str] = None,
    ) -> List[dict]:
        masked_q = self._quick_mask_question(db_id, question)
        q_emb = self._encode_cached(masked_q)
        # Cosine similarity (L2-normalized) == descending dot product == ascending Euclidean distance
        sims = np.dot(self.train_embeddings, q_emb)
        order = np.argsort(-sims)

        if pre_sql is None:
            picked = []
            for idx in order:
                if self.train_items[idx]["db_id"] == db_id:
                    continue
                picked.append(self.train_items[idx])
                if len(picked) >= k:
                    break
            return picked

        pre_sk = sql2skeleton(pre_sql, self.tables_by_id[db_id])
        picked = []
        picked_ids = set()
        for idx in order:
            if self.train_items[idx]["db_id"] == db_id:
                continue
            if jaccard_similarity(self.train_skeletons[idx], pre_sk) >= self.skeleton_threshold:
                picked.append(self.train_items[idx])
                picked_ids.add(int(idx))
                if len(picked) >= k:
                    break

        if len(picked) < k:
            for idx in order:
                if int(idx) in picked_ids or self.train_items[idx]["db_id"] == db_id:
                    continue
                picked.append(self.train_items[idx])
                if len(picked) >= k:
                    break
        return picked

    # ------------------------------------------------------------------
    # FINAL PROMPT ASSEMBLY (P1: 0-shot | P2: Full BGE-M3 DAIL 5-shot)
    # ------------------------------------------------------------------
    def build_prompt(
        self,
        item: dict,
        mode: str,
        k_shot: int = 5,
        pre_sql: Optional[str] = None,
        schema_format: str = "mschema",
        strict_sys_prompt: bool = False,
    ) -> str:
        db_id = item["db_id"]
        question = item["question"].strip()
        meta = self.meta_by_db[db_id]
        db = self.tables_by_id[db_id]

        # Step 3: [Hint] (Python/Regex, no BartPho)
        hints = extract_regex_hints(question)

        # Step 4: 2-channel Value Grounding
        col_values, matched_hints = self.ground_values(db_id, question)

        # Step 5: Column Retrieval -> S_ret
        top_k = 28 if meta["num_cols"] >= self.col_prune_threshold else 15
        s_ret = self.retrieve_columns(db_id, question, set(col_values.keys()), top_k=top_k)

        # Step 6: Adaptive Schema (M-Schema or CREATE TABLE DDL)
        if schema_format == "ddl":
            schema_str = self.format_adaptive_ddl(db_id, s_ret, col_values)
            schema_header = "/* Dưới đây là cấu trúc CSDL SQLite (sử dụng chính xác tên bảng và tên cột đã khai báo): */\n"
        else:
            schema_str = self.format_adaptive_mschema(db_id, s_ret, col_values)
            schema_header = "/* Dưới đây là cấu trúc CSDL SQLite ở định dạng M-Schema (sử dụng chính xác tên bảng và tên cột đã khai báo): */\n"

        blocks = []
        if mode in ("P2_mschema_dail_5shot", "P2_mschema_qmask_5shot"):
            exs = self.select_dail_examples_bge(db_id, question, k=k_shot, pre_sql=pre_sql)
            ex_lines = ["/* Một số ví dụ câu hỏi và câu lệnh SQLite SQL tương tự: */"]
            for ex in exs:
                ex_lines.append(f"/* Câu hỏi: {ex['question']} */\n{ex['query']}")
            blocks.append("\n\n".join(ex_lines))

        blocks.append(schema_header + schema_str)

        # Explicit matched cell values block
        if col_values:
            val_lines = []
            tabs_orig = db["table_names_original"]
            cols_orig = db["column_names_original"]
            for (ti, ci), vals in list(col_values.items())[:8]:
                v_fmt = ", ".join(f"'{v}'" for v in vals[:3])
                val_lines.append(f"  {tabs_orig[ti]}.{cols_orig[ci][1]} = [{v_fmt}]")
            blocks.append("[Value Grounding]\n" + "\n".join(val_lines))

        if hints:
            blocks.append("[Hint]\n" + "\n".join(f"- {h}" for h in hints))

        if strict_sys_prompt:
            blocks.append(
                f"/* Hãy viết duy nhất MỘT câu truy vấn SQLite SQL hợp lệ và bọc trong khối ```sql ... ``` để trả lời câu hỏi sau: */\n"
                f"Câu hỏi: {question}\nSQL:"
            )
        else:
            blocks.append(
                f"/* Hãy viết duy nhất MỘT câu truy vấn SQLite SQL hợp lệ (không giải thích, không markdown) để trả lời câu hỏi sau: */\n"
                f"Câu hỏi: {question}\nSQL:"
            )
        return "\n\n".join(blocks)
