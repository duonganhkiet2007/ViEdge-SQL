"""
Core DAIL-SQL Pipeline for ViText2SQL:
- SQL Skeleton extraction (`sql2skeleton`) & Jaccard similarity (Gao et al., VLDB 2024).
- 6 Ablation Prompt Builders (M0..M5):
    M0_basic_0shot       : Basic Text Schema (0-shot)
    M1_cr_0shot          : Code Representation CREATE TABLE + PK/FK (0-shot)
    M2_cr_sl_0shot       : CR + Vietnamese Schema Linking (0-shot)
    M3_cr_sl_vr_0shot    : CR + Schema Linking + Cross-lingual Value Retrieval (0-shot)
    M4_dail_qmask_5shot  : M3 + 5-shot Masked Question Similarity in DAIL Organization (Phase 1 / Pre-SQL)
    M5_dail_full_5shot   : M3 + 5-shot DAIL Selection (Masked Q-Sim + Pre-SQL Skeleton >= 0.85) (Phase 2)
"""
import collections
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from src.schema_linking import VietnameseSchemaLinker
from src.value_retrieval import CrossLingualValueRetriever


def sql2skeleton(sql: str, canon_db: Optional[dict] = None) -> str:
    """
    Extract DAIL-SQL structural query skeleton by replacing table names, column names,
    string literals, and numbers with '_', and collapsing JOIN/WHERE chains.
    Faithful adaptation of DAIL-SQL utils/utils.py::sql2skeleton for Vietnamese identifiers.
    """
    if not sql:
        return "select _"
    s = sql.strip().rstrip(";").strip()

    # 1. Replace string literals with '_'
    s = re.sub(r'"[^"]*"|\'[^\']*\'', " _ ", s)
    s = s.lower()

    # 2. Remove table aliases: `from tab as t1` -> `from tab`, `t1.col` -> `col`
    alias_map = {}
    for m in re.finditer(r"\b([a-z0-9_à-ỹ]+)\s+as\s+(t\d+)\b", s):
        alias_map[m.group(2)] = m.group(1)
    s = re.sub(r"\s+as\s+t\d+\b", "", s)
    s = re.sub(r"\bt\d+\.", "", s)

    known = set()
    if canon_db:
        for t in canon_db["table_names_original"]:
            known.add(t.lower())
        for _, c in canon_db["column_names_original"][1:]:
            known.add(c.lower())

    sql_kw = {
        "select", "from", "where", "group", "by", "having", "order", "asc", "desc",
        "limit", "intersect", "union", "except", "join", "left", "inner", "outer",
        "on", "as", "and", "or", "not", "in", "between", "like", "is", "null",
        "exists", "distinct", "count", "sum", "avg", "min", "max",
        "(", ")", ",", "=", "!=", "<>", ">", "<", ">=", "<=", "+", "-", "*", "/",
    }

    toks = re.findall(r"!=|<=|>=|<>|[(),=<>+\-*/]|[a-zA-Z0-9_à-ỹ.]+", s)
    out_toks = []
    for tok in toks:
        if tok == "*":
            out_toks.append("_")
        elif tok in sql_kw:
            out_toks.append(tok)
        elif re.match(r"^-?\d+(?:\.\d+)?$", tok):
            out_toks.append("_")
        elif "." in tok:
            out_toks.append("_")
        elif tok in known or tok not in sql_kw:
            out_toks.append("_")
        else:
            out_toks.append(tok)

    sk = " ".join(out_toks)
    # Collapse JOIN ON chains (matching DAIL-SQL lines 355-375)
    sk = sk.replace("on _ = _ and _ = _", "on _ = _")
    sk = sk.replace(" on _ = _", "")
    sk = re.sub(r"_ (?:join _ ?)+", "_ ", sk)
    while "_ , _" in sk:
        sk = sk.replace("_ , _", "_")
    for op in ["=", "!=", "<>", ">", ">=", "<", "<="]:
        sk = sk.replace(f"_ {op} _", "_")
    while "where _ and _" in sk or "where _ or _" in sk:
        sk = sk.replace("where _ and _", "where _").replace("where _ or _", "where _")
    sk = re.sub(r"\s+", " ", sk).strip()
    return sk if sk else "select _"


def jaccard_similarity(sk1: str, sk2: str) -> float:
    """Bag-Jaccard similarity over skeleton tokens (exact DAIL-SQL formula)."""
    t1 = sk1.strip().split()
    t2 = sk2.strip().split()
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    c1 = collections.Counter(t1)
    c2 = collections.Counter(t2)
    inter = sum(min(c1[k], c2[k]) for k in c1 if k in c2)
    union = len(t1) + len(t2) - inter
    return float(inter) / union if union > 0 else 0.0


TYPE_SQL_MAP = {
    "number": "REAL",
    "text": "TEXT",
    "time": "TEXT",
    "boolean": "INTEGER",
    "others": "TEXT",
}


class DAILSQLViPipeline:
    def __init__(
        self,
        tables_by_id: Dict[str, dict],
        train_items: List[dict],
        schema_linker: VietnameseSchemaLinker,
        value_retriever: CrossLingualValueRetriever,
        embedder,
        skeleton_threshold: float = 0.85,
    ):
        self.tables_by_id = tables_by_id
        self.train_items = train_items
        self.schema_linker = schema_linker
        self.value_retriever = value_retriever
        self.embedder = embedder
        self.skeleton_threshold = skeleton_threshold

        # Precompute Masked Questions, Embeddings, and Gold SQL Skeletons for all 6,831 train examples (cached on disk!)
        import pickle
        cache_path = self.value_retriever.processed_dir / "train_dail_index.pkl"
        self._mask_emb_cache: Dict[str, np.ndarray] = {}
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                saved = pickle.load(f)
            self.train_masked_questions = saved["masked_questions"]
            self.train_skeletons = saved["skeletons"]
            self.train_embeddings = saved["embeddings"]
        else:
            self.train_masked_questions = []
            self.train_skeletons = []
            for item in self.train_items:
                db_id = item["db_id"]
                vr = self.value_retriever.retrieve(db_id, item["question"], use_dense=False)
                sl = self.schema_linker.link(
                    db_id,
                    item["question"],
                    external_value_spans=vr["value_spans"],
                    value_matched_cols=set(vr["col_values"].keys()),
                    use_dense=False,
                )
                self.train_masked_questions.append(f"query: {sl['masked_question']}")
                self.train_skeletons.append(sql2skeleton(item["query"], self.tables_by_id[db_id]))

            self.train_embeddings = self.embedder.encode(
                self.train_masked_questions,
                normalize_embeddings=True,
                batch_size=128,
                show_progress_bar=False,
            )
            with open(cache_path, "wb") as f:
                pickle.dump(
                    {
                        "masked_questions": self.train_masked_questions,
                        "skeletons": self.train_skeletons,
                        "embeddings": self.train_embeddings,
                    },
                    f,
                )

    def format_basic_schema(self, db_id: str) -> str:
        """M0: Basic Text Representation (non-DDL)."""
        db = self.tables_by_id[db_id]
        lines = []
        for t_idx, t_name in enumerate(db["table_names_original"]):
            cols = [c_name for ti, c_name in db["column_names_original"][1:] if ti == t_idx]
            lines.append(f"Table {t_name}, columns = [{', '.join(cols)}]")
        fks = []
        cols_all = db["column_names_original"]
        tabs_all = db["table_names_original"]
        for c1, c2 in db["foreign_keys"]:
            fks.append(f"{tabs_all[cols_all[c1][0]]}.{cols_all[c1][1]} = {tabs_all[cols_all[c2][0]]}.{cols_all[c2][1]}")
        if fks:
            lines.append(f"Foreign_keys = [{', '.join(fks)}]")
        return "\n".join(lines)

    def format_ddl_schema(
        self,
        db_id: str,
        table_filter: Optional[List[int]] = None,
        col_values: Optional[Dict[Tuple[int, int], List[str]]] = None,
    ) -> str:
        """Code Representation (CR): CREATE TABLE DDL with PK, FK, and optional cell value comments."""
        db = self.tables_by_id[db_id]
        tabs = db["table_names_original"]
        cols = db["column_names_original"]
        types = db["column_types"]
        pk_set = set(db["primary_keys"])

        selected_tabs = set(table_filter) if table_filter is not None else set(range(len(tabs)))
        fk_by_src = collections.defaultdict(list)
        for src_c, tgt_c in db["foreign_keys"]:
            if cols[src_c][0] in selected_tabs and cols[tgt_c][0] in selected_tabs:
                fk_by_src[src_c].append(tgt_c)

        blocks = []
        for t_idx in range(len(tabs)):
            if t_idx not in selected_tabs:
                continue
            t_name = tabs[t_idx]
            col_lines = []
            pks = []
            fks = []
            for c_idx in range(1, len(cols)):
                ti, c_name = cols[c_idx]
                if ti != t_idx:
                    continue
                sql_t = TYPE_SQL_MAP.get(types[c_idx], "TEXT")
                val_comment = ""
                if col_values and (t_idx, c_idx) in col_values:
                    v_fmt = ", ".join(f'"{v}"' for v in col_values[(t_idx, c_idx)])
                    val_comment = f" /* values: {v_fmt} */"
                col_lines.append(f"  {c_name} {sql_t}{val_comment}")
                if c_idx in pk_set:
                    pks.append(c_name)
                if c_idx in fk_by_src:
                    for tgt_c in fk_by_src[c_idx]:
                        tgt_t = tabs[cols[tgt_c][0]]
                        tgt_col = cols[tgt_c][1]
                        fks.append(f"  FOREIGN KEY ({c_name}) REFERENCES {tgt_t}({tgt_col})")

            constraints = []
            if pks:
                constraints.append(f"  PRIMARY KEY ({', '.join(pks)})")
            constraints.extend(fks)
            body = ",\n".join(col_lines + constraints)
            blocks.append(f"CREATE TABLE {t_name} (\n{body}\n);")
        return "\n\n".join(blocks)

    def select_dail_examples(
        self,
        masked_question: str,
        db_id: str,
        k: int = 5,
        pre_sql: Optional[str] = None,
    ) -> List[dict]:
        """
        DAIL Example Selection:
        - Phase 1 (pre_sql=None): Euclidean distance over Masked Question embeddings (EUCDISQUESTIONMASK).
        - Phase 2 (pre_sql provided): Filter by Jaccard(train_skeleton, pre_skeleton) >= threshold,
          ranked by Masked Question Euclidean distance, with exact DAIL fallback if < k match.
        """
        if masked_question in self._mask_emb_cache:
            q_emb = self._mask_emb_cache[masked_question]
        else:
            q_emb = self.embedder.encode(
                [f"query: {masked_question}"], normalize_embeddings=True, show_progress_bar=False
            )[0]
            self._mask_emb_cache[masked_question] = q_emb
        # Since vectors are L2-normalized, Euclidean distance^2 = 2 - 2 * dot_product (monotonic!)
        dists = np.linalg.norm(self.train_embeddings - q_emb, axis=1)
        order = np.argsort(dists)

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
            sim = jaccard_similarity(self.train_skeletons[idx], pre_sk)
            if sim >= self.skeleton_threshold:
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

    def build_prompt(
        self,
        item: dict,
        mode: str,
        k_shot: int = 5,
        pre_sql: Optional[str] = None,
    ) -> str:
        """
        Build prompt for one of the 6 ablation modes:
        - M0_basic_0shot
        - M1_cr_0shot
        - M2_cr_sl_0shot
        - M3_cr_sl_vr_0shot
        - M4_dail_qmask_5shot
        - M5_dail_full_5shot
        """
        db_id = item["db_id"]
        question = item["question"]
        db = self.tables_by_id[db_id]
        n_tabs = len(db["table_names_original"])

        if mode == "M0_basic_0shot":
            schema_str = self.format_basic_schema(db_id)
            return (
                "Write a valid SQLite SQL query only and with no explanation.\n"
                f"{schema_str}\n"
                f'Q: "{question}"\n'
                "SQL:"
            )

        if mode == "M1_cr_0shot":
            ddl = self.format_ddl_schema(db_id)
            return (
                "/* Given the following SQLite database schema (use exact table and column names as defined): */\n"
                f"{ddl}\n\n"
                f"/* Answer the following with a single SQLite SQL query only and no explanation: {question} */\n"
            )

        # Modes M2..M5 use Schema Linking; Modes M3..M5 also use Value Retrieval
        use_vr = mode in ("M3_cr_sl_vr_0shot", "M4_dail_qmask_5shot", "M5_dail_full_5shot")
        vr_res = self.value_retriever.retrieve(db_id, question) if use_vr else {
            "col_values": {}, "matched_hints": [], "value_spans": []
        }
        sl_res = self.schema_linker.link(
            db_id,
            question,
            external_value_spans=vr_res["value_spans"],
            value_matched_cols=set(vr_res["col_values"].keys()),
        )

        # Soft + FK-closed pruning only when DB has many tables (>= 8 tables) so recall stays near 100%
        table_filter = sl_res["linked_tables"] if n_tabs >= 8 else None
        ddl = self.format_ddl_schema(
            db_id,
            table_filter=table_filter,
            col_values=vr_res["col_values"] if use_vr else None,
        )

        extra_hints = []
        # Schema Linking Hint
        rel_tabs = [db["table_names_original"][ti] for ti in sl_res["linked_tables"]]
        rel_cols = [
            f"{db['table_names_original'][ti]}.{db['column_names_original'][ci][1]}"
            for ti, ci in sl_res["linked_cols"][:8]
        ]
        sl_line = f"/* Relevant tables: {', '.join(rel_tabs)}"
        if rel_cols:
            sl_line += f" | Relevant columns: {', '.join(rel_cols)}"
        sl_line += " */"
        extra_hints.append(sl_line)

        # Value Retrieval Hint
        if use_vr and vr_res["matched_hints"]:
            vh_parts = []
            for ti, ci, val, _ in vr_res["matched_hints"][:6]:
                t_n = db["table_names_original"][ti]
                c_n = db["column_names_original"][ci][1]
                vh_parts.append(f'{t_n}.{c_n} = "{val}"')
            extra_hints.append(f"/* Matched database cell values: {'; '.join(vh_parts)} */")

        examples_prefix = ""
        if mode in ("M4_dail_qmask_5shot", "M5_dail_full_5shot"):
            exs = self.select_dail_examples(
                sl_res["masked_question"],
                db_id=db_id,
                k=k_shot,
                pre_sql=pre_sql if mode == "M5_dail_full_5shot" else None,
            )
            ex_lines = ["/* Some SQL examples are provided based on similar problems: */"]
            for ex in exs:
                ex_lines.append(f"/* Answer the following with no explanation: {ex['question']} */\n{ex['query']}")
            examples_prefix = "\n\n".join(ex_lines) + "\n\n"

        hints_block = "\n".join(extra_hints)
        prompt = (
            f"{examples_prefix}"
            "/* Given the following SQLite database schema (use exact table and column names as defined): */\n"
            f"{ddl}\n\n"
            f"{hints_block}\n"
            f"/* Answer the following with a single SQLite SQL query only and no explanation: {question} */\n"
        )
        return prompt
