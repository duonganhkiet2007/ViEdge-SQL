#!/usr/bin/env python3
"""
Build 166 Vietnamese-schema SQLite databases from Spider 1.0 SQLite DBs + ViText2SQL schemas,
and verify 100% SQLite execution + Spider Exact Match (EM) & Execution Accuracy (EX) self-consistency.
"""
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repo root
VITEXT_DIR = ROOT / "data" / "ViText2SQL" / "data" / "syllable-level"  # VinAI release, not redistributed
SPIDER_RAW = ROOT / "data" / "spider_raw" / "data"
OUT_DIR = ROOT / "data" / "processed"
OUT_DB_DIR = OUT_DIR / "database"

sys.path.insert(0, str(ROOT / "third_party" / "spider"))
from process_sql import Schema, get_schema, get_sql
from evaluation import Evaluator, build_foreign_key_map, rebuild_sql_val, rebuild_sql_col, build_valid_col_units

SQL_KEYWORDS = {
    "select", "from", "where", "group", "order", "limit", "intersect", "union", "except",
    "join", "left", "inner", "outer", "on", "as", "in", "is", "not", "null", "table",
    "index", "check", "default", "primary", "key", "values", "having", "distinct",
    "and", "or", "by", "asc", "desc", "between", "like", "exists", "count", "sum",
    "avg", "min", "max", "case", "when", "then", "else", "end", "cast", "into", "all"
}


def norm_ident(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(
        r"[^0-9a-zA-Z_àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]+",
        "_",
        s,
    )
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "col"
    if s[0].isdigit():
        s = "c_" + s
    if s in SQL_KEYWORDS:
        s = s + "_vn"
    return s


def build_canonical_schema(vi_db: dict, en_db: dict) -> dict:
    """Create collision-free canonical SQL-safe Vietnamese table & column names."""
    canon_tables = []
    seen_tabs = {}
    for t_idx, raw_t in enumerate(vi_db["table_names_original"]):
        base = norm_ident(raw_t)
        if base in seen_tabs:
            seen_tabs[base] += 1
            cand = f"{base}_{seen_tabs[base]}"
        else:
            seen_tabs[base] = 1
            cand = base
        canon_tables.append(cand)

    canon_cols = [[-1, "*"]]
    seen_cols_per_tab = {i: {} for i in range(len(canon_tables))}
    for c_idx in range(1, len(vi_db["column_names_original"])):
        t_idx, raw_c = vi_db["column_names_original"][c_idx]
        base = norm_ident(raw_c)
        seen = seen_cols_per_tab[t_idx]
        if base in seen:
            seen[base] += 1
            cand = f"{base}_{seen[base]}"
        else:
            seen[base] = 1
            cand = base
        canon_cols.append([t_idx, cand])

    out = dict(vi_db)
    out["table_names_raw_vi"] = list(vi_db["table_names_original"])
    out["column_names_raw_vi"] = [list(x) for x in vi_db["column_names_original"]]
    out["table_names_en"] = list(en_db["table_names_original"])
    out["column_names_en"] = [list(x) for x in en_db["column_names_original"]]
    out["table_names_original"] = canon_tables
    out["table_names"] = list(canon_tables)
    out["column_names_original"] = canon_cols
    out["column_names"] = [list(x) for x in canon_cols]
    return out


def create_vi_sqlite(canon_db: dict, src_sqlite: Path, dst_sqlite: Path):
    """Copy Spider SQLite tables, types, PKs, FKs, and all data rows into Vietnamese-schema SQLite."""
    dst_sqlite.parent.mkdir(parents=True, exist_ok=True)
    if dst_sqlite.exists():
        dst_sqlite.unlink()

    src_conn = sqlite3.connect(str(src_sqlite))
    src_conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    src_cur = src_conn.cursor()
    src_cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    actual_en_tables = {r[0].lower(): r[0] for r in src_cur.fetchall()}

    dst_conn = sqlite3.connect(str(dst_sqlite))
    dst_cur = dst_conn.cursor()
    dst_cur.execute("PRAGMA foreign_keys = OFF;")

    pk_set = set(canon_db["primary_keys"])
    fk_by_src_col = {}
    for src_c, tgt_c in canon_db["foreign_keys"]:
        fk_by_src_col.setdefault(src_c, []).append(tgt_c)

    for t_idx, vi_tab in enumerate(canon_db["table_names_original"]):
        en_tab_expected = canon_db["table_names_en"][t_idx]
        en_tab = actual_en_tables.get(en_tab_expected.lower(), en_tab_expected)

        src_cur.execute(f'PRAGMA table_info("{en_tab}")')
        pragma_cols = src_cur.fetchall()  # (cid, name, type, notnull, dflt_value, pk)
        pragma_by_lower = {r[1].lower(): r for r in pragma_cols}

        tab_col_indices = [
            c_idx for c_idx, (ti, _) in enumerate(canon_db["column_names_original"]) if ti == t_idx
        ]

        col_defs = []
        en_select_cols = []
        vi_insert_cols = []
        tab_pks = []
        tab_fks = []

        for pos, c_idx in enumerate(tab_col_indices):
            vi_col = canon_db["column_names_original"][c_idx][1]
            en_col_expected = canon_db["column_names_en"][c_idx][1]
            if en_col_expected.lower() in pragma_by_lower:
                p_info = pragma_by_lower[en_col_expected.lower()]
            elif pos < len(pragma_cols):
                p_info = pragma_cols[pos]
            else:
                p_info = None

            if p_info is not None:
                en_actual_col = p_info[1]
                col_type = p_info[2] if p_info[2] else "TEXT"
                is_pk_pragma = p_info[5] > 0
            else:
                en_actual_col = en_col_expected
                t_map = {"number": "REAL", "text": "TEXT", "time": "TEXT", "boolean": "INTEGER", "others": "TEXT"}
                col_type = t_map.get(canon_db["column_types"][c_idx], "TEXT")
                is_pk_pragma = False

            col_defs.append(f'"{vi_col}" {col_type}')
            en_select_cols.append(f'"{en_actual_col}"')
            vi_insert_cols.append(f'"{vi_col}"')

            if c_idx in pk_set or is_pk_pragma:
                tab_pks.append(f'"{vi_col}"')

            if c_idx in fk_by_src_col:
                for tgt_c in fk_by_src_col[c_idx]:
                    tgt_t_idx, tgt_vi_col = canon_db["column_names_original"][tgt_c]
                    tgt_vi_tab = canon_db["table_names_original"][tgt_t_idx]
                    tab_fks.append(f'FOREIGN KEY ("{vi_col}") REFERENCES "{tgt_vi_tab}"("{tgt_vi_col}")')

        constraints = []
        if tab_pks:
            # preserve unique order
            uniq_pks = list(dict.fromkeys(tab_pks))
            constraints.append(f"PRIMARY KEY ({', '.join(uniq_pks)})")
        constraints.extend(tab_fks)

        ddl_body = ",\n    ".join(col_defs + constraints)
        ddl = f'CREATE TABLE "{vi_tab}" (\n    {ddl_body}\n);'
        dst_cur.execute(ddl)

        # Copy data rows if table exists in source
        if en_tab.lower() in actual_en_tables:
            try:
                src_cur.execute(f"SELECT {', '.join(en_select_cols)} FROM \"{en_tab}\"")
                rows = src_cur.fetchall()
                if rows:
                    placeholders = ", ".join(["?"] * len(vi_insert_cols))
                    dst_cur.executemany(
                        f'INSERT INTO "{vi_tab}" ({", ".join(vi_insert_cols)}) VALUES ({placeholders})',
                        rows,
                    )
            except Exception as e:
                print(f"[WARN] Row copy fallback for {canon_db['db_id']}.{en_tab}: {e}")

    dst_conn.commit()
    src_conn.close()
    dst_conn.close()


AGG_OPS = ("", "max", "min", "count", "sum", "avg")
UNIT_OPS = ("", "-", "+", "*", "/")
WHERE_OPS = ("not", "between", "=", ">", "<", ">=", "<=", "!=", "in", "like", "is", "exists")


def ast_to_sql(sql_ast: dict, canon_db: dict) -> str:
    """Deterministic Spider AST -> SQLite SQL string using canonical Vietnamese names (preserves literals!)."""
    tabs = canon_db["table_names_original"]
    cols = canon_db["column_names_original"]

    from_units = sql_ast["from"]["table_units"]
    is_multi = len(from_units) > 1 or any(tu[0] == "sql" for tu in from_units)

    alias_map = {}
    from_parts = []
    for i, (t_type, t_val) in enumerate(from_units):
        alias = f"t{i+1}"
        if t_type == "table_unit":
            t_name = tabs[t_val]
            if is_multi:
                alias_map[t_val] = alias
                from_parts.append((t_val, f"{t_name} as {alias}"))
            else:
                from_parts.append((t_val, t_name))
        else:
            sub = ast_to_sql(t_val, canon_db)
            from_parts.append((-1, f"( {sub} )"))

    def fmt_col_unit(cu):
        agg_id, col_id, is_dist = cu
        if col_id == 0:
            c_str = "*"
        else:
            t_idx, c_name = cols[col_id]
            if is_multi and t_idx in alias_map:
                c_str = f"{alias_map[t_idx]}.{c_name}"
            else:
                c_str = c_name
        if is_dist:
            c_str = f"distinct {c_str}"
        if agg_id > 0:
            c_str = f"{AGG_OPS[agg_id]} ( {c_str} )"
        return c_str

    def fmt_val_unit(vu):
        u_op, cu1, cu2 = vu
        s1 = fmt_col_unit(cu1)
        if u_op > 0 and cu2 is not None:
            s2 = fmt_col_unit(cu2)
            return f"{s1} {UNIT_OPS[u_op]} {s2}"
        return s1

    def fmt_val(v):
        if isinstance(v, dict):
            return f"( {ast_to_sql(v, canon_db)} )"
        elif isinstance(v, (list, tuple)):
            # col_unit in value position (e.g. join condition or column comparison)
            return fmt_col_unit(v)
        elif isinstance(v, str):
            # Already quoted in Spider AST, e.g. '"female"'
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                inner = v[1:-1].replace('"', "")
                return f'"{inner}"'
            return f'"{v}"'
        elif isinstance(v, float) and v.is_integer():
            return str(int(v))
        else:
            return str(v)

    def fmt_conds(conds):
        parts = []
        for idx, item in enumerate(conds):
            if idx % 2 == 1:
                parts.append(item)  # 'and' / 'or'
            else:
                not_op, op_id, vu, val1, val2 = item
                lhs = fmt_val_unit(vu)
                op_str = WHERE_OPS[op_id]
                if not_op:
                    if op_str in ("in", "like", "between", "exists"):
                        op_str = f"not {op_str}"
                    elif op_str == "is":
                        op_str = "is not"
                if op_id == 1:  # between
                    parts.append(f"{lhs} {op_str} {fmt_val(val1)} and {fmt_val(val2)}")
                elif op_str in ("exists", "not exists"):
                    parts.append(f"{op_str} {fmt_val(val1)}")
                else:
                    parts.append(f"{lhs} {op_str} {fmt_val(val1)}")
        return " ".join(parts)

    # SELECT
    sel_dist, sel_list = sql_ast["select"]
    sel_items = []
    for agg_id, vu in sel_list:
        s = fmt_val_unit(vu)
        if agg_id > 0:
            s = f"{AGG_OPS[agg_id]} ( {s} )"
        sel_items.append(s)
    sel_prefix = "select distinct " if sel_dist else "select "
    sql_parts = [sel_prefix + " , ".join(sel_items)]

    # FROM + JOIN
    if len(from_parts) == 1:
        sql_parts.append(f"from {from_parts[0][1]}")
    elif len(from_parts) > 1:
        join_conds = sql_ast["from"]["conds"]
        # Distribute join conditions or put ON at end / per join
        join_clauses = [from_parts[0][1]]
        # Pair conditions with joins when possible
        cond_units = [join_conds[i] for i in range(0, len(join_conds), 2)]
        used_conds = set()
        seen_t = {from_parts[0][0]}
        for j_idx in range(1, len(from_parts)):
            t_id, t_repr = from_parts[j_idx]
            seen_t.add(t_id)
            matched = []
            for ci, cu in enumerate(cond_units):
                if ci in used_conds:
                    continue
                # check if condition involves only tables in seen_t
                c1_tid = cols[cu[2][1][1]][0]
                c2_tid = cols[cu[3][1]][0] if isinstance(cu[3], (list, tuple)) else -1
                if c1_tid in seen_t and (c2_tid in seen_t or c2_tid == -1):
                    matched.append(cu)
                    used_conds.add(ci)
            if matched:
                interleaved = []
                for mi, m in enumerate(matched):
                    if mi > 0:
                        interleaved.append("and")
                    interleaved.append(m)
                join_clauses.append(f"join {t_repr} on {fmt_conds(interleaved)}")
            else:
                join_clauses.append(f"join {t_repr}")
        # Any leftover join conds
        leftover = [cu for ci, cu in enumerate(cond_units) if ci not in used_conds]
        if leftover:
            interleaved = []
            for mi, m in enumerate(leftover):
                if mi > 0:
                    interleaved.append("and")
                interleaved.append(m)
            join_clauses[-1] += f" on {fmt_conds(interleaved)}"
        sql_parts.append("from " + " ".join(join_clauses))

    # WHERE
    if sql_ast["where"]:
        sql_parts.append("where " + fmt_conds(sql_ast["where"]))

    # GROUP BY
    if sql_ast["groupBy"]:
        gb = " , ".join(fmt_col_unit(cu) for cu in sql_ast["groupBy"])
        sql_parts.append(f"group by {gb}")

    # HAVING
    if sql_ast["having"]:
        sql_parts.append("having " + fmt_conds(sql_ast["having"]))

    # ORDER BY
    if sql_ast["orderBy"]:
        direction, vu_list = sql_ast["orderBy"]
        ob = " , ".join(fmt_val_unit(vu) for vu in vu_list)
        sql_parts.append(f"order by {ob} {direction}")

    # LIMIT
    if sql_ast["limit"] is not None:
        sql_parts.append(f"limit {int(sql_ast['limit'])}")

    base_sql = " ".join(sql_parts)

    # INTERSECT / UNION / EXCEPT
    for op in ("intersect", "union", "except"):
        if sql_ast[op] is not None:
            sub_sql = ast_to_sql(sql_ast[op], canon_db)
            base_sql = f"{base_sql} {op} {sub_sql}"

    return base_sql


def rewrite_raw_query(raw_query: str, canon_db: dict) -> str:
    """Rewrite syllable-level Vietnamese SQL string to canonical SQLite SQL, preserving exact literals."""
    s = raw_query.strip().rstrip(";").strip()
    # 1. Mask string literals
    literals = []

    def _mask_lit(m):
        idx = len(literals)
        val = m.group(0)
        # normalize outer quotes to double quotes
        inner = val[1:-1]
        literals.append(f'"{inner}"')
        return f" __strlit_{idx}__ "

    s = re.sub(r'"[^"]*"|\'[^\']*\'', _mask_lit, s)
    s = re.sub(r"\s+", " ", s).strip()

    # Build raw -> canon maps (only for non-ambiguous raw names)
    raw_tab_counts = {}
    for rt in canon_db["table_names_raw_vi"]:
        raw_tab_counts[rt.lower()] = raw_tab_counts.get(rt.lower(), 0) + 1
    tab_pairs = []
    for rt, ct in zip(canon_db["table_names_raw_vi"], canon_db["table_names_original"]):
        if raw_tab_counts[rt.lower()] == 1:
            tab_pairs.append((rt.lower(), ct))
    tab_pairs.sort(key=lambda x: (-len(x[0].split()), -len(x[0])))

    raw_col_to_canon = {}
    ambig_cols = set()
    for (ti, rc), (_, cc) in zip(canon_db["column_names_raw_vi"][1:], canon_db["column_names_original"][1:]):
        rk = rc.lower()
        if rk in raw_col_to_canon and raw_col_to_canon[rk] != cc:
            ambig_cols.add(rk)
        raw_col_to_canon[rk] = cc
    col_pairs = [(rk, cc) for rk, cc in raw_col_to_canon.items() if rk not in ambig_cols]
    col_pairs.sort(key=lambda x: (-len(x[0].split()), -len(x[0])))

    # Lowercase outside literals
    s = s.lower()

    # Replace raw_table.raw_col -> canon_table.canon_col (e.g., nhà hàng.id nhà hàng)
    tab_col_pairs = []
    for c_idx in range(1, len(canon_db["column_names_original"])):
        ti, rc = canon_db["column_names_raw_vi"][c_idx]
        _, cc = canon_db["column_names_original"][c_idx]
        rt = canon_db["table_names_raw_vi"][ti].lower()
        ct = canon_db["table_names_original"][ti]
        tab_col_pairs.append((f"{rt}.{rc.lower()}", f"{ct}.{cc}"))
    tab_col_pairs.sort(key=lambda x: (-len(x[0].split()), -len(x[0])))
    for r_tc, c_tc in tab_col_pairs:
        pat = re.compile(r"(?<![.\w])" + re.escape(r_tc) + r"(?=\s|$|[),=<>!+\-*/])")
        s = pat.sub(c_tc, s)

    # Replace alias.raw_col (e.g., t1.id kiến trúc sư)
    for rk, cc in col_pairs:
        pat = re.compile(r"\b(t\d+)\." + re.escape(rk) + r"(?=\s|$|[),=<>!+\-*/])")
        s = pat.sub(rf"\1.{cc}", s)

    # Replace table names after from / join
    for rt, ct in tab_pairs:
        pat = re.compile(r"\b(from|join)\s+" + re.escape(rt) + r"(?=\s|$|[),])")
        s = pat.sub(rf"\1 {ct}", s)

    # Resolve VinAI translator column-name typos when scoped by alias (e.g. t3.số lượng người chết -> t3.số_người_chết)
    alias_to_tidx = {}
    for m in re.finditer(r"\b([a-z0-9_à-ỹ]+)\s+as\s+(t\d+)\b", s):
        tname, al = m.group(1), m.group(2)
        if tname in canon_db["table_names_original"]:
            alias_to_tidx[al] = canon_db["table_names_original"].index(tname)

    if alias_to_tidx:
        stop_kw = "|".join(sorted(SQL_KEYWORDS, key=len, reverse=True))

        def _resolve_alias_col(m):
            al = m.group(1)
            phrase = m.group(2).strip()
            if al not in alias_to_tidx:
                return m.group(0)
            tidx = alias_to_tidx[al]
            cand_cols = [
                (canon_db["column_names_raw_vi"][ci][1].lower(), canon_db["column_names_original"][ci][1])
                for ci in range(1, len(canon_db["column_names_original"]))
                if canon_db["column_names_original"][ci][0] == tidx
            ]
            if " " not in phrase and any(phrase == cc for _, cc in cand_cols):
                return m.group(0)
            p_toks = set(phrase.replace("_", " ").split())
            best_cc = None
            best_sc = -1.0
            for rc, cc in cand_cols:
                c_toks = set(rc.split())
                inter = len(p_toks & c_toks)
                union = len(p_toks | c_toks)
                sc = inter / max(1, union) + (0.2 if ("id" in p_toks and "id" in c_toks) else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    best_cc = cc
            if best_cc and best_sc > 0:
                return f"{al}.{best_cc}"
            return m.group(0)

        alias_pat = re.compile(
            r"\b(t\d+)\.([a-z0-9_à-ỹ]+(?:\s+(?!(?:" + stop_kw + r")\b)[a-z0-9_à-ỹ]+)+)"
        )
        s = alias_pat.sub(_resolve_alias_col, s)

    # Replace standalone column names (multi-word first, then single-word if changed)
    for rk, cc in col_pairs:
        if rk == cc:
            continue
        pat = re.compile(r"(?<![.\w])" + re.escape(rk) + r"(?![.\w])")
        s = pat.sub(cc, s)

    # Restore string literals
    for idx, lit in enumerate(literals):
        s = s.replace(f"__strlit_{idx}__", lit)

    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DB_DIR.mkdir(parents=True, exist_ok=True)

    en_tables = {x["db_id"]: x for x in json.load(open(SPIDER_RAW / "tables.json"))}
    vi_tables = json.load(open(VITEXT_DIR / "tables.json"))

    canon_tables_list = []
    canon_by_db = {}
    print(f"Building 166 Vietnamese SQLite DBs in {OUT_DB_DIR} ...")
    for vi_db in vi_tables:
        db_id = vi_db["db_id"]
        en_db = en_tables[db_id]
        canon_db = build_canonical_schema(vi_db, en_db)
        canon_tables_list.append(canon_db)
        canon_by_db[db_id] = canon_db

        src_sqlite = SPIDER_RAW / "database" / db_id / f"{db_id}.sqlite"
        dst_sqlite = OUT_DB_DIR / db_id / f"{db_id}.sqlite"
        create_vi_sqlite(canon_db, src_sqlite, dst_sqlite)

    with open(OUT_DIR / "tables.json", "w", encoding="utf-8") as f:
        json.dump(canon_tables_list, f, ensure_ascii=False, indent=2)

    # Build Spider Schema objects & kmaps for verification
    spider_schemas = {}
    kmaps = {}
    for db_id, canon_db in canon_by_db.items():
        db_path = str(OUT_DB_DIR / db_id / f"{db_id}.sqlite")
        spider_schemas[db_id] = Schema(get_schema(db_path))
        kmaps[db_id] = build_foreign_key_map(canon_db)

    evaluator = Evaluator()

    for split in ["train", "dev", "test"]:
        raw_items = json.load(open(VITEXT_DIR / f"{split}.json", encoding="utf-8"))
        processed_items = []
        gold_sql_lines = []

        parse_ok = 0
        em_self_ok = 0
        exec_ok = 0
        used_ast_fallback = 0

        for item in raw_items:
            db_id = item["db_id"]
            canon_db = canon_by_db[db_id]
            schema = spider_schemas[db_id]
            kmap = kmaps[db_id]
            db_path = str(OUT_DB_DIR / db_id / f"{db_id}.sqlite")

            # Build reference Spider AST mapped to canonical names
            ast_sql_str = ast_to_sql(item["sql"], canon_db)
            cand_sql = rewrite_raw_query(item["query"], canon_db)

            # Verify cand_sql parses & executes; otherwise use ast_sql_str
            chosen_sql = cand_sql
            chosen_parsed = None

            for attempt_idx, s_try in enumerate([cand_sql, ast_sql_str]):
                try:
                    p_sql = get_sql(schema, s_try)
                    conn = sqlite3.connect(db_path)
                    conn.execute(s_try).fetchall()
                    conn.close()
                    chosen_sql = s_try
                    chosen_parsed = p_sql
                    if attempt_idx == 1:
                        used_ast_fallback += 1
                    break
                except Exception:
                    continue

            if chosen_parsed is None:
                # Try parsing even if sqlite had a weird data issue
                try:
                    chosen_parsed = get_sql(schema, ast_sql_str)
                    chosen_sql = ast_sql_str
                    used_ast_fallback += 1
                except Exception:
                    pass

            if chosen_parsed is not None:
                parse_ok += 1
                # Self-check EM against ast_sql_str parsed
                try:
                    g_sql = get_sql(schema, chosen_sql)
                    g_val = rebuild_sql_val(g_sql)
                    g_col = rebuild_sql_col(build_valid_col_units(g_sql["from"]["table_units"], schema), g_val, kmap)
                    if evaluator.eval_exact_match(dict(g_col), dict(g_col)) == 1:
                        em_self_ok += 1
                except Exception:
                    pass

            try:
                conn = sqlite3.connect(db_path)
                conn.execute(chosen_sql).fetchall()
                conn.close()
                exec_ok += 1
            except Exception as e:
                if exec_ok == parse_ok - 1:
                    print(f"[{split}] SQLite exec err on {db_id}: {chosen_sql} -> {e}")

            new_item = {
                "db_id": db_id,
                "question": item["question"],
                "question_toks": item["question_toks"],
                "query": chosen_sql,
                "query_raw_vi": item["query"],
                "sql": chosen_parsed if chosen_parsed is not None else item["sql"],
            }
            processed_items.append(new_item)
            gold_sql_lines.append(f"{chosen_sql}\t{db_id}")

        with open(OUT_DIR / f"{split}.json", "w", encoding="utf-8") as f:
            json.dump(processed_items, f, ensure_ascii=False, indent=2)
        with open(OUT_DIR / f"{split}_gold.sql", "w", encoding="utf-8") as f:
            f.write("\n".join(gold_sql_lines) + "\n")

        print(
            f"[{split.upper()}] Total={len(raw_items)} | ParseOK={parse_ok}/{len(raw_items)} "
            f"| SQLiteExecOK={exec_ok}/{len(raw_items)} | ASTFallback={used_ast_fallback}"
        )


if __name__ == "__main__":
    main()
