"""Read-only SQLite database inspector CLI for AI agents (Hermes, Claude, Codex).

Strictly opens databases in `mode=ro` URI mode and only permits SELECT/WITH/PRAGMA/EXPLAIN.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

_ALLOWED_PREFIX = re.compile(r"^\s*(SELECT|WITH|PRAGMA|EXPLAIN)\b", re.IGNORECASE)
_FORBIDDEN_WORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


def _connect_ro(db_path: str):
    p = Path(db_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"SQLite file not found: {p}")
    return closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True))


def list_dbs(directory: str) -> dict[str, Any]:
    root = Path(directory).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")
    dbs = []
    for ext in ("*.db", "*.sqlite", "*.sqlite3"):
        for p in root.rglob(ext):
            dbs.append({"path": str(p), "size_kb": round(p.stat().st_size / 1024.0, 1)})
    dbs.sort(key=lambda x: x["path"])
    return {"directory": str(root), "count": len(dbs), "databases": dbs}


def inspect_schema(db_path: str, table: str | None = None) -> dict[str, Any]:
    with _connect_ro(db_path) as conn:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        if table:
            if table not in tables:
                raise ValueError(f"Table '{table}' not found. Available: {tables}")
            tables = [table]

        out_tables = []
        for t in tables:
            cols = cur.execute(f'PRAGMA table_info("{t}")').fetchall()
            cnt = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            out_tables.append(
                {
                    "name": t,
                    "rows": int(cnt),
                    "columns": [{"name": c[1], "type": c[2] or "ANY", "pk": bool(c[5])} for c in cols],
                }
            )
    return {"db": str(Path(db_path).resolve()), "tables": out_tables}


def profile_table(db_path: str, table: str, sample: int = 5) -> dict[str, Any]:
    with _connect_ro(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        if table not in tables:
            raise ValueError(f"Table '{table}' not found.")
        total = int(cur.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{table}")').fetchall()]
        col_stats = []
        for col in cols[:25]:
            row = cur.execute(
                f'SELECT SUM(CASE WHEN "{col}" IS NULL THEN 1 ELSE 0 END), MIN("{col}"), MAX("{col}") FROM "{table}"'
            ).fetchone()
            col_stats.append({"column": col, "nulls": int(row[0] or 0), "min": row[1], "max": row[2]})
        rows = [dict(r) for r in cur.execute(f'SELECT * FROM "{table}" LIMIT ?', (sample,)).fetchall()]
    return {"db": str(Path(db_path).resolve()), "table": table, "total_rows": total, "columns": col_stats, "sample": rows}


def run_query(db_path: str, sql: str, limit: int = 50) -> dict[str, Any]:
    clean = sql.strip().rstrip(";")
    if not _ALLOWED_PREFIX.match(clean) or _FORBIDDEN_WORDS.search(clean) or ";" in clean:
        raise ValueError("Only single read-only SELECT/WITH/PRAGMA/EXPLAIN queries are allowed.")

    with _connect_ro(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(clean)
        fetched = cur.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        rows = [dict(r) for r in fetched[:limit]]
    return {"db": str(Path(db_path).resolve()), "row_count": len(rows), "truncated": truncated, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="db_cli", description="Read-only SQLite inspector CLI for AI agents.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("list", help="Discover SQLite files in a directory")
    p_l.add_argument("directory")
    p_l.add_argument("--format", choices=("compact", "json"), default="compact")

    p_s = sub.add_parser("schema", help="List tables, row counts, and column schemas")
    p_s.add_argument("db_path")
    p_s.add_argument("--table", default=None)
    p_s.add_argument("--format", choices=("compact", "json"), default="compact")

    p_p = sub.add_parser("profile", help="Profile table column nulls, min/max, and sample rows")
    p_p.add_argument("db_path")
    p_p.add_argument("table")
    p_p.add_argument("--sample", type=int, default=5)
    p_p.add_argument("--format", choices=("compact", "json"), default="compact")

    p_q = sub.add_parser("query", help="Run a read-only SQL query (SELECT/WITH/PRAGMA/EXPLAIN)")
    p_q.add_argument("db_path")
    p_q.add_argument("sql")
    p_q.add_argument("--limit", type=int, default=50)
    p_q.add_argument("--format", choices=("compact", "json"), default="compact")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "list":
            out = list_dbs(args.directory)
        elif args.cmd == "schema":
            out = inspect_schema(args.db_path, table=args.table)
        elif args.cmd == "profile":
            out = profile_table(args.db_path, args.table, sample=args.sample)
        elif args.cmd == "query":
            out = run_query(args.db_path, args.sql, limit=args.limit)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
