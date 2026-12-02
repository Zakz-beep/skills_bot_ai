---
name: sqlite-db-inspector
description: Safe, strictly read-only SQLite database inspector for AI agents. Discover .db files, inspect table schemas and row counts, profile column nulls/min/max, and run bounded SELECT queries.
---

# SQLite DB Inspector Skill

Strictly read-only SQLite CLI (`tools/db_cli.py`, opens with `?mode=ro` URI and rejects all write SQL).

## Quick Commands (Hermes Terminal)

```powershell
# 1. Discover SQLite databases in a folder
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\db_cli.py" list "d:\Pribadi project\Hydra_Project\python\data"

# 2. Inspect tables, row counts, and column schemas
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\db_cli.py" schema "<DB_PATH>"

# 3. Profile a table (null counts, min/max, 5 sample rows)
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\db_cli.py" profile "<DB_PATH>" "<TABLE>"

# 4. Run a bounded read-only SQL query
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\db_cli.py" query "<DB_PATH>" "SELECT * FROM <TABLE> ORDER BY 1 DESC" --limit 25
```

## Guardrails
- Always inspect `schema` before writing a `query`.
- Only single `SELECT`, `WITH`, `PRAGMA`, or `EXPLAIN` statements are allowed; `--limit 50` is enforced by default to save context tokens.
