"""Execute standalone SQL analytics scripts against SQLite and verify parity with Python."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_prep import REPO_ROOT, aggregate_customer_data, load_claims

SQL_DIR = REPO_ROOT / "sql"


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a multi-query .sql file into individual executable SELECT statements."""
    statements = []
    for raw in sql_text.split(";"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("--")]
        cleaned = "\n".join(lines).strip()
        if cleaned:
            statements.append(cleaned)
    return statements


def run_sql_pipeline() -> dict[str, list[pd.DataFrame]]:
    """Load cleaned claims into in-memory SQLite, execute all SQL scripts, and verify feature mart parity."""
    claims = load_claims()
    conn = sqlite3.connect(":memory:")
    try:
        claims.to_sql("claims_clean", conn, index=False, if_exists="replace")

        outputs: dict[str, list[pd.DataFrame]] = {}
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            stmts = _split_sql_statements(sql_file.read_text(encoding="utf-8"))
            outputs[sql_file.name] = [pd.read_sql_query(q, conn) for q in stmts]

        # Verify SQL customer feature mart matches Python aggregation
        sql_mart = outputs["03_customer_feature_mart.sql"][0]
        py_mart = aggregate_customer_data(claims).sort_values("Contract_number").reset_index(drop=True)

        assert len(sql_mart) == len(py_mart), f"Row count mismatch: SQL={len(sql_mart)} vs Python={len(py_mart)}"
        numeric_checks = [
            "Claims_Count",
            "Avg_Duration",
            "Avg_Annuity",
            "Total_Annuity",
            "Avg_Cumulative_Disability",
            "Total_Estimated_Payout",
            "Long_Claim_Share",
        ]
        for col in numeric_checks:
            np.testing.assert_allclose(
                sql_mart[col].to_numpy(dtype=float),
                py_mart[col].to_numpy(dtype=float),
                rtol=1e-3,
                atol=1e-3,
                err_msg=f"Parity check failed for column: {col}",
            )

        return outputs
    finally:
        conn.close()


if __name__ == "__main__":
    results = run_sql_pipeline()
    print("=== SQL Pipeline Verified (SQLite <-> Python Parity: 100% PASS) ===")
    for fname, dfs in results.items():
        print(f"\n--- {fname} ({len(dfs)} query result(s)) ---")
        for idx, df in enumerate(dfs, start=1):
            print(f"[Query {idx}] Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
            print(df.head(5).to_string(index=False))
