from __future__ import annotations
import ast
import json
import math
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from src.stores.table_store import FinancialTableStore


def validate_python_ast(
    code_str: str,
    table_rows: Optional[List[Dict[str, Any]]] = None,
    narrative_chunks: Optional[List[str]] = None,
    check_grounding: bool = True,
) -> Tuple[bool, Optional[str]]:
    """
    Stage 1 Static Check + Stage 3 AST Source-Grounding Check:
    1. Parses Python snippet into an AST and blocks unsafe imports/calls.
    2. Extracts numeric literals from the AST and verifies non-trivial constants
       exist in the source table or narrative text.
    """
    try:
        tree = ast.parse(code_str, mode="exec")
    except SyntaxError as exc:
        return False, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"

    blocked_names = {"open", "exec", "eval", "compile", "__import__", "os", "sys", "subprocess"}
    numeric_literals: List[float] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "Static check failed: import statements are not allowed; use preloaded `rows`, `df`, and `math`."
        if isinstance(node, ast.Name) and node.id in blocked_names:
            return False, f"Static check failed: restricted identifier `{node.id}`."
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            numeric_literals.append(float(node.value))

    # Stage 3: Verify numeric literals against source table + narrative text
    if check_grounding and (table_rows is not None or narrative_chunks is not None):
        corpus = json.dumps(table_rows or []) + " " + " ".join(narrative_chunks or [])
        normalized_corpus = corpus.replace(",", "").replace("$", "")
        standard_constants = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 100.0, 1000.0, 1_000_000.0}

        for val in numeric_literals:
            abs_val = abs(val)
            if abs_val in standard_constants or (2000 <= abs_val <= 2030 and abs_val.is_integer()):
                continue
            candidates = {str(abs_val), f"{abs_val:g}"}
            if abs_val.is_integer():
                candidates.add(str(int(abs_val)))

            if not any(c in normalized_corpus for c in candidates):
                return (
                    False,
                    f"Source-grounding check failed: number `{val}` was not found in the table or narrative text. Use exact values from the provided context.",
                )

    return True, None


def execute_python_pot(
    code_str: str,
    table_rows: List[Dict[str, Any]],
    narrative_chunks: Optional[List[str]] = None,
    check_grounding: bool = True,
) -> Dict[str, Any]:
    """
    Executes a Program-of-Thought (PoT) Python snippet over structured table rows.
    Expects the snippet to assign the final numeric result to `result`.
    """
    is_valid, static_err = validate_python_ast(
        code_str,
        table_rows=table_rows,
        narrative_chunks=narrative_chunks,
        check_grounding=check_grounding,
    )
    if not is_valid:
        return {"success": False, "value": None, "raw": "", "error": static_err}

    df = pd.DataFrame(table_rows) if table_rows else pd.DataFrame()
    safe_builtins = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "float": float,
        "int": int,
        "list": list,
        "dict": dict,
        "zip": zip,
        "enumerate": enumerate,
    }
    local_env: Dict[str, Any] = {
        "rows": table_rows,
        "df": df,
        "math": math,
        "result": None,
    }

    try:
        exec(code_str, {"__builtins__": safe_builtins}, local_env)  # noqa: S102
        val = local_env.get("result")
        if val is None:
            return {
                "success": False,
                "value": None,
                "raw": "",
                "error": "Runtime check failed: Python snippet did not assign a value to `result`.",
            }

        # Auto-sum if model emitted a tuple/list of numbers for a "total for X and Y" query
        if isinstance(val, (tuple, list)) and len(val) > 0 and all(isinstance(x, (int, float)) for x in val):
            val = sum(float(x) for x in val)

        numeric_val = float(val)
        if math.isnan(numeric_val) or math.isinf(numeric_val):
            return {
                "success": False,
                "value": None,
                "raw": str(val),
                "error": "Runtime check failed: `result` evaluated to NaN or Infinity.",
            }
        return {"success": True, "value": numeric_val, "raw": str(numeric_val), "error": None}
    except Exception as exc:
        return {"success": False, "value": None, "raw": "", "error": f"{type(exc).__name__}: {exc}"}


def execute_duckdb_sql(
    table_store: FinancialTableStore,
    sql_query: str,
) -> Dict[str, Any]:
    """
    Executes a read-only SQL query against DuckDB and extracts a scalar numeric result.
    """
    res = table_store.execute_sql(sql_query)
    if not res["success"]:
        return {"success": False, "value": None, "raw": "", "error": res["error"]}

    rows = res.get("rows", [])
    if not rows:
        return {
            "success": False,
            "value": None,
            "raw": "[]",
            "error": "SQL returned 0 rows. Check WHERE filter string casing or column names.",
        }

    first_row = rows[0]
    for col_val in first_row.values():
        if isinstance(col_val, (int, float)) and not pd.isna(col_val):
            num = float(col_val)
            return {"success": True, "value": num, "raw": str(rows), "error": None}

    return {
        "success": False,
        "value": None,
        "raw": str(rows),
        "error": f"SQL returned non-numeric values: {first_row}.",
    }