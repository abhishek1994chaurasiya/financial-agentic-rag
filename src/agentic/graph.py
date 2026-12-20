from __future__ import annotations
import math
import re
import time
from typing import Any, Dict, List, Literal
import ollama
from langgraph.graph import END, START, StateGraph
from src.agentic.executors import execute_duckdb_sql, execute_python_pot
from src.agentic.state import AgentState, RouteType
from src.stores.table_store import FinancialTableStore
from src.stores.vector_store import FinancialVectorStore


def _strip_code_fences(text: str) -> str:
    """Removes markdown ```sql or ```python fences emitted by LLMs."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:sql|python|py)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _format_rows_as_markdown(rows: List[Dict[str, Any]]) -> str:
    """Formats DuckDB dict rows into a clean, readable Markdown table for LLM grounding."""
    if not rows:
        return "(Empty table)"
    headers = list(rows[0].keys())
    header_line = "| " + " | ".join(str(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(str(r.get(h, "")) for h in headers) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


class FinancialAgenticPipeline:
    """
    LangGraph state-machine orchestrator implementing:
      1. Intent Routing (TABULAR_SQL vs. HYBRID_PYTHON)
      2. Dual-Store Retrieval (ChromaDB full doc narrative + DuckDB structured table)
      3. Grounded Program-of-Thought / SQL Code Generation & Execution
      4. Three-Stage Closed-Loop Verification & Self-Repair
    """

    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        enable_verifier: bool = True,
        max_retries: int = 2,
        top_k_narrative: int = 5,
    ) -> None:
        self.model_name = model_name
        self.enable_verifier = enable_verifier
        self.max_retries = max_retries if enable_verifier else 0
        self.top_k_narrative = top_k_narrative

        self.vstore = FinancialVectorStore(collection_name="finqa_narrative")
        self.tstore = FinancialTableStore()
        self.graph = self._build_graph()

    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 220) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": 0.0,
                "num_ctx": 2048,
                "num_predict": max_tokens,
            },
        )
        elapsed = time.perf_counter() - t0
        return {
            "content": resp["message"]["content"],
            "latency": elapsed,
            "prompt_tokens": resp.get("prompt_eval_count", 0),
            "completion_tokens": resp.get("eval_count", 0),
        }

    # --- Node 1: Intent Router ---
    def _route_node(self, state: AgentState) -> Dict[str, Any]:
        sys_p = (
            "Classify the financial question into exactly one route:\n"
            "- TABULAR_SQL: single-column sum, average, min, max, or direct cell lookup from the table.\n"
            "- HYBRID_PYTHON: ratio, percentage change, cross-column subtraction, or calculation using narrative text.\n"
            "Output ONLY TABULAR_SQL or HYBRID_PYTHON."
        )
        res = self._call_llm(sys_p, f"Question: {state['question']}", max_tokens=12)
        label = res["content"].strip().upper()
        route: RouteType = "TABULAR_SQL" if "SQL" in label else "HYBRID_PYTHON"
        return {
            "route": route,
            "total_latency_sec": state.get("total_latency_sec", 0.0) + res["latency"],
            "prompt_tokens": state.get("prompt_tokens", 0) + res["prompt_tokens"],
            "completion_tokens": state.get("completion_tokens", 0) + res["completion_tokens"],
        }

    # --- Node 2: Dual-Store Context Retrieval ---
    def _retrieve_node(self, state: AgentState) -> Dict[str, Any]:
        hits = self.vstore.query(
            query_text=state["question"],
            top_k=self.top_k_narrative,
            doc_id_filter=state["doc_id"],
        )
        # Preserve original chunk order so pre_text -> post_text reads chronologically
        hits_sorted = sorted(hits, key=lambda h: h.get("chunk_id", ""))
        narrative_chunks = [h["text"] for h in hits_sorted]

        table_name = state["table_name"]
        available_tables = set(self.tstore.list_tables())
        if table_name in available_tables:
            schema_str = self.tstore.get_table_schema(table_name)
            all_rows_res = self.tstore.execute_sql(f'SELECT * FROM "{table_name}"')
            table_rows = all_rows_res.get("rows", [])
        else:
            schema_str = "No structured table available."
            table_rows = []

        return {
            "narrative_chunks": narrative_chunks,
            "table_schema": schema_str,
            "table_rows": table_rows,
        }

    # --- Node 3: Grounded Code / SQL Generation & Execution ---
    def _execute_node(self, state: AgentState) -> Dict[str, Any]:
        route = state["route"]
        feedback = state.get("verification_feedback")
        narrative_str = "\n".join(state.get("narrative_chunks", []))

        if route == "TABULAR_SQL":
            sys_p = (
                "You are a DuckDB SQL generator. Write a single valid read-only SELECT query "
                "answering the question using the table schema below. Output ONLY raw SQL, no markdown."
            )
            user_p = (
                f"{state['table_schema']}\n\n"
                f"Narrative Context:\n{narrative_str}\n\n"
                f"Question: {state['question']}\n"
            )
            if feedback:
                user_p += f"\nPrevious SQL failed with error: {feedback}\nFix the SQL query:"

            llm_out = self._call_llm(sys_p, user_p, max_tokens=150)
            code = _strip_code_fences(llm_out["content"])
            exec_res = execute_duckdb_sql(self.tstore, code)
        else:
            rows = state.get("table_rows", [])
            md_table = _format_rows_as_markdown(rows)
            sys_p = (
                "You are a financial analyst writing Python Program-of-Thought code.\n"
                "First write 1-2 short `#` comment lines identifying the exact source numbers from the Table or Text and the formula.\n"
                "Then assign the exact numeric expression to `result`.\n"
                "Rules:\n"
                "1. Extract exact numbers from the Financial Table or Narrative Text—never guess or invent numbers.\n"
                "2. Check both the Table AND the Narrative Text (pre/post text often states key figures or net changes).\n"
                "3. For 'X as a percentage of Y', compute `(X / Y) * 100` (do NOT subtract 100).\n"
                "4. For cumulative return from base 100, compute `(ending_value - 100) / 100`.\n"
                "5. Keep table units as-is: NEVER divide or multiply by 1000 or 2000 when table values are already in thousands/millions, and 'total for X and Y' means `X + Y`.\n"
                "6. Output ONLY valid Python comments and executable Python statements (no markdown fences or prose)."
            )
            user_p = (
                f"Financial Table:\n{md_table}\n\n"
                f"Narrative Text:\n{narrative_str}\n\n"
                f"Question: {state['question']}\n"
            )
            if feedback:
                user_p += f"\nPrevious attempt failed: {feedback}\nFix the Python code and assign `result`:"

            llm_out = self._call_llm(sys_p, user_p, max_tokens=260)
            code = _strip_code_fences(llm_out["content"])
            is_first_try = state.get("retry_count", 0) == 0
            exec_res = execute_python_pot(
                code,
                rows,
                narrative_chunks=state.get("narrative_chunks", []),
                check_grounding=is_first_try,
            )

        return {
            "generated_code": code,
            "execution_result": exec_res["value"],
            "execution_raw": exec_res["raw"],
            "execution_error": exec_res["error"],
            "total_latency_sec": state.get("total_latency_sec", 0.0) + llm_out["latency"],
            "prompt_tokens": state.get("prompt_tokens", 0) + llm_out["prompt_tokens"],
            "completion_tokens": state.get("completion_tokens", 0) + llm_out["completion_tokens"],
        }

    # --- Node 4: Three-Stage Closed-Loop Verifier ---
    def _verify_node(self, state: AgentState) -> Dict[str, Any]:
        retries = state.get("retry_count", 0)
        err = state.get("execution_error")
        val = state.get("execution_result")

        # Stage 1 & 2: Static / Runtime execution failure check
        if err is not None or val is None:
            next_route: RouteType = "HYBRID_PYTHON" if state["route"] == "TABULAR_SQL" else state["route"]
            return {
                "verification_passed": False,
                "verification_feedback": err or "Execution returned None.",
                "retry_count": retries + 1,
                "route": next_route,
            }

        # Stage 3B: Prevent redundant /1000 or /1000000 scaling when table & question share the same unit
        q_lower = state["question"].lower()
        context_lower = (state.get("table_schema", "") + " " + " ".join(state.get("narrative_chunks", []))).lower()
        code_str = state.get("generated_code", "")
        if ("in thousands" in q_lower and "thousand" in context_lower) and ("/ 1000" in code_str or "/1000" in code_str):
            val = val * 1000.0
        elif ("in millions" in q_lower and "million" in context_lower) and ("/ 1000000" in code_str or "/ 1e6" in code_str):
            val = val * 1_000_000.0
        elif ("in millions" in q_lower or "in thousands" in q_lower) and ("percent" not in q_lower and "%" not in q_lower and "rate" not in q_lower and "ratio" not in q_lower) and ("/ 100" in code_str or "/100" in code_str):
            val = val * 100.0
        # Stage 3: Finite numeric sanity check
        if math.isnan(val) or math.isinf(val):
            return {
                "verification_passed": False,
                "verification_feedback": "Result evaluated to NaN or Inf.",
                "retry_count": retries + 1,
                "route": state["route"],
            }

        return {
            "verification_passed": True,
            "verification_feedback": None,
            "final_answer": val,
            "raw_response": f"ROUTE: {state['route']}\nCODE:\n{state['generated_code']}\nFINAL_ANSWER: {val}",
        }

    def _should_retry(self, state: AgentState) -> Literal["retry", "finish"]:
        if state.get("verification_passed"):
            return "finish"
        if state.get("retry_count", 0) <= self.max_retries:
            return "retry"
        return "finish"

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("router", self._route_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("execute", self._execute_node)
        builder.add_node("verify", self._verify_node)

        builder.add_edge(START, "router")
        builder.add_edge("router", "retrieve")
        builder.add_edge("retrieve", "execute")
        builder.add_edge("execute", "verify")

        builder.add_conditional_edges(
            "verify",
            self._should_retry,
            {
                "retry": "execute",
                "finish": END,
            },
        )
        return builder.compile()

    def run(self, doc_id: str, table_name: str, question: str) -> Dict[str, Any]:
        initial_state: AgentState = {
            "doc_id": doc_id,
            "table_name": table_name,
            "question": question,
            "retry_count": 0,
            "max_retries": self.max_retries,
            "verification_passed": False,
            "total_latency_sec": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        final_state = self.graph.invoke(initial_state)
        return {
            "route": final_state.get("route"),
            "generated_code": final_state.get("generated_code", ""),
            "predicted_answer": final_state.get("final_answer"),
            "verification_passed": final_state.get("verification_passed", False),
            "retries_used": final_state.get("retry_count", 0),
            "latency_sec": round(final_state.get("total_latency_sec", 0.0), 3),
            "prompt_tokens": final_state.get("prompt_tokens", 0),
            "completion_tokens": final_state.get("completion_tokens", 0),
            "raw_output": final_state.get("raw_response", final_state.get("execution_error", "")),
        }

    def close(self) -> None:
        self.tstore.close()