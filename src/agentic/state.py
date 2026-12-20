from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional, TypedDict

RouteType = Literal["NARRATIVE", "TABULAR_SQL", "HYBRID_PYTHON"]


class AgentState(TypedDict, total=False):
    # Input identifiers
    doc_id: str
    table_name: str
    question: str

    # Routing & Context
    route: RouteType
    narrative_chunks: List[str]
    table_schema: str
    table_rows: List[Dict[str, Any]]

    # Code Generation & Execution
    generated_code: str
    execution_result: Optional[float]
    execution_raw: str
    execution_error: Optional[str]

    # 3-Stage Verification & Self-Repair Loop
    retry_count: int
    max_retries: int
    verification_passed: bool
    verification_feedback: Optional[str]

    # Final Output & RQ3 Telemetry
    final_answer: Optional[float]
    raw_response: str
    total_latency_sec: float
    prompt_tokens: int
    completion_tokens: int