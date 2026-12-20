from __future__ import annotations
import argparse
import json
from pathlib import Path
from tqdm import tqdm
from src.agentic.graph import FinancialAgenticPipeline
from src.eval.evaluate_baseline import is_numerically_correct
from src.ingestion.finqa_loader import load_finqa_split


def run_agentic_eval(
    split_path: str,
    limit: int,
    model_name: str,
    enable_verifier: bool,
    output_path: str,
) -> None:
    records = load_finqa_split(split_path, limit=limit)
    pipeline = FinancialAgenticPipeline(
        model_name=model_name,
        enable_verifier=enable_verifier,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_evaluable = 0
    correct_count = 0
    exec_failures = 0
    total_retries = 0
    total_latency = 0.0
    total_tokens = 0

    try:
        with out_file.open("w", encoding="utf-8") as f:
            for rec in tqdm(records, desc=f"Evaluating Agentic RAG ({model_name})"):
                if rec.gold_answer is None:
                    continue

                total_evaluable += 1
                res = pipeline.run(
                    doc_id=rec.doc_id,
                    table_name=rec.table_name,
                    question=rec.question,
                )

                pred = res["predicted_answer"]
                if pred is None:
                    exec_failures += 1

                is_correct = is_numerically_correct(pred, rec.gold_answer)
                if is_correct:
                    correct_count += 1

                total_retries += res["retries_used"]
                total_latency += res["latency_sec"]
                total_tokens += res["prompt_tokens"] + res["completion_tokens"]

                log_entry = {
                    "doc_id": rec.doc_id,
                    "route": res["route"],
                    "question": rec.question,
                    "gold_answer": rec.gold_answer,
                    "gold_program": rec.program,
                    "predicted_answer": pred,
                    "is_correct": is_correct,
                    "verification_passed": res["verification_passed"],
                    "retries_used": res["retries_used"],
                    "latency_sec": res["latency_sec"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "generated_code": res["generated_code"],
                    "raw_output": res["raw_output"],
                }
                f.write(json.dumps(log_entry) + "\n")
    finally:
        pipeline.close()

    ex_acc = (correct_count / total_evaluable * 100.0) if total_evaluable else 0.0
    avg_latency = (total_latency / total_evaluable) if total_evaluable else 0.0
    avg_tokens = (total_tokens / total_evaluable) if total_evaluable else 0.0

    system_label = "Agentic RAG + 3-Stage Verifier" if enable_verifier else "Agentic RAG (No Verifier Ablation)"
    summary = {
        "system": system_label,
        "model": model_name,
        "total_evaluated": total_evaluable,
        "correct": correct_count,
        "execution_accuracy_pct": round(ex_acc, 2),
        "execution_failures": exec_failures,
        "total_self_repair_retries": total_retries,
        "avg_latency_sec": round(avg_latency, 3),
        "avg_tokens_per_query": round(avg_tokens, 1),
    }

    print("\n" + "=" * 60)
    print(f"{system_label.upper()} — EVALUATION SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"Detailed logs saved to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Agentic Routing + Deterministic Execution on FinQA.")
    parser.add_argument("--split", type=str, default="data/finqa/dev.json")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--model", type=str, default="qwen2.5:3b")
    parser.add_argument("--no_verifier", action="store_true", help="Disable self-repair retries for ablation study")
    parser.add_argument("--output", type=str, default="results/agentic_dev_200.jsonl")
    args = parser.parse_args()

    run_agentic_eval(
        split_path=args.split,
        limit=args.limit,
        model_name=args.model,
        enable_verifier=not args.no_verifier,
        output_path=args.output,
    )