"""
Master Evaluation Runner.
Executes automated benchmarks for:
1. Baseline 1 (Trivial Majority)
2. Baseline 2 (Simple TF-IDF + Rules)
3. Proposed AI Support Agent
Generates machine-readable evaluation results, runs LLM Judge & Human Agreement,
and outputs failure analysis.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.simple_baseline import SimpleBaselineAgent
from baselines.trivial import TrivialBaselineAgent
from evaluation.error_analysis import generate_failure_analysis_report, run_error_analysis
from evaluation.human_agreement import compute_human_judge_agreement
from evaluation.judge import LLMAsJudge
from evaluation.metrics import (
    evaluate_escalation_metrics,
    evaluate_intent_metrics,
    evaluate_reply_metrics,
)
from src.agent import SpotifySupportAgent
from src.config import DATA_DIR, GOLDEN_EVAL_JSON, IntentType

console = Console()
logging.basicConfig(level=logging.WARNING)


def run_full_evaluation(golden_path: Optional[Path] = None) -> Dict[str, Any]:
    console.print("\n[bold green]====================================================================[/bold green]")
    console.print("[bold green]    @SpotifyCares AI Support Agent - Comprehensive Evaluation      [/bold green]")
    console.print("[bold green]====================================================================[/bold green]\n")

    t0 = time.time()
    golden_path = golden_path or (DATA_DIR / "golden" / "golden_set.json")
    if not golden_path.exists():
        golden_path = DATA_DIR / "golden_eval_set.json"

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    console.print(f"Loaded Golden Evaluation Set: [bold]{len(golden_set)}[/bold] examples from {golden_path}.\n")

    true_intents = [g.get("gold_intent", g.get("true_intent")) for g in golden_set]
    true_escalate = [bool(g.get("should_escalate")) for g in golden_set]
    references = [g.get("reference_resolution", "") for g in golden_set]
    human_overall_scores = [
        g.get("human_judge_scores", {}).get("overall", 4.0) if isinstance(g.get("human_judge_scores"), dict) else 4.0
        for g in golden_set
    ]

    judge = LLMAsJudge()

    # ==================== 1. Baseline 1 (Trivial) ====================
    console.print("[bold yellow]Evaluating Baseline 1: Trivial Baseline...[/bold yellow]")
    b1_agent = TrivialBaselineAgent()
    b1_preds = []
    b1_judge_scores = []

    for item in golden_set:
        msg = item.get("customer_message", item.get("customer_text"))
        res = b1_agent.process_query(msg)
        b1_preds.append(res)
        score = judge.judge(
            customer_message=msg,
            agent_reply=res["reply"],
            escalation_action=res["decision"],
            reference_resolution=item.get("reference_resolution", ""),
            true_escalate=item.get("should_escalate"),
        )
        b1_judge_scores.append(score.overall)

    b1_pred_intents = [p["intent"] for p in b1_preds]
    b1_pred_escalate = [p["decision"] in ("ESCALATE", "ESCALATE_TO_HUMAN") for p in b1_preds]
    b1_replies = [p["reply"] for p in b1_preds]

    b1_intent_m = evaluate_intent_metrics(true_intents, b1_pred_intents)
    b1_esc_m = evaluate_escalation_metrics(true_escalate, b1_pred_escalate)
    b1_reply_m = evaluate_reply_metrics(references, b1_replies, encoder=judge.encoder)

    # ==================== 2. Baseline 2 (Simple TF-IDF) ====================
    console.print("[bold yellow]Evaluating Baseline 2: Simple TF-IDF + Rules Baseline...[/bold yellow]")
    b2_agent = SimpleBaselineAgent()
    b2_preds = []
    b2_judge_scores = []

    for item in golden_set:
        msg = item.get("customer_message", item.get("customer_text"))
        res = b2_agent.process_query(msg)
        b2_preds.append(res)
        score = judge.judge(
            customer_message=msg,
            agent_reply=res["reply"],
            escalation_action=res["decision"],
            reference_resolution=item.get("reference_resolution", ""),
            true_escalate=item.get("should_escalate"),
        )
        b2_judge_scores.append(score.overall)

    b2_pred_intents = [p["intent"] for p in b2_preds]
    b2_pred_escalate = [p["decision"] in ("ESCALATE", "ESCALATE_TO_HUMAN") for p in b2_preds]
    b2_replies = [p["reply"] for p in b2_preds]

    b2_intent_m = evaluate_intent_metrics(true_intents, b2_pred_intents)
    b2_esc_m = evaluate_escalation_metrics(true_escalate, b2_pred_escalate)
    b2_reply_m = evaluate_reply_metrics(references, b2_replies, encoder=judge.encoder)

    # ==================== 3. Proposed AI Agent ====================
    console.print("[bold green]Evaluating Proposed System: Semantic Embeddings + Policy Engine + Grounded RAG...[/bold green]")
    prod_agent = SpotifySupportAgent()
    prod_preds = []
    prod_judge_scores = []

    for item in golden_set:
        msg = item.get("customer_message", item.get("customer_text"))
        res = prod_agent(msg)
        prod_preds.append(res)
        score = judge.judge(
            customer_message=msg,
            agent_reply=res["reply"],
            escalation_action=res["decision"],
            reference_resolution=item.get("reference_resolution", ""),
            true_escalate=item.get("should_escalate"),
        )
        prod_judge_scores.append(score.overall)

    prod_pred_intents = [p["intent"] for p in prod_preds]
    prod_pred_escalate = [p["decision"] in ("ESCALATE", "ESCALATE_TO_HUMAN") for p in prod_preds]
    prod_replies = [p["reply"] for p in prod_preds]

    prod_intent_m = evaluate_intent_metrics(true_intents, prod_pred_intents)
    prod_esc_m = evaluate_escalation_metrics(true_escalate, prod_pred_escalate)
    prod_reply_m = evaluate_reply_metrics(references, prod_replies, encoder=judge.encoder)

    # ==================== Human-Judge Agreement ====================
    console.print("[bold cyan]Computing Human vs. LLM-as-Judge Agreement...[/bold cyan]")
    judge_on_ref_scores = []
    for item in golden_set:
        msg = item.get("customer_message", item.get("customer_text"))
        ref = item.get("reference_resolution", "")
        act = "ESCALATE_TO_HUMAN" if item.get("should_escalate") else "AUTO_HANDLE"
        s = judge.judge(
            customer_message=msg,
            agent_reply=ref,
            escalation_action=act,
            reference_resolution=ref,
            true_escalate=item.get("should_escalate"),
        )
        judge_on_ref_scores.append(s.overall)

    agreement = compute_human_judge_agreement(judge_on_ref_scores, human_overall_scores)

    # ==================== Error Analysis ====================
    console.print("[bold cyan]Running Qualitative Error Analysis...[/bold cyan]")
    err_summary = run_error_analysis(prod_preds, golden_set)
    generate_failure_analysis_report(err_summary)

    # ==================== Benchmark Summary Table ====================
    table = Table(title="Benchmark Comparison: Baselines vs. Proposed Spotify Agent (N=200)", show_lines=True)
    table.add_column("Evaluation Dimension / Metric", style="cyan", no_wrap=True)
    table.add_column("Baseline 1 (Trivial)", style="magenta")
    table.add_column("Baseline 2 (Simple TF-IDF)", style="yellow")
    table.add_column("Proposed AI Agent", style="green bold")

    table.add_row("Intent Accuracy", f"{b1_intent_m['accuracy']:.3f}", f"{b2_intent_m['accuracy']:.3f}", f"{prod_intent_m['accuracy']:.3f}")
    table.add_row("Intent Macro F1", f"{b1_intent_m['macro_f1']:.3f}", f"{b2_intent_m['macro_f1']:.3f}", f"{prod_intent_m['macro_f1']:.3f}")
    table.add_row("Intent Weighted F1", f"{b1_intent_m['weighted_f1']:.3f}", f"{b2_intent_m['weighted_f1']:.3f}", f"{prod_intent_m['weighted_f1']:.3f}")

    table.add_row("Escalation Precision", f"{b1_esc_m['precision']:.3f}", f"{b2_esc_m['precision']:.3f}", f"{prod_esc_m['precision']:.3f}")
    table.add_row("Escalation Recall", f"{b1_esc_m['recall']:.3f}", f"{b2_esc_m['recall']:.3f}", f"{prod_esc_m['recall']:.3f}")
    table.add_row("Escalation F1", f"{b1_esc_m['f1']:.3f}", f"{b2_esc_m['f1']:.3f}", f"{prod_esc_m['f1']:.3f}")
    table.add_row("False-Auto-Handle Rate (Miss Rate)", f"{b1_esc_m['false_auto_handle_rate']:.3f}", f"{b2_esc_m['false_auto_handle_rate']:.3f}", f"{prod_esc_m['false_auto_handle_rate']:.3f}")
    table.add_row("False-Escalation Rate (FP Rate)", f"{b1_esc_m['false_escalation_rate']:.3f}", f"{b2_esc_m['false_escalation_rate']:.3f}", f"{prod_esc_m['false_escalation_rate']:.3f}")

    table.add_row("ROUGE-1 F1", f"{b1_reply_m['mean_rouge1']:.3f}", f"{b2_reply_m['mean_rouge1']:.3f}", f"{prod_reply_m['mean_rouge1']:.3f}")
    table.add_row("ROUGE-L F1", f"{b1_reply_m['mean_rougeL']:.3f}", f"{b2_reply_m['mean_rougeL']:.3f}", f"{prod_reply_m['mean_rougeL']:.3f}")
    table.add_row("Semantic Cosine Similarity", f"{b1_reply_m['mean_semantic_similarity']:.3f}", f"{b2_reply_m['mean_semantic_similarity']:.3f}", f"{prod_reply_m['mean_semantic_similarity']:.3f}")

    b1_avg_judge = float(np.mean(b1_judge_scores))
    b2_avg_judge = float(np.mean(b2_judge_scores))
    prod_avg_judge = float(np.mean(prod_judge_scores))
    table.add_row("LLM-as-Judge Overall (1-5)", f"{b1_avg_judge:.2f}", f"{b2_avg_judge:.2f}", f"{prod_avg_judge:.2f}")

    console.print("\n")
    console.print(table)

    duration = time.time() - t0
    console.print(f"\n[bold green]Evaluation completed in {duration:.2f} seconds![/bold green]\n")

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_seconds": round(duration, 2),
        "dataset_size": len(golden_set),
        "baseline_1_trivial": {
            "intent": b1_intent_m,
            "escalation": b1_esc_m,
            "reply": b1_reply_m,
            "judge_overall": round(b1_avg_judge, 2),
        },
        "baseline_2_simple": {
            "intent": b2_intent_m,
            "escalation": b2_esc_m,
            "reply": b2_reply_m,
            "judge_overall": round(b2_avg_judge, 2),
        },
        "proposed_system": {
            "intent": prod_intent_m,
            "escalation": prod_esc_m,
            "reply": prod_reply_m,
            "judge_overall": round(prod_avg_judge, 2),
        },
        "human_judge_agreement": agreement,
        "error_analysis_summary": err_summary,
    }

    # Save machine-readable output files
    with open(DATA_DIR / "headline_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(DATA_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    console.print(f"Saved machine-readable results to {DATA_DIR / 'headline_results.json'}")
    return results


if __name__ == "__main__":
    run_full_evaluation()
