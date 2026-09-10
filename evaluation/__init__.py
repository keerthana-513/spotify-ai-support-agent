"""
Evaluation Package for @SpotifyCares AI Support Agent.
Contains automated metrics, LLM-as-judge rubric scoring,
human agreement analysis, and qualitative error analysis.
"""
from evaluation.judge import LLMAsJudge
from evaluation.metrics import (
    compute_confusion_matrix,
    evaluate_escalation_metrics,
    evaluate_intent_metrics,
    evaluate_reply_metrics,
)

__all__ = [
    "evaluate_intent_metrics",
    "evaluate_escalation_metrics",
    "evaluate_reply_metrics",
    "compute_confusion_matrix",
    "LLMAsJudge",
]
