"""
End-to-end pipeline and evaluation harness unit tests.
"""
from src.agent import SpotifySupportAgent
from src.config import EscalationAction, IntentType
from src.evaluator import (
    EvaluationHarness,
    calculate_bleu,
    calculate_rouge,
)


def test_agent_end_to_end_billing():
    agent = SpotifySupportAgent()
    pred = agent.process_query("Why was my credit card billed $9.99 twice for premium?")
    assert pred.predicted_intent == IntentType.BILLING_AND_SUBSCRIPTION
    assert pred.escalation_action == EscalationAction.ESCALATE
    assert "DM" in pred.drafted_reply or "Direct Message" in pred.drafted_reply


def test_bleu_and_rouge_functions():
    ref = "Hey there! Try a clean reinstall from spoti.fi/reinstall"
    cand = "Hey there! Please try reinstalling the app from spoti.fi/reinstall"

    bleu = calculate_bleu(ref, cand)
    rouge = calculate_rouge(ref, cand)

    assert 0.0 <= bleu <= 1.0
    assert 0.0 <= rouge["rouge1"] <= 1.0
    assert 0.0 <= rouge["rougeL"] <= 1.0
    assert rouge["rouge1"] > 0.4


def test_evaluation_harness_metrics():
    harness = EvaluationHarness()
    true_int = ["INT_A", "INT_B", "INT_A"]
    pred_int = ["INT_A", "INT_B", "INT_B"]
    metrics = harness.evaluate_intent_classification(true_int, pred_int)
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert abs(metrics["accuracy"] - (2 / 3)) < 0.05

    true_esc = [True, False, True]
    pred_esc = [True, False, False]
    esc_metrics = harness.evaluate_escalation_decision(true_esc, pred_esc)
    assert esc_metrics["recall"] == 0.5
    assert esc_metrics["false_negative_rate_miss_rate"] == 0.5
