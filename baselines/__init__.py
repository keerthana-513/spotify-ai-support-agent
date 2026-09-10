"""
Baselines Package for SpotifyCares AI Customer Support Agent.
Includes:
- Baseline 1: Trivial Baseline (Majority Intent, Static Macro Reply, Zero Escalation)
- Baseline 2: Simple Baseline (TF-IDF + Logistic Regression, Jaccard Nearest-Neighbor, Keyword Escalation)
"""
from baselines.simple_baseline import SimpleBaselineAgent
from baselines.trivial import TrivialBaselineAgent

__all__ = ["TrivialBaselineAgent", "SimpleBaselineAgent"]
