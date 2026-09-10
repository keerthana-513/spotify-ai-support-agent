"""
Triage and Escalation Decision Engine.
Evaluates incoming customer messages to decide between AUTO_HANDLE and ESCALATE_TO_HUMAN,
providing stated policy reasons, numeric confidence, and evidence flags.
"""
from typing import List, Optional, Tuple

from src.config import (
    EscalationAction,
    EscalationReason,
    IntentType,
)
from src.escalation_engine import (
    ProductionEscalationEngine,
    SimpleRuleEscalationBaseline,
    TrivialEscalationBaseline,
)

__all__ = [
    "EscalationAction",
    "EscalationReason",
    "ProductionEscalationEngine",
    "SimpleRuleEscalationBaseline",
    "TrivialEscalationBaseline",
    "EscalationEngine",
]


class EscalationEngine(ProductionEscalationEngine):
    """
    Standard interface alias for ProductionEscalationEngine.
    Decides between AUTO_HANDLE and ESCALATE_TO_HUMAN.
    """
    pass
