"""
Baseline 1: Trivial Support Agent.
Implements a legitimate majority-class and default response heuristic:
1. Intent: Always predicts the empirical majority class (TECHNICAL_APP_CRASH).
2. Escalation: Static policy (never escalates; always attempts AUTO_HANDLE).
3. Reply: Emits a standard canned support macro directing users to support.spotify.com.
"""
from typing import Any, Dict, List, Optional, Tuple, Union

from src.config import (
    CustomerQuery,
    EscalationAction,
    EscalationReason,
    IntentType,
)
from src.escalation_engine import TrivialEscalationBaseline
from src.intent_classifier import TrivialBaselineClassifier
from src.reply_generator import TrivialReplyBaseline


class TrivialBaselineAgent:
    """
    Trivial support agent baseline.
    Represents the simplest rule-of-thumb support automation.
    """

    def __init__(self, majority_intent: IntentType = IntentType.TECHNICAL_APP_CRASH):
        self.intent_classifier = TrivialBaselineClassifier(majority_intent=majority_intent)
        self.escalation_engine = TrivialEscalationBaseline()
        self.reply_generator = TrivialReplyBaseline()

    def process_query(self, query: Union[str, CustomerQuery]) -> Dict[str, Any]:
        """
        Process a customer query using the trivial heuristic.
        Returns the standard structured assignment schema.
        """
        text = query.text if isinstance(query, CustomerQuery) else str(query)

        intent, intent_conf = self.intent_classifier.predict(text)
        action, reason, esc_conf, flags = self.escalation_engine.decide(text, intent, intent_conf)
        reply, sources = self.reply_generator.generate_reply(text, intent, action, reason)

        decision_str = "ESCALATE_TO_HUMAN" if action in (EscalationAction.ESCALATE, EscalationAction.ESCALATE_TO_HUMAN) else "AUTO_HANDLE"

        return {
            "intent": intent.value,
            "intent_confidence": round(intent_conf, 4),
            "reply": reply,
            "decision": decision_str,
            "escalation_reason": reason.value if hasattr(reason, "value") else str(reason),
            "evidence": sources,
        }

    def __call__(self, query: Union[str, CustomerQuery]) -> Dict[str, Any]:
        return self.process_query(query)
