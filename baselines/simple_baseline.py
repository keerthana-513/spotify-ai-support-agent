"""
Baseline 2: Simple Non-LLM Support Agent.
Implements a classic, interpretable machine learning and retrieval baseline:
1. Intent: TF-IDF (1-2 ngrams) + Regularized Logistic Regression.
2. Escalation: Heuristic keyword checking for high-risk tokens ('charge', 'refund', 'hacked', 'cancel', 'stolen').
3. Reply: Lexical nearest-neighbor retrieval from verified historical resolutions.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.config import (
    CustomerQuery,
    EscalationAction,
    EscalationReason,
    HISTORICAL_KB_FILE,
    IntentType,
)
from src.escalation_engine import SimpleRuleEscalationBaseline
from src.intent_classifier import SimpleTFIDFClassifier
from src.reply_generator import SimpleReplyBaseline


class SimpleBaselineAgent:
    """
    Simple classical NLP support agent.
    Clear, interpretable, and reproducible without deep learning or LLM calls.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        kb_path: Optional[Path] = None,
    ):
        self.intent_classifier = SimpleTFIDFClassifier(model_path=model_path)
        self.escalation_engine = SimpleRuleEscalationBaseline()
        self.reply_generator = SimpleReplyBaseline(kb_path=kb_path or HISTORICAL_KB_FILE)

    def process_query(self, query: Union[str, CustomerQuery]) -> Dict[str, Any]:
        """
        Process a customer query using TF-IDF and keyword retrieval.
        Returns the standard structured assignment schema.
        """
        text = query.text if isinstance(query, CustomerQuery) else str(query)

        # 1. Intent prediction via TF-IDF + Logistic Regression
        intent, intent_conf = self.intent_classifier.predict(text)

        # 2. Heuristic keyword escalation check
        action, reason, esc_conf, flags = self.escalation_engine.decide(text, intent, intent_conf)

        # 3. Nearest-neighbor lexical retrieval
        reply, sources = self.reply_generator.generate_reply(text, intent, action, reason)

        decision_str = "ESCALATE_TO_HUMAN" if action in (EscalationAction.ESCALATE, EscalationAction.ESCALATE_TO_HUMAN) else "AUTO_HANDLE"

        evidence_list = []
        for src in sources:
            evidence_list.append({
                "customer_message": src.get("customer_query", ""),
                "historical_reply": src.get("historical_reply", ""),
                "similarity": round(float(src.get("score", 0.5)), 4),
            })

        return {
            "intent": intent.value,
            "intent_confidence": round(intent_conf, 4),
            "reply": reply,
            "decision": decision_str,
            "escalation_reason": reason.value if hasattr(reason, "value") else str(reason),
            "evidence": evidence_list,
        }

    def __call__(self, query: Union[str, CustomerQuery]) -> Dict[str, Any]:
        return self.process_query(query)
