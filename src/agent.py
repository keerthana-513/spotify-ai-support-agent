"""
Unified SpotifyCares AI Customer Support Agent.
Integrates Intent Classification, Escalation Engine, and Grounded Reply Generation.
"""
import uuid
from typing import Any, Dict, List, Optional, Union

from src.config import (
    AgentPrediction,
    CustomerQuery,
    EscalationAction,
    EscalationReason,
    IntentType,
)
from src.escalation_engine import ProductionEscalationEngine
from src.intent_classifier import SemanticIntentClassifier
from src.reply_generator import GroundedRAGReplyGenerator


class SpotifySupportAgent:
    """
    Production-grade AI Support Agent for @SpotifyCares.
    """

    def __init__(
        self,
        intent_classifier: Optional[SemanticIntentClassifier] = None,
        escalation_engine: Optional[ProductionEscalationEngine] = None,
        reply_generator: Optional[GroundedRAGReplyGenerator] = None,
    ):
        self.intent_classifier = intent_classifier or SemanticIntentClassifier()
        self.escalation_engine = escalation_engine or ProductionEscalationEngine()
        self.reply_generator = reply_generator or GroundedRAGReplyGenerator()

    def process_query(self, query: Union[str, CustomerQuery]) -> AgentPrediction:
        """
        Processes an incoming customer tweet through the full support pipeline.
        """
        if isinstance(query, str):
            query_obj = CustomerQuery(query_id=str(uuid.uuid4())[:8], text=query)
        else:
            query_obj = query

        text = query_obj.text.strip()

        # Step 1: Intent Classification
        predicted_intent, intent_conf = self.intent_classifier.predict(text)

        # Step 2: Escalation & Triage Decision
        action, reason, esc_conf, flags = self.escalation_engine.decide(
            text=text,
            predicted_intent=predicted_intent,
            intent_confidence=intent_conf,
        )

        # Step 3: Grounded Reply Generation
        reply, sources = self.reply_generator.generate_reply(
            query_text=text,
            predicted_intent=predicted_intent,
            action=action,
            reason=reason,
        )

        return AgentPrediction(
            query_id=query_obj.query_id,
            predicted_intent=predicted_intent,
            intent_confidence=round(intent_conf, 4),
            escalation_action=action,
            escalation_reason=reason,
            escalation_confidence=round(esc_conf, 4),
            drafted_reply=reply,
            grounding_sources=sources,
            detected_flags=flags,
        )

    def __call__(self, query: Union[str, CustomerQuery]) -> Dict[str, Any]:
        """Callable interface returning authoritative assignment dictionary schema."""
        return self.process_query(query).to_dict()

    def predict_json(self, query: Union[str, CustomerQuery]) -> str:
        """Returns valid formatted JSON string matching Section 6 output schema."""
        return self.process_query(query).to_json()

    def process_batch(self, queries: List[Union[str, CustomerQuery]]) -> List[AgentPrediction]:
        return [self.process_query(q) for q in queries]

