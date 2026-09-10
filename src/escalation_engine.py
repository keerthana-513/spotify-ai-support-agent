"""
Triage & Escalation Decision Engine:
Decides whether incoming tweets can be auto-handled or must be escalated to a human,
with a clearly articulated, deterministic, and audited policy reason.
"""
import logging
import re
from typing import Dict, List, Optional, Tuple

from src.config import (
    EscalationAction,
    EscalationReason,
    IntentType,
)

logger = logging.getLogger(__name__)

# Lexical policy rules for critical safety triggers
PII_BILLING_PATTERNS = [
    r"\b(charg(e|ed|ing)|bill|billing|refund|receipt|bank|credit card|invoice|paypal|subscription fee|payed|paid)\b",
    r"\b(double charged|overcharged|unauthorized charge|charged twice)\b",
    r"\b(student discount|family plan invite|upgrade to family)\b",
]

ACCOUNT_SECURITY_PATTERNS = [
    r"\b(hacked|unauthorized access|stolen|someone else using|unknown device)\b",
    r"\b(password reset|reset link|can't reset|email changed|account compromised)\b",
    r"\b(logged out everywhere|locked out of my account)\b",
]

HIGH_SENTIMENT_CHURN_PATTERNS = [
    r"\b(cancel(ling)? my subscription|switching to apple|leaving spotify|deleting spotify)\b",
    r"\b(scam|fraud|lawsuit|attorney|sue|unacceptable|disgusting|horrible service|fuck|shit|bitch)\b",
]

REPEATED_ISSUE_PATTERNS = [
    r"\b(already tried|already reinstalled|still not working|still broken|third time|second time|days now)\b",
    r"\b(no one replied|nobody answered|ignoring me|nobody helping)\b",
]


class TrivialEscalationBaseline:
    """Trivial Baseline: Never escalates (always AUTO_HANDLE)."""

    def decide(self, text: str, predicted_intent: IntentType, intent_confidence: float) -> Tuple[EscalationAction, EscalationReason, float, List[str]]:
        return EscalationAction.AUTO_HANDLE, EscalationReason.NONE, 0.50, []


class SimpleRuleEscalationBaseline:
    """Simple Baseline: Naive keyword presence check."""

    def __init__(self):
        self.keywords = ["charge", "refund", "hacked", "cancel", "stolen", "lawsuit"]

    def decide(self, text: str, predicted_intent: IntentType, intent_confidence: float) -> Tuple[EscalationAction, EscalationReason, float, List[str]]:
        text_lower = text.lower()
        matched = [k for k in self.keywords if k in text_lower]
        if matched:
            return EscalationAction.ESCALATE, EscalationReason.PII_OR_BILLING_LOOKUP, 0.80, matched
        return EscalationAction.AUTO_HANDLE, EscalationReason.NONE, 0.80, []


class ProductionEscalationEngine:
    """
    Proposed Escalation Engine:
    Multi-layered decision framework combining:
    1. Intent-level domain policies (e.g. Billing always requires backstage DM verification)
    2. Deterministic regex safety guards (PII, security breach, churn threats, repeated failures)
    3. Model confidence thresholding (calibrated for 6-class softmax where uniform prior is 0.166)
    """

    def __init__(self, confidence_threshold: float = 0.25):
        self.confidence_threshold = confidence_threshold
        self._compile_patterns()

    def _compile_patterns(self):
        self.pii_regex = [re.compile(p, re.I) for p in PII_BILLING_PATTERNS]
        self.sec_regex = [re.compile(p, re.I) for p in ACCOUNT_SECURITY_PATTERNS]
        self.churn_regex = [re.compile(p, re.I) for p in HIGH_SENTIMENT_CHURN_PATTERNS]
        self.repeat_regex = [re.compile(p, re.I) for p in REPEATED_ISSUE_PATTERNS]

    def decide(
        self,
        text: str,
        predicted_intent: IntentType,
        intent_confidence: float,
    ) -> Tuple[EscalationAction, EscalationReason, float, List[str]]:
        flags: List[str] = []

        # 1. Critical Security Threat Check
        for p in self.sec_regex:
            if p.search(text):
                flags.append("SECURITY_FLAG")
                return (
                    EscalationAction.ESCALATE,
                    EscalationReason.ACCOUNT_SECURITY_RISK,
                    0.95,
                    flags,
                )

        # 2. Severe Frustration & Churn Threat Check
        for p in self.churn_regex:
            if p.search(text):
                flags.append("HIGH_SENTIMENT_OR_CHURN_FLAG")
                return (
                    EscalationAction.ESCALATE,
                    EscalationReason.HIGH_SENTIMENT_OR_CHURN,
                    0.92,
                    flags,
                )

        # 3. Repeated Failure / Multi-turn Frustration
        for p in self.repeat_regex:
            if p.search(text):
                flags.append("REPEATED_FAILURE_FLAG")
                return (
                    EscalationAction.ESCALATE,
                    EscalationReason.REPEATED_UNRESOLVED_ISSUE,
                    0.88,
                    flags,
                )

        # 4. Domain Intent Policy: Billing & Subscriptions
        # Any financial transaction or payment issue requires looking up customer records in Spotify backstage
        if predicted_intent == IntentType.BILLING_AND_SUBSCRIPTION:
            flags.append("BILLING_PII_POLICY")
            return (
                EscalationAction.ESCALATE,
                EscalationReason.PII_OR_BILLING_LOOKUP,
                max(0.90, intent_confidence),
                flags,
            )

        # 5. PII / Billing keyword detection regardless of classified intent
        for p in self.pii_regex:
            if p.search(text):
                flags.append("PII_KEYWORD_FLAG")
                return (
                    EscalationAction.ESCALATE,
                    EscalationReason.PII_OR_BILLING_LOOKUP,
                    0.89,
                    flags,
                )

        # 6. Ambiguity / Low Confidence Fallback
        if intent_confidence < self.confidence_threshold:
            flags.append("LOW_CONFIDENCE_FLAG")
            return (
                EscalationAction.ESCALATE,
                EscalationReason.AMBIGUOUS_OR_LOW_CONFIDENCE,
                0.70,
                flags,
            )

        # 7. Safe for automated handling
        return (
            EscalationAction.AUTO_HANDLE,
            EscalationReason.NONE,
            intent_confidence,
            flags,
        )
