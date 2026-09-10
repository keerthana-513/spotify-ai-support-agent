"""
Unit tests for escalation decision engine.
"""
from src.config import EscalationAction, EscalationReason, IntentType
from src.escalation_engine import (
    ProductionEscalationEngine,
    SimpleRuleEscalationBaseline,
    TrivialEscalationBaseline,
)


def test_trivial_escalation_never_escalates():
    engine = TrivialEscalationBaseline()
    action, reason, conf, flags = engine.decide("Help my account was hacked!", IntentType.ACCOUNT_SECURITY_ACCESS, 0.9)
    assert action == EscalationAction.AUTO_HANDLE


def test_production_escalation_critical_security():
    engine = ProductionEscalationEngine()
    query = "My account was hacked and someone changed my email address!"
    action, reason, conf, flags = engine.decide(query, IntentType.ACCOUNT_SECURITY_ACCESS, 0.9)
    assert action == EscalationAction.ESCALATE
    assert reason == EscalationReason.ACCOUNT_SECURITY_RISK
    assert "SECURITY_FLAG" in flags


def test_production_escalation_billing_policy():
    engine = ProductionEscalationEngine()
    query = "Why did my bank card get charged twice for Spotify Premium?"
    action, reason, conf, flags = engine.decide(query, IntentType.BILLING_AND_SUBSCRIPTION, 0.85)
    assert action == EscalationAction.ESCALATE
    assert reason == EscalationReason.PII_OR_BILLING_LOOKUP


def test_production_escalation_churn_threat():
    engine = ProductionEscalationEngine()
    query = "Horrible service! I am cancelling my subscription and switching to Apple Music!"
    action, reason, conf, flags = engine.decide(query, IntentType.FEEDBACK_AND_PRAISE, 0.8)
    assert action == EscalationAction.ESCALATE
    assert reason == EscalationReason.HIGH_SENTIMENT_OR_CHURN


def test_production_escalation_safe_playback():
    engine = ProductionEscalationEngine()
    query = "Spotify crashes when playing music offline on my Android."
    action, reason, conf, flags = engine.decide(query, IntentType.TECHNICAL_APP_CRASH, 0.60)
    assert action == EscalationAction.AUTO_HANDLE
    assert reason == EscalationReason.NONE
