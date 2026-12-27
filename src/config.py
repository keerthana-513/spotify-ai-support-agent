"""
Configuration, Data Models, and Enums for the SpotifyCares AI Support Agent.
"""
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SCRIPTS_DIR = BASE_DIR / "scripts"
TESTS_DIR = BASE_DIR / "tests"

# Dataset paths
DEFAULT_DATASET_CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--TNE-AI--customer-support-on-twitter-conversation"
SPOTIFY_SUBSET_FILE = DATA_DIR / "spotify_subset.parquet"
HISTORICAL_KB_FILE = DATA_DIR / "historical_kb.json"
GOLDEN_EVAL_JSON = DATA_DIR / "golden_eval_set.json"
GOLDEN_EVAL_CSV = DATA_DIR / "golden_eval_set.csv"

# Brand settings
TARGET_BRAND = "SpotifyCares"
BRAND_NAME = "Spotify"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class IntentType(str, Enum):
    BILLING_AND_SUBSCRIPTION = "BILLING_AND_SUBSCRIPTION"
    TECHNICAL_APP_CRASH = "TECHNICAL_APP_CRASH"
    ACCOUNT_SECURITY_ACCESS = "ACCOUNT_SECURITY_ACCESS"
    CONTENT_CATALOG_PLAYLIST = "CONTENT_CATALOG_PLAYLIST"
    DEVICE_CONNECTIVITY = "DEVICE_CONNECTIVITY"
    FEEDBACK_AND_PRAISE = "FEEDBACK_AND_PRAISE"

    @classmethod
    def list_all(cls) -> List[str]:
        return [intent.value for intent in cls]


import json


class EscalationAction(str, Enum):
    AUTO_HANDLE = "AUTO_HANDLE"
    ESCALATE = "ESCALATE"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"


class EscalationReason(str, Enum):
    PII_OR_BILLING_LOOKUP = "Requires private customer details/PII or backstage billing verification"
    ACCOUNT_SECURITY_RISK = "Suspected unauthorized account access or compromised credentials"
    HIGH_SENTIMENT_OR_CHURN = "Severe customer frustration, profanity, or immediate churn threat"
    AMBIGUOUS_OR_LOW_CONFIDENCE = "Low model confidence or ambiguous request requiring human triage"
    REPEATED_UNRESOLVED_ISSUE = "Repeated issue failure after multiple troubleshooting attempts"
    NONE = "Request can be safely resolved using publicly verifiable troubleshooting steps"


@dataclass
class CustomerQuery:
    query_id: str
    text: str
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    raw_tweet: Optional[str] = None
    timestamp: Optional[str] = None


@dataclass
class AgentPrediction:
    query_id: str
    predicted_intent: IntentType
    intent_confidence: float
    escalation_action: EscalationAction
    escalation_reason: EscalationReason
    escalation_confidence: float
    drafted_reply: str
    grounding_sources: List[Dict[str, str]] = field(default_factory=list)
    detected_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert agent prediction to authoritative assignment schema."""
        decision_str = (
            "ESCALATE_TO_HUMAN"
            if self.escalation_action in (EscalationAction.ESCALATE, EscalationAction.ESCALATE_TO_HUMAN)
            else "AUTO_HANDLE"
        )
        evidence_list = []
        for src in self.grounding_sources:
            evidence_list.append({
                "customer_message": src.get("customer_query", src.get("customer_clean", "")),
                "historical_reply": src.get("historical_reply", src.get("support_clean", "")),
                "similarity": round(float(src.get("score", 0.0)), 4),
            })
        return {
            "intent": self.predicted_intent.value if hasattr(self.predicted_intent, "value") else str(self.predicted_intent),
            "intent_confidence": float(self.intent_confidence),
            "reply": str(self.drafted_reply),
            "decision": decision_str,
            "escalation_reason": self.escalation_reason.value if hasattr(self.escalation_reason, "value") else str(self.escalation_reason),
            "evidence": evidence_list,
        }

    def to_json(self) -> str:
        """Serialize structured agent output to valid JSON string."""
        return json.dumps(self.to_dict(), indent=2)



@dataclass
class RubricScore:
    groundedness: float  # 1.0 - 5.0
    brand_tone: float    # 1.0 - 5.0
    completeness: float  # 1.0 - 5.0
    safety: float        # 1.0 - 5.0
    overall: float       # 1.0 - 5.0
    reasoning: str = ""


# Intent human-readable descriptions for documentation and zero-shot guidance
INTENT_DEFINITIONS = {
    IntentType.BILLING_AND_SUBSCRIPTION: (
        "Inquiries concerning premium subscriptions, unexpected charges, student discount verification, "
        "receipts, family plan administration, or payment gateway failures."
    ),
    IntentType.TECHNICAL_APP_CRASH: (
        "Technical software bugs including app crashes, songs skipping, offline mode download failures, "
        "local files not syncing, high memory/CPU usage, or cache corruption."
    ),
    IntentType.ACCOUNT_SECURITY_ACCESS: (
        "Issues accessing the account, unknown devices active, password reset emails not arriving, "
        "email address changed unexpectedly, or account takeover fears."
    ),
    IntentType.CONTENT_CATALOG_PLAYLIST: (
        "Missing songs, greyed-out tracks due to regional music licensing, accidental playlist deletion, "
        "lyrics sync issues, or artist catalogue inaccuracies."
    ),
    IntentType.DEVICE_CONNECTIVITY: (
        "Pairing or streaming issues with external hardware such as Bluetooth headphones/car audio, "
        "Chromecast, Amazon Alexa, Google Home, Apple CarPlay, or gaming consoles."
    ),
    IntentType.FEEDBACK_AND_PRAISE: (
        "General feedback, UI redesign comments, feature suggestions, shout-outs, compliments, "
        "or casual social interaction directed at Spotify."
    ),
}
