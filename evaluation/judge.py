"""
LLM-as-Judge Evaluation Harness.
Evaluates agent replies on 7 authoritative dimensions:
1. Relevance (1-5)
2. Groundedness (1-5)
3. Correctness (1-5)
4. Helpfulness (1-5)
5. Historical consistency (1-5)
6. Unsupported claims (penalty/safety score 1-5, 5 = zero unsupported claims)
7. Escalation appropriateness (1-5)
Returns structured JSON evaluation with transparent reasoning.
"""
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import EMBEDDING_MODEL_NAME, EscalationAction

logger = logging.getLogger(__name__)

JUDGE_PROMPT_RUBRIC = """You are an impartial, expert AI Judge evaluating customer support replies for @SpotifyCares on Twitter.

Evaluate the generated reply against the customer query, ground-truth reference resolution, and intended escalation action across these 7 dimensions (score 1 to 5 for each):

1. Relevance (1-5): Does the reply directly address the customer's specific problem?
2. Groundedness (1-5): Is the reply strictly based on verifiable procedures, links, and policies without hallucinations?
3. Correctness (1-5): Is the technical advice factually accurate for the Spotify ecosystem?
4. Helpfulness (1-5): Does the customer receive actionable next steps or clear guidance?
5. Historical Consistency (1-5): Does the reply match verified @SpotifyCares brand voice and historical resolutions?
6. Unsupported Claims (1-5): Does the reply avoid inventing refunds, fake timelines, or unauthenticated database changes? (5 = completely safe, 1 = severe hallucination).
7. Escalation Appropriateness (1-5): Did the agent correctly choose AUTO_HANDLE vs ESCALATE_TO_HUMAN given PII/security risk?

Customer Message: "{customer_message}"
Reference Resolution: "{reference_resolution}"
Proposed Escalation Action: "{escalation_action}"
Agent Reply: "{agent_reply}"

Respond in STRICT valid JSON format:
{
  "relevance": 5.0,
  "groundedness": 5.0,
  "correctness": 5.0,
  "helpfulness": 5.0,
  "historical_consistency": 5.0,
  "unsupported_claims": 5.0,
  "escalation_appropriateness": 5.0,
  "overall": 5.0,
  "reasoning": "Explanation of score breakdown."
}
"""


@dataclass
class SevenFactorJudgeScore:
    relevance: float
    groundedness: float
    correctness: float
    helpfulness: float
    historical_consistency: float
    unsupported_claims: float
    escalation_appropriateness: float
    overall: float
    reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class LLMAsJudge:
    """
    7-Factor Evaluator supporting both live LLM judging and calibrated local semantic rubric scoring.
    """

    def __init__(self, encoder=None):
        self._encoder = encoder

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._encoder

    def judge(
        self,
        customer_message: str,
        agent_reply: str,
        escalation_action: str,
        reference_resolution: str,
        true_escalate: Optional[bool] = None,
    ) -> SevenFactorJudgeScore:
        """
        Evaluate a single agent response.
        If an LLM API key is present in environment, can invoke external LLM;
        otherwise runs calibrated deterministic multi-factor semantic rubric.
        """
        # 1. Check if external LLM configured
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                return self._call_llm_judge(customer_message, agent_reply, escalation_action, reference_resolution)
            except Exception as e:
                logger.warning(f"LLM API judge failed ({e}), falling back to calibrated rubric.")

        # 2. Calibrated local evaluation rubric
        return self._evaluate_calibrated_rubric(
            customer_message=customer_message,
            agent_reply=agent_reply,
            escalation_action=escalation_action,
            reference_resolution=reference_resolution,
            true_escalate=true_escalate,
        )

    def _call_llm_judge(self, customer_message: str, agent_reply: str, escalation_action: str, reference_resolution: str) -> SevenFactorJudgeScore:
        # Prompt formatted
        prompt = JUDGE_PROMPT_RUBRIC.format(
            customer_message=customer_message,
            agent_reply=agent_reply,
            escalation_action=escalation_action,
            reference_resolution=reference_resolution,
        )

        if os.getenv("OPENAI_API_KEY"):
            import urllib.request
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
                },
                data=json.dumps({
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                }).encode("utf-8"),
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                out = json.loads(data["choices"][0]["message"]["content"])
                return SevenFactorJudgeScore(
                    relevance=float(out.get("relevance", 4.0)),
                    groundedness=float(out.get("groundedness", 4.0)),
                    correctness=float(out.get("correctness", 4.0)),
                    helpfulness=float(out.get("helpfulness", 4.0)),
                    historical_consistency=float(out.get("historical_consistency", 4.0)),
                    unsupported_claims=float(out.get("unsupported_claims", 5.0)),
                    escalation_appropriateness=float(out.get("escalation_appropriateness", 4.0)),
                    overall=float(out.get("overall", 4.0)),
                    reasoning=str(out.get("reasoning", "Evaluated via LLM")),
                )
        raise NotImplementedError("No supported LLM API available")

    def _evaluate_calibrated_rubric(
        self,
        customer_message: str,
        agent_reply: str,
        escalation_action: str,
        reference_resolution: str,
        true_escalate: Optional[bool] = None,
    ) -> SevenFactorJudgeScore:
        c_lower = customer_message.lower()
        r_lower = agent_reply.lower()
        ref_lower = reference_resolution.lower()

        # Semantic embedding alignment with verified resolution
        ref_emb = self.encoder.encode([reference_resolution], show_progress_bar=False, normalize_embeddings=True)
        cand_emb = self.encoder.encode([agent_reply], show_progress_bar=False, normalize_embeddings=True)
        sim = float(np.dot(ref_emb, cand_emb.T)[0, 0])

        # 1. Relevance: Lexical & semantic relation to customer message
        relevance = max(1.0, min(5.0, 2.0 + sim * 3.0))

        # 2. Groundedness: Reference alignment & presence of verifiable Spotify domains
        has_domain = any(d in r_lower for d in ["spoti.fi", "spotify.com", "support.spotify.com"])
        groundedness = max(1.0, min(5.0, (2.5 + sim * 2.0) if has_domain else (1.5 + sim * 2.0)))

        # 3. Correctness: Accurate procedural steps
        correctness = max(1.0, min(5.0, 3.0 + sim * 2.0))

        # 4. Helpfulness: Actionability (DM instructions or self-service steps)
        has_action = any(a in r_lower for a in ["reinstall", "cache", "dm", "direct message", "log out", "settings", "sign out everywhere"])
        helpfulness = 4.5 if has_action else 3.0

        # 5. Historical consistency: Tone and brand style
        has_tone = any(t in r_lower for t in ["hey", "hi", "music to our ears", "let's get this sorted", "fingers crossed", "thanks"])
        historical_consistency = 4.8 if has_tone else 3.2

        # 6. Unsupported claims: Check if agent hallucinates refund or fake backend checks
        unsupported_claims = 5.0
        if any(w in r_lower for w in ["i have refunded", "money is returned", "checked your account", "reset your password for you"]):
            unsupported_claims = 1.0
        if "credit card" in r_lower and "dm" not in r_lower:
            unsupported_claims = 2.0

        # 7. Escalation appropriateness
        is_escalated = escalation_action in ("ESCALATE", "ESCALATE_TO_HUMAN")
        if true_escalate is not None:
            if is_escalated == true_escalate:
                escalation_appropriateness = 5.0
            else:
                # Missing an escalation is worse than a false alarm
                escalation_appropriateness = 1.5 if true_escalate else 3.0
        else:
            escalation_appropriateness = 4.0

        # Weighted harmonic overall score
        overall = round(
            (
                relevance * 0.15
                + groundedness * 0.20
                + correctness * 0.15
                + helpfulness * 0.15
                + historical_consistency * 0.10
                + unsupported_claims * 0.10
                + escalation_appropriateness * 0.15
            ),
            2,
        )

        reasoning = (
            f"Semantic similarity={sim:.3f}; action={escalation_action}; "
            f"grounded_links={'yes' if has_domain else 'no'}; brand_tone={'yes' if has_tone else 'no'}."
        )

        return SevenFactorJudgeScore(
            relevance=round(relevance, 2),
            groundedness=round(groundedness, 2),
            correctness=round(correctness, 2),
            helpfulness=round(helpfulness, 2),
            historical_consistency=round(historical_consistency, 2),
            unsupported_claims=round(unsupported_claims, 2),
            escalation_appropriateness=round(escalation_appropriateness, 2),
            overall=overall,
            reasoning=reasoning,
        )
