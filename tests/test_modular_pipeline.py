"""
Unit tests for modular pipeline components:
- Preprocessing and conversation builder
- Retriever evidence matching
- Agent Section 6 output dictionary schema
- Baseline 1 and Baseline 2 execution
- Automated evaluation metrics calculation
"""
from baselines.simple_baseline import SimpleBaselineAgent
from baselines.trivial import TrivialBaselineAgent
from evaluation.judge import LLMAsJudge
from evaluation.metrics import (
    compute_confusion_matrix,
    evaluate_escalation_metrics,
    evaluate_intent_metrics,
)
from src.agent import SpotifySupportAgent
from src.config import EscalationAction, IntentType
from src.conversation_builder import extract_primary_pair, parse_conversation_turns
from src.preprocessing import clean_tweet_text, is_english
from src.retriever import LexicalRetriever


def test_preprocessing_cleaning():
    raw = "@SpotifyCares @115888 Why did my app crash??? https://t.co/xyz123 /TF"
    cleaned = clean_tweet_text(raw)
    assert "@SpotifyCares" not in cleaned
    assert "@115888" not in cleaned
    assert "https://t.co" not in cleaned
    assert "/TF" not in cleaned
    assert "crash?" in cleaned


def test_english_heuristic():
    assert is_english("Why is my Spotify offline music not playing?") is True
    assert is_english("Hola mi cuenta no funciona por favor ayuda") is False


def test_conversation_builder_turn_parsing():
    raw_conv = (
        "Customer: My songs keep pausing on desktop.\n"
        "Support: Hey! Try logging out and back in to see if that helps /TF"
    )
    turns = parse_conversation_turns(raw_conv)
    assert len(turns) == 2
    assert turns[0]["speaker"] == "Customer"
    assert turns[1]["speaker"] == "Support"

    pair = extract_primary_pair(turns)
    assert pair is not None
    assert "keep pausing" in pair[0]


def test_lexical_retriever():
    retriever = LexicalRetriever()
    results = retriever.retrieve("offline download songs", top_k=2)
    assert isinstance(results, list)
    if results:
        assert "customer_message" in results[0]
        assert "historical_reply" in results[0]
        assert "similarity" in results[0]


def test_agent_section_6_structured_output():
    agent = SpotifySupportAgent()
    query = "Why did my bank card get charged twice for Spotify Premium?"
    pred = agent(query)

    assert isinstance(pred, dict)
    assert "intent" in pred
    assert "intent_confidence" in pred
    assert "reply" in pred
    assert "decision" in pred
    assert "escalation_reason" in pred
    assert "evidence" in pred

    assert pred["decision"] in ("AUTO_HANDLE", "ESCALATE_TO_HUMAN")
    assert isinstance(pred["evidence"], list)
    assert isinstance(pred["intent_confidence"], float)


def test_baseline_1_trivial_agent():
    b1 = TrivialBaselineAgent()
    pred = b1("Any random query")
    assert pred["intent"] == IntentType.TECHNICAL_APP_CRASH.value
    assert pred["decision"] == "AUTO_HANDLE"
    assert "support.spotify.com" in pred["reply"]


def test_baseline_2_simple_agent():
    b2 = SimpleBaselineAgent()
    pred = b2("Someone hacked my account and changed my password!")
    assert pred["decision"] == "ESCALATE_TO_HUMAN"
    assert "DM" in pred["reply"] or "direct message" in pred["reply"].lower()


def test_evaluation_intent_metrics():
    trues = ["TECHNICAL_APP_CRASH", "BILLING_AND_SUBSCRIPTION", "TECHNICAL_APP_CRASH"]
    preds = ["TECHNICAL_APP_CRASH", "BILLING_AND_SUBSCRIPTION", "FEEDBACK_AND_PRAISE"]
    m = evaluate_intent_metrics(trues, preds)
    assert m["accuracy"] == round(2 / 3, 4)
    assert "macro_f1" in m
    assert "confusion_matrix" in m


def test_evaluation_escalation_metrics():
    trues = [True, False, True, False]
    preds = [True, False, False, False]
    m = evaluate_escalation_metrics(trues, preds)
    assert m["tp"] == 1
    assert m["fn"] == 1
    assert m["false_auto_handle_rate"] == 0.5


def test_llm_as_judge_rubric_structure():
    judge = LLMAsJudge()
    score = judge.judge(
        customer_message="Why does my app crash?",
        agent_reply="Hey! Try a clean reinstall here: spoti.fi/reinstall. That should fix it!",
        escalation_action="AUTO_HANDLE",
        reference_resolution="Hey! Reinstalling the app from spoti.fi/reinstall often helps.",
        true_escalate=False,
    )
    assert 1.0 <= score.relevance <= 5.0
    assert 1.0 <= score.groundedness <= 5.0
    assert 1.0 <= score.overall <= 5.0
    assert score.unsupported_claims == 5.0
