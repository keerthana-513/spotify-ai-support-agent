"""
Unit tests for grounded reply generation.
"""
from src.config import EscalationAction, EscalationReason, IntentType
from src.reply_generator import (
    GroundedRAGReplyGenerator,
    SimpleReplyBaseline,
    TrivialReplyBaseline,
)


def test_trivial_reply_returns_static_macro():
    gen = TrivialReplyBaseline()
    reply, sources = gen.generate_reply("help", IntentType.TECHNICAL_APP_CRASH, EscalationAction.AUTO_HANDLE, EscalationReason.NONE)
    assert "support.spotify.com" in reply
    assert len(sources) == 0


def test_grounded_reply_escalation_dm_instructions():
    gen = GroundedRAGReplyGenerator()
    reply, sources = gen.generate_reply(
        "I was charged twice",
        IntentType.BILLING_AND_SUBSCRIPTION,
        EscalationAction.ESCALATE,
        EscalationReason.PII_OR_BILLING_LOOKUP,
    )
    assert "Direct Message" in reply or "DM" in reply
    assert "backstage" in reply or "account" in reply


def test_grounded_reply_playlist_recovery():
    gen = GroundedRAGReplyGenerator()
    reply, sources = gen.generate_reply(
        "I accidentally deleted my favorite playlist",
        IntentType.CONTENT_CATALOG_PLAYLIST,
        EscalationAction.AUTO_HANDLE,
        EscalationReason.NONE,
    )
    assert "Recover playlists" in reply or "spotify.com/account" in reply
