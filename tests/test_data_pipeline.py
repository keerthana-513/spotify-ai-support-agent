"""
Unit tests for data preprocessing and cleaning functions.
"""
from src.data_pipeline import clean_tweet_text, is_english, parse_conversation_turns


def test_clean_tweet_text_removes_handles():
    raw = "@115888 @SpotifyCares I need help with my account @john_doe"
    cleaned = clean_tweet_text(raw)
    assert "@115888" not in cleaned
    assert "@SpotifyCares" not in cleaned
    assert "@john_doe" not in cleaned
    assert "need help with my account" in cleaned


def test_clean_tweet_text_removes_tco_links():
    raw = "Check this out https://t.co/xyz123abc for details"
    cleaned = clean_tweet_text(raw)
    assert "https://t.co" not in cleaned
    assert "Check this out for details" in cleaned


def test_clean_tweet_text_strips_agent_signatures():
    raw = "We would love to help you out! /TF"
    cleaned = clean_tweet_text(raw)
    assert not cleaned.endswith("/TF")
    assert "help you out" in cleaned


def test_is_english():
    assert is_english("Why is my Spotify app skipping tracks when I play music?")
    assert is_english("I cannot log into my premium family account.")
    assert not is_english("Hola como estas quiero ayuda por favor con mi cuenta")
    assert not is_english("123456789")


def test_parse_conversation_turns():
    conv = "Customer: Help me please\nSupport: Sure, what is the problem?\nCustomer: App crashes"
    turns = parse_conversation_turns(conv)
    assert len(turns) == 3
    assert turns[0]["speaker"] == "Customer"
    assert turns[0]["text"] == "Help me please"
    assert turns[1]["speaker"] == "Support"
    assert turns[2]["speaker"] == "Customer"
