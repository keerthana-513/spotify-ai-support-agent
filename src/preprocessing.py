"""
Text Preprocessing and Normalization Module for Support Tweets.
Cleans raw Twitter noise, strips anonymized handles, normalizes URLs,
removes support agent signatures, and filters non-English content.
"""
import html
import re
from typing import Optional


def clean_tweet_text(text: str) -> str:
    """
    Clean Twitter noise while preserving essential semantic content.
    - Resolves HTML entities (&amp; -> &, &lt; -> <)
    - Removes anonymous user handles (@115888, @SpotifyCares)
    - Normalizes t.co short links
    - Strips agent signature tags (e.g. /TF, /JU, ^IP)
    - Normalizes punctuation repetitions (e.g. !!!!!!! -> !)
    - Collapses excess whitespace
    """
    if not text or not isinstance(text, str):
        return ""

    # Unescape HTML entities
    cleaned = html.unescape(text)

    # Remove twitter handles (@user, @SpotifyCares, @115888)
    cleaned = re.sub(r"@\w+", "", cleaned)

    # Remove t.co shortlinks
    cleaned = re.sub(r"https?://t\.co/\S+", "", cleaned)

    # Remove trailing support agent signatures like /TF, /JU, /AP, ^IP, /RV
    cleaned = re.sub(r"\s+[/^][A-Z]{2}\b", "", cleaned)

    # Remove excessive punctuation repetitions (e.g. !!!!!!! -> !)
    cleaned = re.sub(r"([!?.,])\1+", r"\1", cleaned)

    # Normalize whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def is_english(text: str) -> bool:
    """
    Fast lexical heuristic to filter non-English tweets (<1% of Spotify dataset).
    Checks ASCII character density and common English function word overlap.
    """
    if not text:
        return False

    # Check ASCII character density (>= 80%)
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    if ascii_chars / len(text) < 0.80:
        return False

    # Common English stop words
    common_en = {
        "the", "to", "and", "my", "is", "in", "it", "you", "that", "he", "was",
        "for", "on", "are", "with", "as", "i", "his", "they", "be", "at", "one",
        "have", "this", "from", "or", "had", "by", "not", "word", "but", "what",
        "some", "we", "can", "out", "other", "were", "all", "there", "when", "up",
        "use", "your", "how", "said", "an", "each", "she", "which", "do", "their",
        "time", "if", "will", "way", "about", "many", "then", "them", "write",
        "would", "like", "so", "these", "her", "long", "make", "thing", "see",
        "him", "two", "has", "look", "more", "day", "could", "go", "come", "did",
        "number", "sound", "no", "most", "people", "water", "than", "first", "help",
        "app", "song", "play", "account", "music", "spotify"
    }
    words = set(re.findall(r"\b[a-z]{2,}\b", text.lower()))
    intersection = words.intersection(common_en)
    return len(intersection) >= 2
