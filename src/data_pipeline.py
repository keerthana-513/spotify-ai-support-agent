"""
Data Preprocessing, Extraction, and Cleaning Pipeline for SpotifyCares Tweets.
"""
import glob
import html
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.config import (
    DEFAULT_DATASET_CACHE,
    HISTORICAL_KB_FILE,
    SPOTIFY_SUBSET_FILE,
    TARGET_BRAND,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def find_raw_parquet_path() -> Optional[Path]:
    """Locate the cached customer-support parquet file on disk."""
    if SPOTIFY_SUBSET_FILE.exists():
        return SPOTIFY_SUBSET_FILE

    patterns = [
        str(DEFAULT_DATASET_CACHE / "snapshots" / "*" / "data" / "*.parquet"),
        str(Path.home() / ".cache" / "huggingface" / "hub" / "**" / "*.parquet"),
    ]
    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        for m in matches:
            if "customer-support-on-twitter" in m.replace("\\", "/"):
                return Path(m)

    return None


def clean_tweet_text(text: str) -> str:
    """
    Clean Twitter noise while preserving essential semantic content.
    - Resolves HTML entities
    - Removes anonymous user handles (@123456, @SpotifyCares)
    - Normalizes short URLs (https://t.co/...)
    - Strips agent signature tags (e.g. /TF, /JU, ^IP)
    - Normalizes whitespace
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
    """Fast lexical heuristic to filter non-English tweets."""
    if not text:
        return False
    # Check ASCII ratio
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


def parse_conversation_turns(conv_text: str) -> List[Dict[str, str]]:
    """Parse raw multi-turn conversation string into a list of {speaker, text} dictionaries."""
    turns: List[Dict[str, str]] = []
    parts = re.split(r"(?m)^(Customer|Support):", conv_text)
    if len(parts) < 3:
        return turns

    for i in range(1, len(parts), 2):
        speaker = parts[i].strip()
        text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        turns.append({"speaker": speaker, "text": text})

    return turns


def extract_spotify_dataset(limit: Optional[int] = None) -> pd.DataFrame:
    """
    Extracts and parses all Spotify conversations into structured columns:
    - conversation_id
    - customer_raw
    - customer_clean
    - support_raw
    - support_clean
    - turns_count
    - contains_dm_escalation
    """
    if SPOTIFY_SUBSET_FILE.exists():
        logger.info(f"Loading existing Spotify subset from {SPOTIFY_SUBSET_FILE}")
        df = pd.read_parquet(SPOTIFY_SUBSET_FILE)
        return df if limit is None else df.head(limit)

    raw_path = find_raw_parquet_path()
    if not raw_path:
        raise FileNotFoundError("Could not find customer support dataset parquet in cache.")

    logger.info(f"Reading raw dataset from {raw_path}")
    raw_df = pd.read_parquet(raw_path)
    spotify_df = raw_df[raw_df["company"] == TARGET_BRAND].copy()
    logger.info(f"Found {len(spotify_df)} total {TARGET_BRAND} conversations")

    records = []
    dm_regex = re.compile(r"\b(dm|direct message|private message)\b", re.I)

    for idx, row in spotify_df.iterrows():
        conv_id = row["conversation_id"]
        raw_conv = row["conversation"]
        turns = parse_conversation_turns(raw_conv)

        if len(turns) < 2:
            continue
        if turns[0]["speaker"] != "Customer" or turns[1]["speaker"] != "Support":
            continue

        c_raw = turns[0]["text"]
        s_raw = turns[1]["text"]

        c_clean = clean_tweet_text(c_raw)
        s_clean = clean_tweet_text(s_raw)

        if not c_clean or len(c_clean) < 10:
            continue
        if not is_english(c_clean):
            continue

        has_dm = bool(dm_regex.search(s_raw) or dm_regex.search(raw_conv))

        records.append({
            "conversation_id": conv_id,
            "customer_raw": c_raw,
            "customer_clean": c_clean,
            "support_raw": s_raw,
            "support_clean": s_clean,
            "turns_count": len(turns),
            "contains_dm_escalation": has_dm,
        })

    result_df = pd.DataFrame(records)
    logger.info(f"Filtered to {len(result_df)} clean English Customer-Support pairs")

    SPOTIFY_SUBSET_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_parquet(SPOTIFY_SUBSET_FILE, index=False)
    logger.info(f"Saved processed subset to {SPOTIFY_SUBSET_FILE}")

    return result_df if limit is None else result_df.head(limit)


def build_historical_knowledge_base(num_entries: int = 500) -> List[Dict[str, Any]]:
    """
    Builds a high-quality grounding knowledge base of historical resolutions from Spotify support.
    Focuses on informative, solution-oriented replies without purely asking for DMs.
    """
    if HISTORICAL_KB_FILE.exists():
        logger.info(f"Loading historical knowledge base from {HISTORICAL_KB_FILE}")
        with open(HISTORICAL_KB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    df = extract_spotify_dataset()
    # Filter for non-DM or highly informative public resolutions
    candidates = df[~df["contains_dm_escalation"] & (df["support_clean"].str.len() > 40)].copy()

    # If not enough, take top length replies
    if len(candidates) < num_entries:
        candidates = df[df["support_clean"].str.len() > 40].copy()

    sample_pool = candidates.head(num_entries)

    kb_entries = []
    for _, row in sample_pool.iterrows():
        kb_entries.append({
            "id": row["conversation_id"],
            "customer_query": row["customer_clean"],
            "historical_reply": row["support_clean"],
            "raw_support_reply": row["support_raw"],
        })

    HISTORICAL_KB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORICAL_KB_FILE, "w", encoding="utf-8") as f:
        json.dump(kb_entries, f, indent=2)

    logger.info(f"Saved {len(kb_entries)} historical knowledge base entries to {HISTORICAL_KB_FILE}")
    return kb_entries


if __name__ == "__main__":
    df = extract_spotify_dataset()
    print(f"Extraction successful: {len(df)} records available.")
    kb = build_historical_knowledge_base()
    print(f"Knowledge Base built with {len(kb)} entries.")
