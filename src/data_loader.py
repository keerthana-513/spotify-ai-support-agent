"""
Data Loader Module for Customer Support Tweets.
Loads raw Kaggle / Hugging Face datasets or processed Spotify subsets,
filters to @SpotifyCares, and supports offline mock/sample fallback.
"""
import glob
import logging
import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_DATASET_CACHE,
    SPOTIFY_SUBSET_FILE,
    TARGET_BRAND,
)
from src.conversation_builder import extract_primary_pair, parse_conversation_turns
from src.preprocessing import clean_tweet_text, is_english

logger = logging.getLogger(__name__)

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


def find_raw_dataset_path() -> Optional[Path]:
    """
    Search standard locations for raw Customer Support on Twitter files:
    1. data/raw/twcs.csv
    2. data/raw/*.parquet
    3. Hugging Face dataset cache
    4. data/raw/sample_raw_tweets.csv (reproducible offline fallback)
    """
    # 1. Check data/raw/ directory
    if (RAW_DATA_DIR / "twcs.csv").exists():
        return RAW_DATA_DIR / "twcs.csv"

    parquet_matches = list(RAW_DATA_DIR.glob("*.parquet"))
    if parquet_matches:
        return parquet_matches[0]

    # 2. Check pre-extracted parquet in data/
    if SPOTIFY_SUBSET_FILE.exists():
        return SPOTIFY_SUBSET_FILE

    # 3. Check Hugging Face hub cache
    patterns = [
        str(DEFAULT_DATASET_CACHE / "snapshots" / "*" / "data" / "*.parquet"),
        str(Path.home() / ".cache" / "huggingface" / "hub" / "**" / "*.parquet"),
    ]
    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        for m in matches:
            if "customer-support-on-twitter" in m.replace("\\", "/"):
                return Path(m)

    # 4. Check sample mock raw CSV
    if (RAW_DATA_DIR / "sample_raw_tweets.csv").exists():
        return RAW_DATA_DIR / "sample_raw_tweets.csv"

    return None


def load_spotify_dataset(limit: Optional[int] = None, force_reprocess: bool = False) -> pd.DataFrame:
    """
    Loads and extracts the Spotify customer support dataset.
    Returns DataFrame with columns:
    - conversation_id
    - customer_raw, customer_clean
    - support_raw, support_clean
    - turns_count
    - contains_dm_escalation
    """
    # If already processed and not force_reprocess, return directly
    if not force_reprocess:
        if (PROCESSED_DATA_DIR / "spotify_clean.parquet").exists():
            df = pd.read_parquet(PROCESSED_DATA_DIR / "spotify_clean.parquet")
            return df if limit is None else df.head(limit)
        elif SPOTIFY_SUBSET_FILE.exists():
            df = pd.read_parquet(SPOTIFY_SUBSET_FILE)
            return df if limit is None else df.head(limit)

    raw_path = find_raw_dataset_path()
    if not raw_path:
        raise FileNotFoundError(
            f"No raw dataset found in {RAW_DATA_DIR} or cache. "
            "Please place twcs.csv in data/raw/ or use data/raw/sample_raw_tweets.csv."
        )

    logger.info(f"Loading raw dataset from {raw_path}")
    if raw_path.suffix == ".csv":
        raw_df = pd.read_csv(raw_path)
    else:
        raw_df = pd.read_parquet(raw_path)

    # Support twcs.csv format or pre-grouped conversation parquet format
    if "company" in raw_df.columns:
        brand_df = raw_df[raw_df["company"] == TARGET_BRAND].copy()
    elif "author_id" in raw_df.columns:
        brand_df = raw_df[raw_df["author_id"] == TARGET_BRAND].copy()
    else:
        brand_df = raw_df.copy()

    records = []
    dm_regex = re.compile(r"\b(dm|direct message|private message)\b", re.I)

    # If dataset is pre-grouped conversation format
    if "conversation" in brand_df.columns and "conversation_id" in brand_df.columns:
        for _, row in brand_df.iterrows():
            cid = str(row["conversation_id"])
            raw_conv = str(row["conversation"])
            turns = parse_conversation_turns(raw_conv)
            pair = extract_primary_pair(turns)
            if not pair:
                continue

            c_raw, s_raw = pair
            c_clean = clean_tweet_text(c_raw)
            s_clean = clean_tweet_text(s_raw)

            if len(c_clean) < 10 or not is_english(c_clean):
                continue

            has_dm = bool(dm_regex.search(s_raw) or dm_regex.search(raw_conv))
            records.append({
                "conversation_id": cid,
                "customer_raw": c_raw,
                "customer_clean": c_clean,
                "support_raw": s_raw,
                "support_clean": s_clean,
                "turns_count": len(turns),
                "contains_dm_escalation": has_dm,
            })
    else:
        # Fallback for tweet-level CSV rows
        for idx, row in brand_df.iterrows():
            text = str(row.get("text", ""))
            clean_txt = clean_tweet_text(text)
            if len(clean_txt) >= 10 and is_english(clean_txt):
                records.append({
                    "conversation_id": str(row.get("tweet_id", idx)),
                    "customer_raw": text,
                    "customer_clean": clean_txt,
                    "support_raw": "Hey! Please check support.spotify.com or DM us.",
                    "support_clean": "Hey! Please check support.spotify.com or DM us.",
                    "turns_count": 2,
                    "contains_dm_escalation": bool(dm_regex.search(text)),
                })

    result_df = pd.DataFrame(records)
    logger.info(f"Loaded {len(result_df)} valid Customer-Support records for {TARGET_BRAND}")

    # Cache to processed
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_parquet(PROCESSED_DATA_DIR / "spotify_clean.parquet", index=False)
    if not SPOTIFY_SUBSET_FILE.exists():
        result_df.to_parquet(SPOTIFY_SUBSET_FILE, index=False)

    return result_df if limit is None else result_df.head(limit)
