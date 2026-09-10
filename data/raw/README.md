# Raw Dataset Setup Instructions

This directory is designated for the raw *Customer Support on Twitter* dataset.

---

## 1. How to Place the Real Kaggle Dataset

1. Download the dataset from Kaggle:
   [Kaggle: Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
   *(File name: `twcs.csv`, size: ~734 MB)*

2. Place `twcs.csv` directly into this directory:
   ```
   data/raw/twcs.csv
   ```
   *(Alternatively, if using the HuggingFace Parquet format, place it as `data/raw/customer_support.parquet`)*

3. Run the automated data preparation script:
   ```bash
   python scripts/prepare_data.py
   ```
   This will:
   - Filter all tweets where `company == "SpotifyCares"`
   - Strip noisy tokens (anonymous handles like `@115888`, `https://t.co/...` shortlinks, agent signatures like `/TF`)
   - Filter non-English noise (<1% of tweets)
   - Reconstruct Customer-Support turns
   - Save the cleaned dataset to `data/processed/spotify_clean.parquet`
   - Build the verified 500-entry grounding knowledge base at `data/historical_kb.json`

---

## 2. Offline / Mock Reproducibility Mode

If the full 734 MB Kaggle CSV is not downloaded, the repository includes:
1. `data/raw/sample_raw_tweets.csv` — A small, 100% reproducible sample of raw Twitter interactions.
2. `data/spotify_subset.parquet` (and `data/processed/spotify_clean.parquet`) — The pre-extracted, pre-cleaned 23,806 English Spotify conversation pairs.
3. `data/historical_kb.json` — The curated 500-entry knowledge base.

This ensures all models, baselines, tests, and Streamlit demos run immediately out of the box in under 90 seconds without needing to download external files.
