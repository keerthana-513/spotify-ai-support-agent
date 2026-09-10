# Data Directory: @SpotifyCares Support Dataset

This directory contains datasets, knowledge base indices, models, and evaluation sets for the `@SpotifyCares` AI Customer Support Agent.

---

## Directory Structure

```
data/
├── README.md                      # Overview of data assets and setup instructions
├── intent_taxonomy.md             # Empirical 6-intent taxonomy with examples and edge cases
├── raw/                           # Raw incoming data instructions and small reproducible sample
│   ├── README.md                  # Detailed guide to placing full Kaggle Customer Support on Twitter dataset
│   └── sample_raw_tweets.csv      # Small reproducible mock raw sample for offline demonstration
├── processed/                     # Cleaned, filtered, turn-reconstructed datasets
│   ├── README.md                  # Processing documentation and schema specification
│   └── spotify_clean.parquet      # 23,806 cleaned English Customer-Support conversation pairs
├── golden/                        # Curated, hand-annotated golden evaluation set
│   ├── README.md                  # Golden set curation methodology, stratification, and labeling protocol
│   ├── golden_set.json            # 200 hand-labelled test cases (structured JSON)
│   └── golden_set.csv             # 200 hand-labelled test cases (CSV format)
├── historical_kb.json             # 500 verified, substantive historical resolutions for RAG grounding
├── tfidf_intent_model.pkl         # Trained TF-IDF + Logistic Regression Baseline model
├── semantic_intent_model.pkl      # Trained Dense Embedding Softmax Classifier model
└── headline_results.json          # Cached reproduction benchmark metrics across all models
```

---

## Dataset Provenance & Brand Selection

- **Source Dataset**: *Customer Support on Twitter* (Kaggle / Hugging Face `thoughtvector/customer-support-on-twitter`)
- **Total Dataset Size**: ~2.8 million customer support tweets across 30+ top brands.
- **Selected Brand**: `@SpotifyCares` (Company ID in dataset: `SpotifyCares`).
- **Total Spotify Conversations**: 27,910 multi-turn threads.
- **Cleaned English Customer-Support Pairs**: 23,806 pairs after removing non-English entries, single-turn mentions, and stripping user handles / shortlinks.

---

## Leakage Prevention Protocol

To guarantee **zero data leakage** during model training, retrieval, and evaluation:
1. **Golden Evaluation Set Isolation**: The 200 golden evaluation conversation IDs (`data/golden/golden_set.json`) were strictly partitioned away *prior* to sampling training pairs or compiling the historical knowledge base.
2. **Retrieval Independence**: The historical grounding knowledge base (`data/historical_kb.json`) contains only verified resolutions outside the evaluation set.
3. **Reproducible Subsampling**: Random seeds (`RANDOM_SEED = 42`) are fixed across all preprocessing, sampling, and training routines.
