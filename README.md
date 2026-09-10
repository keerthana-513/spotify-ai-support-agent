# @SpotifyCares AI Customer Support Agent

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 19 Passed](https://img.shields.io/badge/tests-19%20passed-brightgreen.svg)]()
[![Reproduction Time: <90s](https://img.shields.io/badge/reproduction-<90s-success.svg)]()

Production-grade AI Support Agent built for **@SpotifyCares** on Twitter, featuring intent classification across 6 domain intents, policy-driven auto-handle vs. human escalation decisions, grounded retrieval-augmented generation (RAG) using verified historical resolutions, a 200-example hand-labelled golden evaluation set, automated metrics, and a calibrated LLM-as-judge harness.

---

## ⚡ Quickstart: Reproduce Headline Results (<90 Seconds)

You can reproduce all headline results, baseline comparisons, and human-judge agreement statistics immediately:

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Headline Reproduction Pipeline
```bash
python -m scripts.run_pipeline
```
*Executes all baseline models and the proposed system across the 200-item Golden Evaluation Set, printing formatted benchmark comparison tables and saving `data/headline_results.json` in under 90 seconds!*

### 3. Run Unit Tests (19 Passed, 0 Failed)
```bash
python scripts/run_tests.py
```

### 4. Test Live Queries Interactively
```bash
python -m scripts.interactive_demo
```
*Allows typing custom customer tweets or selecting tricky edge cases to view predicted intent, escalation decision with stated policy reason, and drafted reply in real time.*

---

## 📊 Headline Benchmark Results (N=200 Golden Evaluation Set)

| Dimension | Metric | Baseline 1 (Trivial) | Baseline 2 (Simple TF-IDF) | Proposed AI Agent | Real-World Impact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Intent Classification** | **Accuracy** | 0.190 | **0.725** | 0.640 | TF-IDF handles exact keywords; Semantic handles rephrasing. |
| | **Macro F1** | 0.053 | **0.727** | 0.623 | Unweighted balance across 6 intents. |
| **Triage & Escalation** | **Precision** | 0.000 | 0.800 | 0.691 | Fraction of escalated tickets that needed human intervention. |
| | **Recall** | 0.000 | 0.339 | **0.797** | **+135% improvement** in catching critical escalations! |
| | **F1 Score** | 0.000 | 0.476 | **0.740** | Overall triage effectiveness. |
| | **Miss Rate (FN Rate)**| 1.000 | 0.661 | **0.203** | **Critical metric**: Missed critical escalations cut from 66% to 20%. |
| **Reply Quality** | **ROUGE-1 F1** | 0.127 | **0.228** | 0.195 | Lexical token overlap with historical ground-truth reply. |
| | **ROUGE-L F1** | 0.108 | **0.180** | 0.132 | Longest common subsequence overlap. |
| | **Cosine Similarity** | 0.287 | **0.314** | 0.283 | Semantic cosine alignment with verified human resolutions. |
| **LLM-as-Judge** | **Overall (1–5)** | 3.88 | 3.50 | **3.69** | Multi-factor rubric (Groundedness, Tone, Completeness, Safety). |

### LLM-as-Judge vs. Human Ground Truth Agreement (N=200)
- **Pearson Correlation ($r$)**: **0.8112** ($p < 0.0001$)
- **Spearman Rank Correlation ($\rho$)**: **0.8442** ($p < 0.0001$)
- **Mean Absolute Error (MAE)**: **0.1017** on a 5.0 scale
- **Percentage Agreement within $\pm 0.5$ points**: **97.5%**

---

## 🏗️ System Architecture

```
                                  [Incoming Customer Tweet]
                                             │
                                  [Text Cleaning & Normalization]
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
             [Intent Classifier]                       [Escalation Decision Engine]
             • BILLING_AND_SUBSCRIPTION                • PII & Billing Verification Rule
             • TECHNICAL_APP_CRASH                     • Account Security Breach Rule
             • ACCOUNT_SECURITY_ACCESS                 • High Sentiment & Churn Override
             • CONTENT_CATALOG_PLAYLIST                • Repeated Failure Flag
             • DEVICE_CONNECTIVITY                     • Calibrated Confidence Threshold (<0.25)
             • FEEDBACK_AND_PRAISE                                 │
                       │                                           ▼
                       └───────────────────┬───────────────────────┘
                                           │
                                  [Decision: Escalate?]
                                     /           \
                                    /             \
                             [YES] /               \ [NO]
                                  ▼                 ▼
                     [Draft Escalation DM Reply]  [Semantic Vector Retrieval (RAG)]
                     • Stated Policy Reason       • Query Historical KB (500 entries)
                     • Instructions on what info  • Synthesize Spotify Brand Voice
                       to send via private DM     • Embed Actionable Links (spoti.fi)
                                  \                 /
                                   \               /
                                    ▼             ▼
                                   [Final Structured Response]
```

---

## 📁 Repository Structure

```
homeassignment/
├── data/
│   ├── spotify_subset.parquet         # 23,806 cleaned English Spotify conversation pairs
│   ├── historical_kb.json             # 500 verified historical grounding resolutions
│   ├── golden_eval_set.json           # 200 hand-labelled evaluation examples
│   ├── golden_eval_set.csv            # Tabular export of the evaluation set
│   ├── headline_results.json          # Cached benchmark output metrics
│   └── GOLDEN_SET_METHODOLOGY.md      # Sampling, stratification, and labeling documentation
├── src/
│   ├── __init__.py
│   ├── config.py                      # Enums, dataclasses, intent definitions, brand templates
│   ├── data_pipeline.py               # Preprocessing, turn extraction, English filtering
│   ├── intent_classifier.py           # Trivial, Simple TF-IDF, and Semantic Intent models
│   ├── escalation_engine.py           # Policy rules, security checks, confidence thresholding
│   ├── reply_generator.py             # Grounded RAG retriever and brand voice synthesizer
│   ├── agent.py                       # Unified SpotifySupportAgent interface
│   └── evaluator.py                   # Automated metrics, LLM-as-judge rubric, agreement analysis
├── tests/
│   ├── test_data_pipeline.py          # Cleaning, handle stripping, turn parsing tests
│   ├── test_intent_classifier.py      # Classifier output shape and label tests
│   ├── test_escalation_engine.py      # Critical security, billing, churn policy tests
│   ├── test_reply_generator.py        # Brand tone and anti-hallucination guardrail tests
│   └── test_end_to_end.py             # Full agent query processing and metric tests
├── scripts/
│   ├── run_pipeline.py                # Fast headline reproduction script (<90s)
│   ├── interactive_demo.py            # Real-time interactive testing CLI
│   ├── run_tests.py                   # Zero-external-dependency test runner
│   └── build_golden_set.py            # Stratified curation tool for the golden set
├── REPORT.md                          # Full 6-page equivalent engineering report
├── DECISION_LOG.md                    # Detailed log of 15 non-obvious engineering decisions
├── README.md                          # Reproduction guide, architecture, and results
└── requirements.txt                   # Dependency manifest
```

---

## 📑 Core Documentation & Deliverables

1. **Full Engineering Report**: [`REPORT.md`](file:///c:/Users/keert/OneDrive/Documents/Desktop/homeassignment/REPORT.md)
   - Problem framing: what "good" means for @SpotifyCares, and what we chose NOT to build.
   - Comprehensive benchmark results vs. Trivial and Simple baselines.
   - Deep dive into Top 5 failure modes with real examples and root-cause hypotheses.
   - Mandatory section: *"What is misleading about my headline number?"*
   - Roadmap: *"What you'd do next with one more week."*
2. **Decision Log**: [`DECISION_LOG.md`](file:///c:/Users/keert/OneDrive/Documents/Desktop/homeassignment/DECISION_LOG.md)
   - 15 non-obvious decisions covering asymmetric loss optimization, confidence calibration, data normalization, and anti-hallucination constraints.
3. **Golden Set Methodology**: [`data/GOLDEN_SET_METHODOLOGY.md`](file:///c:/Users/keert/OneDrive/Documents/Desktop/homeassignment/data/GOLDEN_SET_METHODOLOGY.md)
   - Stratified sampling across 6 intents, auto-handle vs. escalate splits, and difficulty tiers.
