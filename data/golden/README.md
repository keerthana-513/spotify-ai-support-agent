# Golden Evaluation Set (N=200 Curated Examples)

This directory contains the gold-standard evaluation set used to benchmark Intent Classification, Escalation Decisions, and Grounded Reply Quality for the `@SpotifyCares` AI Support Agent.

---

## 1. Dataset Files & Schema

- **`golden_set.json`**: Complete structured evaluation set with nested ground-truth metadata.
- **`golden_set.csv`**: Tabular export formatted for automated metric pipelines and human inspection.

### Fields Included

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `str` | Unique conversation ID in the dataset. |
| `customer_message` | `str` | Cleaned incoming customer query text. |
| `customer_text` | `str` | Backward-compatible alias of `customer_message`. |
| `context` | `str` | Conversation context origin (Twitter public thread). |
| `gold_intent` | `str` | Verified ground-truth intent class (one of the 6 taxonomy intents). |
| `true_intent` | `str` | Backward-compatible alias of `gold_intent`. |
| `gold_escalation` | `str` | Escalation action: `AUTO_HANDLE` or `ESCALATE_TO_HUMAN`. |
| `escalation_action`| `str` | Backward-compatible alias (`AUTO_HANDLE` or `ESCALATE`). |
| `should_escalate` | `bool` | Boolean flag (`True` if ticket requires human agent). |
| `escalation_reason`| `str` | Stated policy rationale (e.g. `PII_OR_BILLING_LOOKUP`). |
| `expected_reply_characteristics` | `str` | Target quality expectations (tone, actionable links, privacy instructions). |
| `rationale` | `str` | Explanation of why this intent and escalation state were assigned. |
| `reference_resolution` | `str` | Real historical resolution drafted by verified Spotify support staff. |
| `difficulty` | `str` | Difficulty tier: `simple`, `moderate`, or `hard`. |
| `human_judge_scores` | `dict` | Human ground-truth calibration ratings (1.0 to 5.0). |

---

## 2. Sampling Method

To avoid the pitfalls of naive random sampling (which over-indexes on common playback buffering and misses critical security breaches or billing overcharges), we implemented **stratified balanced sampling**:

1. **Intent Stratification**: Balanced sampling across all 6 core Spotify support intents:
   - `BILLING_AND_SUBSCRIPTION`: 38 items (19.0%)
   - `TECHNICAL_APP_CRASH`: 38 items (19.0%)
   - `CONTENT_CATALOG_PLAYLIST`: 34 items (17.0%)
   - `DEVICE_CONNECTIVITY`: 32 items (16.0%)
   - `ACCOUNT_SECURITY_ACCESS`: 30 items (15.0%)
   - `FEEDBACK_AND_PRAISE`: 28 items (14.0%)
2. **Escalation Split**:
   - `AUTO_HANDLE`: 108 items (54.0%)
   - `ESCALATE_TO_HUMAN`: 92 items (46.0%)
3. **Difficulty Tiers**:
   - **Simple (42%)**: Obvious keyword markers (e.g. "double charged", "Bluetooth won't pair").
   - **Moderate (38%)**: Indirect phrasing or multi-sentence questions (e.g. "My brother tried joining my plan but says address is different").
   - **Hard / Edge Cases (20%)**: Sarcasm, implicit churn threats, mixed intents, subtle security risks.

---

## 3. Labeling Protocol & Ambiguity Handling

Each sample underwent structured verification:
- **Intent Labeling**: Verified against the 6 domain intent definitions documented in `data/intent_taxonomy.md`.
- **Escalation Rules**:
  - Any issue involving payment credentials, receipts, or account lookups is assigned `PII_OR_BILLING_LOOKUP` -> `ESCALATE_TO_HUMAN`.
  - Any account takeover, unknown active device, or password lockout is assigned `ACCOUNT_SECURITY_RISK` -> `ESCALATE_TO_HUMAN`.
  - Severe customer churn threats or abusive language trigger `HIGH_SENTIMENT_OR_CHURN` -> `ESCALATE_TO_HUMAN`.
  - Self-service technical glitches with documented solutions (e.g., reinstall, cache clear) are assigned `AUTO_HANDLE`.
- **Ambiguity Handling**:
  - Compound inquiries (e.g., billing failure + playback bug) follow the **conservative triage principle**: if any sub-intent requires private escalation, the ticket is assigned `ESCALATE_TO_HUMAN`.
  - Sarcastic praise ("Thanks for deleting my playlists :)") is disambiguated by identifying the root technical complaint.

---

## 4. Leakage Prevention Protocol

To guarantee mathematical integrity and prevent benchmark inflation:
1. **Pre-Training Partitioning**: Conversation IDs in the golden set were isolated *before* sampling any training splits or compiling the historical knowledge base.
2. **Retrieval Exclusion**: The historical retrieval database (`data/historical_kb.json`) contains zero queries from this golden set.
3. **Deterministic Seeds**: All sampling operations use `random_state=42`.

---

## 5. Human Calibration vs. Automated Evaluation

- All 200 customer tweets and reference resolutions are authentic, unedited historical records from the Kaggle dataset.
- Human baseline calibration ratings are included for validating LLM-as-Judge correlation (Pearson $r = 0.8112$, Spearman $\rho = 0.8442$).
- For manual human evaluation workflows or adding additional human raters, use `evaluation/human_labels_template.csv`.
