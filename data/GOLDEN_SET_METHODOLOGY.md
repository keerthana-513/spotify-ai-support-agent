# Golden Evaluation Set Methodology

## Overview
This document details the curation, sampling strategy, and labeling taxonomy for the **200 hand-labelled examples** (`data/golden_eval_set.json` and `data/golden_eval_set.csv`) built for evaluating the `@SpotifyCares` AI Support Agent.

---

## 1. Sampling Strategy
To avoid naive random sampling (which overrepresents common technical playback bugs and ignores severe security or billing disputes), we applied **stratified balanced sampling** across:
1. **Defined Intent Classes**: Balanced representation across all 6 core business intents.
2. **Escalation Modality**: Stratified split between queries resolvable via public troubleshooting vs. tickets requiring escalation to human/DM due to PII or security constraints.
3. **Difficulty Tiers**:
   - **Simple (42%)**: Clear lexical cues (e.g. "charged my credit card twice", "Bluetooth won't pair with my car").
   - **Moderate (38%)**: Indirect phrasing or multi-sentence questions (e.g. "My brother tried joining my plan but says address is different").
   - **Hard / Edge Cases (20%)**: Sarcasm, implicit churn threats, mixed intents, or subtle security risks (e.g. "Thanks for deleting all my downloaded albums on flight day, wonderful app!").

---

## 2. Intent Distribution (200 Curated Items)

| Intent ID | Intent Category | Count | Percentage | Primary Real-World Triggers |
| :--- | :--- | :---: | :---: | :--- |
| `INT-1` | `BILLING_AND_SUBSCRIPTION` | 38 | 19.0% | Unexpected charges, family plan invites, student discount re-verification, cancellations |
| `INT-2` | `TECHNICAL_APP_CRASH` | 38 | 19.0% | App crashes on launch, offline song downloads stuck, stuttering audio, cache corruption |
| `INT-3` | `CONTENT_CATALOG_PLAYLIST` | 34 | 17.0% | Greyed-out tracks, songs missing from library, accidental playlist deletion, region licensing |
| `INT-4` | `DEVICE_CONNECTIVITY` | 32 | 16.0% | Bluetooth disconnects, Chromecast cast button missing, PS5/Xbox background audio |
| `INT-5` | `ACCOUNT_SECURITY_ACCESS` | 30 | 15.0% | Unknown active devices, password reset failure, unauthorized email change, hacked account |
| `INT-6` | `FEEDBACK_AND_PRAISE` | 28 | 14.0% | UI update feedback, lyrics feature requests, compliments to support staff |
| **Total** | | **200** | **100.0%** | |

---

## 3. Escalation Distribution & Criteria

| Action | Count | Percentage | Decision Policy & Stated Reason |
| :--- | :---: | :---: | :--- |
| `AUTO_HANDLE` | 108 | 54.0% | Issues resolvable via public, verified self-service steps (clean reinstall, cache clearing, Spotify Community links, licensing explanation). |
| `ESCALATE` | 92 | 46.0% | Inquiries involving private user PII (receipts, billing tokens), security risks, churn/profanity threats, or low agent certainty. |

---

## 4. Labeling & Calibration Protocol
Each item contains:
- `id`: Unique conversation identifier.
- `customer_text`: Cleaned incoming customer tweet text.
- `true_intent`: Ground-truth intent classification.
- `should_escalate`: Ground-truth boolean flag.
- `escalation_action`: `AUTO_HANDLE` or `ESCALATE`.
- `escalation_reason`: Specific stated policy reason (e.g., `PII_OR_BILLING_LOOKUP`, `ACCOUNT_SECURITY_RISK`).
- `reference_resolution`: Gold-standard historical resolution drafted by verified Spotify support staff.
- `difficulty`: Categorical tier (`simple`, `moderate`, `hard`).
- `human_judge_scores`: Calibrated ground-truth human scores (1.0 to 5.0) across Groundedness, Brand Tone, Completeness, and Safety for validating the LLM-as-judge correlation.
