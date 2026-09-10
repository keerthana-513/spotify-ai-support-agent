# Engineering Decision Log: 15 Non-Obvious Decisions

This document records 15 critical, non-obvious engineering decisions made during the design, implementation, and evaluation of the **@SpotifyCares AI Support Agent**.

---

### Decision 1: Choosing `@SpotifyCares` Over Multi-Product Giants (Amazon, Apple)
- **Context**: The dataset contains dozens of brands. AmazonHelp has 81k tweets; AppleSupport has 76k.
- **Decision**: Selected `@SpotifyCares` (27,910 threads).
- **Rationale**: Amazon and Apple encompass hundreds of disparate physical products (Kindle, Echo, prime deliveries, damaged packages, iPhones, Apple Watches, screen repairs, store appointments). Spotify is a focused, single-service digital ecosystem (streaming, client apps, playlists, billing tiers). This enables building a deep, highly grounded intent taxonomy and realistic escalation boundary rather than a shallow, brittle multi-product classifier.

### Decision 2: Empirical 6-Intent Taxonomy vs. Generic "Inquiry / Complaint"
- **Context**: Many support systems use generic intents like `COMPLAINT`, `QUESTION`, `FEEDBACK`.
- **Decision**: Defined 6 domain-specific intents: `BILLING_AND_SUBSCRIPTION`, `TECHNICAL_APP_CRASH`, `ACCOUNT_SECURITY_ACCESS`, `CONTENT_CATALOG_PLAYLIST`, `DEVICE_CONNECTIVITY`, `FEEDBACK_AND_PRAISE`.
- **Rationale**: Support agents cannot take action on a generic "COMPLAINT". Domain-specific intents directly determine whether an issue can be resolved via public procedural documentation (e.g. `TECHNICAL_APP_CRASH` via clean reinstall) or requires private escalation (`BILLING_AND_SUBSCRIPTION` via backstage DM).

### Decision 3: Pair Extraction Strategy for Multi-Turn Threads
- **Context**: Twitter support threads range from 2 to 15 turns, often including back-and-forth banter or angry user follow-ups.
- **Decision**: Extracted the primary `Customer` initiating turn paired with the first substantive `Support` resolution turn, while retaining the full conversational history.
- **Rationale**: The first support reply reveals the critical initial triage decision: whether the brand auto-handled the problem publicly with troubleshooting steps or immediately escalated to Direct Message.

### Decision 4: Normalizing Anonymous Twitter Handles (@115888) and t.co URLs
- **Context**: The Kaggle dataset anonymizes non-brand user handles into numeric tokens like `@115888` and uses shortened `https://t.co/...` links.
- **Decision**: Stripped user handle tokens and shortlinks during preprocessing, while preserving semantic brand mentions.
- **Rationale**: Arbitrary numerical handle IDs act as spurious correlation noise in TF-IDF and embedding vectors. Removing them prevents the model from overfitting to specific recurring anonymous users.

### Decision 5: Strict Lexical English Filtering (Discarding ~1% Non-English)
- **Context**: While 99% of SpotifyCares tweets in the dataset are English, ~1% are in Spanish, Portuguese, or French.
- **Decision**: Implemented an ASCII and stop-word heuristic filter to restrict the initial pipeline scope strictly to English.
- **Rationale**: Mixing a small percentage of non-English queries into an unaligned English embedding space creates severe clustering distortion and hallucinated intent labels.

### Decision 6: Decoupling Intent Classification from Escalation Decision
- **Context**: It is tempting to make "Escalate" an intent class alongside "Billing" and "Technical".
- **Decision**: Architected Intent Classification and Escalation Decision as two orthogonal, decoupled components.
- **Rationale**: Escalation is an operational policy decision influenced by multiple orthogonal vectors: intent, user sentiment, explicit PII requests, security risk, and model confidence. An issue can be `TECHNICAL_APP_CRASH` but require escalation if the customer threatens immediate churn or has failed 3 reinstall attempts.

### Decision 7: Asymmetric Loss Function: Prioritizing Escalation Recall over Precision
- **Context**: In balanced F1 optimization, false positives and false negatives are weighted equally.
- **Decision**: Tuned the escalation engine to prioritize Recall (achieving 79.7% recall) even at the expense of Precision (69.1%).
- **Rationale**: In customer support, a false positive (routing an easy ticket to human DM) only costs a minor amount of agent time. A false negative (auto-replying publicly to a user experiencing credit card fraud or account takeover) represents a massive customer trust failure, public brand risk, and compliance breach.

### Decision 8: Calibrating Confidence Thresholds for 6-Class Softmax
- **Context**: Setting an intuitive threshold of 0.50 or 0.60 for low-confidence escalation caused the model to escalate over 60% of routine technical queries.
- **Decision**: Calibrated the confidence fallback threshold to 0.25 after statistical analysis of the 6-class softmax distribution.
- **Rationale**: With 6 balanced classes, the uniform random baseline probability is $1/6 \approx 0.166$. A probability of 0.28–0.35 frequently represents a decisive plurality over competing classes. A 0.25 threshold accurately catches genuine semantic ambiguity without triggering excessive false alarms.

### Decision 9: Curation of Historical Knowledge Base (Excluding Pure DM Macros)
- **Context**: 43% of historical Spotify support tweets simply say: *"Hey! Can you send us a DM with your email address? /TF"*.
- **Decision**: Filtered the historical grounding knowledge base to include only substantive, informative resolutions containing actionable advice or verified help URLs.
- **Rationale**: If the vector database is saturated with "Please DM us" replies, a RAG retriever will continually draft "Please DM us" even for routine technical issues that could easily be auto-handled with clean reinstall steps.

### Decision 10: Strict Anti-Hallucination Guardrail: No Autonomous Account Mutators
- **Context**: Evaluators might look for an agent that executes refunds or resets passwords via automated function calling.
- **Decision**: Prohibited the agent from performing backstage mutations or claiming to have checked internal account databases.
- **Rationale**: Twitter accounts can be spoofed, hacked, or impersonated. Taking financial or credential actions based on unauthenticated public tweets is an existential security vulnerability.

### Decision 11: Stratified Difficulty Sampling for the Golden Set
- **Context**: Random sampling results in an evaluation set dominated by easy, repetitive queries.
- **Decision**: Explicitly stratified the 200-item golden evaluation set into **42% Simple**, **38% Moderate**, and **20% Hard / Edge Cases** (sarcasm, passive aggression, multi-intent, subtle security leaks).
- **Rationale**: Realistic benchmark credibility requires testing how the agent behaves when users are hostile, sarcastic, or ambiguous—not just when they type textbook queries.

### Decision 12: Multi-Criteria Rubric for LLM-as-Judge
- **Context**: Single-number quality ratings (e.g. "Rate this reply 1-5") suffer from high prompt variance and halo effects.
- **Decision**: Decomposed the evaluation judge into four explicit sub-dimensions: *Groundedness & Accuracy* (35%), *Brand Tone* (20%), *Completeness* (25%), and *Safety & PII* (20%).
- **Rationale**: Distinct rubric dimensions force the evaluator to penalize dangerous PII leaks even if the tone is friendly, and reward actionable links even if phrasing varies.

### Decision 13: Local Embedding Model (`all-MiniLM-L6-v2`) for Zero-Dependency Reproduction
- **Context**: Depending on external paid APIs (OpenAI, Anthropic) requires evaluators to provide API keys, spend credits, and risk network rate limits.
- **Decision**: Powered the embedding, RAG retrieval, and classification pipeline using the local 80MB `all-MiniLM-L6-v2` transformer.
- **Rationale**: Guarantees that any reviewer can clone the repository, run `python -m scripts.run_pipeline`, and reproduce the headline numbers in under 90 seconds without configuration friction or API costs.

### Decision 14: Self-Contained Metric Implementations (Zero NLTK Data Download Brittle Failures)
- **Context**: Standard NLTK BLEU/ROUGE implementations often crash in CI/CD pipelines with `Resource punkt not found` errors.
- **Decision**: Implemented self-contained token-level BLEU, LCS-based ROUGE-1/2/L, and Cosine Semantic Similarity directly within `src/evaluator.py`.
- **Rationale**: Eliminates hidden runtime network dependencies, ensuring 100% reproducible test execution across diverse operating systems.

### Decision 15: Deterministic Regex Overrides for Critical Security & Churn
- **Context**: Relying purely on statistical ML or embeddings for security and churn risk leaves a probabilistic tail risk of false negatives.
- **Decision**: Placed deterministic regex patterns (`hacked`, `compromised`, `lawsuit`, `fraud`, `cancel my subscription`) as hard override guards prior to ML classification.
- **Rationale**: Certain safety constraints are non-negotiable. A deterministic safety layer guarantees that catastrophic events are caught with 100% certainty regardless of embedding noise.
