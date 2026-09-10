# Engineering Decision Log: 15 Non-Obvious Decisions

This document records 15 critical, non-obvious technical decisions made during the design, implementation, and evaluation of the **@SpotifyCares AI Support Agent**.

---

### Decision 1: Brand Selection
- **Decision**: Selected `@SpotifyCares` (27,910 conversations) over multi-product giants like Amazon (`AmazonHelp`, 81k) or Apple (`AppleSupport`, 76k).
- **Why**: Amazon and Apple encompass hundreds of disparate physical product lines (Kindle, Echo, delivery logistics, damaged packages, iPhones, watches, Genius Bar appointments). Spotify represents a single-service digital ecosystem (music/podcasts, client apps, playlists, subscription tiers), enabling a deep, coherent intent taxonomy and realistic escalation policies.
- **Trade-off**: Lower raw sample count than Amazon (27k vs. 81k), but substantially higher topical purity and operational coherence.

---

### Decision 2: Intent Taxonomy Size (6 Intents vs. 20+ Granular Micro-Intents)
- **Decision**: Constrained intent taxonomy to 6 business-actionable classes: `BILLING_AND_SUBSCRIPTION`, `TECHNICAL_APP_CRASH`, `ACCOUNT_SECURITY_ACCESS`, `CONTENT_CATALOG_PLAYLIST`, `DEVICE_CONNECTIVITY`, and `FEEDBACK_AND_PRAISE`.
- **Why**: High-level intents (e.g. `COMPLAINT` / `QUESTION`) offer zero routing utility, while granular 25-intent taxonomies create severe semantic overlap and confused decision boundaries on short tweets. 6 intents map directly to operational actions (self-serve troubleshooting vs. private DM escalation).
- **Trade-off**: Subtle sub-intents (e.g. student discount vs. family plan) are collapsed into `BILLING_AND_SUBSCRIPTION`, requiring sub-rules in reply generation.

---

### Decision 3: Text Preprocessing & Handle Anonymization Stripping
- **Decision**: Stripped user handle tokens (e.g. `@115888`), brand mentions (`@SpotifyCares`), `https://t.co/...` shortlinks, and support agent signatures (`/TF`, `/JU`) during normalization.
- **Why**: Numerical handle IDs and random hash URLs create high-dimensional spurious correlations in lexical and embedding models, causing models to overfit to recurring anonymous user IDs rather than semantic complaints.
- **Trade-off**: Lost ability to track conversation thread links directly from tweet text, requiring graph linkage via tweet ID metadata.

---

### Decision 4: Conversation Turn Reconstruction (First Turn Pair Extraction)
- **Decision**: Extracted the initiating Customer turn paired with the first substantive Support turn, rather than modeling multi-turn threads end-to-end.
- **Why**: In public Twitter support, the critical triage decision (public troubleshooting vs. private DM escalation) occurs at Turn 1. Modeling full 10-turn threads introduces back-and-forth noise and customer frustration escalation unrelated to initial triage.
- **Trade-off**: Multi-turn context after human intervention is not modeled by the initial triage agent.

---

### Decision 5: Dataset Split & Strict Leakage Prevention
- **Decision**: Curated and locked the 200-item Golden Evaluation Set (`data/golden/golden_set.json`) prior to sampling training data or building the 500-entry retrieval knowledge base.
- **Why**: In retrieval-augmented generation, data leakage occurs if evaluation customer queries or reference resolutions exist in the retrieval vector index, causing artificially inflated ROUGE and cosine scores.
- **Trade-off**: Required writing custom isolation filters across all data preparation scripts.

---

### Decision 6: Decoupling Intent Classification from Escalation Decision
- **Decision**: Architected Intent Classification and Escalation Decision as two orthogonal, decoupled components rather than making "ESCALATE" a 7th intent class.
- **Why**: Escalation is an operational policy decision influenced by multiple factors: intent, sentiment, PII requirements, security risks, and model confidence. An issue can be `TECHNICAL_APP_CRASH` but require escalation if the user threatens immediate churn or has failed 3 reinstall attempts.
- **Trade-off**: Requires evaluating two separate model components instead of a single classification head.

---

### Decision 7: Asymmetric Loss Optimization for Escalation Recall
- **Decision**: Tuned the escalation engine to aggressively prioritize Recall (achieving 79.7%) over Precision (69.1%), slashing the critical miss rate from 66.1% to 20.3%.
- **Why**: In customer support, a false positive (routing an easy playback bug to human DM) only costs 2 minutes of agent time. A false negative (auto-replying publicly to credit card fraud or an unauthorized account takeover) represents a massive customer trust failure, public PR crisis, and compliance breach.
- **Trade-off**: Higher false-alarm rate (30.5%), meaning ~30% of auto-handlable tickets are routed to human DMs.

---

### Decision 8: Confidence Fallback Threshold Calibration (0.25 on 6-Class Softmax)
- **Decision**: Set the low-confidence escalation threshold to 0.25 rather than an intuitive 0.50 or 0.60.
- **Why**: With 6 balanced classes, the uniform random baseline probability is $1/6 \approx 0.166$. A probability of 0.28–0.35 frequently represents a decisive plurality over competing classes. A 0.50 threshold caused the system to unnecessarily escalate over 60% of routine technical queries.
- **Trade-off**: Minor residual risk of accepting a low-margin classification if one class barely edges out others (e.g. 0.26 vs 0.24).

---

### Decision 9: Curation of Historical Grounding KB (Excluding Pure DM Macros)
- **Decision**: Filtered historical resolutions to exclude pure DM macros (e.g. *"Hey! Please send us a DM /TF"*) from the retrieval knowledge base, retaining only informative, solution-oriented replies.
- **Why**: 43% of historical Spotify support tweets are pure DM deflection macros. If included in the retrieval index, the RAG retriever repeatedly suggests "Please DM us" even for routine technical issues that have verified public fixes.
- **Trade-off**: The retrieval database is smaller (500 entries), but contains substantially higher solution density.

---

### Decision 10: Strict Anti-Hallucination Guardrail: Zero Autonomous Account Mutations
- **Decision**: Explicitly prohibited the agent from executing backstage mutations (refunds, password resets, plan changes) or claiming to have checked internal databases.
- **Why**: Twitter accounts are unauthenticated and easily impersonated. Executing financial or credential actions based on public tweets creates catastrophic security vulnerabilities.
- **Trade-off**: The agent cannot provide end-to-end autonomous resolution for billing transactions; it must guide users to secure authenticated channels (DMs or web account management).

---

### Decision 11: Stratified Difficulty Sampling for Golden Set
- **Decision**: Stratified the 200-item golden evaluation set into 42% Simple, 38% Moderate, and 20% Hard / Edge Cases (sarcasm, mixed intents, subtle security cues).
- **Why**: Uniform random sampling yields an evaluation set dominated by trivial textbook queries, masking model brittleness on real-world angry, sarcastic, or ambiguous customer tweets.
- **Trade-off**: Reported headline accuracy (64.0%) appears lower than models evaluated on easy synthetic sets, but represents genuine operational difficulty.

---

### Decision 12: Multi-Criteria Rubric for LLM-as-Judge
- **Decision**: Evaluated replies across 7 explicit criteria (Relevance, Groundedness, Correctness, Helpfulness, Consistency, Unsupported Claims, Escalation Appropriateness) rather than a single 1–5 scalar rating.
- **Why**: Single-number quality ratings suffer from high prompt variance and halo effects (e.g., scoring a dangerous PII leak highly simply because the greeting was polite). Decomposing criteria enforces strict penalties for hallucinations and security risks.
- **Trade-off**: Requires structured JSON schema parsing and multi-dimensional weighting.

---

### Decision 13: Local Lightweight Embeddings (`all-MiniLM-L6-v2`) for Zero-Dependency Reproduction
- **Decision**: Built the default embedding, retrieval, and classification pipeline using the local 80MB `all-MiniLM-L6-v2` model.
- **Why**: Relying exclusively on paid external APIs (OpenAI, Anthropic) introduces evaluation friction, credential setup barriers, network timeouts, and cost for reviewers. A local model guarantees 100% reproducible execution in under 90 seconds.
- **Trade-off**: Slightly lower semantic zero-shot capacity compared to 70B+ proprietary LLMs, which is compensated for by deterministic policy rules.

---

### Decision 14: Deterministic Regex Overrides for High-Stakes Security & Churn
- **Decision**: Layered deterministic regex patterns (`hacked`, `compromised`, `stolen`, `lawsuit`, `fraud`, `cancel subscription`) as hard override guards ahead of machine learning classifiers.
- **Why**: Machine learning models have probabilistic tail risk. For safety-critical events like account theft or legal threats, a probabilistic classifier with 95% accuracy still fails 5% of the time. Deterministic overrides guarantee 100% detection on known critical triggers.
- **Trade-off**: Risk of occasional false-positive escalations on figurative usage (e.g. "this new song hacked my brain").

---

### Decision 15: Self-Contained Metric Implementations
- **Decision**: Implemented token-level BLEU, LCS-based ROUGE-1/2/L, and cosine similarity directly in `evaluation/metrics.py` without requiring brittle NLTK punkt downloads.
- **Why**: Standard `nltk` tokenizers often fail in isolated CI/CD environments with `Resource punkt not found` download errors. Self-contained implementations ensure seamless, zero-error test execution on any machine.
- **Trade-off**: Slight deviation from C++ tokenizer implementations, though mathematically identical at token boundaries.
