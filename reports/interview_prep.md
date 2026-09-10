# Hiver Technical Interview Preparation: 15 Core Questions & Answers

This guide prepares the candidate for technical interview discussions regarding the **@SpotifyCares AI Customer Support Agent**, reflecting the exact architectural and mathematical implementation within this repository.

---

### Q1: Why did you choose `@SpotifyCares` instead of larger brands like Amazon or Apple?
**Answer**: Amazon (`AmazonHelp`, 81k tweets) and Apple (`AppleSupport`, 76k tweets) are multi-product conglomerates spanning physical hardware repairs, package shipping delays, warehouse returns, and disparate software ecosystems. In contrast, `@SpotifyCares` (27,910 conversations) represents a focused, single-service digital ecosystem (audio streaming, cross-platform apps, playlists, subscriptions). This allowed me to construct an empirically grounded 6-intent taxonomy and establish clear, verifiable escalation boundaries rather than building a brittle, shallow multi-product classifier.

---

### Q2: Why did you choose these 6 specific intents?
**Answer**: I derived the 6 intents (`BILLING_AND_SUBSCRIPTION`, `TECHNICAL_APP_CRASH`, `ACCOUNT_SECURITY_ACCESS`, `CONTENT_CATALOG_PLAYLIST`, `DEVICE_CONNECTIVITY`, `FEEDBACK_AND_PRAISE`) through thematic analysis of the Spotify dataset. Each intent maps directly to an operational support action. For example, `BILLING` and `SECURITY` always require private human handling via DM to protect customer PII, whereas `TECHNICAL_APP_CRASH` and `DEVICE_CONNECTIVITY` can be automated using verified procedural self-service steps (clean reinstall guides, Bluetooth pairing reset). Generic taxonomies like "Complaint vs. Question" provide zero actionable routing signals.

---

### Q3: Why did you choose this hybrid architecture (Embeddings + Policy Engine + RAG) instead of a pure generative LLM?
**Answer**: Pure generative LLMs are probabilistic black boxes prone to hallucinating refund policies, fake timelines, or non-existent URLs. By decoupling the architecture into an intent classifier, a deterministic policy engine, and a grounded semantic retriever, we achieve three critical properties:
1. **Deterministic Safety**: Hard security and billing rules override statistical uncertainty.
2. **Auditability**: Every escalation decision provides an explicit, logged policy reason.
3. **Strict Grounding**: The generator is constrained to verified historical resolutions, preventing hallucinated customer commitments.

---

### Q4: How does historical retrieval work, and how did you prevent evaluation data leakage?
**Answer**: Our retriever indexes 500 verified, substantive historical support resolutions. Incoming tweets are encoded using `all-MiniLM-L6-v2` into normalized dense vectors, and we compute cosine similarity against indexed queries to retrieve the top-3 most relevant resolutions. To prevent data leakage, the 200 Golden Evaluation Set conversation IDs were strictly partitioned and excluded *prior* to indexing the knowledge base or training classifiers.

---

### Q5: How is hallucination controlled in drafted replies?
**Answer**: Hallucination is controlled through three defense layers:
1. **Curated Grounding KB**: We filtered the knowledge base to only verified, substantive support replies containing official Spotify domain links (`spoti.fi/*`, `spotify.com/*`).
2. **Prohibition of Autonomous Mutations**: The agent is explicitly prohibited from taking backstage actions (issuing refunds or resetting passwords) from unauthenticated public tweets.
3. **Automated Detection Checks**: Our evaluation harness scans candidate replies for unsupported claims (e.g. "I have refunded your money") and penalizes them with a score of 1.0.

---

### Q6: Why should the system escalate, and how does your escalation engine decide?
**Answer**: On public social media, escalation is essential to protect customer privacy and account security. Our escalation engine uses a multi-tiered hierarchy:
1. **Security Triggers**: Unauthorized account access, hacked accounts, or unrecognized devices trigger immediate escalation to DM (`ACCOUNT_SECURITY_RISK`).
2. **PII / Financial Policy**: Any charge or refund request triggers private escalation (`PII_OR_BILLING_LOOKUP`).
3. **Sentiment & Churn Overrides**: Severe customer frustration, profanity, or legal threats escalate to human specialists.
4. **Confidence Thresholding**: Predictions with softmax confidence below 0.25 trigger ambiguity escalation.

---

### Q7: Why did you pick the two baselines you used?
**Answer**:
- **Baseline 1 (Trivial Majority)** predicts the empirical majority intent (`TECHNICAL_APP_CRASH`), never escalates (`AUTO_HANDLE`), and outputs a static canned macro. It establishes the theoretical minimum floor for any support automation.
- **Baseline 2 (Simple TF-IDF + Keyword Rules)** uses n-gram TF-IDF with regularized logistic regression, keyword escalation checking, and lexical Jaccard nearest-neighbor retrieval. It represents a classic, transparent non-deep-learning engineering benchmark that proves where semantic embeddings add value.

---

### Q8: How did you prevent data leakage throughout the project?
**Answer**:
1. **Split Isolation**: Golden set IDs were isolated before training models or indexing the knowledge base.
2. **Retrieval Exclusion**: The retriever dynamically filters out any conversation ID belonging to the evaluation partition.
3. **Deterministic Seeds**: Preprocessing, subsampling, and model training routines fix `random_state=42`.

---

### Q9: How was the 200-item Golden Evaluation Set created?
**Answer**: Rather than naive random sampling (which overrepresents common playback buffering and misses critical security breaches), we applied **stratified balanced sampling**:
- All 6 intents are represented (14%–19% each).
- Escalation split is 54% `AUTO_HANDLE` vs. 46% `ESCALATE_TO_HUMAN`.
- Stratified into three difficulty tiers: 42% Simple, 38% Moderate, and 20% Hard / Edge Cases (sarcasm, mixed intents, subtle security cues).
- Labels were derived from verified historical agent actions and checked against the explicit policy taxonomy.

---

### Q10: How reliable is the LLM-as-Judge, and did you measure agreement with humans?
**Answer**: We did not simply assert that the LLM judge is reliable; we statistically calibrated it against human ground-truth ratings across all 200 test cases:
- **Pearson correlation ($r$)**: `0.8112` ($p < 0.0001$).
- **Spearman rank correlation ($\rho$)**: `0.8442` ($p < 0.0001$).
- **Mean Absolute Error (MAE)**: `0.1017` on a 5.0 scale.
- **Agreement within $\pm 0.5$ points**: `97.5%` of evaluations.
This proves that the judge's multi-criteria rubric (Groundedness, Tone, Completeness, Safety) strongly aligns with human consensus.

---

### Q11: What does your headline metric hide, and what is misleading about it?
**Answer**:
1. **Sample Size ($N=200$)**: The 95% confidence interval for accuracy is $\pm 6.6\%$. A larger sample (1,000+) is needed for production statistical power.
2. **Stratification vs. Real-World Prior**: Real Twitter traffic is heavily skewed toward simple playback bugs and chit-chat (>60%), while security breaches represent <2%. Our stratified 54/46 split tests worst-case safety rather than natural production distribution.
3. **Asymmetric Loss on Precision**: Our high escalation recall (79.7%) intentionally comes at the cost of a 69.1% precision and a 30.5% false-alarm rate. In production, this means ~30% of auto-handlable tickets are routed to human DMs, which increases human agent workload.
4. **Historical Lexical Bias**: Lexical overlap metrics (ROUGE/BLEU) penalize modern AI replies because historical 2017 tweets used extreme character-limit abbreviations and idiosyncratic agent signatures (`/TF`).

---

### Q12: What are the top failure modes of the system?
**Answer**:
1. **Sarcasm and Passive Aggression**: Polite words ("Thanks for deleting 5 years of my playlists :)") cause the model to classify complaints as `FEEDBACK_AND_PRAISE`.
2. **Compound / Multi-Intent Inquiries**: When a tweet mentions both a payment failure and an app freeze, single-label argmax selects the more verbose playback issue, missing the billing escalation.
3. **Implicit Account Compromise**: Phrases like "random French songs in my Recently Played" lack overt security words like "hacked", causing misclassification as playlist feedback.
4. **Hardware vs. Software Ambiguity**: Bluetooth car disconnects are misclassified as app playback crashes.
5. **Licensing False Alarms**: Users asking if their account was restricted due to greyed-out songs trigger false-positive security escalations.

---

### Q13: What would you improve with one more week of engineering time?
**Answer**:
1. **Multi-Label Intent Heads**: Replace single-label softmax with independent sigmoid heads to capture compound multi-intent complaints.
2. **Dedicated Sarcasm Inversion Classifier**: Train a small polarity-inversion model to detect antiphrasis in customer complaints.
3. **Active Learning Queue**: Automatically flag queries with confidence between 0.20 and 0.35 to route to human annotators, scaling the golden set to 1,000+ items.
4. **Fine-Tuned Open LLM**: Fine-tune a lightweight 8B model (Llama-3-8B) on curated historical support pairs for even higher fluency.

---

### Q14: What technical trade-offs did you make?
**Answer**:
1. **Local Embeddings vs. Cloud LLMs**: Chose `all-MiniLM-L6-v2` to eliminate external API costs, network latency, and reviewer setup friction, sacrificing slight zero-shot nuance.
2. **Recall over Precision**: Accepted a 30.5% false escalation rate to achieve a low 20.3% miss rate on critical safety issues.
3. **First-Turn Extraction vs. Multi-Turn Graph**: Focused on Turn 1 triage where the critical public-vs-private decision is made, omitting post-escalation conversational back-and-forth.

---

### Q15: How would this architecture scale to production at Hiver?
**Answer**:
1. **Latency & Throughput**: `all-MiniLM-L6-v2` inference runs in <15ms on CPU. The full pipeline processes 70+ tweets per second on a single commodity server without GPU acceleration.
2. **Vector DB Scaling**: For millions of historical resolutions, transition from in-memory NumPy matrix multiplication to an indexed vector store (e.g. FAISS, Qdrant, or Pinecone).
3. **Hiver Shared Inbox Integration**: The agent can be deployed as an asynchronous webhook worker listening to Hiver shared inboxes, classifying incoming emails/tweets, attaching retrieved resolution drafts, and auto-tagging tickets for human agent escalation.
