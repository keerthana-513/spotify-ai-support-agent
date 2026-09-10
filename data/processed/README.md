# Processed Data

This directory contains cleaned, filtered, and turn-reconstructed datasets derived from `@SpotifyCares` conversations.

---

## Files

1. **`spotify_clean.parquet`**:
   - 23,806 cleaned Customer-Support conversation pairs.
   - Cleaned text removes noise (handles `@...`, shortlinks `t.co`, signature tags `/TF`).
   - Verified English via lexical stop-word heuristics.
   - Extracted primary customer inquiry and first substantive support resolution turn.

2. **Schema**:
   - `conversation_id` (`str`): Unique ID of the support conversation.
   - `customer_raw` (`str`): Raw incoming customer tweet text.
   - `customer_clean` (`str`): Normalized, cleaned customer tweet text.
   - `support_raw` (`str`): Raw first substantive support agent reply.
   - `support_clean` (`str`): Normalized, cleaned support agent reply.
   - `turns_count` (`int`): Total turns in the conversation thread.
   - `contains_dm_escalation` (`bool`): Whether the support agent escalated the issue to Direct Message.
