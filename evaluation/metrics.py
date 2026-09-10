"""
Evaluation Metrics Module.
Implements:
1. Intent metrics: accuracy, macro precision, macro recall, macro F1, per-intent P/R/F1, confusion matrix.
2. Escalation metrics: accuracy, precision, recall, F1, false-auto-handle rate, false-escalation rate.
3. Reply metrics: BLEU, ROUGE-1/2/L, Semantic Cosine Similarity, and heuristic groundedness/relevance checks.
"""
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import EMBEDDING_MODEL_NAME


def compute_token_ngrams(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def calculate_bleu(reference: str, candidate: str, max_n: int = 4) -> float:
    ref_tokens = re.findall(r"\w+", reference.lower())
    cand_tokens = re.findall(r"\w+", candidate.lower())
    if not cand_tokens or not ref_tokens:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        cand_ngrams = compute_token_ngrams(cand_tokens, n)
        ref_ngrams = compute_token_ngrams(ref_tokens, n)
        if not cand_ngrams:
            precisions.append(1e-6)
            continue
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in cand_ngrams.items())
        total = sum(cand_ngrams.values())
        precisions.append((clipped + 0.1) / (total + 0.1))

    c, r = len(cand_tokens), len(ref_tokens)
    bp = math.exp(1 - r / c) if c < r else 1.0
    log_precisions = [math.log(p) for p in precisions]
    score = bp * math.exp(sum(log_precisions) / max_n)
    return float(max(0.0, min(1.0, score)))


def calculate_lcs_length(x: List[str], y: List[str]) -> int:
    m, n = len(x), len(y)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if x[i - 1] == y[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def calculate_rouge(reference: str, candidate: str) -> Dict[str, float]:
    ref_tokens = re.findall(r"\w+", reference.lower())
    cand_tokens = re.findall(r"\w+", candidate.lower())
    if not ref_tokens or not cand_tokens:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    # ROUGE-1
    ref_1, cand_1 = Counter(ref_tokens), Counter(cand_tokens)
    overlap_1 = sum(min(cand_1[w], ref_1[w]) for w in cand_1)
    p_1 = overlap_1 / len(cand_tokens)
    r_1 = overlap_1 / len(ref_tokens)
    f1_1 = 2 * p_1 * r_1 / (p_1 + r_1) if (p_1 + r_1) > 0 else 0.0

    # ROUGE-2
    ref_2 = compute_token_ngrams(ref_tokens, 2)
    cand_2 = compute_token_ngrams(cand_tokens, 2)
    overlap_2 = sum(min(cand_2[g], ref_2[g]) for g in cand_2)
    tot_cand_2, tot_ref_2 = max(1, sum(cand_2.values())), max(1, sum(ref_2.values()))
    p_2 = overlap_2 / tot_cand_2
    r_2 = overlap_2 / tot_ref_2
    f1_2 = 2 * p_2 * r_2 / (p_2 + r_2) if (p_2 + r_2) > 0 else 0.0

    # ROUGE-L
    lcs = calculate_lcs_length(ref_tokens, cand_tokens)
    p_l = lcs / len(cand_tokens)
    r_l = lcs / len(ref_tokens)
    f1_l = 2 * p_l * r_l / (p_l + r_l) if (p_l + r_l) > 0 else 0.0

    return {
        "rouge1": round(f1_1, 4),
        "rouge2": round(f1_2, 4),
        "rougeL": round(f1_l, 4),
    }


def compute_confusion_matrix(true_labels: List[str], pred_labels: List[str]) -> Dict[str, Any]:
    labels = sorted(list(set(true_labels).union(set(pred_labels))))
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    matrix = np.zeros((k, k), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        matrix[label_to_idx[t], label_to_idx[p]] += 1

    return {
        "labels": labels,
        "matrix": matrix.tolist(),
    }


def evaluate_intent_metrics(true_intents: List[str], pred_intents: List[str]) -> Dict[str, Any]:
    labels = sorted(list(set(true_intents).union(set(pred_intents))))
    n = len(true_intents)
    if n == 0:
        return {}

    acc = sum(1 for t, p in zip(true_intents, pred_intents) if t == p) / n

    precisions, recalls, f1s, supports = [], [], [], []
    per_class = {}

    for lab in labels:
        tp = sum(1 for t, p in zip(true_intents, pred_intents) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(true_intents, pred_intents) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(true_intents, pred_intents) if t == lab and p != lab)
        support = sum(1 for t in true_intents if t == lab)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

        per_class[lab] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    macro_f1 = float(np.mean(f1s))
    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))
    weighted_f1 = float(np.average(f1s, weights=supports)) if sum(supports) > 0 else 0.0

    conf_mat = compute_confusion_matrix(true_intents, pred_intents)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": conf_mat,
    }


def evaluate_escalation_metrics(
    true_escalate: List[bool],
    pred_escalate: List[bool],
) -> Dict[str, Any]:
    n = len(true_escalate)
    if n == 0:
        return {}

    tp = sum(1 for t, p in zip(true_escalate, pred_escalate) if t and p)
    tn = sum(1 for t, p in zip(true_escalate, pred_escalate) if not t and not p)
    fp = sum(1 for t, p in zip(true_escalate, pred_escalate) if not t and p)
    fn = sum(1 for t, p in zip(true_escalate, pred_escalate) if t and not p)

    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # False-Auto-Handle Rate (Miss Rate): Tickets that should have escalated but were auto-handled
    false_auto_handle_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    # False-Escalation Rate: Tickets that could have been auto-handled but were unnecessarily escalated
    false_escalation_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_auto_handle_rate": round(false_auto_handle_rate, 4),
        "false_escalation_rate": round(false_escalation_rate, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_reply_metrics(
    references: List[str],
    candidates: List[str],
    encoder=None,
) -> Dict[str, Any]:
    if not references or not candidates or len(references) != len(candidates):
        return {}

    bleus = [calculate_bleu(r, c) for r, c in zip(references, candidates)]
    rouges = [calculate_rouge(r, c) for r, c in zip(references, candidates)]

    if encoder is None:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    ref_embs = encoder.encode(references, show_progress_bar=False, normalize_embeddings=True)
    cand_embs = encoder.encode(candidates, show_progress_bar=False, normalize_embeddings=True)
    cos_sims = np.sum(ref_embs * cand_embs, axis=1)

    # Groundedness checks: check for unsupported claims or fake URLs
    unsupported_claims_count = 0
    grounded_count = 0
    for cand in candidates:
        c_lower = cand.lower()
        # Unsupported claim patterns (hallucinating refunds or fake promises)
        if any(w in c_lower for w in ["i refunded", "i have refunded", "money is returned", "refund is processed"]):
            unsupported_claims_count += 1
        # Grounded URL patterns
        if any(w in c_lower for w in ["spoti.fi", "spotify.com", "support.spotify.com"]):
            grounded_count += 1

    return {
        "mean_bleu": round(float(np.mean(bleus)), 4),
        "mean_rouge1": round(float(np.mean([x["rouge1"] for x in rouges])), 4),
        "mean_rouge2": round(float(np.mean([x["rouge2"] for x in rouges])), 4),
        "mean_rougeL": round(float(np.mean([x["rougeL"] for x in rouges])), 4),
        "mean_semantic_similarity": round(float(np.mean(cos_sims)), 4),
        "unsupported_claim_rate": round(unsupported_claims_count / len(candidates), 4),
        "grounded_url_rate": round(grounded_count / len(candidates), 4),
    }
