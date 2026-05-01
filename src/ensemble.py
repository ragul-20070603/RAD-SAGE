# TRI ARM NLP - Ensemble: Disagreement Detector + UNCERTAIN Flag
import pandas as pd
import torch
from collections import Counter
from arm_rules import rules_classify
from arm_rag   import rag_classify, get_collection
from arm_bert  import bert_classify, load_model
from preprocess import extract_negex_features

# ── Label maps ────────────────────────────────────────────────────────────────
URGENCY_LABELS   = ["ROUTINE", "PRIORITY", "CRITICAL"]
NORMALITY_LABELS = ["NORMAL", "ABNORMAL"]

# ── Urgency severity order for tie-breaking ───────────────────────────────────
URGENCY_RANK = {"ROUTINE": 0, "PRIORITY": 1, "CRITICAL": 2}

# ── Core ensemble logic ───────────────────────────────────────────────────────
def ensemble_classify(text: str, model, tokenizer, collection) -> dict:

    # Run all 3 arms
    bert_result  = bert_classify(text, model, tokenizer)
    rag_result   = rag_classify(text, collection)
    rules_result = rules_classify(text)
    negex        = extract_negex_features(text)

    # Collect votes
    urgency_votes = [
        bert_result["urgency_pred"],
        rag_result["urgency_pred"],
        rules_result["urgency_pred"],
    ]
    normality_votes = [
        bert_result["normality_pred"],
        rag_result["normality_pred"],
        rules_result["normality_pred"],
    ]

    # ── NegEx safety override ─────────────────────────────────────────────────
    # If NegEx finds ONLY negated findings and ZERO affirmed findings,
    # BERT/RAG have been fooled by keyword presence — Rules arm wins.
    negex_override = (
        len(negex["affirmed_findings"]) == 0 and
        len(negex["negated_findings"])  >  0 and
        rules_result["urgency_pred"] == "ROUTINE"
    )

    if negex_override:
        final_urgency     = "ROUTINE"
        urgency_status    = "NEGEX_OVERRIDE"
        urgency_conf      = rules_result["urgency_conf"]

        final_normality   = "NORMAL"
        normality_status  = "NEGEX_OVERRIDE"
        normality_conf    = rules_result["normality_conf"]

        needs_escalation  = False
        ood_warning       = rag_result["is_ood"]

        return {
            "final_urgency":      final_urgency,
            "urgency_conf":       urgency_conf,
            "urgency_status":     urgency_status,
            "final_normality":    final_normality,
            "normality_conf":     normality_conf,
            "normality_status":   normality_status,
            "needs_escalation":   needs_escalation,
            "ood_warning":        ood_warning,
            "bert_urgency":       bert_result["urgency_pred"],
            "bert_urgency_conf":  bert_result["urgency_conf"],
            "rag_urgency":        rag_result["urgency_pred"],
            "rag_urgency_conf":   rag_result["urgency_conf"],
            "rules_urgency":      rules_result["urgency_pred"],
            "rules_urgency_conf": rules_result["urgency_conf"],
            "urgency_votes":      urgency_votes,
            "urgency_unique":     len(set(urgency_votes)),
            "negated_findings":   negex["negated_findings"],
            "affirmed_findings":  negex["affirmed_findings"],
            "rag_similarity":     rag_result["avg_similarity"],
        }

    # ── Standard voting logic (no NegEx override) ─────────────────────────────

    # Count disagreements
    urgency_unique   = len(set(urgency_votes))
    normality_unique = len(set(normality_votes))

    urgency_disagreement   = urgency_unique > 1
    normality_disagreement = normality_unique > 1

    # ── Final urgency decision ────────────────────────────────────────────────
    if not urgency_disagreement:
        # All 3 agree
        final_urgency     = urgency_votes[0]
        urgency_status    = "CONSENSUS"
        urgency_conf      = round((bert_result["urgency_conf"] +
                                   rag_result["urgency_conf"] +
                                   rules_result["urgency_conf"]) / 3, 3)
    elif urgency_votes[0] == urgency_votes[1]:
        # BERT + RAG agree (most reliable pair)
        final_urgency  = urgency_votes[0]
        urgency_status = "BERT_RAG_AGREE"
        urgency_conf   = round((bert_result["urgency_conf"] +
                                rag_result["urgency_conf"]) / 2, 3)
    elif urgency_unique == 3:
        # All 3 different — full UNCERTAIN
        final_urgency  = "UNCERTAIN"
        urgency_status = "FULL_DISAGREEMENT"
        urgency_conf   = 0.0
    else:
        # Majority vote (2 vs 1)
        counts         = Counter(urgency_votes)
        final_urgency  = counts.most_common(1)[0][0]
        urgency_status = "MAJORITY_VOTE"
        urgency_conf   = round(counts[final_urgency] / 3, 3)

    # ── Final normality decision ──────────────────────────────────────────────
    if not normality_disagreement:
        final_normality  = normality_votes[0]
        normality_status = "CONSENSUS"
        normality_conf   = round((bert_result["normality_conf"] +
                                  rag_result["normality_conf"] +
                                  rules_result["normality_conf"]) / 3, 3)
    elif normality_votes[0] == normality_votes[1]:
        final_normality  = normality_votes[0]
        normality_status = "BERT_RAG_AGREE"
        normality_conf   = round((bert_result["normality_conf"] +
                                  rag_result["normality_conf"]) / 2, 3)
    else:
        counts           = Counter(normality_votes)
        final_normality  = counts.most_common(1)[0][0]
        normality_status = "MAJORITY_VOTE"
        normality_conf   = round(counts[final_normality] / 3, 3)

    # ── Safety escalation flag ────────────────────────────────────────────────
    needs_escalation = (
        final_urgency == "UNCERTAIN" or
        final_urgency == "CRITICAL"  or
        rag_result["is_ood"]         or
        urgency_unique == 3
    )

    # ── OOD warning ───────────────────────────────────────────────────────────
    ood_warning = rag_result["is_ood"]

    return {
        # Final decisions
        "final_urgency":      final_urgency,
        "urgency_conf":       urgency_conf,
        "urgency_status":     urgency_status,
        "final_normality":    final_normality,
        "normality_conf":     normality_conf,
        "normality_status":   normality_status,

        # Safety
        "needs_escalation":   needs_escalation,
        "ood_warning":        ood_warning,

        # Individual arm results
        "bert_urgency":       bert_result["urgency_pred"],
        "bert_urgency_conf":  bert_result["urgency_conf"],
        "rag_urgency":        rag_result["urgency_pred"],
        "rag_urgency_conf":   rag_result["urgency_conf"],
        "rules_urgency":      rules_result["urgency_pred"],
        "rules_urgency_conf": rules_result["urgency_conf"],

        # Votes
        "urgency_votes":      urgency_votes,
        "urgency_unique":     urgency_unique,

        # NegEx
        "negated_findings":   negex["negated_findings"],
        "affirmed_findings":  negex["affirmed_findings"],

        # RAG similarity
        "rag_similarity":     rag_result["avg_similarity"],
    }

# ── Batch evaluation ──────────────────────────────────────────────────────────
def evaluate_ensemble(test_df: pd.DataFrame, model, tokenizer, collection) -> pd.DataFrame:
    from tqdm import tqdm
    test_df = test_df.copy()
    test_df["combined_text"] = test_df["combined_text"].fillna("").astype(str)

    results = []
    uncertain_count   = 0
    escalation_count  = 0

    print("[TRI ARM NLP] Running full ensemble on test set...")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        pred = ensemble_classify(row["combined_text"], model, tokenizer, collection)
        if pred["final_urgency"] == "UNCERTAIN":
            uncertain_count += 1
        if pred["needs_escalation"]:
            escalation_count += 1
        results.append({
            "uid":              row.get("uid", ""),
            "true_urgency":     row.get("urgency", ""),
            "final_urgency":    pred["final_urgency"],
            "urgency_conf":     pred["urgency_conf"],
            "urgency_status":   pred["urgency_status"],
            "final_normality":  pred["final_normality"],
            "normality_conf":   pred["normality_conf"],
            "needs_escalation": pred["needs_escalation"],
            "ood_warning":      pred["ood_warning"],
            "bert_urgency":     pred["bert_urgency"],
            "rag_urgency":      pred["rag_urgency"],
            "rules_urgency":    pred["rules_urgency"],
            "rag_similarity":   pred["rag_similarity"],
        })

    results_df = pd.DataFrame(results)

    # Accuracy (excluding UNCERTAIN)
    decided   = results_df[results_df["final_urgency"] != "UNCERTAIN"]
    correct   = (decided["final_urgency"] == decided["true_urgency"]).sum()
    total     = len(results_df)
    decided_n = len(decided)

    print(f"\n[TRI ARM NLP] Ensemble Results:")
    print(f"  Total:            {total}")
    print(f"  UNCERTAIN flags:  {uncertain_count} ({uncertain_count/total:.1%})")
    print(f"  Escalations:      {escalation_count} ({escalation_count/total:.1%})")
    print(f"  Decided accuracy: {correct}/{decided_n} = {correct/decided_n:.2%}")
    print(f"\n  Urgency status breakdown:")
    print(results_df["urgency_status"].value_counts().to_string())

    results_df.to_csv(r"E:\SREC HACK\ensemble_predictions.csv", index=False)
    print("\n[TRI ARM NLP] Saved to ensemble_predictions.csv")
    return results_df

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[TRI ARM NLP] Loading all components...")
    model, tokenizer = load_model()
    collection       = get_collection()

    # Quick demo
    test_cases = [
        ("CLEAR",     "No acute cardiopulmonary findings. Lungs are clear. No pneumothorax."),
        ("CRITICAL",  "Large left pleural effusion. Consolidation in right lower lobe. Possible mass."),
        ("PRIORITY",  "Borderline cardiomegaly. Enlarged pulmonary arteries. No acute infiltrate."),
        ("AMBIGUOUS", "Interval change. Opacity noted. Cannot exclude early infiltrate."),
    ]

    print("\n[TRI ARM NLP] Ensemble Demo\n" + "="*60)
    for label, text in test_cases:
        r = ensemble_classify(text, model, tokenizer, collection)
        print(f"\n[{label}] {text[:55]}...")
        print(f"  BERT:  {r['bert_urgency']}  | RAG: {r['rag_urgency']}  | Rules: {r['rules_urgency']}")
        print(f"  ➜ Final Urgency:   {r['final_urgency']} ({r['urgency_status']}, conf={r['urgency_conf']})")
        print(f"  ➜ Final Normality: {r['final_normality']} (conf={r['normality_conf']})")
        print(f"  ➜ Escalation: {'🚨 YES' if r['needs_escalation'] else '✓ No'} | OOD: {r['ood_warning']}")
        print(f"  ➜ Negated: {r['negated_findings']} | Affirmed: {r['affirmed_findings']}")

    # Full evaluation
    test_df = pd.read_csv(r"E:\SREC HACK\test.csv")
    evaluate_ensemble(test_df, model, tokenizer, collection)