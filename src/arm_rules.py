# TRI ARM NLP - Arm 3: Rule-Based NegEx Classifier
import re
import pandas as pd
from preprocess import extract_negex_features

# ── Clinical keyword dictionaries ─────────────────────────────────────────────
CRITICAL_KEYWORDS = [
    "pneumothorax", "tension pneumothorax", "hemothorax", "massive effusion",
    "consolidation", "mass", "nodule", "tumor", "malignancy", "fracture",
    "opacity", "infiltrate", "effusion", "pleural effusion", "pulmonary embolism",
    "aortic aneurysm", "mediastinal widening", "tracheal deviation",
    "pulmonary edema", "ground glass", "cavitation", "abscess"
]

PRIORITY_KEYWORDS = [
    "cardiomegaly", "enlarged heart", "pulmonary artery enlarged",
    "atelectasis", "interstitial", "prominent", "increased density",
    "scarring", "fibrosis", "hyperinflation", "pleural thickening",
    "calcification", "tortuous aorta", "degenerative", "scoliosis",
    "borderline", "mild", "moderate", "stable"
]

NORMAL_INDICATORS = [
    "no acute", "normal", "unremarkable", "clear lungs", "clear and expanded",
    "no evidence", "no pneumothorax", "no effusion", "no consolidation",
    "no active disease", "no significant", "within normal limits",
    "heart size is normal", "no focal", "lungs are clear",
    "cardiomediastinal silhouette is within normal", "no acute cardiopulmonary"
]

# ── Single report classifier ──────────────────────────────────────────────────
def rules_classify(text: str) -> dict:
    text_lower = str(text).lower()
    negex = extract_negex_features(text)

    # Score each finding keyword, skip if negated
    critical_hits = []
    priority_hits = []

    sentences = re.split(r'[.;]', text_lower)

    for sent in sentences:
        sent = sent.strip()
        is_negated = any(t in sent for t in [
            "no ", "not ", "without ", "absent", "free of",
            "no evidence", "no sign", "unremarkable", "rules out", "ruled out"
        ])

        for kw in CRITICAL_KEYWORDS:
            if kw in sent and not is_negated:
                critical_hits.append(kw)

        for kw in PRIORITY_KEYWORDS:
            if kw in sent and not is_negated:
                priority_hits.append(kw)

    # Urgency decision
    if critical_hits:
        urgency_pred = "CRITICAL"
        urgency_conf = min(0.6 + 0.1 * len(critical_hits), 0.95)
    elif priority_hits:
        urgency_pred = "PRIORITY"
        urgency_conf = min(0.5 + 0.08 * len(priority_hits), 0.85)
    else:
        urgency_pred = "ROUTINE"
        urgency_conf = 0.75

    # Normality decision
    normal_hits = sum(1 for ind in NORMAL_INDICATORS if ind in text_lower)
    if normal_hits >= 1 and not critical_hits:
        normality_pred = "NORMAL"
        normality_conf = min(0.6 + 0.1 * normal_hits, 0.95)
    else:
        normality_pred = "ABNORMAL"
        normality_conf = min(0.5 + 0.05 * len(critical_hits + priority_hits), 0.90)

    return {
        "arm":               "RULES",
        "urgency_pred":      urgency_pred,
        "urgency_conf":      round(urgency_conf, 3),
        "normality_pred":    normality_pred,
        "normality_conf":    round(normality_conf, 3),
        "critical_hits":     critical_hits,
        "priority_hits":     priority_hits,
        "negated_findings":  negex["negated_findings"],
        "affirmed_findings": negex["affirmed_findings"],
    }

# ── Batch evaluation ──────────────────────────────────────────────────────────
def evaluate_rules_arm(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for _, row in df.iterrows():
        pred = rules_classify(row["combined_text"])
        results.append({
            "uid":                   row.get("uid", ""),
            "true_urgency":          row.get("urgency", ""),
            "rules_urgency_pred":    pred["urgency_pred"],
            "rules_urgency_conf":    pred["urgency_conf"],
            "rules_normality_pred":  pred["normality_pred"],
            "rules_normality_conf":  pred["normality_conf"],
            "rules_critical_hits":   "|".join(pred["critical_hits"]),
            "rules_affirmed":        "|".join(pred["affirmed_findings"]),
            "rules_negated":         "|".join(pred["negated_findings"]),
        })
    return pd.DataFrame(results)

# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        "No acute cardiopulmonary findings. Lungs are clear. No pneumothorax.",
        "Large left pleural effusion. Consolidation in right lower lobe. Possible mass.",
        "Borderline cardiomegaly. Enlarged pulmonary arteries. No acute infiltrate.",
        "Mild atelectasis at the left base. Otherwise unremarkable.",
    ]

    print("[TRI ARM NLP] Arm 3 - Rule-Based NegEx Test\n")
    for i, text in enumerate(test_cases):
        result = rules_classify(text)
        print(f"Case {i+1}: {text[:60]}...")
        print(f"  Urgency:   {result['urgency_pred']} (conf={result['urgency_conf']})")
        print(f"  Normality: {result['normality_pred']} (conf={result['normality_conf']})")
        print(f"  Affirmed:  {result['affirmed_findings']}")
        print(f"  Negated:   {result['negated_findings']}")
        print()

    # Full test set evaluation
    print("[TRI ARM NLP] Running on test.csv...")
    test_df = pd.read_csv(r"E:\SREC HACK\test.csv")
    results_df = evaluate_rules_arm(test_df)

    correct_urgency = (results_df["rules_urgency_pred"] == results_df["true_urgency"]).sum()
    total = len(results_df)
    print(f"Rules Arm Urgency Accuracy: {correct_urgency}/{total} = {correct_urgency/total:.2%}")
    results_df.to_csv(r"E:\SREC HACK\rules_predictions.csv", index=False)
    print("[TRI ARM NLP] Saved to rules_predictions.csv")