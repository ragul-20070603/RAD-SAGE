# TRI ARM NLP - Preprocessing with Pure Python NegEx
import pandas as pd
import re
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ── Pure Python NegEx (no spaCy needed) ──────────────────────────────────────
NEGATION_TRIGGERS = [
    "no", "not", "without", "absent", "free of", "negative for",
    "denies", "denied", "no evidence of", "no sign of", "no signs of",
    "unremarkable", "no acute", "no significant", "cannot identify",
    "no visible", "rules out", "ruled out", "no definite"
]

CLINICAL_FINDINGS = [
    "pneumothorax", "effusion", "consolidation", "opacity", "mass",
    "nodule", "fracture", "cardiomegaly", "infiltrate", "atelectasis",
    "edema", "lesion", "tumor", "calcification", "enlargement",
    "prominent", "increased", "abnormal", "pleural", "interstitial"
]

def extract_negex_features(text: str) -> dict:
    text_lower = str(text).lower()
    sentences = re.split(r'[.;]', text_lower)

    negated = []
    affirmed = []

    for sent in sentences:
        sent = sent.strip()
        is_negated = any(trigger in sent for trigger in NEGATION_TRIGGERS)
        for finding in CLINICAL_FINDINGS:
            if finding in sent:
                if is_negated:
                    negated.append(finding)
                else:
                    affirmed.append(finding)

    total = len(negated) + len(affirmed)
    negation_ratio = len(negated) / max(total, 1)

    return {
        "negated_findings": negated,
        "affirmed_findings": affirmed,
        "negation_ratio": round(negation_ratio, 3),
        "negated_count": len(negated),
        "affirmed_count": len(affirmed)
    }

# ── Text Cleaning ─────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\,\;\:\-]', '', text)
    return text

# ── Load Dataset ──────────────────────────────────────────────────────────────
def load_dataset():
    df = pd.read_csv(r"E:\SREC HACK\reports.csv")
    print(f"[TRI ARM NLP] Loaded {len(df)} reports")
    print(f"[TRI ARM NLP] Columns: {list(df.columns)}")
    return df

# ── Build Combined Text ───────────────────────────────────────────────────────
def build_text_column(df: pd.DataFrame) -> pd.DataFrame:
    text_cols = [c for c in ["findings", "impression", "report", "text"] if c in df.columns]
    if not text_cols:
        text_cols = df.select_dtypes(include="object").columns.tolist()
    df["combined_text"] = df[text_cols].fillna("").agg(" ".join, axis=1)
    df["combined_text"] = df["combined_text"].apply(clean_text)
    return df

# ── Assign Labels ─────────────────────────────────────────────────────────────
def assign_labels(df: pd.DataFrame) -> pd.DataFrame:
    if "urgency" not in df.columns:
        def urgency_heuristic(text):
            t = str(text).lower()
            if any(w in t for w in ["pneumothorax", "mass", "effusion", "fracture",
                                     "opacity", "consolidation", "tumor", "lesion"]):
                return "CRITICAL"
            elif any(w in t for w in ["cardiomegaly", "enlarged", "abnormal",
                                       "increased", "prominent", "infiltrate"]):
                return "PRIORITY"
            return "ROUTINE"
        df["urgency"] = df["combined_text"].apply(urgency_heuristic)

    if "normality" not in df.columns:
        def normality_heuristic(text):
            t = str(text).lower()
            if any(p in t for p in ["no acute", "normal", "unremarkable",
                                      "clear", "no evidence", "no pneumothorax"]):
                return "NORMAL"
            return "ABNORMAL"
        df["normality"] = df["combined_text"].apply(normality_heuristic)

    return df

# ── Encode Labels ─────────────────────────────────────────────────────────────
def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["urgency_label"] = df["urgency"].map({"ROUTINE": 0, "PRIORITY": 1, "CRITICAL": 2})
    df["normality_label"] = df["normality"].map({"NORMAL": 0, "ABNORMAL": 1})
    return df

# ── Add NegEx Features ────────────────────────────────────────────────────────
def add_negex_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[TRI ARM NLP] Running NegEx on all reports...")
    features = [extract_negex_features(t) for t in tqdm(df["combined_text"])]
    feat_df = pd.DataFrame(features)
    df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)
    return df

# ── Master Pipeline ───────────────────────────────────────────────────────────
def run_preprocessing():
    df = load_dataset()
    df = build_text_column(df)
    df = assign_labels(df)
    df = encode_labels(df)
    df = add_negex_features(df)

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["urgency_label"]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(r"E:\SREC HACK\train.csv", index=False)
    test_df.to_csv(r"E:\SREC HACK\test.csv", index=False)

    print(f"[TRI ARM NLP] Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"[TRI ARM NLP] Urgency distribution:\n{df['urgency'].value_counts()}")
    print(f"[TRI ARM NLP] Normality distribution:\n{df['normality'].value_counts()}")
    print("[TRI ARM NLP] Preprocessing complete. train.csv and test.csv saved.")
    return train_df, test_df

if __name__ == "__main__":
    run_preprocessing()