# TRI ARM NLP - Arm 2: RAG + ChromaDB Retrieval Classifier
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm
from collections import Counter
from config import DB_DIR, CHROMA_COLLECTION, SBERT_MODEL, RAG_OOD_SIMILARITY_THRESHOLD

# ── Init ChromaDB ─────────────────────────────────────────────────────────────
def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=SBERT_MODEL
    )
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )
    return collection

# ── Index training data into ChromaDB ────────────────────────────────────────
def build_index(train_df: pd.DataFrame, force_rebuild: bool = False):
    collection = get_collection()

    if collection.count() > 0 and not force_rebuild:
        print(f"[TRI ARM NLP] ChromaDB already has {collection.count()} docs. Skipping rebuild.")
        return collection

    train_df = train_df.copy()
    train_df["combined_text"] = train_df["combined_text"].fillna("").astype(str)
    print(f"[TRI ARM NLP] Building ChromaDB index from {len(train_df)} reports...")

    BATCH = 100
    for i in tqdm(range(0, len(train_df), BATCH), desc="Indexing"):
        batch = train_df.iloc[i:i+BATCH]
        collection.add(
            documents=batch["combined_text"].tolist(),
            metadatas=[
                {
                    "urgency":   row["urgency"],
                    "normality": row["normality"],
                    "uid":       str(row.get("uid", i+j))
                }
                for j, (_, row) in enumerate(batch.iterrows())
            ],
            ids=[str(row.get("uid", f"doc_{i+j}")) for j, (_, row) in enumerate(batch.iterrows())]
        )

    print(f"[TRI ARM NLP] Index built. Total docs: {collection.count()}")
    return collection

# ── Classify a single report via RAG ─────────────────────────────────────────
def rag_classify(text: str, collection, k: int = 5) -> dict:
    results = collection.query(
        query_texts=[text],
        n_results=k,
        include=["metadatas", "distances"]
    )

    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Cosine distance → similarity
    similarities = [1 - d for d in distances]
    avg_similarity = sum(similarities) / len(similarities)

    # OOD detection — low similarity = out of distribution
    is_ood = avg_similarity < RAG_OOD_SIMILARITY_THRESHOLD

    # Majority vote from top-k neighbours
    urgency_votes   = [m["urgency"]   for m in metadatas]
    normality_votes = [m["normality"] for m in metadatas]

    urgency_counts   = Counter(urgency_votes)
    normality_counts = Counter(normality_votes)

    urgency_pred   = urgency_counts.most_common(1)[0][0]
    normality_pred = normality_counts.most_common(1)[0][0]

    urgency_conf   = urgency_counts[urgency_pred]   / k
    normality_conf = normality_counts[normality_pred] / k

    return {
        "arm":            "RAG",
        "urgency_pred":   urgency_pred,
        "urgency_conf":   round(urgency_conf, 3),
        "normality_pred": normality_pred,
        "normality_conf": round(normality_conf, 3),
        "avg_similarity": round(avg_similarity, 4),
        "is_ood":         is_ood,
        "top_k_urgency":  "|".join(urgency_votes),
    }

# ── Batch evaluation ──────────────────────────────────────────────────────────
def evaluate_rag_arm(test_df: pd.DataFrame, collection) -> pd.DataFrame:
    test_df = test_df.copy()
    test_df["combined_text"] = test_df["combined_text"].fillna("").astype(str)
    results = []
    print("[TRI ARM NLP] Running RAG arm on test set...")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        pred = rag_classify(row["combined_text"], collection)
        results.append({
            "uid":                  row.get("uid", ""),
            "true_urgency":         row.get("urgency", ""),
            "rag_urgency_pred":     pred["urgency_pred"],
            "rag_urgency_conf":     pred["urgency_conf"],
            "rag_normality_pred":   pred["normality_pred"],
            "rag_normality_conf":   pred["normality_conf"],
            "rag_avg_similarity":   pred["avg_similarity"],
            "rag_is_ood":           pred["is_ood"],
        })
    return pd.DataFrame(results)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_df = pd.read_csv(r"E:\SREC HACK\train.csv")
    test_df  = pd.read_csv(r"E:\SREC HACK\test.csv")

    collection = build_index(train_df, force_rebuild=False)

    # Quick test
    sample_texts = [
        "No acute cardiopulmonary findings. Lungs are clear. No pneumothorax.",
        "Large left pleural effusion. Consolidation in right lower lobe. Possible mass.",
        "Borderline cardiomegaly. Enlarged pulmonary arteries. No acute infiltrate.",
    ]

    print("\n[TRI ARM NLP] Arm 2 - RAG Test\n")
    for i, text in enumerate(sample_texts):
        result = rag_classify(text, collection)
        print(f"Case {i+1}: {text[:60]}...")
        print(f"  Urgency:    {result['urgency_pred']} (conf={result['urgency_conf']})")
        print(f"  Normality:  {result['normality_pred']} (conf={result['normality_conf']})")
        print(f"  Similarity: {result['avg_similarity']} | OOD: {result['is_ood']}")
        print()

    # Full evaluation
    results_df = evaluate_rag_arm(test_df, collection)
    correct = (results_df["rag_urgency_pred"] == results_df["true_urgency"]).sum()
    total   = len(results_df)
    print(f"RAG Arm Urgency Accuracy: {correct}/{total} = {correct/total:.2%}")
    results_df.to_csv(r"E:\SREC HACK\rag_predictions.csv", index=False)
    print("[TRI ARM NLP] Saved to rag_predictions.csv")