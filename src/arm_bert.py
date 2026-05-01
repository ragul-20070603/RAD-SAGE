# TRI ARM NLP - Arm 1: ClinicalBERT Fine-tuned Classifier
import os
import torch
import pandas as pd
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import classification_report
from tqdm import tqdm
from config import (CLINICALBERT_MODEL, MAX_LEN, BATCH_SIZE,
                    EPOCHS, LEARNING_RATE, MODELS_DIR, DEVICE)

# ── Dataset ───────────────────────────────────────────────────────────────────
class RadiologyDataset(Dataset):
    def __init__(self, texts, urgency_labels, normality_labels, tokenizer):
        self.texts             = texts
        self.urgency_labels    = urgency_labels
        self.normality_labels  = normality_labels
        self.tokenizer         = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "urgency_label":  torch.tensor(self.urgency_labels[idx], dtype=torch.long),
            "normality_label":torch.tensor(self.normality_labels[idx], dtype=torch.long),
        }

# ── Model ─────────────────────────────────────────────────────────────────────
class ClinicalBERTClassifier(nn.Module):
    def __init__(self, model_name, n_urgency=3, n_normality=2, dropout=0.3):
        super().__init__()
        self.bert         = AutoModel.from_pretrained(model_name)
        hidden            = self.bert.config.hidden_size
        self.dropout      = nn.Dropout(dropout)
        self.urgency_head   = nn.Linear(hidden, n_urgency)
        self.normality_head = nn.Linear(hidden, n_normality)

    def forward(self, input_ids, attention_mask):
        out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(out.pooler_output)
        return self.urgency_head(pooled), self.normality_head(pooled)

# ── Class weights for imbalanced data ────────────────────────────────────────
def compute_class_weights(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * n_classes
    return torch.tensor(weights, dtype=torch.float).to(DEVICE)

# ── Train ─────────────────────────────────────────────────────────────────────
def train(model, loader, optimizer, urgency_criterion, normality_criterion):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="  Training", leave=False):
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        u_labels       = batch["urgency_label"].to(DEVICE)
        n_labels       = batch["normality_label"].to(DEVICE)

        optimizer.zero_grad()
        u_logits, n_logits = model(input_ids, attention_mask)
        loss = urgency_criterion(u_logits, u_labels) + normality_criterion(n_logits, n_labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    u_preds, u_trues = [], []
    n_preds, n_trues = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="  Evaluating", leave=False):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            u_logits, n_logits = model(input_ids, attention_mask)

            u_preds.extend(torch.argmax(u_logits, dim=1).cpu().numpy())
            u_trues.extend(batch["urgency_label"].numpy())
            n_preds.extend(torch.argmax(n_logits, dim=1).cpu().numpy())
            n_trues.extend(batch["normality_label"].numpy())

    u_acc = np.mean(np.array(u_preds) == np.array(u_trues))
    n_acc = np.mean(np.array(n_preds) == np.array(n_trues))
    return u_acc, n_acc, u_preds, u_trues, n_preds, n_trues

# ── Single report inference ───────────────────────────────────────────────────
def bert_classify(text: str, model, tokenizer) -> dict:
    URGENCY_MAP   = {0: "ROUTINE", 1: "PRIORITY", 2: "CRITICAL"}
    NORMALITY_MAP = {0: "NORMAL",  1: "ABNORMAL"}

    model.eval()
    enc = tokenizer(
        str(text),
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        u_logits, n_logits = model(input_ids, attention_mask)

    u_probs = torch.softmax(u_logits, dim=1).cpu().numpy()[0]
    n_probs = torch.softmax(n_logits, dim=1).cpu().numpy()[0]

    u_pred = int(np.argmax(u_probs))
    n_pred = int(np.argmax(n_probs))

    return {
        "arm":            "BERT",
        "urgency_pred":   URGENCY_MAP[u_pred],
        "urgency_conf":   round(float(u_probs[u_pred]), 3),
        "normality_pred": NORMALITY_MAP[n_pred],
        "normality_conf": round(float(n_probs[n_pred]), 3),
        "urgency_probs":  {URGENCY_MAP[i]: round(float(p), 3) for i, p in enumerate(u_probs)},
    }

# ── Load saved model ──────────────────────────────────────────────────────────
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(CLINICALBERT_MODEL)
    model     = ClinicalBERTClassifier(CLINICALBERT_MODEL).to(DEVICE)
    ckpt_path = os.path.join(MODELS_DIR, "clinicalbert_triarm.pt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        print(f"[TRI ARM NLP] Loaded model from {ckpt_path}")
    return model, tokenizer

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[TRI ARM NLP] Arm 1 - ClinicalBERT Training")

    train_df = pd.read_csv(r"E:\SREC HACK\train.csv")
    test_df  = pd.read_csv(r"E:\SREC HACK\test.csv")

    train_df["combined_text"] = train_df["combined_text"].fillna("").astype(str)
    test_df["combined_text"]  = test_df["combined_text"].fillna("").astype(str)

    tokenizer = AutoTokenizer.from_pretrained(CLINICALBERT_MODEL)

    train_dataset = RadiologyDataset(
        train_df["combined_text"].tolist(),
        train_df["urgency_label"].tolist(),
        train_df["normality_label"].tolist(),
        tokenizer
    )
    test_dataset = RadiologyDataset(
        test_df["combined_text"].tolist(),
        test_df["urgency_label"].tolist(),
        test_df["normality_label"].tolist(),
        tokenizer
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

    # Class weights
    u_weights = compute_class_weights(train_df["urgency_label"].tolist(), 3)
    n_weights = compute_class_weights(train_df["normality_label"].tolist(), 2)

    model = ClinicalBERTClassifier(CLINICALBERT_MODEL).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    urgency_criterion   = nn.CrossEntropyLoss(weight=u_weights)
    normality_criterion = nn.CrossEntropyLoss(weight=n_weights)

    best_acc = 0
    for epoch in range(EPOCHS):
        print(f"\n[Epoch {epoch+1}/{EPOCHS}]")
        loss = train(model, train_loader, optimizer, urgency_criterion, normality_criterion)
        u_acc, n_acc, u_preds, u_trues, _, _ = evaluate(model, test_loader)
        print(f"  Loss: {loss:.4f} | Urgency Acc: {u_acc:.2%} | Normality Acc: {n_acc:.2%}")

        if u_acc > best_acc:
            best_acc = u_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "clinicalbert_triarm.pt"))
            print(f"  ✓ Best model saved (urgency acc={u_acc:.2%})")

    print(f"\n[TRI ARM NLP] Training complete. Best urgency acc: {best_acc:.2%}")
    print("\nFinal Classification Report (Urgency):")
    print(classification_report(u_trues, u_preds, target_names=["ROUTINE","PRIORITY","CRITICAL"]))

    # Quick inference test
    sample_texts = [
        "No acute cardiopulmonary findings. Lungs are clear. No pneumothorax.",
        "Large left pleural effusion. Consolidation in right lower lobe.",
        "Borderline cardiomegaly. Enlarged pulmonary arteries.",
    ]
    print("\n[TRI ARM NLP] Arm 1 - Inference Test")
    for i, text in enumerate(sample_texts):
        result = bert_classify(text, model, tokenizer)
        print(f"Case {i+1}: {text[:55]}...")
        print(f"  Urgency:   {result['urgency_pred']} (conf={result['urgency_conf']})")
        print(f"  Normality: {result['normality_pred']} (conf={result['normality_conf']})")
        print(f"  Probs:     {result['urgency_probs']}")