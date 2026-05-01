# TRI ARM NLP - Configuration
import os

# Paths
BASE_DIR = r"E:\SREC HACK"
DATASET_DIR = os.path.join(BASE_DIR, "DATASET")
REPORTS_CSV = os.path.join(BASE_DIR, "reports.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_DIR = os.path.join(BASE_DIR, "db")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Model
CLINICALBERT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
SBERT_MODEL = "all-MiniLM-L6-v2"

# ChromaDB
CHROMA_COLLECTION = "triarm_reports"

# Labels
URGENCY_LABELS = ["ROUTINE", "PRIORITY", "CRITICAL"]
NORMALITY_LABELS = ["NORMAL", "ABNORMAL"]

# Training
MAX_LEN    = 128   # was 256
BATCH_SIZE = 8     # was 16
EPOCHS     = 3     # was 5 — saves time too
LEARNING_RATE = 2e-5
TEST_SPLIT = 0.2
RANDOM_SEED = 42

# GPU
DEVICE = "cuda"  # RTX 2050

# Ensemble thresholds
DISAGREEMENT_THRESHOLD = 1  # if >=2 arms disagree → UNCERTAIN
RAG_OOD_SIMILARITY_THRESHOLD = 0.35  # below this → Out Of Distribution

# Streamlit
APP_TITLE = "TRI ARM NLP — Radiology Report Classifier"
APP_SUBTITLE = "Retrieval-Augmented Diagnostic Safety & Grounded Ensemble"