import os
# config.py

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ============================================
# ARBORESCENCE DES DONNÉES
# ============================================
# data/
#   raw/         -> données sources (ptb-xl, guidelines PDF)
#   processed/   -> fichiers jsonl produits (cas cliniques, rapports)
#   vectordb/    -> bases ChromaDB (guidelines, reports)
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTORDB_DIR = DATA_DIR / "vectordb"

# --- Sources brutes ---
GUIDELINES_DIR = RAW_DIR / "guidelines"
PTBXL_DIR = RAW_DIR / "ptb-xl"
PTBXL_CSV = PTBXL_DIR / "ptbxl_database.csv"
SCP_CSV = PTBXL_DIR / "scp_statements.csv"
PTBXL_RECORDS_100 = PTBXL_DIR / "records100"
PTBXL_RECORDS_500 = PTBXL_DIR / "records500"

USE_RECORDS = "records100"

# --- Fichiers traités ---
REPORTS_JSONL = PROCESSED_DIR / "cas_cliniques_rag_enrichis.jsonl"
ECG_REPORTS_JSONL = PROCESSED_DIR / "rapports_ecg_structures.jsonl"

# ============================================
# BASE VECTORIELLE 1 : GUIDELINES (4202 chunks)
# ============================================
# Nom CHROMA_DIR conservé pour ne pas casser le code existant.
CHROMA_DIR = VECTORDB_DIR / "guidelines"
GUIDELINES_DB_PATH = CHROMA_DIR
GUIDELINES_COLLECTION = "langchain"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ============================================
# BASE VECTORIELLE 2 : CAS CLINIQUES / RAPPORTS (19 633 cas)
# ============================================
# Indexée sur Kaggle : e5-large, préfixes "passage: " / "query: ",
# embeddings normalisés, distance cosinus.
REPORTS_DB_PATH = VECTORDB_DIR / "reports"
REPORTS_COLLECTION = "cas_cliniques_ptbxl"
REPORTS_EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
REPORTS_RERANKER_MODEL = "BAAI/bge-reranker-base"

RAG_ADVANCED = True

# ============================================
# MODÈLES (slugs OpenRouter)
# ============================================
# gpt-oss-20b supprimé. LLM_FAST_MODEL est gardé comme alias de compatibilité
# (au cas où un autre fichier l'importe encore) : il pointe sur le 120b.
LLM_STRONG_MODEL = "openai/gpt-oss-120b"
LLM_FAST_MODEL = LLM_STRONG_MODEL


# ============================================
# ROUTES LLM : Groq direct + NVIDIA direct (gestion des tokens)
# ============================================
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
GPT_OSS_MODEL = "openai/gpt-oss-120b"                 # Groq uniquement (410/Gone chez NVIDIA)
NEMOTRON_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"  # NVIDIA : super-120b = 404 sur ce compte
NVIDIA_LIGHT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"  # NVIDIA : remplace gpt-oss-120b (410)

# Une "route" = un modèle chez un provider.
# "tpm" / "tpd" : plafonds de tokens par minute / par jour (None = pas de bridage).
#    -> mets les limites réelles de ton compte (Groq : console.groq.com, page Limits)
#       pour que le routeur attende au lieu de se prendre un 429.
# "group" : les routes d'un même groupe partagent la limite de concurrence (même clé API).
# "reasoning_style" : "effort" (gpt-oss/Groq), "nemotron" (thinking on/off), None.
ROUTES = {
    "groq_oss": {
        "model": GPT_OSS_MODEL, "base_url": GROQ_BASE_URL, "api_key_env": "GROQ_API_KEY",
        "reasoning_style": "effort", "timeout": 90,
        "tpm": 8000, "tpd": None, "max_concurrent": 2,
    },
    "nvidia_oss": {
        "model": NVIDIA_LIGHT_MODEL, "base_url": NVIDIA_BASE_URL, "api_key_env": "NVIDIA_API_KEY",
        "reasoning_style": None, "timeout": float(os.getenv("NVIDIA_TIMEOUT_S", "300")),
        "group": "nvidia", "tpm": None, "tpd": None, "max_concurrent": int(os.getenv("NVIDIA_MAX_CONCURRENT", "4")),
    },
    "nvidia_nemo": {
        "model": NEMOTRON_MODEL, "base_url": NVIDIA_BASE_URL, "api_key_env": "NVIDIA_API_KEY",
        "reasoning_style": "nemotron", "timeout": float(os.getenv("NVIDIA_TIMEOUT_S", "300")),
        "group": "nvidia", "tpm": None, "tpd": None, "max_concurrent": int(os.getenv("NVIDIA_MAX_CONCURRENT", "4")),
    },
}

# agent -> (route principale, route de secours = AUTRE provider)
AGENT_ROUTES = {
    # agents indépendants (vague 1) : gpt-oss-120b, 2 sur Groq et 2 sur NVIDIA
    "signal":     ("groq_oss",   "nvidia_oss"),
    "literature": ("groq_oss",   "nvidia_oss"),
    "code":       ("nvidia_oss", "groq_oss"),
    "web_search": ("nvidia_oss", "groq_oss"),
    # agents dépendants : Nemotron sur NVIDIA ; secours = gpt-oss-120b sur Groq
    "clinical":    ("nvidia_nemo", "groq_oss"),
    "synthesizer": ("nvidia_nemo", "groq_oss"),
    "critic":      ("nvidia_nemo", "groq_oss"),
}

# Raisonnement (compté dans max_tokens) :
#  - gpt-oss sur Groq : {"effort": "low"|"medium"|"high"}  (défaut "low")
#  - Nemotron : {"enabled": False} coupe le thinking (comme avant : critic et synthesizer)
AGENT_REASONING = {
    "signal":      {"effort": "low"},
    "literature":  {"effort": "low"},
    "code":        {"effort": "low"},
    "web_search":  {"effort": "low"},
    "critic":      {"enabled": False},
    "synthesizer": {"enabled": False},
}
TEMP_BY_AGENT = {"critic": 0.0, "synthesizer": 0.0}

# ============================================
# PARAMÈTRES
# ============================================
MAX_PARALLEL_WORKERS = 4
MAX_FEEDBACK_ITERATIONS = 2
LITERATURE_MIN_DOCS = 2
LITERATURE_MAX_DISTANCE = 0.8

# ============================================
# CONFIGURATION NVIDIA
# ============================================
NVIDIA_MODEL = NEMOTRON_MODEL   # utilisé pour l'appel logprobs (langgraph_orchestrator)

USE_NVIDIA = {
    "signal": True,
    "literature": True,
    "clinical": True,
    "code": True,
    "web_search": True,
    "critic": True,
    "synthesizer": True,
}
# ============================================
# ECG IMAGE -> SIGNAL -> CLASSIFICATION (NOUVEAU)
# ============================================
# Digitiseur d'image ECG (felixkrones/ECG-Digitiser)
ECG_DIGITISER_DIR = BASE_DIR / "external" / "ecg_digitiser"
ECG_DIGITISER_MODEL_DIR = ECG_DIGITISER_DIR / "models" / "M1"

# Modèle de classification finetuné (ResNet1D Wang officiel PTB-XL benchmark)
# -> reste utilisé pour le mode SIGNAL BRUT (PTB-XL / démo), inchangé.
CLASSIFIER_MODEL_PATH = BASE_DIR / "models" / "best_resnet1d_wang_finetuned_reconstructed.pt"
CLASSIFIER_SCALER_PATH = BASE_DIR / "models" / "global_standard_scaler.json"
CLASSIFIER_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# ============================================
# CLASSIFICATION DIRECTE SUR IMAGE ECG (NOUVEAU, remplace le digitiseur)
# ============================================
# Modèle InceptionV3 finetuné multi-label (PhysioNet Challenge 2024, équipe
# dsail) qui classifie l'image ECG directement en pixels, sans passer par
# une étape de digitisation signal (donc plus besoin d'ECG-Digitiser/nnU-Net
# pour le mode "image uploadée").
# Source : https://github.com/vickruto/physionet-challenge-2024-dsail-full-dataset
IMAGE_CLASSIFIER_MODEL_PATH = BASE_DIR / "models" / "classification_model.pth"
IMAGE_CLASSIFIER_CLASSES_PATH = BASE_DIR / "models" / "classes.txt"