"""Runtime configuration for the ECG retrieval backends.

The notebook-exported hybrid bundle is the production default.  The older
Chroma retrievers remain selectable for the existing evaluation scripts.
"""

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

# Use the validated, notebook-exported BM25 + multilingual-E5 bundle by
# default.  Set RAG_MODE=guidelines/reports/both only for legacy experiments.
RAG_MODE = os.getenv("RAG_MODE", "bundle").strip().lower()
if RAG_MODE not in {"bundle", "guidelines", "reports", "both"}:
    raise ValueError(
        f"RAG_MODE={RAG_MODE!r} invalide. Valeurs acceptées : "
        "bundle, guidelines, reports, both."
    )

# Bundle produced by notebook2f92d1bf6c (2).ipynb.
BUNDLE_DIR = Path(os.getenv("RAG_BUNDLE_DIR", str(DATA_DIR / "vectordb" / "cardio_bundle")))
BUNDLE_TOP_K = int(os.getenv("BUNDLE_TOP_K", "8"))
BUNDLE_N_CASES = int(os.getenv("BUNDLE_N_CASES", "3"))
BUNDLE_RERANK_CANDIDATES = int(os.getenv("BUNDLE_RERANK_CANDIDATES", "50"))

# Match the notebook's locked configuration: BM25 + multilingual-E5 with
# the clinical-case prior. The selected config did not use a reranker or an
# LLM translation step; French query expansion is already in rag_core.py.
BUNDLE_RERANKER = None
BUNDLE_LLM_TRANSLATE = False

# Optional experimental bundle variants. The default remains the notebook's
# locked configuration above.
BUNDLE_VARIANTS = {
    "bundle-base": (None, False),
    "bundle-tr": (None, True),
    "bundle-rr": ("BAAI/bge-reranker-v2-m3", False),
    "bundle-rr-tr": ("BAAI/bge-reranker-v2-m3", True),
}

# Context limits shared by the existing prompt builders.
RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
RAG_MAX_CHARS_PER_DOC = int(os.getenv("RAG_MAX_CHARS_PER_DOC", "1200"))

# Legacy Chroma backends (not used when RAG_MODE=bundle).
CHROMA_DIR = DATA_DIR / "vectordb" / "guidelines"
GUIDELINES_COLLECTION = os.getenv("GUIDELINES_COLLECTION", "langchain")
GUIDELINES_USE_RERANKER = os.getenv("GUIDELINES_USE_RERANKER", "false").lower() in {
    "1", "true", "yes", "on"
}
GUIDELINES_ALLOWED_SOURCES = tuple(
    s.strip() for s in os.getenv("GUIDELINES_ALLOWED_SOURCES", "").split(",") if s.strip()
)
GUIDELINES_FETCH_K = int(os.getenv("GUIDELINES_FETCH_K", "30"))
GUIDELINES_TOP_N_BEFORE_RERANK = int(os.getenv("GUIDELINES_TOP_N_BEFORE_RERANK", "20"))
RERANKER_NAME = os.getenv("RERANKER_NAME", "BAAI/bge-reranker-base")

CHROMA_REPORTS_DIR = DATA_DIR / "vectordb" / "reports"
REPORTS_COLLECTION = os.getenv("REPORTS_COLLECTION", "cas_cliniques_ptbxl")
REPORTS_EMBEDDING_MODEL = os.getenv(
    "REPORTS_EMBEDDING_MODEL", "intfloat/multilingual-e5-large"
)
REPORTS_TOP_K = int(os.getenv("REPORTS_TOP_K", "5"))
REPORTS_TOP_N_BEFORE_RERANK = int(os.getenv("REPORTS_TOP_N_BEFORE_RERANK", "30"))


def apply_mode(mode: str) -> None:
    """Switch RAG backend or a bundle experiment and clear cached retrievers."""
    global RAG_MODE, BUNDLE_RERANKER, BUNDLE_LLM_TRANSLATE

    mode = mode.strip().lower()
    if mode in BUNDLE_VARIANTS:
        RAG_MODE = "bundle"
        BUNDLE_RERANKER, BUNDLE_LLM_TRANSLATE = BUNDLE_VARIANTS[mode]
    elif mode in {"bundle", "guidelines", "reports", "both"}:
        RAG_MODE = mode
        if mode == "bundle":
            BUNDLE_RERANKER, BUNDLE_LLM_TRANSLATE = None, False
    else:
        raise ValueError(f"Mode RAG inconnu : {mode!r}")

    from rag.retriever_manager import reset_retrievers_for_tests

    reset_retrievers_for_tests()
