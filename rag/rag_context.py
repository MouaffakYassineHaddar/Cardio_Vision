# rag/rag_context.py
#
# Construit le contexte RAG (guidelines et/ou reports selon RAG_MODE).
# Changement : la troncature se fait PAR DOCUMENT (et non sur toute la
# section guidelines), avec un budget calculé pour que les 5 guidelines
# ET les cas cliniques tiennent dans RAG_MAX_CONTEXT_CHARS.

import re

from rag import rag_config
from rag.retriever_manager import get_guidelines_retriever, get_reports_retriever, get_bundle_retriever
from rag.rag_config import RAG_MAX_CHARS_PER_DOC, RAG_MAX_CONTEXT_CHARS
from rag.query_translation import translate_for_guidelines

GUIDELINES_HEADER = "### Guidelines ESC/AHA\n"
REPORTS_HEADER = "### Cas cliniques similaires (PTB-XL)\n"

LABEL_OVERHEAD = 90     # place réservée à "[i] Source: ..., page: ..." par guideline
MIN_DOC_CHARS = 300
MAX_DOC_CHARS = 1200    # = chunk_size de chunking.py

# En-tête répété au début de chaque chunk ESC (~170 caractères inutiles)
_ESC_HEADER = re.compile(
    r"^\d{4} ESC Guidelines for the .{0,250}?www\.escardio\.org/guidelines\s*\u00a9\s*ESC\s*",
    re.IGNORECASE,
)


def _truncate(text: str, max_chars: int) -> str:
    """Troncature simple, avec marqueur explicite."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n[...tronqué...]"


def _cut_at_sentence(text: str, max_chars: int) -> str:
    """Coupe à la fin d'une phrase si possible (dans les 30% derniers caractères)."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("; "))
    if end >= max_chars * 0.7:
        cut = cut[: end + 1]
    return cut.rstrip() + " [...]"


def _clean(text: str) -> str:
    """Espaces normalisés + suppression de l'en-tête ESC répété."""
    text = " ".join(text.split())
    return _ESC_HEADER.sub("", text, count=1)


def _format_guidelines(docs, per_doc_chars: int) -> str:
    lines = []
    for i, d in enumerate(docs, start=1):
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        content = _cut_at_sentence(_clean(d.page_content), per_doc_chars)
        lines.append(f"[{i}] Source: {source}, page: {page}\n{content}")
    return "\n\n".join(lines)


BUNDLE_EVIDENCE_HEADER = "### Preuves documentaires (guidelines, règles vérifiées, glossaire)\n"
BUNDLE_CASES_HEADER = "### Cas cliniques similaires (illustratifs uniquement, ne prouvent aucun diagnostic)\n"

_BUNDLE_STATUS_MSG = {
    "out_of_domain": "Question hors du domaine ECG : aucune source documentaire consultée.",
    "clarification_required": "Question trop courte pour lancer une recherche documentaire.",
    "insufficient_evidence": "Aucune preuve documentaire suffisante trouvée pour cette requête.",
}


def _bundle_item(e: dict, text: str) -> str:
    page = f", p. {e['page']}" if e.get("page") is not None else ""
    return f"[{e['citation']}] type={e['kind']} | source={e['source']}{page}\n{text}"


def _build_bundle_context(question: str, memory, prefix: str = "") -> tuple[str, int]:
    """Mode "bundle" : un seul retriever (BM25 + multilingual-e5) -> preuves S1.. + cas C1.."""
    retriever = get_bundle_retriever()
    if retriever is None:
        return "Aucun contexte RAG disponible (retriever bundle non initialisé).", 0

    pkg = retriever.retrieve((prefix + question).strip())
    ev, cases = pkg["evidence"], pkg["similar_cases"]
    n_found = len(ev) + len(cases)

    # Documents COMPLETS tracés dans SharedMemory (RAGAS) ; seul le prompt est tronqué
    if n_found:
        memory.add_retrieved_docs([e["text"] for e in ev + cases])

    if pkg["status"] != "ok":
        return _BUNDLE_STATUS_MSG.get(pkg["status"], "Aucun contexte RAG disponible."), n_found

    overhead = len(BUNDLE_EVIDENCE_HEADER) + len(BUNDLE_CASES_HEADER) + 2
    per_doc = (RAG_MAX_CONTEXT_CHARS - overhead) // max(n_found, 1) - LABEL_OVERHEAD
    per_doc = max(MIN_DOC_CHARS, min(MAX_DOC_CHARS, per_doc))

    parts = [BUNDLE_EVIDENCE_HEADER + "\n\n".join(
        _bundle_item(e, _cut_at_sentence(_clean(e["text"]), per_doc)) for e in ev)]
    if cases:
        parts.append(BUNDLE_CASES_HEADER + "\n\n".join(
            _bundle_item(c, _cut_at_sentence(_clean(c["text"]), per_doc)) for c in cases))

    return _truncate("\n\n".join(parts), RAG_MAX_CONTEXT_CHARS), n_found


def build_rag_context(question: str, memory, guidelines_query_prefix: str = "") -> tuple[str, int]:
    """Retourne (contexte_texte, nombre_total_de_documents_trouvés).
    Les documents COMPLETS sont tracés dans SharedMemory (pour RAGAS) ;
    seule la version insérée dans le prompt est tronquée."""
    if rag_config.RAG_MODE == "bundle":
        return _build_bundle_context(question, memory, guidelines_query_prefix)

    n_docs_found = 0
    guidelines_docs = None
    reports_block = ""

    guidelines_retriever = get_guidelines_retriever()
    if guidelines_retriever:
        # Index guidelines (MiniLM, anglais) : on cherche avec la question traduite.
        guidelines_query = translate_for_guidelines(question)
        guidelines_docs = guidelines_retriever.retrieve(guidelines_query_prefix + guidelines_query)
        n_docs_found += len(guidelines_docs)
        memory.add_retrieved_docs([d.page_content for d in guidelines_docs])

    reports_retriever = get_reports_retriever()
    if reports_retriever:
        results = reports_retriever.retrieve(question)
        n_docs_found += len(results)
        memory.add_retrieved_docs([r["document"] for r in results])
        formatted = reports_retriever.format_docs(results)
        formatted = _truncate(formatted, RAG_MAX_CHARS_PER_DOC * max(len(results), 1))
        reports_block = REPORTS_HEADER + formatted

    parts = []

    if guidelines_docs is not None:
        # Budget restant pour les guidelines après les cas cliniques
        overhead = len(GUIDELINES_HEADER) + (2 + len(reports_block) if reports_block else 0)
        n = max(len(guidelines_docs), 1)
        per_doc = (RAG_MAX_CONTEXT_CHARS - overhead) // n - LABEL_OVERHEAD
        per_doc = max(MIN_DOC_CHARS, min(MAX_DOC_CHARS, per_doc))
        parts.append(GUIDELINES_HEADER + _format_guidelines(guidelines_docs, per_doc))

    if reports_block:
        parts.append(reports_block)

    if not parts:
        return "Aucun contexte RAG disponible (RAG_MODE invalide ou aucun retriever initialisé).", 0

    context = "\n\n".join(parts)
    # Garde-fou global, normalement inactif grâce au budget calculé ci-dessus
    context = _truncate(context, RAG_MAX_CONTEXT_CHARS)

    return context, n_docs_found