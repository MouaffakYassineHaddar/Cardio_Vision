import re

from rag import rag_config
from rag.embeddings import load_vector_database

_CITATION = re.compile(r"\b\d{4};\d{1,4}:\d{1,5}")   # ex. "2019;394:1335"
_DOT_LEADER = re.compile(r"\.{6,}")                  # points de conduite d'une table des matières


def _is_noise(text: str) -> bool:
    """Bibliographie ou table des matières."""
    if text.lower().count("doi.org") >= 2:
        return True
    if len(_CITATION.findall(text)) >= 2:
        return True
    if len(_DOT_LEADER.findall(text)) >= 2:
        return True
    return False


def _norm(text: str) -> str:
    """Clé de dédoublonnage : les deux PDF identiques donnent la même clé."""
    return " ".join(text.split())[:300].lower()


class MedicalRetriever:
    '''
    Retriever RAG médical (guidelines).
    Étapes : recherche large -> filtre sources cliniques + bruit
    -> dédoublonnage -> reranking cross-encoder -> top k.
    '''

    def __init__(self, k: int = 5):
        self.k = k
        self.db = load_vector_database()
        self._reranker = None
        if rag_config.GUIDELINES_USE_RERANKER:
            # Chargé ici (et non à la première requête) pour éviter une
            # double charge si plusieurs agents interrogent en parallèle.
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(rag_config.RERANKER_NAME)

    def _is_allowed(self, doc) -> bool:
        source = doc.metadata.get("source", "")
        return any(s in source for s in rag_config.GUIDELINES_ALLOWED_SOURCES)

    def retrieve(self, question: str):
        cands = self.db.similarity_search(question, k=rag_config.GUIDELINES_FETCH_K)

        seen, clean = set(), []
        for d in cands:
            if not self._is_allowed(d) or _is_noise(d.page_content):
                continue
            key = _norm(d.page_content)
            if key in seen:
                continue
            seen.add(key)
            clean.append(d)

        if not clean:                      # garde-fou : ne jamais renvoyer vide
            return cands[: self.k]

        if self._reranker is None:
            return clean[: self.k]

        pool = clean[: rag_config.GUIDELINES_TOP_N_BEFORE_RERANK]
        scores = self._reranker.predict([(question, d.page_content) for d in pool])
        ranked = sorted(zip(scores, pool), key=lambda x: -x[0])
        return [d for _, d in ranked[: self.k]]

    def format_docs(self, docs) -> str:
        lines = []

        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            content = doc.page_content.strip()
            lines.append(f"[{i}] Source: {source}, page: {page}\n{content}")

        return "\n\n".join(lines)