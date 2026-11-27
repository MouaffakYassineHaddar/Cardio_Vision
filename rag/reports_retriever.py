# rag/reports_retriever.py
#
# Retriever RAG sur les rapports cliniques PTB-XL (mode "reports").
# Reproduit fidèlement retrieve_with_confidence() du notebook Kaggle
# (notebook92ae81f789.ipynb, cellule 20) : embedding e5-large -> top-30
# ChromaDB -> reranker CrossEncoder -> top-k final avec score de confiance.
#
# Différent de rag/retriever.py (mode "guidelines", langchain+Chroma) :
# ici on utilise chromadb brut + sentence-transformers, comme sur Kaggle,
# pour rester cohérent avec la base exportée (chroma_ptbxl_export.zip).

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from rag.rag_config import (
    CHROMA_REPORTS_DIR,
    REPORTS_COLLECTION,
    REPORTS_EMBEDDING_MODEL,
    RERANKER_NAME,
    REPORTS_TOP_K,
    REPORTS_TOP_N_BEFORE_RERANK,
)


class ClinicalReportsRetriever:
    """Retriever RAG sur les rapports cliniques PTB-XL (mode 'reports')."""

    def __init__(self, k: int = None, top_n_before_rerank: int = None):
        self.k = k or REPORTS_TOP_K
        self.top_n_before_rerank = top_n_before_rerank or REPORTS_TOP_N_BEFORE_RERANK

        print(f"[ClinicalReportsRetriever] Chargement du modèle {REPORTS_EMBEDDING_MODEL}...")
        self.model = SentenceTransformer(REPORTS_EMBEDDING_MODEL)

        print(f"[ClinicalReportsRetriever] Chargement du reranker {RERANKER_NAME}...")
        self.reranker = CrossEncoder(RERANKER_NAME, max_length=512)

        print(f"[ClinicalReportsRetriever] Connexion à ChromaDB : {CHROMA_REPORTS_DIR}")
        client = chromadb.PersistentClient(path=str(CHROMA_REPORTS_DIR))
        self.collection = client.get_collection(REPORTS_COLLECTION)
        print(f"[ClinicalReportsRetriever] {self.collection.count()} cas disponibles dans la collection.")

    @staticmethod
    def _cosine_distance_to_similarity(distance):
        return max(0.0, 1 - distance / 2)

    def retrieve(self, question: str):
        """Retourne une liste de dicts triés par confiance décroissante :
        {ecg_id, document, metadata, embed_similarity, rerank_similarity, confidence}
        """
        q_emb = self.model.encode([f"query: {question}"], normalize_embeddings=True)
        res = self.collection.query(
            query_embeddings=q_emb.tolist(),
            n_results=self.top_n_before_rerank,
        )

        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        if not docs:
            return []

        pairs = [[question, d] for d in docs]
        rerank_scores = self.reranker.predict(pairs)
        rerank_sim = 1 / (1 + np.exp(-np.array(rerank_scores)))  # sigmoid -> [0,1]

        combined = []
        for doc, meta, dist, rr_sim in zip(docs, metas, dists, rerank_sim):
            embed_sim = self._cosine_distance_to_similarity(dist)
            confidence = 0.4 * embed_sim + 0.6 * float(rr_sim)
            combined.append({
                "ecg_id": meta.get("ecg_id"),
                "document": doc,
                "metadata": meta,
                "embed_similarity": round(embed_sim, 4),
                "rerank_similarity": round(float(rr_sim), 4),
                "confidence": round(confidence, 4),
            })

        combined.sort(key=lambda x: x["confidence"], reverse=True)
        return combined[: self.k]

    def format_docs(self, results) -> str:
        """Formate les résultats pour insertion dans un prompt LLM."""
        if not results:
            return "Aucun cas clinique similaire trouvé."
        lines = []
        for i, r in enumerate(results, start=1):
            diag = r["metadata"].get("diagnostic_superclasses", "?")
            lines.append(
                f"[{i}] ecg_id={r['ecg_id']} (confiance={r['confidence']:.2f}, "
                f"diagnostic={diag})\n{r['document']}"
            )
        return "\n\n".join(lines)
