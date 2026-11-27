# evaluation/rag_evaluator.py

import time
from typing import List, Dict, Any

from evaluation.retrieval_metrics import precision_at_k, reciprocal_rank
from evaluation.reports_retrieval_metrics import evaluate_case_retrieval
from rag.rag_config import RAG_MODE


class _FakeDoc:
    """Wrapper pour que les résultats du mode 'reports' (dicts) exposent la
    même interface (.metadata / .page_content) que les Documents langchain
    du mode 'guidelines'. Permet de réutiliser precision_at_k/reciprocal_rank
    tels quels, sans les réécrire pour chaque format de retriever."""

    def __init__(self, source: str, page_content: str):
        self.metadata = {"source": source}
        self.page_content = page_content


class RAGEvaluator:
    """Évalue la performance du RAG, selon RAG_MODE (guidelines / reports / both)."""

    def __init__(self):
        self.mode = RAG_MODE
        self.guidelines_retriever = None
        self.reports_retriever = None
        self.available = False

        if self.mode in ("guidelines", "both"):
            try:
                from rag.retriever import MedicalRetriever
                self.guidelines_retriever = MedicalRetriever(k=5)
                self.available = True
            except Exception as e:
                print(f"⚠️ RAG guidelines non disponible: {e}")

        if self.mode in ("reports", "both"):
            try:
                from rag.reports_retriever import ClinicalReportsRetriever
                self.reports_retriever = ClinicalReportsRetriever(k=5)
                self.available = True
            except Exception as e:
                print(f"⚠️ RAG reports non disponible: {e}")

        if not self.available:
            print(f"⚠️ Aucun retriever disponible pour RAG_MODE='{self.mode}'")

    def _retrieve_normalized(self, question: str, k: int):
        """Interroge le(s) retriever(s) actif(s) selon RAG_MODE et retourne
        une liste uniforme de _FakeDoc (source, page_content), quel que soit
        le format natif du retriever d'origine."""
        normalized = []

        if self.guidelines_retriever:
            docs = self.guidelines_retriever.retrieve(question)
            for doc in docs:
                normalized.append(_FakeDoc(
                    source=doc.metadata.get("source", "unknown"),
                    page_content=doc.page_content,
                ))

        if self.reports_retriever:
            results = self.reports_retriever.retrieve(question)
            for r in results:
                diag = r["metadata"].get("diagnostic_superclasses", "?")
                normalized.append(_FakeDoc(
                    source=f"ecg_id={r['ecg_id']}|diag={diag}",
                    page_content=r["document"],
                ))

        return normalized[:k] if self.mode != "both" else normalized

    def evaluate_retrieval(self, questions: List[str], relevant_sources: List[str] = None, k: int = 5) -> Dict[str, Any]:
        """
        Évalue la qualité de la récupération, pour le(s) retriever(s) actif(s)
        selon RAG_MODE ('guidelines', 'reports', ou 'both').

        relevant_sources : liste optionnelle, alignée avec `questions`, contenant
            pour chaque question le mot-clé attendu dans le nom du fichier PDF
            source pertinent (colonne `source_pertinente` de benchmark_ecg.csv).
            Utilisée uniquement pour la partie 'guidelines' (jugement de
            pertinence par nom de fichier).

        Méthodologie par mode (le mot-clé source_pertinente n'a aucun sens
        pour des cas cliniques PTB-XL, donc chaque mode a sa propre logique) :
          - 'guidelines' : Precision@K / MRR classiques, jugement par présence
            du mot-clé attendu dans metadata['source'] (nom du PDF).
            -> stockés dans results['mean_precision_at_k'] / results['mrr'].
          - 'reports' : `relevant_sources` est ignoré (pas de cas clinique
            attendu associé aux questions de benchmark_ecg.csv). Precision@K
            / MRR sont calculés séparément en leave-one-out sur les cas déjà
            indexés dans ChromaDB, avec un jugement de pertinence basé sur le
            partage de diagnostic_superclasses (voir evaluation.reports_retrieval_metrics).
            -> stockés dans results['reports_case_relevance'].
          - 'both' : les deux blocs ci-dessus sont calculés indépendamment
            (results['mean_precision_at_k']/['mrr'] pour guidelines,
            results['reports_case_relevance'] pour reports) ; ils ne sont
            volontairement PAS moyennés ensemble, les jugements de pertinence
            n'étant pas comparables terme à terme.
        """

        if not self.available:
            return {
                'rag_mode': self.mode,
                'total_queries': len(questions),
                'successful_queries': 0,
                'average_docs': 0,
                'average_time': 0,
                'error': f"RAG non disponible pour RAG_MODE='{self.mode}'"
            }

        results = {
            'rag_mode': self.mode,
            'total_queries': len(questions),
            'successful_queries': 0,
            'average_docs': 0,
            'average_time': 0,
            'query_results': []
        }

        total_time = 0
        total_docs = 0
        precisions = []
        reciprocal_ranks = []
        compute_relevance = (
            relevant_sources is not None
            and len(relevant_sources) == len(questions)
            and self.guidelines_retriever is not None
        )
        if relevant_sources is not None and self.mode == "reports":
            print("ℹ️  RAG_MODE='reports' : relevant_sources ignoré (pas de cas clinique "
                  "attendu associé aux questions) — voir results['reports_case_relevance'].")

        for i, question in enumerate(questions):
            try:
                start = time.time()
                docs = self._retrieve_normalized(question, k)
                elapsed = time.time() - start

                total_time += elapsed
                total_docs += len(docs)
                results['successful_queries'] += 1

                query_result = {
                    'question': question,
                    'num_docs': len(docs),
                    'time': elapsed,
                    'sources': [doc.metadata.get('source', 'unknown') for doc in docs[:3]],
                    'snippets': [doc.page_content[:150] + '...' for doc in docs[:2]]
                }

                if compute_relevance:
                    # Jugement de pertinence par nom de fichier PDF : on ne
                    # l'applique qu'aux docs du retriever guidelines, jamais
                    # aux cas reports (dont metadata['source'] ne peut par
                    # construction jamais matcher un mot-clé de guideline).
                    guideline_docs = self.guidelines_retriever.retrieve(question)[:k]
                    expected = relevant_sources[i]
                    p_at_k = precision_at_k(guideline_docs, expected, k=k)
                    rr = reciprocal_rank(guideline_docs, expected)
                    precisions.append(p_at_k)
                    reciprocal_ranks.append(rr)
                    query_result[f'precision_at_{k}'] = p_at_k
                    query_result['reciprocal_rank'] = rr
                    query_result['source_attendue'] = expected

                results['query_results'].append(query_result)

            except Exception as e:
                results['query_results'].append({
                    'question': question,
                    'error': str(e),
                    'num_docs': 0
                })

        if results['successful_queries'] > 0:
            results['average_docs'] = total_docs / results['successful_queries']
            results['average_time'] = total_time / results['successful_queries']

        if compute_relevance and precisions:
            results[f'mean_precision_at_{k}'] = sum(precisions) / len(precisions)
            results['mrr'] = sum(reciprocal_ranks) / len(reciprocal_ranks)

        if self.mode in ("reports", "both") and self.reports_retriever is not None:
            try:
                # Leave-one-out sur les cas déjà indexés dans ChromaDB :
                # jugement de pertinence par partage de diagnostic_superclasses,
                # pas par nom de fichier (voir docstring de la méthode).
                results['reports_case_relevance'] = evaluate_case_retrieval(
                    self.reports_retriever, n_queries=len(questions), k=k
                )
            except Exception as e:
                results['reports_case_relevance'] = {'error': str(e)}
                print(f"⚠️ Évaluation reports_case_relevance en échec: {e}")

        return results