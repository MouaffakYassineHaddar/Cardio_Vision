# evaluation/reports_retrieval_metrics.py
"""
Métriques de pertinence adaptées au mode "reports" (ClinicalReportsRetriever).

Pourquoi un fichier séparé de evaluation/retrieval_metrics.py :
----------------------------------------------------------------
Le mode "guidelines" juge la pertinence en comparant metadata['source']
(nom du PDF) à la colonne source_pertinente de benchmark_ecg.csv.

Le mode "reports" ne renvoie pas des passages de PDF mais des CAS
CLINIQUES PTB-XL (metadata['source'] = "ecg_id=...|diag=..."). Il n'y a
donc jamais de correspondance avec "ESC 2023" ou "Ondes P-QRS-T" -> avec
retrieval_metrics.py, Precision@5/MRR valent 0.000 par construction, pas
parce que la récupération est mauvaise.

De plus, benchmark_ecg.csv contient des questions de connaissance clinique
générale (définitions, critères ESC...), pas des requêtes "voici un cas,
trouve des cas similaires". Il n'existe donc pas de "cas attendu" pour ces
questions -> même en réparant le nom de champ, ce benchmark ne permettrait
pas d'évaluer un retriever case-based comme celui-ci.

Approche retenue ici : leave-one-out sur les cas déjà indexés dans
ChromaDB. On pioche N cas, on réinterroge le retriever avec leur texte,
on exclut le cas lui-même des résultats, et un résultat est jugé pertinent
s'il partage au moins une classe diagnostique (diagnostic_superclasses)
avec le cas requête. Ça ne nécessite aucun benchmark manuel supplémentaire.
"""

import random
from typing import List, Dict, Any

from rag.reports_retriever import ClinicalReportsRetriever


def _diag_set(diag_field) -> set:
    """Normalise diagnostic_superclasses (string 'NORM,MI' ou liste) en set."""
    if diag_field is None:
        return set()
    if isinstance(diag_field, (list, tuple, set)):
        return {str(d).strip() for d in diag_field}
    return {d.strip() for d in str(diag_field).split(",") if d.strip()}


def is_relevant_case(candidate: Dict[str, Any], query_diag: set) -> bool:
    """Un cas candidat est pertinent s'il partage au moins une classe
    diagnostique avec le cas requête."""
    candidate_diag = _diag_set(candidate["metadata"].get("diagnostic_superclasses"))
    return bool(candidate_diag & query_diag)


def evaluate_case_retrieval(
    retriever: ClinicalReportsRetriever,
    n_queries: int = 30,
    k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Évalue le retriever "reports" en leave-one-out : pioche n_queries cas
    déjà indexés, les réutilise comme requêtes, vérifie si les cas remontés
    partagent le diagnostic du cas requête (le cas requête lui-même est
    exclu des résultats).
    """
    all_data = retriever.collection.get(include=["metadatas", "documents"])
    total = len(all_data["ids"])
    if total == 0:
        raise RuntimeError("Collection ChromaDB vide — vérifie CHROMA_REPORTS_DIR.")

    rng = random.Random(seed)
    sample_idx = rng.sample(range(total), min(n_queries, total))

    per_question = []
    precisions, reciprocal_ranks = [], []

    for idx in sample_idx:
        query_ecg_id = all_data["metadatas"][idx].get("ecg_id")
        query_text = all_data["documents"][idx]
        query_diag = _diag_set(all_data["metadatas"][idx].get("diagnostic_superclasses"))

        results = retriever.retrieve(query_text)
        # on exclut le cas requête lui-même (il se retrouve sinon en position 1 à coup sûr)
        results = [r for r in results if r["ecg_id"] != query_ecg_id]
        top_k = results[:k]

        relevant_count = sum(1 for r in top_k if is_relevant_case(r, query_diag))
        p_at_k = relevant_count / k if top_k else 0.0

        rr = 0.0
        for rank, r in enumerate(results, start=1):
            if is_relevant_case(r, query_diag):
                rr = 1.0 / rank
                break

        precisions.append(p_at_k)
        reciprocal_ranks.append(rr)
        per_question.append({
            "query_ecg_id": query_ecg_id,
            "query_diag": sorted(query_diag),
            "cas_recuperes": [
                {"ecg_id": r["ecg_id"], "diag": sorted(_diag_set(r["metadata"].get("diagnostic_superclasses")))}
                for r in top_k
            ],
            f"precision_at_{k}": p_at_k,
            "reciprocal_rank": rr,
        })

    n = len(sample_idx) or 1
    return {
        "k": k,
        "n_queries": len(sample_idx),
        f"mean_precision_at_{k}": sum(precisions) / n,
        "mrr": sum(reciprocal_ranks) / n,
        "details": per_question,
    }


if __name__ == "__main__":
    # python -m evaluation.reports_retrieval_metrics
    import json

    retriever = ClinicalReportsRetriever(k=5)
    results = evaluate_case_retrieval(retriever, n_queries=30, k=5)

    print(f"\nPrecision@5 moyenne : {results['mean_precision_at_5']:.3f}")
    print(f"MRR                 : {results['mrr']:.3f}")

    misses = [d for d in results["details"] if d["reciprocal_rank"] == 0.0]
    print(f"\n⚠️  {len(misses)}/{results['n_queries']} requêtes sans cas pertinent récupéré :")
    for m in misses[:10]:
        print(f"   - ecg_id={m['query_ecg_id']} (diag attendu: {m['query_diag']})")

    with open("reports_retrieval_metrics_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n✅ Détails sauvegardés dans reports_retrieval_metrics_results.json")
