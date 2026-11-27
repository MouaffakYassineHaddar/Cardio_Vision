# evaluation/retrieval_metrics.py
"""
Métriques de pertinence de la récupération RAG : Precision@K et MRR.

Contrairement aux métriques déjà en place (temps de réponse, nombre de docs),
celles-ci mesurent si les documents réellement pertinents pour la question
sont bien remontés par la base vectorielle.

Jugement de pertinence utilisé ici : un document récupéré est jugé "pertinent"
si le mot-clé attendu (colonne `source_pertinente` de benchmark_ecg.csv,
ex: "ESC_ACS_2023") apparaît dans son metadata['source'] (nom du fichier PDF).
C'est un jugement au niveau du document source, pas du chunk exact — largement
suffisant ici car chaque guideline ne couvre qu'un seul PDF.

Si tu veux un jugement plus fin (au niveau du chunk / de la page), remplace
`is_relevant()` par une vérification sur le contenu du chunk (ex: présence
d'un mot-clé clinique attendu) plutôt que sur le seul nom de fichier.
"""

from typing import List, Dict, Any, Callable


def is_relevant(doc, expected_source_keyword: str) -> bool:
    """
    Un document est pertinent si l'un des mots-clés attendus figure dans son
    nom de source.

    expected_source_keyword peut contenir plusieurs mots-clés alternatifs
    séparés par '|' (ex: "Ondes P-QRS-T|Troubles de conduction|Segment ST"),
    utile quand une catégorie (ex: "ECG_Basics") est en réalité répartie sur
    plusieurs fichiers PDF distincts plutôt qu'un seul.
    """
    source = str(doc.metadata.get("source", "")).lower()
    keywords = [kw.strip().lower() for kw in expected_source_keyword.split("|") if kw.strip()]
    return any(kw in source for kw in keywords)


def precision_at_k(docs: List[Any], expected_source_keyword: str, k: int = 5) -> float:
    """
    Precision@K = (nombre de documents pertinents parmi les k premiers) / k

    docs : liste des documents retournés par le retriever, DÉJÀ classés par
           pertinence décroissante (c'est ce que renvoie similarity_search).
    """
    top_k = docs[:k]
    if not top_k:
        return 0.0
    relevant_count = sum(1 for d in top_k if is_relevant(d, expected_source_keyword))
    return relevant_count / k


def reciprocal_rank(docs: List[Any], expected_source_keyword: str) -> float:
    """
    Reciprocal Rank = 1 / rang du premier document pertinent (1-indexé).
    Retourne 0.0 si aucun document pertinent n'est trouvé.
    """
    for rank, doc in enumerate(docs, start=1):
        if is_relevant(doc, expected_source_keyword):
            return 1.0 / rank
    return 0.0


def evaluate_retrieval_relevance(
    retriever,
    benchmark: List[Dict[str, str]],
    k: int = 5,
) -> Dict[str, Any]:
    """
    Calcule Precision@K et MRR sur tout un benchmark.

    benchmark : liste de dicts avec au moins les clés
                'question' et 'source_pertinente'
                (c'est exactement le format de benchmark_ecg.csv une fois chargé).

    Retourne un résumé global + le détail par question (utile pour identifier
    les questions où le RAG rate complètement la bonne source).
    """
    per_question = []
    precisions = []
    reciprocal_ranks = []

    for item in benchmark:
        question = item["question"]
        expected = item["source_pertinente"]

        docs = retriever.retrieve(question)[:k]

        p_at_k = precision_at_k(docs, expected, k=k)
        rr = reciprocal_rank(docs, expected)

        precisions.append(p_at_k)
        reciprocal_ranks.append(rr)

        per_question.append({
            "question": question,
            "source_attendue": expected,
            "sources_recuperees": [d.metadata.get("source", "unknown") for d in docs],
            f"precision_at_{k}": p_at_k,
            "reciprocal_rank": rr,
        })

    n = len(benchmark) or 1
    summary = {
        "k": k,
        "n_questions": len(benchmark),
        f"mean_precision_at_{k}": sum(precisions) / n,
        "mrr": sum(reciprocal_ranks) / n,
        "details": per_question,
    }
    return summary


if __name__ == "__main__":
    # Exemple d'utilisation autonome :
    #   python -m evaluation.retrieval_metrics
    import csv
    import json

    from rag.retriever import MedicalRetriever

    with open("benchmark_ecg.csv", encoding="utf-8") as f:
        benchmark = list(csv.DictReader(f))

    retriever = MedicalRetriever(k=5)
    results = evaluate_retrieval_relevance(retriever, benchmark, k=5)

    print(f"\nPrecision@5 moyenne : {results['mean_precision_at_5']:.3f}")
    print(f"MRR                 : {results['mrr']:.3f}")

    # Questions où aucun document pertinent n'a été récupéré (RR = 0)
    misses = [d for d in results["details"] if d["reciprocal_rank"] == 0.0]
    print(f"\n⚠️  {len(misses)}/{len(benchmark)} questions sans document pertinent récupéré :")
    for m in misses[:10]:
        print(f"   - {m['question'][:70]}...  (attendu: {m['source_attendue']})")

    with open("retrieval_metrics_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n✅ Détails sauvegardés dans retrieval_metrics_results.json")