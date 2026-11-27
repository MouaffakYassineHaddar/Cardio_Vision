# evaluation/literature_cascade_benchmark.py
"""
Challenge D du tutoriel, adapté à ce projet :

    "Sur 10 cas [...], compter combien de fois chaque niveau de la cascade
    est déclenché. Calculer le BERTScore moyen par source."

Ici, la "cascade" n'est pas GNN binôme/NIM/Groq (Challenge A, non applicable
à ce projet — voir discussion), mais celle de LiteratureAgent (Challenge E) :
    rag_only / rag_plus_web / web_fallback_no_rag

Ce script exécute LiteratureAgent seul (pas tout l'orchestrateur, pour
rester rapide — cf. les ~307s/question déjà mesurées pour le pipeline
complet dans full_evaluation_results.json) sur les questions de
benchmark_ecg.csv, et pour chaque question :
  1. lit la source utilisée (fact "literature_source" dans SharedMemory) ;
  2. calcule le BERTScore entre la sortie de l'agent et reponse_attendue
     (réutilise evaluation/metrics.py, donc le BERTScorer singleton déjà
     corrigé pour ne charger le modèle qu'une fois).

Usage :
    python -m evaluation.literature_cascade_benchmark --n 10
"""

import argparse
import csv
import json

from memory.shared_memory import SharedMemory
from agents.literature_agent import LiteratureAgent
from orchestrator.graph import build_llm
from evaluation.metrics import Metrics


def load_benchmark(path: str, n: int):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:n]


def run_benchmark(rows):
    llm = build_llm("literature")

    compteur_source = {"rag_only": 0, "rag_plus_web": 0, "web_fallback_no_rag": 0}
    bertscores_par_source = {"rag_only": [], "rag_plus_web": [], "web_fallback_no_rag": []}
    details = []

    for row in rows:
        question = row["question"]
        reference = row.get("reponse_attendue", "")

        # Nouvelle instance de mémoire par question : on veut isoler
        # `literature_source` par question, pas l'accumuler entre elles.
        memory = SharedMemory()
        agent = LiteratureAgent("literature_agent", llm, memory)

        print(f"\n📚 {question[:70]}...")
        output = agent.run(question)

        source = memory.get_fact("literature_source") or "rag_only"
        compteur_source[source] = compteur_source.get(source, 0) + 1

        score = Metrics.bert_score_single(reference, output) if reference else 0.0
        bertscores_par_source.setdefault(source, []).append(score)

        print(f"   -> source={source}, bertscore={score:.3f}")

        details.append({
            "question": question,
            "source": source,
            "bertscore": score,
        })

    return compteur_source, bertscores_par_source, details


def summarize(compteur_source, bertscores_par_source):
    print("\n" + "=" * 60)
    print("RÉSUMÉ — CASCADE RAG vs WEB (LiteratureAgent, Challenge D)")
    print("=" * 60)
    print("Déclenchements par source :", compteur_source)

    avg_by_source = {}
    for source, scores in bertscores_par_source.items():
        if scores:
            avg_by_source[source] = sum(scores) / len(scores)
            print(f"BERTScore moyen [{source}] : {avg_by_source[source]:.3f} (n={len(scores)})")
        else:
            avg_by_source[source] = None
            print(f"BERTScore moyen [{source}] : aucune donnée")

    return avg_by_source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Nombre de questions du benchmark à utiliser")
    parser.add_argument("--benchmark", type=str, default="benchmark_ecg.csv")
    parser.add_argument("--output", type=str, default="literature_cascade_results.json")
    args = parser.parse_args()

    rows = load_benchmark(args.benchmark, args.n)
    print(f"{len(rows)} question(s) chargée(s) depuis {args.benchmark}")

    compteur_source, bertscores_par_source, details = run_benchmark(rows)
    avg_by_source = summarize(compteur_source, bertscores_par_source)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({
            "compteur_source": compteur_source,
            "bertscore_moyen_par_source": avg_by_source,
            "details": details,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n📁 Résultats sauvegardés dans {args.output}")


if __name__ == "__main__":
    main()
