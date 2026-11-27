# scripts/run_latency_experiment.py
"""
Tache 3.1 - Profilage du temps + experience max_retries.

Ce script :
1. Lance le pipeline complet (LangGraphOrchestrator) sur un lot de questions,
   une fois avec MAX_FEEDBACK_ITERATIONS=1 et une fois avec =2.
2. Pour chaque run, enregistre :
   - le temps total,
   - le temps passe dans chaque noeud (select_agents, run_parallel_agents,
     run_clinical, critic_evaluation, synthesize),
   - le nombre de passages dans la boucle Generateur <-> Critique,
   - le score moyen des feedbacks du critique.
3. Trace un graphique empile (stacked bar chart) montrant, question par
   question, ou passe le temps total (ex: les ~307s observes en prod).
4. Compare le score moyen du critique entre les deux configs pour repondre a
   la question : "le score de 34.5 chute-t-il encore plus avec plus de
   retries, ou reste-t-il stable ?"

Usage :
    python scripts/run_latency_experiment.py --n 5
    python scripts/run_latency_experiment.py --n 30   # run final complet

Necessite les cles API (GROQ_API_KEY / NVIDIA_API_KEY dans .env), les PDFs
dans data/guidelines/ et l'index Chroma deja construit (rag/build_index.py).
"""

import argparse
import csv
import json
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orchestrator.langgraph_orchestrator import LangGraphOrchestrator


def load_questions(path: str, n: int):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["question"] for r in rows[:n]]


def average_feedback_score(feedbacks):
    scores = [f.get("score", 0) for f in feedbacks if isinstance(f.get("score", 0), (int, float))]
    return statistics.mean(scores) if scores else 0.0


def run_experiment(questions, max_feedback_iterations: int, label: str):
    orchestrator = LangGraphOrchestrator(max_feedback_iterations=max_feedback_iterations)
    run_records = []

    for i, question in enumerate(questions, start=1):
        print(f"[{label}] ({i}/{len(questions)}) {question[:60]}...")
        result = orchestrator.run(question)
        record = {
            "question": question,
            "total_duration": result["total_duration"],
            "time_by_node": result["time_by_node"],
            "num_critic_loop_iterations": result["num_critic_loop_iterations"],
            "average_feedback_score": average_feedback_score(result["feedbacks"]),
        }
        run_records.append(record)
        print(f"    -> {record['total_duration']:.1f}s, "
              f"{record['num_critic_loop_iterations']} passage(s) critique, "
              f"score moyen critique={record['average_feedback_score']:.1f}")

    return run_records


def plot_latency_breakdown(records_by_config: dict, output_path: str):
    """
    Un graphique par configuration : barres empilees, une barre par question,
    une couleur par noeud. Permet de voir immediatement quel noeud domine le
    temps total (typiquement critic_evaluation ou run_parallel_agents).
    """
    node_order = ["select_agents", "run_parallel_agents", "run_clinical", "critic_evaluation", "synthesize"]
    colors = {
        "select_agents": "#8899aa",
        "run_parallel_agents": "#4C72B0",
        "run_clinical": "#DD8452",
        "critic_evaluation": "#C44E52",
        "synthesize": "#55A868",
    }

    n_configs = len(records_by_config)
    fig, axes = plt.subplots(1, n_configs, figsize=(7 * n_configs, 5), sharey=True)
    if n_configs == 1:
        axes = [axes]

    for ax, (label, records) in zip(axes, records_by_config.items()):
        n = len(records)
        bottoms = [0] * n
        x = list(range(1, n + 1))
        for node in node_order:
            heights = [r["time_by_node"].get(node, 0.0) for r in records]
            ax.bar(x, heights, bottom=bottoms, label=node, color=colors.get(node, "gray"))
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        ax.set_title(f"{label}\n(temps total moyen : {statistics.mean([r['total_duration'] for r in records]):.1f}s)")
        ax.set_xlabel("Question #")
        ax.set_ylabel("Temps (s)")
        ax.set_xticks(x)

    axes[-1].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nGraphique sauvegarde dans {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5, help="Nombre de questions a tester (5 pour un essai rapide, 30 pour le run final)")
    parser.add_argument("--benchmark", type=str, default="benchmark_ecg.csv")
    parser.add_argument("--output-json", type=str, default="latency_experiment_results.json")
    parser.add_argument("--output-plot", type=str, default="latency_experiment_plot.png")
    args = parser.parse_args()

    questions = load_questions(args.benchmark, args.n)
    print(f"{len(questions)} question(s) chargee(s) depuis {args.benchmark}\n")

    configs = {
        "max_retries=1 (config actuelle si MAX_FEEDBACK_ITERATIONS=1)": 1,
        "max_retries=2": 2,
    }

    all_results = {}
    for label, max_iter in configs.items():
        print("=" * 60)
        print(f"CONFIGURATION : {label}")
        print("=" * 60)
        all_results[label] = run_experiment(questions, max_iter, label)

    # ---- Resume comparatif ----
    print("\n" + "=" * 60)
    print("RESUME COMPARATIF")
    print("=" * 60)
    summary = {}
    for label, records in all_results.items():
        avg_total = statistics.mean([r["total_duration"] for r in records])
        avg_score = statistics.mean([r["average_feedback_score"] for r in records])
        avg_loops = statistics.mean([r["num_critic_loop_iterations"] for r in records])
        summary[label] = {
            "avg_total_duration": avg_total,
            "avg_critic_score": avg_score,
            "avg_loop_iterations": avg_loops,
        }
        print(f"{label} :")
        print(f"   - Temps total moyen        : {avg_total:.1f}s")
        print(f"   - Score critique moyen     : {avg_score:.1f}")
        print(f"   - Passages boucle critique : {avg_loops:.1f}")

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": all_results}, f, indent=2, ensure_ascii=False)
    print(f"\nDetails sauvegardes dans {args.output_json}")

    plot_latency_breakdown(all_results, args.output_plot)


if __name__ == "__main__":
    main()
