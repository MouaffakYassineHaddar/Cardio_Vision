# run_full_test.py

import csv
import json
import time
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=None,
                     help="Nombre de questions à utiliser (par défaut : toutes, soit 30)")
args, _ = parser.parse_known_args()

print("\n" + "="*60)
print("🧪 ÉVALUATION COMPLÈTE DU SYSTÈME ECG MULTI-AGENT")
print("="*60)

# Vérification des fichiers
# NOTE: benchmark_ecg.csv (30 questions, cf. Tâche 2) remplace test_dataset.json
# (4 questions) comme jeu de test principal. On garde test_dataset.json dans
# la liste de vérification si présent, mais il n'est plus obligatoire.
files_to_check = [
    "evaluation/__init__.py",
    "evaluation/metrics.py",
    "evaluation/rag_evaluator.py",
    "evaluation/agent_evaluator.py",
    "evaluation/llm_evaluator.py",
    "benchmark_ecg.csv"
]

print("\n📁 Vérification des fichiers:")
for f in files_to_check:
    if os.path.exists(f):
        print(f"  ✅ {f}")
    else:
        print(f"  ❌ {f} manquant")
        sys.exit(1)

try:
    from evaluation.rag_evaluator import RAGEvaluator
    from evaluation.agent_evaluator import AgentEvaluator
    from evaluation.llm_evaluator import LLMEvaluator
    print("✅ Modules importés avec succès")
except Exception as e:
    print(f"❌ Erreur d'import: {e}")
    sys.exit(1)

def main():
    try:
        with open("benchmark_ecg.csv", "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        # Reformate au format attendu par AgentEvaluator/RAGEvaluator :
        # {'question': ..., 'reference': ...}
        test_data = [
            {"question": r["question"], "reference": r["reponse_attendue"]}
            for r in rows
        ]
        relevant_sources = [r["source_pertinente"] for r in rows]

        # Limite optionnelle du nombre de questions (--n), pour tester
        # rapidement sans lancer les 30 questions du benchmark complet.
        if args.n is not None:
            test_data = test_data[:args.n]
            relevant_sources = relevant_sources[:args.n]

        print(f"✅ {len(test_data)} questions chargées depuis benchmark_ecg.csv"
              + (f" (limité à --n {args.n})" if args.n is not None else ""))
    except Exception as e:
        print(f"❌ Erreur chargement benchmark_ecg.csv: {e}")
        return

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tests": {}
    }

    # ============================================
    # 1. TEST RAG
    # ============================================
    print("\n" + "="*60)
    print("📚 TEST DU RAG")
    print("="*60)

    try:
        rag_evaluator = RAGEvaluator()
        questions = [item["question"] for item in test_data]
        rag_results = rag_evaluator.evaluate_retrieval(questions, relevant_sources=relevant_sources, k=5)
        results["tests"]["rag"] = rag_results

        print(f"✅ Queries réussies: {rag_results.get('successful_queries', 0)}/{rag_results.get('total_queries', 0)}")
        print(f"📄 Documents moyens: {rag_results.get('average_docs', 0):.1f}")
        print(f"⏱️  Temps moyen: {rag_results.get('average_time', 0):.2f}s")
        if 'mean_precision_at_5' in rag_results:
            print(f"🎯 Precision@5 moyenne: {rag_results['mean_precision_at_5']:.3f}")
            print(f"🏅 MRR: {rag_results['mrr']:.3f}")
    except Exception as e:
        print(f"❌ Erreur test RAG: {e}")
        results["tests"]["rag"] = {"error": str(e)}

    # ============================================
    # 2. TEST DES AGENTS
    # ============================================
    print("\n" + "="*60)
    print("🤖 TEST DES AGENTS")
    print("="*60)
    print("⚠️  Ce test peut prendre plusieurs minutes...")

    try:
        agent_evaluator = AgentEvaluator()
        agent_results = agent_evaluator.evaluate_batch(test_data)
        results["tests"]["agents"] = agent_results

        if "error" not in agent_results:
            print(f"\n✅ Tests réussis: {agent_results.get('successful', 0)}/{agent_results.get('total_tests', 0)}")
            print(f"⏱️  Temps moyen: {agent_results.get('average_time', 0):.2f}s")
            print(f"📝 ROUGE-1 moyen: {agent_results.get('average_rouge1', 0):.3f}")
            print(f"📝 ROUGE-2 moyen: {agent_results.get('average_rouge2', 0):.3f}")
            print(f"📝 ROUGE-L moyen: {agent_results.get('average_rougeL', 0):.3f}")
            print(f"📝 BLEU moyen: {agent_results.get('average_bleu', 0):.3f}")
            print(f"📝 BERTScore moyen: {agent_results.get('average_bertscore', 0):.3f}")
            print(f"📝 METEOR moyen: {agent_results.get('average_meteor', 0):.3f}")          # NOUVEAU
            print(f"🎲 Entropie moyenne: {agent_results.get('average_entropy', 0):.3f}")      # NOUVEAU
            print(f"🎯 Confiance moyenne: {agent_results.get('average_confidence', 0):.3f}")  # NOUVEAU
            print(f"🤝 Taux de succès agents: {agent_results.get('average_agent_success_rate', 0):.1%}")   # NOUVEAU
            print(f"👨‍⚖️ Score critique moyen: {agent_results.get('average_feedback_score', 0):.1f}")        # NOUVEAU
            print(f"📚 RAGAS faithfulness: {agent_results.get('average_faithfulness', 0):.3f}")             # NOUVEAU
            print(f"📚 RAGAS answer_relevancy: {agent_results.get('average_answer_relevancy', 0):.3f}")     # NOUVEAU

        agent_evaluator.save_results()
    except Exception as e:
        print(f"❌ Erreur test agents: {e}")
        results["tests"]["agents"] = {"error": str(e)}

    # ============================================
    # 3. TEST LLM (NVIDIA) — Groq désactivé
    # ============================================
    print("\n" + "="*60)
    print("🔬 TEST LLM")
    print("="*60)
    n_llm_sample = min(5, len(test_data))
    print(f"⚠️  Comparatif limité aux {n_llm_sample} première(s) question(s) (test rapide).")

    try:
        llm_evaluator = LLMEvaluator()
        sample_prompts = [item["question"] for item in test_data[:n_llm_sample]]
        llm_results = llm_evaluator.compare_batch(sample_prompts)
        results["tests"]["llm"] = llm_results
        llm_evaluator.save_results(llm_results)

        print(f"✅ NVIDIA: {llm_results.get('nvidia_success', 0)}/{llm_results.get('total', 0)} succès")
        if 'nvidia_avg_time' in llm_results:
            print(f"⏱️  Temps moyen NVIDIA: {llm_results['nvidia_avg_time']:.2f}s")
        if 'nvidia_avg_entropy' in llm_results:
            print(f"🎲 Entropie moyenne NVIDIA: {llm_results['nvidia_avg_entropy']:.3f}")
        if 'nvidia_avg_confidence' in llm_results:
            print(f"🎯 Confiance moyenne NVIDIA: {llm_results['nvidia_avg_confidence']:.3f}")
    except Exception as e:
        print(f"❌ Erreur test LLM: {e}")
        results["tests"]["llm"] = {"error": str(e)}

    # ============================================
    # SAUVEGARDE FINALE
    # ============================================
    print("\n" + "="*60)
    print("💾 SAUVEGARDE DES RÉSULTATS")
    print("="*60)

    try:
        with open("full_evaluation_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print("✅ Résultats sauvegardés dans full_evaluation_results.json")
    except Exception as e:
        print(f"❌ Erreur sauvegarde: {e}")

    # ============================================
    # RÉSUMÉ FINAL
    # ============================================
    print("\n" + "="*60)
    print("📊 RÉSUMÉ FINAL")
    print("="*60)

    print("\n📈 STATISTIQUES GLOBALES:")

    rag = results["tests"].get("rag")
    if rag and "error" not in rag:
        print(f"\n🔵 RAG:")
        print(f"   - Succès: {rag.get('successful_queries', 0)}/{rag.get('total_queries', 0)}")
        print(f"   - Documents moyens: {rag.get('average_docs', 0):.1f}")
        if 'mean_precision_at_5' in rag:
            print(f"   - Precision@5: {rag['mean_precision_at_5']:.3f}")
            print(f"   - MRR: {rag['mrr']:.3f}")

    agents = results["tests"].get("agents")
    if agents and "error" not in agents:
        print(f"\n🤖 AGENTS:")
        print(f"   - Succès: {agents.get('successful', 0)}/{agents.get('total_tests', 0)}")
        print(f"   - Temps moyen: {agents.get('average_time', 0):.2f}s")
        print(f"   - ROUGE-1: {agents.get('average_rouge1', 0):.3f}")
        print(f"   - ROUGE-2: {agents.get('average_rouge2', 0):.3f}")
        print(f"   - ROUGE-L: {agents.get('average_rougeL', 0):.3f}")
        print(f"   - BLEU: {agents.get('average_bleu', 0):.3f}")
        print(f"   - BERTScore: {agents.get('average_bertscore', 0):.3f}")
        print(f"   - METEOR: {agents.get('average_meteor', 0):.3f}")           # NOUVEAU
        print(f"   - Entropie: {agents.get('average_entropy', 0):.3f}")        # NOUVEAU
        print(f"   - Confiance: {agents.get('average_confidence', 0):.3f}")    # NOUVEAU
        print(f"   - Taux de succès agents: {agents.get('average_agent_success_rate', 0):.1%}")   # NOUVEAU
        print(f"   - Score critique moyen: {agents.get('average_feedback_score', 0):.1f}")         # NOUVEAU
        print(f"   - RAGAS faithfulness: {agents.get('average_faithfulness', 0):.3f}")             # NOUVEAU
        print(f"   - RAGAS answer_relevancy: {agents.get('average_answer_relevancy', 0):.3f}")     # NOUVEAU

    llm = results["tests"].get("llm")
    if llm and "error" not in llm:
        print(f"\n🔬 LLM:")
        print(f"   - NVIDIA: {llm.get('nvidia_success', 0)}/{llm.get('total', 0)} succès")
        if 'nvidia_avg_entropy' in llm:
            print(f"   - Entropie (NVIDIA): {llm['nvidia_avg_entropy']:.3f}, Confiance: {llm['nvidia_avg_confidence']:.3f}")

    print("\n" + "="*60)
    print("✅ ÉVALUATION TERMINÉE")

if __name__ == "__main__":
    main()