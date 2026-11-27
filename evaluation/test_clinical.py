# evaluation/test_clinical.py : lance uniquement l'agent clinical sur les questions du CSV
import csv, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8")

from rag import rag_config
rag_config.RAG_MODE = "both"
from orchestrator.langgraph_orchestrator import LangGraphOrchestrator

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
with open(ROOT / "evaluation" / "benchmark_both.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))[:n]

orch = LangGraphOrchestrator()
for r in rows:
    orch.memory.reset_run()
    orch.memory.write_fact("user_question", r["question"], "orchestrator")
    t0 = time.time()
    out = orch.agents["clinical"].run(r["question"], orch.memory.get_context_summary())
    print(f"\n=== Q{r['id']} ({time.time() - t0:.1f}s) ===")
    print(r["question"][:150])
    print("--- sortie clinical ---")
    print(out)
    print("--- attendu ---")
    print(r["reponse_attendue"][:300])
    print("contextes récupérés :", len(orch.memory.get_retrieved_docs()))