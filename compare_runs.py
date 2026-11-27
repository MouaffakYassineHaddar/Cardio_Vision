# compare_runs.py : resume compact de tous les fichiers evaluation/results_ragas/results_*.json
# A placer a la racine du projet.   Lancer :
#   .\venv\Scripts\python.exe -X utf8 compare_runs.py 2>&1 | Out-File cmp.txt -Encoding utf8
#   Get-Content cmp.txt -Encoding UTF8
import glob
import json
import os

METRICS = ["faithfulness", "answer_relevancy", "context_precision",
           "context_recall", "factual_correctness"]
HEAD = "F=faithfulness AR=answer_relevancy CP=context_precision CR=context_recall FC=factual_correctness"

files = sorted(glob.glob("evaluation/results_ragas/results_*.json"), key=os.path.getmtime)
if not files:
    raise SystemExit("Aucun fichier evaluation/results_ragas/results_*.json trouve.")

print(HEAD)
for f in files:
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print("=" * 100)
        print(os.path.basename(f), "| illisible :", type(e).__name__, e)
        continue
    rows = d.get("rows", [])
    judges = sorted({r.get("judge") or "-" for r in rows})
    print("=" * 100)
    print(f"{os.path.basename(f)} | {len(rows)} ligne(s) | juge : {', '.join(judges)}")
    for r in rows:
        sc = " ".join("  -- " if r.get(m) is None else f"{r[m]:5.2f}" for m in METRICS)
        errs = ",".join((r.get("ragas_errors") or {}).keys()) or "-"
        has_ctx = "oui" if r.get("contexts") else "non"
        print(f"  {r.get('mode', '?'):<10} {r.get('qset', '?')}#{str(r.get('id', '?')):<3} | "
              f"F AR CP CR FC = {sc} | ctx={r.get('n_contexts', '?')} "
              f"rep={len(r.get('final_answer') or '')}c "
              f"phrases_retirees={r.get('n_removed_sentences', 0)} "
              f"contextes_complets={has_ctx} erreurs={errs}")
