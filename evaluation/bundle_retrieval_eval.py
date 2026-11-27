# evaluation/bundle_retrieval_eval.py
"""
Metriques de RETRIEVAL du RAG bundle. AUCUN appel LLM (0 token) : tourne en local.

  Hit@k, Precision@k, MRR : il faut dire quels passages sont pertinents.
      Les sources du bundle sont des identifiants (epmc-PMC..., hfg-<hash>,
      sp-<Titre>, wiki-<Titre>), PAS les PDF ESC de source_pertinente : ce jugement
      par nom de fichier donne 0 par construction avec ce corpus.
      On utilise donc --gold : un CSV (id,groups) de MOTS-CLES par question.
      Un passage est pertinent s'il contient, dans son texte/titre/source, au moins
      un mot de CHAQUE groupe (groupes separes par ';', alternatives par '|').
      C'est une pertinence THEMATIQUE (proxy), pas une verite terrain : relis les
      mots-cles. Sans --gold : retombe sur source_pertinente (ancien corpus).
      Question sans jugement possible -> "--" (exclue des moyennes), JAMAIS 0.
  NumCov@k : part des valeurs chiffrees de reponse_attendue (120, 2.5, ...)
      retrouvees dans les k premiers passages (proxy du recall, marche avec tous
      les CSV). NumCov_ctx : meme chose sur TOUT le contexte (preuves + cas).

A placer dans : evaluation/bundle_retrieval_eval.py
A lancer depuis la racine du projet :

  python -m evaluation.bundle_retrieval_eval --benchmark evaluation/benchmark_ecg.csv
  python -m evaluation.bundle_retrieval_eval --benchmark benchmark_ecg.csv --gold evaluation/gold_ecg.csv
  python -m evaluation.bundle_retrieval_eval --benchmark evaluation/benchmark_both.csv --gold evaluation/gold_both.csv

Resultats : eval_results/bundle_retrieval.json
"""
import argparse
import csv
import json
import os
import re
import statistics as st
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Valeurs de source_pertinente qui sont des categories, pas des noms de fichier.
CATEGORY_LABELS = {"guidelines", "cas_cliniques", "cas cliniques", "reports", "both", "bundle"}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", (text or "").lower())
                   if not unicodedata.combining(c))


def numbers(text: str) -> set:
    t = re.sub(r"(?<=\d),(?=\d)", ".", text or "")
    return {n for n in re.findall(r"\d+(?:\.\d+)?", t) if len(n) > 1 or "." in n}


def expected_sources(row: dict) -> list:
    raw = (row.get("source_pertinente") or "").split("|")
    return [x.strip() for x in raw if x.strip() and x.strip().lower() not in CATEGORY_LABELS]


def is_relevant(item: dict, pert: list) -> bool:
    hay = strip_accents(f"{item.get('source', '')} {item.get('title', '')}")
    return any(strip_accents(p) in hay for p in pert)


def load_gold(path: str) -> dict:
    """CSV id,groups -> {id: [[alt, ...], ...]}"""
    gold = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            groups = [[strip_accents(a.strip()) for a in g.split("|") if a.strip()]
                      for g in (r.get("groups") or "").split(";") if g.strip()]
            if groups:
                gold[str(r["id"]).strip()] = groups
    return gold


def _has(text: str, alt: str) -> bool:
    if len(alt) <= 4:  # mots courts (crt, pvc, mi...) : mot entier, pas sous-chaine
        return re.search(r"\b" + re.escape(alt) + r"\b", text) is not None
    return alt in text


def matches_gold(item: dict, groups: list) -> bool:
    text = strip_accents(f"{item.get('source', '')} {item.get('title', '')} {item.get('text', '')}")
    return all(any(_has(text, alt) for alt in g) for g in groups)


def num_coverage(texts: list, reference: str):
    ref = numbers(reference)
    if not ref:
        return None
    found = numbers(" ".join(texts))
    return round(len(ref & found) / len(ref), 3)


def evaluate_question(retriever, row: dict, ks: list, gold: dict = None) -> dict:
    question = row["question"]
    reference = row.get("reponse_attendue", "") or ""
    pert = expected_sources(row)

    t0 = time.time()
    pkg = retriever.retrieve(question)
    latency = time.time() - t0
    ev, cases = pkg.get("evidence", []), pkg.get("similar_cases", [])

    out = {"id": row.get("id"), "question": question, "status": pkg.get("status"),
           "latency_s": round(latency, 2), "n_evidence": len(ev), "n_cases": len(cases),
           "expected_sources": pert, "metrics": {}}

    groups = (gold or {}).get(str(row.get("id", "")).strip())
    if groups:
        flags, mode = [matches_gold(e, groups) for e in ev], "gold"
    elif pert:
        flags, mode = [is_relevant(e, pert) for e in ev], "source"
    else:
        flags, mode = None, "none"
    out["relevance_mode"] = mode
    first_rank = next((i for i, f in enumerate(flags or [], 1) if f), None)
    out["metrics"]["MRR"] = None if flags is None else (round(1 / first_rank, 3) if first_rank else 0.0)
    for k in ks:
        top = flags[:k] if flags is not None else None
        out["metrics"][f"Hit@{k}"] = None if top is None else float(any(top))
        out["metrics"][f"P@{k}"] = None if top is None else round(sum(top) / k, 3)
        out["metrics"][f"NumCov@{k}"] = num_coverage([e["text"] for e in ev[:k]], reference)
    out["metrics"]["NumCov_ctx"] = num_coverage([d["text"] for d in ev + cases], reference)

    out["retrieved"] = [{"citation": e.get("citation"), "kind": e.get("kind"),
                         "source": str(e.get("source", ""))[:60], "page": e.get("page"),
                         "title": str(e.get("title", ""))[:80], "snippet": str(e.get("text", ""))[:160],
                         "relevant": (flags[i] if flags is not None else None)}
                        for i, e in enumerate(ev)]
    return out


def mean_valid(values):
    ok = [v for v in values if v is not None]
    return (round(st.mean(ok), 3) if ok else None), len(ok)


def summarize(results: list, ks: list) -> dict:
    names = ["MRR"] + [f"Hit@{k}" for k in ks] + [f"P@{k}" for k in ks] \
        + [f"NumCov@{k}" for k in ks] + ["NumCov_ctx"]
    table = {}
    for n in names:
        m, cnt = mean_valid([r["metrics"].get(n) for r in results])
        table[n] = {"mean": m, "n_scored": cnt, "n_total": len(results)}
    statuses = {}
    for r in results:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    return {"metrics": table, "status_counts": statuses,
            "mean_latency_s": round(st.mean(r["latency_s"] for r in results), 2) if results else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default="evaluation/benchmark_both.csv")
    p.add_argument("--n", type=int, default=None, help="nb de questions (defaut : toutes)")
    p.add_argument("--ks", default="1,3,5", help="valeurs de k, ex. 1,3,5")
    p.add_argument("--top-k", type=int, default=8, help="nb de preuves recuperees (>= max des k)")
    p.add_argument("--gold", default=None, help="CSV id,groups de mots-cles de pertinence (voir docstring)")
    p.add_argument("--output", default="eval_results/bundle_retrieval.json")
    args = p.parse_args()

    ks = sorted({int(x) for x in args.ks.split(",") if x.strip()})
    top_k = max(args.top_k, max(ks))

    from rag import rag_config
    rag_config.RAG_MODE = "bundle"
    from rag.retriever_manager import get_bundle_retriever

    with open(args.benchmark, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.n:
        rows = rows[: args.n]

    retriever = get_bundle_retriever()
    retriever.top_k = top_k

    gold = load_gold(args.gold) if args.gold else None
    results = []
    for i, row in enumerate(rows, 1):
        r = evaluate_question(retriever, row, ks, gold)
        results.append(r)
        m = r["metrics"]
        show = lambda v: "  -- " if v is None else f"{v:5.2f}"
        print(f"[{i}/{len(rows)}] {r['question'][:55]:<55} status={r['status']:<12} "
              f"MRR={show(m['MRR'])} Hit@{ks[-1]}={show(m[f'Hit@{ks[-1]}'])} "
              f"NumCov_ctx={show(m['NumCov_ctx'])}")

    summary = summarize(results, ks)
    print("\n" + "=" * 70 + f"\nRESUME RETRIEVAL BUNDLE ({len(results)} questions, top_k={top_k})\n" + "=" * 70)
    for name, d in summary["metrics"].items():
        val = "  --  (non evaluable : fournis --gold)" if d["mean"] is None else f"{d['mean']:.3f}"
        print(f"  {name:<12} {val:<8} (n={d['n_scored']}/{d['n_total']})")
    print(f"\n  statuts : {summary['status_counts']} | latence moyenne : {summary['mean_latency_s']}s")
    modes = {}
    for r in results:
        modes[r["relevance_mode"]] = modes.get(r["relevance_mode"], 0) + 1
    print(f"  jugement de pertinence : {modes}  (gold = mots-cles, source = nom de fichier, none = aucun)")
    print("  '--' = jugement impossible (pas de source attendue exploitable), exclu des moyennes.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "summary": summary, "results": results},
                              ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()