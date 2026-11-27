# evaluation/ragas_quick_check.py
"""
Mesure RAGAS (faithfulness + answer_relevancy) sur QUELQUES questions seulement,
avec des erreurs visibles (pas de 0 silencieux).

A placer dans : evaluation/ragas_quick_check.py
A lancer depuis la racine du projet (VS Code : terminal integre) :

  # 1) Test de fumee : RAGAS seul, sans pipeline, sur des donnees fixes.
  #    Sert a verifier que les imports + le LLM juge fonctionnent.
  python -m evaluation.ragas_quick_check --smoke

  # 2) Pipeline complet + RAGAS sur 3 questions (les 3 premieres du benchmark)
  python -m evaluation.ragas_quick_check --n 3

  # 3) Questions precises (index 0-based dans benchmark_ecg.csv) ou aleatoires
  python -m evaluation.ragas_quick_check --ids 0,7,12
  python -m evaluation.ragas_quick_check --n 5 --random --seed 1

  # Options utiles
  --judge groq|nvidia        LLM juge de RAGAS (defaut : groq)
  --judge-model NOM          modele du juge (defaut selon le fournisseur)
  --rag-mode guidelines|reports|both
  --with-logprobs            garde l'appel NVIDIA d'entropie (desactive par defaut)
  --verbose                  affiche les tracebacks complets de RAGAS

Resultats : ragas_quick_check_results.json
"""
import argparse
import asyncio
import csv
import json
import os
import random
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # chemins relatifs (data/chroma_reports, benchmark_ecg.csv...)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# DOIT venir avant tout "import ragas" (cf. _ragas_compat.py)
from evaluation import _ragas_compat  # noqa: F401,E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from config import EMBEDDING_MODEL, NVIDIA_MODEL  # noqa: E402

# ---------------------------------------------------------------- reglages
MAX_CONTEXTS = 10          # nb max de documents envoyes au juge
MAX_CHARS_PER_CONTEXT = 1500
METRIC_TIMEOUT_S = 300     # timeout par metrique RAGAS
JUDGE_MODE = "md_json"     # tools | json | md_json | json_schema (change via --judge-mode)

SMOKE_CASE = {
    "question": "Quels sont les criteres ECG de la fibrillation auriculaire ?",
    "answer": ("La fibrillation auriculaire se caracterise par un rythme RR "
               "irregulier et l'absence d'onde P distincte."),
    "contexts": [
        "Selon les recommandations ESC 2020, la fibrillation auriculaire est "
        "diagnostiquee sur un ECG montrant un rythme irregulierement irregulier "
        "sans onde P distincte, d'une duree d'au moins 30 secondes."
    ],
}


# ---------------------------------------------------------------- juge RAGAS
def build_judge(provider: str, model: str | None):
    from openai import AsyncOpenAI

    if provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        base = "https://api.groq.com/openai/v1"
        model = model or "openai/gpt-oss-20b"
    else:
        key = os.getenv("NVIDIA_API_KEY")
        base = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
        model = model or NVIDIA_MODEL
    if not key:
        raise RuntimeError(f"Cle API manquante pour le juge '{provider}' (.env)")

    client = AsyncOpenAI(api_key=key, base_url=base, timeout=120.0, max_retries=1)

    # llm_factory() de ragas 0.3.9 force instructor en mode "tools" (function
    # calling), sans option pour le changer. Les modeles gpt-oss de Groq y
    # repondent en appelant un outil inexistant nomme "json" -> erreur 400
    # "tool_use_failed". On construit donc le juge a la main avec un mode de
    # sortie structuree qui n'utilise pas le function calling.
    import instructor
    from ragas.llms.base import InstructorLLM, InstructorModelArgs

    mode = {
        "tools": instructor.Mode.TOOLS,
        "json": instructor.Mode.JSON,
        "md_json": instructor.Mode.MD_JSON,
        "json_schema": instructor.Mode.JSON_SCHEMA,
    }[JUDGE_MODE]
    patched = instructor.from_openai(client, mode=mode)
    llm = InstructorLLM(
        client=patched,
        model=model,
        provider="openai",
        # 4096 : les modeles "raisonneurs" depensent des tokens a reflechir,
        # le defaut de ragas (1024) peut couper la reponse JSON.
        model_args=InstructorModelArgs(max_tokens=4096),
    )
    return llm, f"{model} [{JUDGE_MODE}]"


_EMB = None


def get_embeddings():
    global _EMB
    if _EMB is None:
        # Interface "moderne" de ragas (BaseRagasEmbedding), exigee par
        # ragas.metrics.collections. Le wrapper LangChain n'est plus accepte.
        from ragas.embeddings import HuggingFaceEmbeddings

        _EMB = HuggingFaceEmbeddings(model=EMBEDDING_MODEL, device="cpu")
    return _EMB


def prepare_contexts(docs):
    seen, out = set(), []
    for d in docs:
        d = (d or "").strip()
        if d and d not in seen:
            seen.add(d)
            out.append(d[:MAX_CHARS_PER_CONTEXT])
        if len(out) >= MAX_CONTEXTS:
            break
    return out


async def _score_async(question, answer, contexts, provider, model, verbose):
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy

    out = {"faithfulness": None, "answer_relevancy": None, "errors": {}}

    # Client + LLM crees ICI (donc dans la boucle asyncio courante) : evite
    # l'erreur "Event loop is closed" d'un client reutilise entre deux asyncio.run.
    llm, model_used = build_judge(provider, model)
    out["judge"] = f"{provider}:{model_used}"

    try:
        metric = Faithfulness(llm=llm)
        res = await asyncio.wait_for(
            metric.ascore(user_input=question, response=answer, retrieved_contexts=contexts),
            METRIC_TIMEOUT_S,
        )
        out["faithfulness"] = float(res.value)
    except Exception as e:
        out["errors"]["faithfulness"] = f"{type(e).__name__}: {e}"
        if verbose:
            traceback.print_exc()

    try:
        metric = AnswerRelevancy(llm=llm, embeddings=get_embeddings())
        res = await asyncio.wait_for(
            metric.ascore(user_input=question, response=answer),
            METRIC_TIMEOUT_S,
        )
        out["answer_relevancy"] = float(res.value)
    except Exception as e:
        out["errors"]["answer_relevancy"] = f"{type(e).__name__}: {e}"
        if verbose:
            traceback.print_exc()

    return out


def score_ragas(question, answer, contexts, provider, model, verbose=False):
    try:
        return asyncio.run(_score_async(question, answer, contexts, provider, model, verbose))
    except Exception as e:
        if verbose:
            traceback.print_exc()
        return {"faithfulness": None, "answer_relevancy": None,
                "errors": {"setup": f"{type(e).__name__}: {e}"}}


# ---------------------------------------------------------------- pipeline
def reset_memory(mem):
    """Vide la memoire partagee ENTRE deux questions (sinon retrieved_docs,
    faits et sorties d'agents s'accumulent d'une question a l'autre)."""
    with mem._lock:
        mem.knowledge_base.clear()
        mem.message_bus.clear()
        mem.agent_outputs.clear()
        mem.feedback_log.clear()
        mem.context_window.clear()
        mem.retrieved_docs.clear()
        mem.message_count = 0
        mem.fact_count = 0
    if hasattr(mem, "patient_memory"):
        mem.patient_memory._store.clear()


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_rows(rows, args):
    if args.ids:
        idx = [int(x) for x in args.ids.split(",") if x.strip()]
        return [(i, rows[i]) for i in idx if 0 <= i < len(rows)]
    if args.random:
        rng = random.Random(args.seed)
        idx = sorted(rng.sample(range(len(rows)), min(args.n, len(rows))))
        return [(i, rows[i]) for i in idx]
    return list(enumerate(rows[: args.n]))


def fmt(x):
    return "  --  " if x is None else f"{x:.3f}"


def mean(values):
    v = [x for x in values if x is not None]
    return (sum(v) / len(v)) if v else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--ids", type=str, default=None)
    p.add_argument("--random", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--benchmark", type=str, default="benchmark_ecg.csv")
    p.add_argument("--judge", choices=["groq", "nvidia"], default="groq")
    p.add_argument("--judge-model", type=str, default=None)
    p.add_argument("--judge-mode", choices=["tools", "json", "md_json", "json_schema"],
                   default="md_json",
                   help="Mode de sortie structuree du juge (defaut md_json ; essaie json_schema ou json si besoin)")
    p.add_argument("--rag-mode", choices=["guidelines", "reports", "both", "bundle"], default=None)
    p.add_argument("--with-logprobs", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--output", type=str, default="ragas_quick_check_results.json")
    args = p.parse_args()

    global JUDGE_MODE
    JUDGE_MODE = args.judge_mode

    try:
        import ragas
        print(f"ragas version : {getattr(ragas, '__version__', '?')}")
    except Exception as e:
        print(f"Import ragas impossible : {type(e).__name__}: {e}")
        traceback.print_exc()
        return

    # ------------------------------------------------------------ smoke
    if args.smoke:
        print("\n== TEST DE FUMEE (RAGAS seul, donnees fixes) ==")
        t0 = time.time()
        r = score_ragas(SMOKE_CASE["question"], SMOKE_CASE["answer"], SMOKE_CASE["contexts"],
                        args.judge, args.judge_model, verbose=True)
        print(f"judge={r.get('judge')}  duree={time.time() - t0:.1f}s")
        print(f"faithfulness     = {fmt(r['faithfulness'])}")
        print(f"answer_relevancy = {fmt(r['answer_relevancy'])}")
        if r["errors"]:
            print("ERREURS :")
            for k, v in r["errors"].items():
                print(f"  - {k}: {v}")
        else:
            print("OK : RAGAS fonctionne. Tu peux lancer le pipeline (--n 3).")
        return

    # ------------------------------------------------------------ pipeline
    if args.rag_mode:
        from rag import rag_config
        rag_config.RAG_MODE = args.rag_mode  # relu a chaque appel par retriever_manager

    rows = select_rows(load_rows(args.benchmark), args)
    print(f"\n{len(rows)} question(s) : indices {[i for i, _ in rows]}")

    from orchestrator.langgraph_orchestrator import LangGraphOrchestrator

    orch = LangGraphOrchestrator()
    if not args.with_logprobs:
        # Evite l'appel NVIDIA d'entropie (inutile pour RAGAS, et lent si NVIDIA ne repond pas)
        orch._call_llm_with_logprobs = lambda prompt: (0.0, 0.0)

    results = []
    for i, row in rows:
        question = row["question"]
        print("\n" + "=" * 70)
        print(f"[{i}] {question[:100]}")
        reset_memory(orch.memory)

        t0 = time.time()
        entry = {"index": i, "question": question}
        try:
            res = orch.run(question)
        except Exception as e:
            entry["pipeline_error"] = f"{type(e).__name__}: {e}"
            results.append(entry)
            print(f"  pipeline en echec : {entry['pipeline_error']}")
            continue

        entry["pipeline_time_s"] = round(time.time() - t0, 1)
        answer = res.get("final_answer", "") or ""
        contexts = prepare_contexts(res.get("retrieved_docs", []))
        entry["answer_preview"] = answer[:300]
        entry["n_contexts"] = len(contexts)
        print(f"  pipeline : {entry['pipeline_time_s']}s | reponse {len(answer)} car. | {len(contexts)} contextes")

        if res.get("error") or not answer.strip() or "[ERREUR LLM" in answer:
            entry["pipeline_error"] = res.get("error") or "reponse vide ou erreur LLM"
            results.append(entry)
            print(f"  reponse inutilisable -> RAGAS saute ({entry['pipeline_error']})")
            continue
        if not contexts:
            entry["ragas_error"] = "aucun contexte RAG recupere"
            results.append(entry)
            print("  aucun contexte RAG -> RAGAS saute")
            continue

        t1 = time.time()
        r = score_ragas(question, answer, contexts, args.judge, args.judge_model, args.verbose)
        entry.update({
            "faithfulness": r["faithfulness"],
            "answer_relevancy": r["answer_relevancy"],
            "ragas_errors": r["errors"],
            "judge": r.get("judge"),
            "ragas_time_s": round(time.time() - t1, 1),
        })
        results.append(entry)
        print(f"  RAGAS ({entry['judge']}, {entry['ragas_time_s']}s) : "
              f"faithfulness={fmt(r['faithfulness'])}  relevancy={fmt(r['answer_relevancy'])}")
        for k, v in r["errors"].items():
            print(f"    ! {k}: {v}")

    # ------------------------------------------------------------ resume
    print("\n" + "=" * 70)
    print("RESUME")
    print("=" * 70)
    print(f"{'idx':>4} | {'faith.':>7} | {'relev.':>7} | notes")
    for e in results:
        note = e.get("pipeline_error") or e.get("ragas_error") or ", ".join(e.get("ragas_errors", {}).keys())
        print(f"{e['index']:>4} | {fmt(e.get('faithfulness')):>7} | {fmt(e.get('answer_relevancy')):>7} | {note}")

    f_vals = [e.get("faithfulness") for e in results]
    r_vals = [e.get("answer_relevancy") for e in results]
    nf = sum(v is not None for v in f_vals)
    nr = sum(v is not None for v in r_vals)
    print(f"\nfaithfulness moyenne     : {fmt(mean(f_vals))}  (sur {nf}/{len(results)} questions scorees)")
    print(f"answer_relevancy moyenne : {fmt(mean(r_vals))}  (sur {nr}/{len(results)} questions scorees)")
    print("Les questions sans score sont EXCLUES de la moyenne (pas comptees comme 0).")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "results": results,
                   "mean_faithfulness": mean(f_vals), "mean_answer_relevancy": mean(r_vals)},
                  f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResultats sauvegardes dans {args.output}")


if __name__ == "__main__":
    main()