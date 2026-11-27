# evaluation/full_eval_ragas.py
"""
Evaluation complete de CardioVision IA : pipeline reel + 5 metriques RAGAS,
pour un ou plusieurs modes RAG (guidelines / reports / both).

Adapte du script de ton ami (run_full_evaluation_ragas.py) a TON projet :
  - pipeline : LangGraphOrchestrator().run(question)  (et non run_agentic_rag)
  - questions : benchmark_ecg.csv (tes 30 questions) et, en option, les
    questions "guideline" et "ptbxl" de son questions.json
  - juge RAGAS : meme construction que evaluation/ragas_quick_check.py
    (mode de sortie md_json, valide chez toi), importee sans la dupliquer
  - aucune valeur n'est remplacee par 0 en silence : un echec reste None et
    son message d'erreur est enregistre (ragas_errors) et affiche.

A placer dans : evaluation/full_eval_ragas.py
A lancer depuis la racine du projet :

  # 1) Petit test (3 questions, mode both)
  python -m evaluation.full_eval_ragas --rag-mode both --n 3

  # 2) Comparer les 3 modes sur 10 questions du benchmark
  python -m evaluation.full_eval_ragas --rag-mode all --n 10

  # 3) Ajouter les questions de ton ami (guideline + ptbxl)
  python -m evaluation.full_eval_ragas --rag-mode all --questions all

  # 4) Reprendre apres un quota Groq epuise (meme fichier de resultats)
  python -m evaluation.full_eval_ragas --rag-mode all --questions all ^
      --resume evaluation/results_ragas/results_AAAAMMJJ_HHMM.json

Options utiles :
  --metrics faithfulness,answer_relevancy   sous-ensemble de metriques (economise le quota)
  --no-ragas                                pipeline seul, sans juge
  --text-metrics                            + ROUGE (et BERTScore) contre la reference
  --direct-answer-only                      n'evalue que la section "Reponse directe"
  --ids 1,5,12  /  --random --n 5 --seed 1  choix des questions
  --smoke-only                              teste seulement le juge (aucun pipeline)
  --max-contexts N / --max-chars N          limite ce qui est envoye au juge
  --judge-max-tokens N                      evite "max_tokens" sur la faithfulness
  --strip-boilerplate                       retire les phrases de precaution avant de juger
  --rejudge results_*.json                  re-note des reponses deja generees avec un
                                            autre juge (sans relancer le pipeline)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------- constantes
ALL_METRICS = ("faithfulness", "answer_relevancy", "context_precision",
               "context_recall", "factual_correctness")
NEEDS_CONTEXTS = {"faithfulness", "context_precision", "context_recall"}
NEEDS_REFERENCE = {"context_precision", "context_recall", "factual_correctness"}
MODES = ("guidelines", "reports", "both", "bundle")

# Les references "ptbxl" du questions.json de ton ami sont des gabarits
# ("la recherche doit retourner des cas similaires...") : elles ne contiennent
# aucune information clinique, donc les metriques basees sur la reference
# (context_precision, context_recall, factual_correctness) n'ont pas de sens.
TEMPLATE_MARK = "Les éléments pertinents sont ceux explicitement décrits"

# Les questions du benchmark sont en francais : on utilise un modele
# d'embedding multilingue pour answer_relevancy (all-MiniLM-L6-v2 est anglais).
DEFAULT_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

RESULTS_DIR = ROOT / "evaluation" / "results_ragas"

SMOKE_CASE = {
    "question": "Quels sont les criteres ECG de la fibrillation auriculaire ?",
    "answer": ("La fibrillation auriculaire se caracterise par un rythme RR "
               "irregulier et l'absence d'onde P distincte."),
    "contexts": [
        "Selon les recommandations ESC 2020, la fibrillation auriculaire est "
        "diagnostiquee sur un ECG montrant un rythme irregulierement irregulier "
        "sans onde P distincte, d'une duree d'au moins 30 secondes."
    ],
    "reference": ("La fibrillation auriculaire se definit par un rythme "
                  "irregulierement irregulier sans onde P distincte."),
}


# ---------------------------------------------------------------- questions
def find_file(name: str) -> Path:
    p = Path(name)
    candidates = [p] if p.is_absolute() else [ROOT / p, ROOT / "evaluation" / p]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Fichier introuvable : {name} (cherche dans {[str(c) for c in candidates]})")


def load_benchmark(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        ref = (r.get("reponse_attendue") or "").strip()
        out.append({
            "qset": "benchmark",
            "id": str(r["id"]).strip(),
            "category": f"groupe_{(r.get('groupe_experience') or '?').strip()}",
            "question": (r["question"] or "").strip(),
            "reference": ref,
            "reference_ok": bool(ref),
        })
    return out


def load_friend(path: Path, categories: set[str]) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for x in data:
        if categories and x.get("category") not in categories:
            continue
        ref = (x.get("reference_answer") or "").strip()
        out.append({
            "qset": "friend",
            "id": str(x["id"]).strip(),
            "category": x.get("category", ""),
            "question": (x.get("question") or "").strip(),
            "reference": ref,
            "reference_ok": bool(ref) and TEMPLATE_MARK not in ref,
        })
    return out


def select_items(items: list[dict], args) -> list[dict]:
    by_set: dict[str, list[dict]] = {}
    for it in items:
        by_set.setdefault(it["qset"], []).append(it)

    chosen: list[dict] = []
    for lst in by_set.values():
        if args.ids:
            wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
            lst = [it for it in lst if it["id"] in wanted]
        elif args.random:
            rng = random.Random(args.seed)
            lst = rng.sample(lst, min(args.n or 5, len(lst)))
            lst.sort(key=lambda it: int(it["id"]) if it["id"].isdigit() else 0)
        elif args.n:
            lst = lst[: args.n]
        chosen.extend(lst)
    return chosen


# ---------------------------------------------------------------- texte
_DIRECT = re.compile(
    r"r[ée]ponse directe\s*:?\s*\n(.*?)(?=\n\s*(?:\d+\s*[.)]\s+\S|#{1,4}\s)|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def extract_direct(answer: str) -> str:
    """Section 'Reponse directe' si elle existe, sinon la reponse entiere."""
    m = _DIRECT.search(answer or "")
    if m and m.group(1).strip():
        return m.group(1).strip()
    return answer


# Phrases de precaution / meta-commentaire du systeme : ce ne sont pas des
# affirmations cliniques verifiables dans les contextes recuperes, mais RAGAS
# les compte comme des affirmations non supportees (faithfulness en baisse).
# Option --strip-boilerplate : on les retire AVANT de juger. Liste modifiable.
BOILERPLATE = re.compile(
    r"avis m[ée]dical|professionnel(?:le)? de sant[ée]|consultation m[ée]dicale|ne remplace|"
    r"aide [àa] la d[ée]cision|consult(?:er|ez) (?:imm[ée]diatement )?un m[ée]decin|"
    r"services? d.urgence|aucune mesure r[ée]elle|interpr[ée]t[ée]e? par un|"
    r"examen clinique complet|usage [ée]ducatif|titre [ée]ducatif|"
    r"pas [ée]t[ée] mesur[ée]|signal analys[ée]|absence de trac[ée]|aucun diagnostic ne peut",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_boilerplate(text: str) -> tuple[str, int]:
    """Retire les phrases de precaution. Renvoie (texte, nb_phrases_retirees).
    Si tout serait retire, le texte d'origine est conserve."""
    parts = [x for x in _SENTENCES.split(text or "") if x.strip()]
    kept = [x for x in parts if not BOILERPLATE.search(x)]
    if not kept or len(kept) == len(parts):
        return text, 0
    return " ".join(kept), len(parts) - len(kept)


def is_rate_limit(msg: str) -> bool:
    m = msg.lower()
    return "429" in m or "rate limit" in m or "rate_limit" in m


def parse_retry_after(msg: str):
    """Extrait le delai 'Please try again in 1.5225s / 442.5ms / 7m10.7s' d'un 429 Groq.
    Retourne des secondes (float) ou None."""
    m = re.search(r"try again in\s+(?:(\d+)m)?\s*([\d.]+)(ms|s)\b", msg)
    if not m:
        return None
    mins = float(m.group(1) or 0)
    val = float(m.group(2))
    return mins * 60 + (val / 1000.0 if m.group(3) == "ms" else val)


def is_daily_quota(msg: str) -> bool:
    m = msg.lower()
    return "tokens per day" in m or "(tpd)" in m or "per day" in m


def rouge_scores(reference: str, answer: str) -> dict:
    from rouge_score import rouge_scorer

    class _Tok:  # tokenisation compatible avec les accents francais
        def tokenize(self, text):
            return re.findall(r"\w+", text.lower())

    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=_Tok())
    s = sc.score(reference, answer)
    return {k: round(v.fmeasure, 4) for k, v in s.items()}


# ---------------------------------------------------------------- RAGAS
_EMB: dict = {}

# Boucle asyncio UNIQUE pour tout le run + juge construit UNE fois : evite a la
# fois "Event loop is closed" (client reutilise entre deux asyncio.run) et les
# tracebacks "Task exception was never retrieved" a la fermeture du client.
_LOOP = None
_JUDGE: dict = {}


def get_loop():
    global _LOOP
    if _LOOP is None or _LOOP.is_closed():
        _LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_LOOP)
    return _LOOP


def get_judge(qc, args):
    key = (args.judge, args.judge_model, args.judge_mode, args.judge_max_tokens)
    if key not in _JUDGE:
        llm, label = qc.build_judge(args.judge, args.judge_model)
        if args.judge_max_tokens:
            ma = getattr(llm, "model_args", None)
            if isinstance(ma, dict):
                ma["max_tokens"] = args.judge_max_tokens
            elif ma is not None and hasattr(ma, "max_tokens"):
                ma.max_tokens = args.judge_max_tokens
            else:
                print("  ! --judge-max-tokens NON applique (model_args inattendu)")
                ma = None
            if ma is not None:
                label += f" max_tokens={args.judge_max_tokens}"
        _JUDGE[key] = (llm, label)
    return _JUDGE[key]


def shutdown_async() -> None:
    """Ferme proprement le client HTTP du juge puis la boucle."""
    global _LOOP
    if _LOOP is None or _LOOP.is_closed():
        return
    try:
        for llm, _ in _JUDGE.values():
            raw = getattr(getattr(llm, "client", None), "client", None)  # AsyncOpenAI sous-jacent
            if raw is not None and hasattr(raw, "close"):
                _LOOP.run_until_complete(raw.close())
        _LOOP.run_until_complete(_LOOP.shutdown_asyncgens())
    except Exception:  # noqa: BLE001  (la fermeture ne doit jamais faire echouer le run)
        pass
    finally:
        _LOOP.close()
        _LOOP = None


def get_embeddings(model_name: str):
    if model_name not in _EMB:
        from ragas.embeddings import HuggingFaceEmbeddings
        _EMB[model_name] = HuggingFaceEmbeddings(model=model_name, device="cpu")
    return _EMB[model_name]


async def _score_async(qc, args, question, answer, contexts, reference,
                       use_reference, metrics, skip_metrics=None):
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecisionWithReference, ContextRecall,
        FactualCorrectness, Faithfulness,
    )

    scores = {m: None for m in ALL_METRICS}
    errors: dict = {}
    quota_hit = False

    llm, label = get_judge(qc, args)

    builders = {
        "faithfulness": lambda: (
            Faithfulness(llm=llm),
            dict(user_input=question, response=answer, retrieved_contexts=contexts)),
        "answer_relevancy": lambda: (
            AnswerRelevancy(llm=llm, embeddings=get_embeddings(args.embedding_model)),
            dict(user_input=question, response=answer)),
        "context_precision": lambda: (
            ContextPrecisionWithReference(llm=llm),
            dict(user_input=question, reference=reference, retrieved_contexts=contexts)),
        "context_recall": lambda: (
            ContextRecall(llm=llm),
            dict(user_input=question, retrieved_contexts=contexts, reference=reference)),
        "factual_correctness": lambda: (
            FactualCorrectness(llm=llm),
            dict(response=answer, reference=reference)),
    }

    for name in metrics:
        if name in (skip_metrics or ()):
            continue  # deja score dans le fichier --rejudge-merge : 0 token depense
        if name in NEEDS_CONTEXTS and not contexts:
            errors[name] = "aucun contexte recupere"
            continue
        if name in NEEDS_REFERENCE and not use_reference:
            errors[name] = "reference absente ou gabarit : metrique non applicable"
            continue
        for attempt in range(args.retries + 1):
            try:
                if args.min_interval > 0:  # lisse la consommation TPM (Groq gratuit : 8000/min)
                    wait_gap = args.min_interval - (time.time() - _LAST_CALL[0])
                    if wait_gap > 0:
                        await asyncio.sleep(wait_gap)
                _LAST_CALL[0] = time.time()
                metric, kwargs = builders[name]()
                res = await asyncio.wait_for(metric.ascore(**kwargs), args.metric_timeout)
                value = res.value
                if value is None or (isinstance(value, float) and math.isnan(value)):
                    raise ValueError("valeur vide (None/NaN)")
                scores[name] = round(float(value), 4)
                break
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
                if is_daily_quota(msg):
                    errors[name] = "QUOTA JOURNALIER ATTEINT : " + msg[:250]
                    quota_hit = True
                    break
                if is_rate_limit(msg) and attempt < args.retries:
                    ra = parse_retry_after(msg)
                    wait = min(args.rate_limit_wait, ra + 2) if ra is not None else args.rate_limit_wait
                    print(f"    [{name}] limite de debit, pause {wait:.0f}s "
                          f"(essai {attempt + 1}/{args.retries})")
                    await asyncio.sleep(wait)
                    continue
                errors[name] = msg[:300]
                if args.verbose:
                    traceback.print_exc()
                break
        if quota_hit:
            break

    return scores, errors, label, quota_hit


_LAST_CALL = [0.0]


def score_ragas(qc, args, question, answer, contexts, reference, use_reference, metrics,
                skip_metrics=None):
    try:
        return get_loop().run_until_complete(
            _score_async(qc, args, question, answer, contexts,
                         reference, use_reference, metrics, skip_metrics))
    except Exception as e:  # noqa: BLE001
        if args.verbose:
            traceback.print_exc()
        return ({m: None for m in ALL_METRICS},
                {"setup": f"{type(e).__name__}: {e}"}, None, False)


def smoke_test(qc, args, metrics: list[str]) -> list[str]:
    """Teste chaque metrique sur un exemple fixe AVANT de lancer les pipelines.
    Renvoie les metriques qui fonctionnent."""
    print("\n== Test de fumee RAGAS (exemple fixe) ==")
    s = SMOKE_CASE
    working, failed = [], {}
    for name in metrics:
        t0 = time.time()
        scores, errors, label, _ = score_ragas(
            qc, args, s["question"], s["answer"], s["contexts"], s["reference"],
            True, [name])
        if scores.get(name) is not None:
            working.append(name)
            print(f"  OK     {name:<20} = {scores[name]:.3f}  ({time.time() - t0:.1f}s, juge {label})")
        else:
            failed[name] = errors.get(name) or errors.get("setup") or "inconnu"
            print(f"  ECHEC  {name:<20} : {failed[name]}")
    if not working:
        raise SystemExit("Aucune metrique RAGAS ne fonctionne (voir les erreurs ci-dessus). "
                         "Corrige le juge, ou lance avec --no-ragas.")
    if failed:
        print("Metriques desactivees pour ce run :", ", ".join(failed))
    return working


# ---------------------------------------------------------------- pipeline
def build_orchestrator(mode: str, with_logprobs: bool):
    from rag import rag_config
    rag_config.RAG_MODE = mode  # relu a chaque appel par retriever_manager
    from orchestrator.langgraph_orchestrator import LangGraphOrchestrator

    orch = LangGraphOrchestrator()  # recree par mode : les agents voient le bon mode
    if not with_logprobs:
        # Evite l'appel NVIDIA d'entropie (inutile pour RAGAS, lent si NVIDIA ne repond pas)
        orch._call_llm_with_logprobs = lambda prompt: (0.0, 0.0)
    return orch


def evaluate_one(orch, qc, args, mode, it, metrics):
    qc.reset_memory(orch.memory)

    t0 = time.time()
    res, perr = {}, None
    try:
        res = orch.run(it["question"]) or {}
    except Exception as e:  # noqa: BLE001
        perr = f"{type(e).__name__}: {e}"
    latency = round(time.time() - t0, 1)

    answer = res.get("final_answer", "") or ""
    perr = perr or res.get("error")
    if not perr and (not answer.strip() or "[ERREUR LLM" in answer):
        perr = "reponse vide ou erreur LLM"

    contexts = qc.prepare_contexts(res.get("retrieved_docs", []))
    eval_answer = extract_direct(answer) if args.direct_answer_only else answer
    n_removed = 0
    if args.strip_boilerplate:
        eval_answer, n_removed = strip_boilerplate(eval_answer)

    row = {
        "mode": mode,
        "qset": it["qset"],
        "id": it["id"],
        "category": it["category"],
        "question": it["question"],
        "reference": it["reference"],
        "reference_ok": it["reference_ok"],
        "final_answer": answer,
        "eval_answer": eval_answer,
        "n_contexts": len(contexts),
        "contexts_preview": [c[:300] for c in contexts],
        "contexts": contexts,            # tels qu'envoyes au juge : permet --rejudge
        "n_removed_sentences": n_removed,
        "latency_s": latency,
        "pipeline_error": perr,
        # valeurs numeriques renvoyees par l'orchestrateur (confiance, entropie...)
        "pipeline_numbers": {k: v for k, v in res.items()
                             if isinstance(v, (int, float)) and not isinstance(v, bool)},
        "result_keys": sorted(res.keys()),
        "judge": None,
        "ragas_errors": {},
        "quota_hit": False,
        "complete": False,
        "rouge1": None, "rouge2": None, "rougeL": None, "bertscore": None,
        **{m: None for m in ALL_METRICS},
    }

    print(f"  pipeline {latency}s | reponse {len(answer)} car. | {len(contexts)} contextes"
          + (f" | ERREUR: {perr}" if perr else ""))
    if perr:
        return row  # pas de RAGAS sur une reponse inutilisable (et non completee : sera rejouee)

    if metrics and eval_answer.strip():
        use_ref = bool(it["reference_ok"])
        t1 = time.time()
        scores, errors, label, quota_hit = score_ragas(
            qc, args, it["question"], eval_answer, contexts,
            it["reference"], use_ref, metrics)
        row.update(scores)
        row["ragas_errors"] = errors
        row["judge"] = label
        row["quota_hit"] = quota_hit
        print(f"  RAGAS {time.time() - t1:.0f}s | " + " | ".join(
            f"{m[:8]}={'--' if scores[m] is None else format(scores[m], '.3f')}"
            for m in metrics))
        for k, v in errors.items():
            print(f"    ! {k}: {v}")

    if args.text_metrics and it["reference_ok"] and eval_answer.strip():
        try:
            row.update(rouge_scores(it["reference"], eval_answer))
        except ImportError:
            print("    ! ROUGE ignore : pip install rouge-score")
        except Exception as e:  # noqa: BLE001
            print(f"    ! ROUGE echec : {type(e).__name__}: {e}")

    row["complete"] = not row["quota_hit"]
    return row


def add_bertscore(rows: list[dict]) -> None:
    elig = [r for r in rows
            if r.get("reference_ok") and (r.get("eval_answer") or "").strip()
            and not r.get("pipeline_error")]
    if not elig:
        return
    try:
        from bert_score import score as bs
    except ImportError:
        print("BERTScore ignore : pip install bert-score")
        return
    try:
        _, _, f1 = bs([r["eval_answer"] for r in elig],
                      [r["reference"] for r in elig], lang="fr", verbose=False)
        for r, f in zip(elig, f1.tolist()):
            r["bertscore"] = round(float(f), 4)
    except Exception as e:  # noqa: BLE001
        print(f"BERTScore echec : {type(e).__name__}: {e}")


# ---------------------------------------------------------------- resume
SUMMARY_COLS = list(ALL_METRICS) + ["rouge1", "rougeL", "bertscore", "latency_s", "n_contexts"]


def mean_valid(rows, key):
    vals = [r[key] for r in rows
            if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
    return round(statistics.mean(vals), 4) if vals else None


def summarize(rows: list[dict]) -> dict:
    def block(sub):
        d = {"n_questions": len(sub),
             "n_pipeline_ok": sum(1 for r in sub if not r.get("pipeline_error"))}
        for c in SUMMARY_COLS:
            d["mean_" + c] = mean_valid(sub, c)
            if c in ALL_METRICS:
                d["n_" + c] = sum(1 for r in sub if isinstance(r.get(c), (int, float)))
        return d

    out = {"overall": block(rows), "by_mode": {}, "by_mode_category": {}}
    for mode in MODES:
        sub = [r for r in rows if r["mode"] == mode]
        if sub:
            out["by_mode"][mode] = block(sub)
            cats = sorted({r["category"] for r in sub})
            out["by_mode_category"][mode] = {
                c: block([r for r in sub if r["category"] == c]) for c in cats}
    return out


def fmt(x, w=6):
    return f"{'--':>{w}}" if x is None else f"{x:>{w}.3f}"


def print_summary(summary: dict, metrics: list[str]) -> None:
    print("\n" + "=" * 100)
    print("RESUME PAR MODE (moyennes sur les valeurs disponibles ; n = questions scorees / total)")
    print("=" * 100)
    head = f"{'mode':<11}{'ok/n':>7}"
    for m in metrics:
        head += f"{m[:12]:>14}"
    head += f"{'latence':>9}"
    print(head)
    for mode, b in summary["by_mode"].items():
        line = f"{mode:<11}{str(b['n_pipeline_ok']) + '/' + str(b['n_questions']):>7}"
        for m in metrics:
            line += f"{fmt(b['mean_' + m], 7)} ({b['n_' + m]:>2})"
        line += f"{fmt(b['mean_latency_s'], 9)}"
        print(line)
    print("\nLes questions sans score sont EXCLUES des moyennes (jamais comptees comme 0).")


def save_all(rows, summary, json_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False,
                  indent=2, default=str)
    if rows:
        csv_path = json_path.with_suffix(".csv")
        flat = []
        for r in rows:
            flat.append({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                         for k, v in r.items()
                         if k not in ("final_answer", "eval_answer", "contexts_preview", "contexts")})
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)


# ---------------------------------------------------------------- rejudge
def run_rejudge(args, qc, metrics: list[str]) -> None:
    """Re-score des reponses deja generees (aucun appel au pipeline). Utile pour
    comparer deux juges sur EXACTEMENT les memes reponses et contextes."""
    src = Path(args.rejudge)
    if not src.is_absolute():
        src = ROOT / src
    with open(src, encoding="utf-8") as f:
        src_rows = json.load(f).get("rows", [])
    out_path = src.with_name(src.stem + f"_rejudge_{time.strftime('%H%M%S')}.json")
    print(f"[REJUDGE] {len(src_rows)} ligne(s) lues dans {src.name}")
    print(f"Fichier de sortie : {out_path}  (ecrit apres chaque question)")

    # --rejudge-merge : reprend les scores deja obtenus (fichier *_rejudge_*.json partiel)
    prev: dict = {}
    if args.rejudge_merge:
        mp = Path(args.rejudge_merge)
        if not mp.is_absolute():
            mp = ROOT / mp
        with open(mp, encoding="utf-8") as f:
            for pr in json.load(f).get("rows", []):
                prev[(pr.get("mode"), pr.get("qset"), pr.get("id"))] = pr
        print(f"[REJUDGE] scores deja obtenus repris depuis {mp.name} ({len(prev)} ligne(s))")

    rows: list[dict] = []
    for k, r in enumerate(src_rows, start=1):
        print(f"\n[rejudge] ({k}/{len(src_rows)}) {r['mode']} {r['qset']}#{r['id']} {r['question'][:80]}")
        new = dict(r)
        for m in ALL_METRICS:
            new[m] = None
        new["ragas_errors"], new["quota_hit"], new["complete"] = {}, False, False
        ctx = r.get("contexts")
        if r.get("pipeline_error") or not (r.get("final_answer") or "").strip():
            print("  ligne ignoree : pas de reponse exploitable")
            rows.append(new)
            continue
        if not ctx:
            print("  ligne ignoree : contextes complets absents (fichier d'un ancien format)")
            rows.append(new)
            continue

        ans = extract_direct(r["final_answer"]) if args.direct_answer_only else r["final_answer"]
        new["n_removed_sentences"] = 0
        if args.strip_boilerplate:
            ans, new["n_removed_sentences"] = strip_boilerplate(ans)
        new["eval_answer"] = ans

        old = prev.get((r["mode"], r["qset"], r["id"]), {})
        done = {m for m in metrics if old.get(m) is not None}
        if done:
            print(f"  deja scorees (reprises, 0 token) : {', '.join(sorted(done))}")
        t1 = time.time()
        scores, errors, label, quota_hit = score_ragas(
            qc, args, r["question"], ans, ctx, r["reference"], bool(r["reference_ok"]), metrics,
            skip_metrics=done)
        for m in done:
            scores[m] = old[m]
        new.update(scores)
        new.update(ragas_errors=errors, judge=label, quota_hit=quota_hit, complete=not quota_hit)
        print(f"  RAGAS {time.time() - t1:.0f}s ({label}) | " + " | ".join(
            f"{m[:8]}={'--' if scores[m] is None else format(scores[m], '.3f')}" for m in metrics))
        for kk, v in errors.items():
            print(f"    ! {kk}: {v}")
        rows.append(new)
        save_all(rows, summarize(rows), out_path)
        if quota_hit:
            print("\nQUOTA JOURNALIER DU JUGE ATTEINT : arret propre (resultats partiels sauvegardes).")
            break

    summary = summarize(rows)
    save_all(rows, summary, out_path)
    print_summary(summary, metrics or list(ALL_METRICS))
    print(f"\nResultats : {out_path}")


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rag-mode", choices=list(MODES) + ["all"], default="both")
    p.add_argument("--questions", choices=["benchmark", "friend", "all"], default="benchmark")
    p.add_argument("--benchmark", default="benchmark_ecg.csv")
    p.add_argument("--friend-file", default="questions.json")
    p.add_argument("--friend-categories", default="guideline,ptbxl",
                   help="categories du questions.json a utiliser (defaut : guideline,ptbxl)")
    p.add_argument("--n", type=int, default=None, help="nb de questions PAR jeu de questions")
    p.add_argument("--ids", default=None, help="ids a evaluer, ex: 1,5,12")
    p.add_argument("--random", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--metrics", default=",".join(ALL_METRICS))
    p.add_argument("--no-ragas", action="store_true")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--smoke-only", action="store_true",
                   help="teste seulement le juge sur l'exemple fixe, sans lancer le pipeline")
    p.add_argument("--max-contexts", type=int, default=None,
                   help="nb max de contextes envoyes au juge (defaut : valeur de ragas_quick_check)")
    p.add_argument("--max-chars", type=int, default=None,
                   help="nb max de caracteres par contexte envoye au juge")
    p.add_argument("--judge-max-tokens", type=int, default=None,
                   help="max_tokens de la reponse du juge (defaut : valeur de ragas_quick_check)")
    p.add_argument("--judge", choices=["groq", "nvidia"], default="groq")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-mode", choices=["tools", "json", "md_json", "json_schema"],
                   default="md_json")
    p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING)
    p.add_argument("--metric-timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--rate-limit-wait", type=int, default=60)
    p.add_argument("--with-logprobs", action="store_true")
    p.add_argument("--text-metrics", action="store_true")
    p.add_argument("--direct-answer-only", action="store_true")
    p.add_argument("--strip-boilerplate", action="store_true",
                   help="retire les phrases de precaution/meta avant de juger (voir BOILERPLATE)")
    p.add_argument("--rejudge", default=None,
                   help="re-note avec le juge courant les reponses DEJA generees d'un fichier "
                        "results_*.json, sans relancer le pipeline")
    p.add_argument("--resume", default=None, help="fichier results_*.json a poursuivre")
    p.add_argument("--rejudge-merge", default=None,
                   help="avec --rejudge : fichier *_rejudge_*.json partiel dont on reprend les "
                        "scores deja obtenus (seules les metriques manquantes sont re-appelees)")
    p.add_argument("--min-interval", type=float, default=0.0,
                   help="secondes minimales entre deux appels de metrique (ex. 25 pour Groq "
                        "gratuit, TPM=8000) : evite la plupart des 429")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # --- questions
    items: list[dict] = []
    modes = list(MODES) if args.rag_mode == "all" else [args.rag_mode]
    if not (args.rejudge or args.smoke_only):
        if args.questions in ("benchmark", "all"):
            items += load_benchmark(find_file(args.benchmark))
        if args.questions in ("friend", "all"):
            cats = {c.strip() for c in args.friend_categories.split(",") if c.strip()}
            items += load_friend(find_file(args.friend_file), cats)
        items = select_items(items, args)
        if not items:
            raise SystemExit("Aucune question selectionnee.")

        n_templ = sum(1 for it in items if not it["reference_ok"])
        print(f"{len(items)} question(s) x {len(modes)} mode(s) = {len(items) * len(modes)} execution(s) du pipeline")
        if n_templ:
            print(f"  dont {n_templ} sans reference exploitable : seules faithfulness et "
                  f"answer_relevancy leur seront appliquees")

    # --- helpers valides du projet (juge md_json, reset memoire, contextes)
    import evaluation.ragas_quick_check as qc
    qc.JUDGE_MODE = args.judge_mode
    if args.max_contexts:
        qc.MAX_CONTEXTS = args.max_contexts
    if args.max_chars:
        qc.MAX_CHARS_PER_CONTEXT = args.max_chars

    metrics: list[str] = []
    if not args.no_ragas:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        bad = [m for m in metrics if m not in ALL_METRICS]
        if bad:
            raise SystemExit(f"Metriques inconnues : {bad}. Valides : {list(ALL_METRICS)}")
        if not args.skip_smoke or args.smoke_only:
            metrics = smoke_test(qc, args, metrics)
        if args.smoke_only:
            shutdown_async()
            print("\n--smoke-only : fin, aucun pipeline lance.")
            return
        if args.rejudge:
            run_rejudge(args, qc, metrics)
            shutdown_async()
            return

    # --- fichier de resultats (nouveau, ou reprise)
    rows: list[dict] = []
    if args.resume:
        json_path = Path(args.resume)
        if not json_path.is_absolute():
            json_path = ROOT / json_path
        with open(json_path, encoding="utf-8") as f:
            rows = json.load(f).get("rows", [])
        print(f"[REPRISE] {len(rows)} ligne(s) deja presentes dans {json_path.name}")
    else:
        json_path = RESULTS_DIR / f"results_{time.strftime('%Y%m%d_%H%M')}.json"

    print(f"Fichier de resultats : {json_path}  (ecrit apres chaque question)")

    def row_key(r):
        return (r["mode"], r["qset"], r["id"])

    done = {row_key(r) for r in rows if r.get("complete")}
    stop = False

    for mode in modes:
        todo = [it for it in items if (mode, it["qset"], it["id"]) not in done]
        if not todo:
            print(f"\n[{mode}] rien a faire (deja complet)")
            continue
        print("\n" + "#" * 90)
        print(f"MODE {mode.upper()} : {len(todo)} question(s)")
        print("#" * 90)
        orch = build_orchestrator(mode, args.with_logprobs)

        for k, it in enumerate(todo, start=1):
            print(f"\n[{mode}] ({k}/{len(todo)}) {it['qset']}#{it['id']} [{it['category']}] "
                  f"{it['question'][:90]}")
            row = evaluate_one(orch, qc, args, mode, it, metrics)
            rows = [r for r in rows if row_key(r) != row_key(row)] + [row]
            save_all(rows, summarize(rows), json_path)
            if row["quota_hit"]:
                print("\nQUOTA JOURNALIER DU JUGE ATTEINT : arret propre. Reprends plus tard avec\n"
                      f"  --resume {json_path.relative_to(ROOT) if json_path.is_relative_to(ROOT) else json_path}")
                stop = True
                break
        if stop:
            break

    if args.text_metrics:
        add_bertscore(rows)  # une seule fois, en lot, a la fin
    summary = summarize(rows)
    save_all(rows, summary, json_path)
    print_summary(summary, metrics or list(ALL_METRICS))

    # erreurs RAGAS : jamais silencieuses
    err_count: dict = {}
    for r in rows:
        for k in (r.get("ragas_errors") or {}):
            err_count[k] = err_count.get(k, 0) + 1
    if err_count:
        print("\nMetriques RAGAS en echec (voir 'ragas_errors' dans le JSON) :",
              ", ".join(f"{k} x{v}" for k, v in err_count.items()))
    print(f"\nResultats : {json_path}\nCSV       : {json_path.with_suffix('.csv')}")
    shutdown_async()


if __name__ == "__main__":
    main()