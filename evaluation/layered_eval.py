# evaluation/layered_eval.py
#
# Évaluation PAR COUCHES, chaque couche écrit son propre JSON :
#   rag     -> la recherche seule (guidelines FR vs EN, reports). 0 appel LLM
#              (sauf la traduction si --translate llm).
#   judge   -> le JUGE seul : sur des cas fabriqués dont on connaît la bonne
#              réponse, vérifie qu'il discrimine bien. À lancer AVANT le reste.
#   agents  -> chaque agent seul (literature, clinical, ...) + note du critic.
#   system  -> tout le pipeline (orchestrateur) + RAGAS sur la réponse finale.
#   all     -> les quatre dans cet ordre, puis un résumé.
#
# Règle : un score absent (erreur du juge) est None, JAMAIS 0, et il est
# exclu des moyennes ; le nombre d'erreurs est affiché.
#
# Usage (depuis la racine du projet) :
#   python -m evaluation.layered_eval --stage rag --n 10
#   python -m evaluation.layered_eval --stage judge --judge nvidia
#   python -m evaluation.layered_eval --stage agents --n 5
#   python -m evaluation.layered_eval --stage system --n 5 --judge nvidia

import argparse
import csv
import json
import math
import os
import re
import statistics as st
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
# ragas importe GitPython (ragas.experiment) ; sans exécutable git dans le PATH
# il plante à l'import. On le rend silencieux : on n'utilise pas cette fonction.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
OUT_DIR = Path("eval_results")
REF_COLS = ["reponse_attendue", "reference", "ground_truth", "reponse_reference", "expected_answer"]
SRC_COL = "source_pertinente"


# ----------------------------------------------------------------- utilitaires
def load_benchmark(path, n, ids=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["_ref"] = next((r[c] for c in REF_COLS if r.get(c)), "")
        r["_src"] = [x.strip() for x in (r.get(SRC_COL) or "").split("|") if x.strip()]
    if ids:
        wanted = {i.strip() for i in ids.split(",")}
        return [r for r in rows if r.get("id", "").strip() in wanted]
    return rows[:n] if n else rows


def mean_ok(values):
    ok = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return (round(st.mean(ok), 3) if ok else None), len(ok), len(values)


def save(stage, payload):
    OUT_DIR.mkdir(exist_ok=True)
    p = OUT_DIR / f"{stage}.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n-> {p}")


def show_means(title, table):
    print(f"\n=== {title} ===")
    for k, vals in table.items():
        m, ok, tot = mean_ok(vals)
        print(f"  {k:<28} moyenne={m}  (scores valides {ok}/{tot})")


# ------------------------------------------------------------------ le juge
def _patch_ragas_imports():
    """ragas 0.3.x importe ChatVertexAI / VertexAI depuis langchain_community,
    supprimés dans langchain-community >= 1.0 -> ModuleNotFoundError dès
    `import ragas`. On fournit des classes vides (ragas ne s'en sert que pour
    des tests isinstance). Ne fait rien si les imports fonctionnent déjà."""
    import importlib
    import sys
    import types
    try:
        importlib.import_module("langchain_community.chat_models.vertexai")
    except Exception:
        try:
            mod = types.ModuleType("langchain_community.chat_models.vertexai")
            mod.ChatVertexAI = type("ChatVertexAI", (), {})
            sys.modules[mod.__name__] = mod
            import langchain_community.chat_models as cm
            cm.vertexai = mod
            print("[patch] langchain_community.chat_models.vertexai simulé pour ragas")
        except Exception as e:
            print(f"[patch] impossible de simuler vertexai : {e}")
    try:
        from langchain_community.llms import VertexAI  # noqa: F401
    except Exception:
        try:
            import langchain_community.llms as lm
            lm.VertexAI = type("VertexAI", (), {})
            print("[patch] langchain_community.llms.VertexAI simulé pour ragas")
        except Exception as e:
            print(f"[patch] impossible de simuler VertexAI : {e}")


def make_judge(kind):
    """Retourne (llm_ragas, embeddings_ragas, description)."""
    _patch_ragas_imports()
    from ragas.llms import LangchainLLMWrapper
    from config import LLM_STRONG_MODEL, NVIDIA_MODEL

    if kind == "nvidia":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise SystemExit("Pour --judge nvidia : pip install \"langchain-openai<1.0\"")
        llm = ChatOpenAI(model=os.getenv("JUDGE_MODEL", NVIDIA_MODEL), temperature=0,
                         base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                         api_key=os.environ["NVIDIA_API_KEY"], max_tokens=4096, timeout=180)
    else:
        from langchain_groq import ChatGroq   # déjà utilisé dans ton projet
        llm = ChatGroq(model=os.getenv("JUDGE_MODEL", LLM_STRONG_MODEL), temperature=0,
                       api_key=os.environ["GROQ_API_KEY"], max_tokens=4096, timeout=120)
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    # Embeddings de RAGAS (answer_relevancy seulement) : sans lien avec ceux du RAG.
    # Multilingue car questions/réponses en français (MiniLM anglais écrase les écarts).
    emb_model = os.getenv("JUDGE_EMBEDDING", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    try:
        from ragas.embeddings import HuggingfaceEmbeddings
        emb = HuggingfaceEmbeddings(model_name=emb_model)
    except Exception:
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=emb_model))
    name = getattr(llm, "model_name", None) or getattr(llm, "model", "?")
    return LangchainLLMWrapper(llm), emb, f"{kind}:{name}"


def ragas_scores(judge, question, answer, contexts, reference="", want=("faith", "rel", "prec", "recall")):
    """Un échantillon à la fois. Retourne ({metrique: score|None}, {metrique: erreur})."""
    from ragas import evaluate, EvaluationDataset
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import (Faithfulness, ResponseRelevancy,
                               LLMContextPrecisionWithoutReference, LLMContextRecall)
    from ragas.run_config import RunConfig

    llm, emb, _ = judge
    if reference:
        # Juge les contextes par rapport à la réponse ATTENDUE : mesure pure de la
        # recherche, indépendante de la qualité de la réponse générée.
        from ragas.metrics import LLMContextPrecisionWithReference
        prec = LLMContextPrecisionWithReference(llm=llm)
    else:
        prec = LLMContextPrecisionWithoutReference(llm=llm)
    metrics = {
        "faith": ("faithfulness", Faithfulness(llm=llm)),
        "rel": ("answer_relevancy", ResponseRelevancy(llm=llm, embeddings=emb, strictness=1)),
        "prec": ("context_precision", prec),
    }
    if reference:
        metrics["recall"] = ("context_recall", LLMContextRecall(llm=llm))
    scores, errors = {}, {}
    for key in want:
        if key not in metrics:
            continue
        name, metric = metrics[key]
        sample = SingleTurnSample(user_input=question, response=answer,
                                  retrieved_contexts=contexts, reference=reference or None)
        try:
            df = evaluate(EvaluationDataset([sample]), metrics=[metric], llm=llm, embeddings=emb,
                          run_config=RunConfig(max_workers=1, timeout=180, max_retries=6),
                          raise_exceptions=False, show_progress=False).to_pandas()
            col = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")][0]
            v = float(df[col].iloc[0])
            scores[name] = None if math.isnan(v) else round(v, 3)
            if scores[name] is None:
                errors[name] = "pas de score (erreur du juge avalée par ragas)"
        except Exception as e:
            scores[name], errors[name] = None, f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(float(os.getenv("JUDGE_PAUSE_S", "2")))   # évite les 429 par minute
    return scores, errors


# ------------------------------------------------------------- couche : RAG
def _strip(t):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))


def source_precision(docs, pertinent):
    """Part des documents dont le NOM DE FICHIER contient une des sources
    attendues (colonne source_pertinente du CSV). None si pas de colonne."""
    if not pertinent or not docs:
        return None
    pert = [_strip(x) for x in pertinent]
    hit = sum(any(p in _strip(str(d.metadata.get("source", ""))) for p in pert) for d in docs)
    return round(hit / len(docs), 3)


def _numbers(text):
    t = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return {n for n in re.findall(r"\d+(?:\.\d+)?", t) if len(n) > 1 or "." in n}


def number_coverage(docs, reference):
    """Part des valeurs numériques de la réponse attendue (120, 2.5, 500...)
    retrouvées dans les documents. Indépendant de la langue ; proxy du recall."""
    nums = _numbers(reference or "")
    if not nums:
        return None
    found = _numbers(" ".join(d.page_content for d in docs))
    return round(len(nums & found) / len(nums), 3)


def load_keywords(path):
    """CSV (match;keywords) -> liste de (sous-chaîne de question, groupes).
    Chaque groupe = alternatives séparées par | ; un groupe est "couvert" si
    l'une des alternatives apparaît dans le texte des documents retrouvés."""
    if not path:
        return []
    if not Path(path).exists():
        print(f"[!] fichier de mots-clés introuvable : {Path(path).resolve()} (ignoré ; "
              "les mesures basées sur le CSV du benchmark restent actives)")
        return []
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            groups = [[a.strip().lower() for a in g.split("|") if a.strip()]
                      for g in r["keywords"].split(";") if g.strip()]
            out.append((r["match"].strip().lower(), groups))
    return out


def keyword_coverage(docs, groups):
    if not groups:
        return None
    text = " ".join(" ".join(d.page_content.split()) for d in docs).lower()
    return round(sum(any(a in text for a in g) for g in groups) / len(groups), 3)


def merged_retrieve(gl, q_fr, q_en, k=5):
    """Recherche avec la question FR ET la question EN, fusion, dédoublonnage,
    reranking (score = max des deux requêtes). Les index contiennent des PDF
    français ET anglais : traduire seulement peut faire perdre les sources FR."""
    from itertools import zip_longest
    from rag import rag_config
    from rag.retriever import _is_noise, _norm
    half = max(rag_config.GUIDELINES_FETCH_K // 2, 10)
    lists = [gl.db.similarity_search(q, k=half) for q in (q_fr, q_en)]
    seen, clean = set(), []
    for pair in zip_longest(*lists):                  # alternance FR / EN
        for d in pair:
            if d is None or not gl._is_allowed(d) or _is_noise(d.page_content):
                continue
            key = _norm(d.page_content)
            if key not in seen:
                seen.add(key)
                clean.append(d)
    if not clean:
        return []
    if gl._reranker is None:
        return clean[:k]
    pool = clean[: rag_config.GUIDELINES_TOP_N_BEFORE_RERANK]
    s_fr = gl._reranker.predict([(q_fr, d.page_content) for d in pool])
    s_en = gl._reranker.predict([(q_en, d.page_content) for d in pool])
    ranked = sorted(zip(map(max, s_fr, s_en), pool), key=lambda x: -x[0])
    return [d for _, d in ranked[:k]]


def stage_rag(args, rows):
    from rag import rag_config
    from rag.query_translation import translate_for_guidelines
    from rag.retriever_manager import get_guidelines_retriever, get_reports_retriever
    if args.rag_mode:
        rag_config.RAG_MODE = args.rag_mode

    kws = load_keywords(args.keywords)
    print(f"mots-clés chargés pour {len(kws)} questions ({args.keywords})")
    gl, rp = get_guidelines_retriever(), get_reports_retriever()
    res = []
    for r in rows:
        q = r["question"]
        item = {"question": q}
        if gl:
            q_en = translate_for_guidelines(q, args.translate)
            variants = {"fr": gl.retrieve(q), "en": gl.retrieve(q_en),
                        "fusion": merged_retrieve(gl, q, q_en)}
            groups = next((g for m, g in kws if m in q.lower()), None)
            pg = lambda docs: sorted({f"{d.metadata.get('source', '?')[:25]} p.{d.metadata.get('page', '?')}" for d in docs})
            item["guidelines"] = {"query_en": q_en, "keyword_groups": groups}
            for name, docs in variants.items():
                item["guidelines"][name] = {
                    "source_precision": source_precision(docs, r["_src"]),
                    "number_coverage": number_coverage(docs, r["_ref"]),
                    "coverage": keyword_coverage(docs, groups), "pages": pg(docs)}
            a, b = set(pg(variants["fr"])), set(pg(variants["en"]))
            item["guidelines"]["overlap_fr_en"] = round(len(a & b) / max(len(a | b), 1), 3)
        if rp:
            hits = rp.retrieve(q)
            conf = [h["confidence"] for h in hits]
            item["reports"] = {"top1_confidence": conf[0] if conf else None,
                               "mean_confidence": round(st.mean(conf), 3) if conf else None,
                               "n": len(hits)}
        res.append(item)
        g = item.get("guidelines", {})
        sp = lambda v: g.get(v, {}).get("source_precision")
        print(f"[rag] {q[:50]:<50} bonnes sources FR/EN/fusion = {sp('fr')}/{sp('en')}/{sp('fusion')}")

    G = lambda v: [x.get("guidelines", {}).get(v, {}).get("coverage") for x in res]
    S = lambda v, k: [x.get("guidelines", {}).get(v, {}).get(k) for x in res]
    show_means("RAG (sans LLM juge)", {
        "bonnes sources (P@5) FR": S("fr", "source_precision"),
        "bonnes sources (P@5) EN": S("en", "source_precision"),
        "bonnes sources (P@5) FUSION": S("fusion", "source_precision"),
        "valeurs chiffrées retrouvées FR": S("fr", "number_coverage"),
        "valeurs chiffrées retrouvées EN": S("en", "number_coverage"),
        "valeurs chiffrées retrouvées FUSION": S("fusion", "number_coverage"),
        "mots-clés (optionnel) FR": G("fr"),
        "mots-clés (optionnel) EN": G("en"),
        "mots-clés (optionnel) FUSION": G("fusion"),
        "overlap FR/EN (info)": [x.get("guidelines", {}).get("overlap_fr_en") for x in res],
        "reports top1_confidence": [x.get("reports", {}).get("top1_confidence") for x in res],
        "reports mean_confidence": [x.get("reports", {}).get("mean_confidence") for x in res],
    })
    print("  bonnes sources = part des 5 documents venant d'un fichier listé dans la colonne "
          "source_pertinente du CSV.\n  valeurs chiffrées = part des nombres de reponse_attendue "
          "(120, 2.5, 500...) présents dans les 5 documents (proxy du recall).")
    save("rag", {"translate": args.translate, "rag_mode": rag_config.RAG_MODE, "results": res})
    return res


# ---------------------------------------------------------- couche : JUGE
JUDGE_CASES = [
    {"id": "fidele", "attendu": "faithfulness haute",
     "q": "Quelle est la durée normale du QRS chez l'adulte ?",
     "ctx": ["The normal QRS duration in adults is 80 to 100 ms. A QRS duration of 120 ms or more is considered wide."],
     "a": "La durée normale du QRS chez l'adulte est de 80 à 100 ms ; un QRS de 120 ms ou plus est considéré comme large."},
    {"id": "contredit", "attendu": "faithfulness basse",
     "q": "Quelle est la durée normale du QRS chez l'adulte ?",
     "ctx": ["The normal QRS duration in adults is 80 to 100 ms. A QRS duration of 120 ms or more is considered wide."],
     "a": "La durée normale du QRS est de 200 à 300 ms ; un QRS de 400 ms est considéré comme normal."},
    {"id": "hors_sujet", "attendu": "answer_relevancy basse",
     "q": "Quelle est la durée normale du QRS chez l'adulte ?",
     "ctx": ["The normal QRS duration in adults is 80 to 100 ms."],
     "a": "La tour Eiffel mesure environ 330 mètres et a été construite en 1889."},
    {"id": "contexte_inutile", "attendu": "context_precision basse",
     "q": "Quelle est la durée normale du QRS chez l'adulte ?",
     "ctx": ["Recipes for sourdough bread require a starter and 12 hours of fermentation.",
             "The Tunisian dinar is the currency of Tunisia."],
     "a": "La durée normale du QRS chez l'adulte est de 80 à 100 ms."},
]


def stage_judge(args, rows):
    judge = make_judge(args.judge)
    print(f"[judge] {judge[2]}")
    res = []
    for c in JUDGE_CASES:
        t0 = time.time()
        s, e = ragas_scores(judge, c["q"], c["a"], c["ctx"], want=("faith", "rel", "prec"))
        res.append({"cas": c["id"], "attendu": c["attendu"], "scores": s, "erreurs": e,
                    "temps_s": round(time.time() - t0, 1)})
        print(f"[judge] {c['id']:<17} attendu: {c['attendu']:<26} -> {s}  {('ERR ' + str(e)) if e else ''}")
    g = {r["cas"]: r["scores"] for r in res}
    checks = {
        "fidèle > contredit (faithfulness)": _gt(g["fidele"].get("faithfulness"), g["contredit"].get("faithfulness")),
        "fidèle > hors-sujet (answer_relevancy)": _gt(g["fidele"].get("answer_relevancy"), g["hors_sujet"].get("answer_relevancy")),
        "fidèle > contexte inutile (context_precision)": _gt(g["fidele"].get("context_precision"), g["contexte_inutile"].get("context_precision")),
    }
    n_err = sum(bool(r["erreurs"]) for r in res)
    print("\n=== VERDICT DU JUGE ===")
    for k, v in checks.items():
        print(f"  {k:<48} {'OK' if v else ('ÉCHEC' if v is False else 'indéterminé (score absent)')}")
    print(f"  cas avec erreur : {n_err}/{len(res)}")
    print("  Si un test échoue ou est indéterminé, NE PAS interpréter les scores des autres couches.")
    save("judge", {"judge": judge[2], "checks": checks, "cases": res})


def _gt(a, b):
    return None if a is None or b is None else a > b


# ------------------------------------------------------ couche : AGENTS seuls
def stage_agents(args, rows):
    from orchestrator.langgraph_orchestrator import LangGraphOrchestrator
    orch = LangGraphOrchestrator()
    names = [a for a in args.agents.split(",") if a in orch.agents]
    res = []
    for r in rows:
        q = r["question"]
        orch.memory.clear() if hasattr(orch.memory, "clear") else None
        orch.memory.write_fact("user_question", q, "eval")
        for name in names:
            t0 = time.time()
            try:
                out = orch.agents[name].run(q, "")
            except Exception as e:
                out = f"[ERREUR] {e}"
            dur = time.time() - t0
            failed = str(out).lstrip().startswith(("[ERREUR", "[ERROR"))
            item = {"question": q, "agent": name, "duree_s": round(dur, 1), "echec": failed,
                    "longueur": len(str(out)), "cite_sources": bool(re.search(r"\[\d+\]", str(out))),
                    "sortie": str(out)[:1500]}
            if not failed and name in ("signal", "literature", "clinical") and not args.no_critic:
                try:
                    fb = orch.critic.evaluate(name, out, q)
                    item["critic_verdict"], item["critic_score"] = fb.get("verdict"), fb.get("score")
                except Exception as e:
                    item["critic_error"] = str(e)[:150]
            res.append(item)
            print(f"[agents] {name:<11} {dur:5.1f}s echec={failed} critic={item.get('critic_verdict')}/{item.get('critic_score')}")

    print("\n=== AGENTS (un par un, sans synthèse) ===")
    for name in names:
        sub = [x for x in res if x["agent"] == name]
        m, ok, tot = mean_ok([x.get("critic_score") for x in sub])
        print(f"  {name:<11} échecs={sum(x['echec'] for x in sub)}/{len(sub)}  "
              f"durée moy={round(st.mean(x['duree_s'] for x in sub), 1)}s  "
              f"cite [n]={sum(x['cite_sources'] for x in sub)}/{len(sub)}  critic moy={m} ({ok}/{tot})")
    save("agents", {"agents": names, "results": res})


# ------------------------------------------------------ couche : SYSTÈME
def stage_system(args, rows):
    from orchestrator.langgraph_orchestrator import LangGraphOrchestrator
    judge = make_judge(args.judge)
    orch = LangGraphOrchestrator()
    res = []
    for r in rows:
        q = r["question"]
        out = orch.run(q)
        ctx = out.get("retrieved_docs") or []
        ans = out.get("final_answer", "")
        item = {"question": q, "duree_s": round(out.get("total_duration", 0), 1),
                "erreur_pipeline": out.get("error"), "n_contextes": len(ctx),
                "boucle_critic": out.get("num_critic_loop_iterations"),
                "confiance": out.get("final_answer_confidence"), "reponse": ans[:1500]}
        if ans and ctx and not item["erreur_pipeline"]:
            s, e = ragas_scores(judge, q, ans, ctx, r["_ref"])
            item["ragas"], item["ragas_erreurs"] = s, e
        else:
            item["ragas"], item["ragas_erreurs"] = {}, {"all": "pas de réponse ou pas de contexte : non évalué"}
        res.append(item)
        print(f"[system] {q[:60]}... {item['duree_s']}s ragas={item['ragas']}")

    show_means(f"SYSTÈME COMPLET (juge {judge[2]})", {
        k: [x["ragas"].get(k) for x in res]
        for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")})
    save("system", {"judge": judge[2], "results": res})


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rag", "judge", "agents", "system", "all"], required=True)
    ap.add_argument("--benchmark", default="benchmark_ecg.csv")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ids", default=None, help="ex: 3,7,8 (prioritaire sur --n)")
    ap.add_argument("--keywords", default=None, help="optionnel : CSV match,keywords")
    ap.add_argument("--judge", choices=["groq", "nvidia"], default="groq")
    ap.add_argument("--translate", choices=["off", "glossary", "llm"], default="llm")
    ap.add_argument("--rag-mode", choices=["guidelines", "reports", "both", "bundle"], default=None)
    ap.add_argument("--agents", default="literature,clinical")
    ap.add_argument("--no-critic", action="store_true")
    args = ap.parse_args()

    rows = load_benchmark(args.benchmark, args.n, args.ids)
    print(f"{len(rows)} questions ; références présentes : {sum(bool(r['_ref']) for r in rows)}")
    stages = ["rag", "judge", "agents", "system"] if args.stage == "all" else [args.stage]
    for s in stages:
        print(f"\n################ COUCHE : {s} ################")
        {"rag": stage_rag, "judge": stage_judge, "agents": stage_agents, "system": stage_system}[s](args, rows)
    if args.stage == "all":
        summary = {s: json.loads((OUT_DIR / f"{s}.json").read_text(encoding="utf-8")) for s in stages}
        save("summary", {s: list(v.keys()) for s, v in summary.items()})


if __name__ == "__main__":
    main()