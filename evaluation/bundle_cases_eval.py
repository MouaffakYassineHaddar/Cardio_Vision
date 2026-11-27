# evaluation/bundle_cases_eval.py
"""
Evalue le RAG *bundle* SEUL sur les CAS CLINIQUES PTB-XL (pas les guidelines).

Principe (leave-one-out) :
  1. on tire des cas deja indexes dans le bundle, equilibres par superclasse
     (NORM, MI, STTC, CD, HYP) ;
  2. la requete = le cas SANS son diagnostic : age/sexe + mesures ECG (mode "meas"),
     ou + rythme / morphologie / notes de signal (mode "findings").
     Les lignes "Diagnostic classes / statements" sont retirees, sinon le label fuit ;
  3. la recherche se fait UNIQUEMENT parmi les cas cliniques (le prior 0.2 du bundle,
     regle pour les questions guidelines, est ignore), le cas lui-meme est exclu ;
  4. un cas retrouve est pertinent s'il partage >= 1 superclasse (ou exactement les memes
     en mode strict) ;
  5. resultats compares a une base ALEATOIRE exacte (NORM ~ 44 % => P@5 haute sans rien faire)
     et vote kNN (top-5) vs base 1/5 en rappel macro.

Limites : les chunks n'ont pas de patient_id (les autres ECG du meme patient ne sont pas
exclus) ; le reranker n'est pas applique ; labels lus dans le texte "Diagnostic classes:".

Usage (racine du projet) :
    python -m evaluation.bundle_cases_eval
    python -m evaluation.bundle_cases_eval --per-class 40 --modes meas,findings
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CLASSES = [("NORM", "normal ecg"), ("MI", "myocardial infarction"), ("STTC", "st/t change"),
           ("CD", "conduction disturbance"), ("HYP", "hypertrophy")]
SECTIONS = ["Diagnostic classes:", "Diagnostic statements:", "Rhythm:", "Morphology:",
            "Signal notes:", "Measurements (12sl):"]
K, DEPTH = 5, 10


def split_case(text):
    pos = sorted((text.find(s), s) for s in SECTIONS if text.find(s) >= 0)
    seg = {"header": text[: pos[0][0] if pos else len(text)].strip()}
    for j, (p, s) in enumerate(pos):
        end = pos[j + 1][0] if j + 1 < len(pos) else len(text)
        seg[s] = text[p + len(s):end].strip()
    return seg


def case_labels(seg):
    s = seg.get("Diagnostic classes:", "").lower()
    return frozenset(code for code, pat in CLASSES if pat in s)


def tidy(s):
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+([.,;])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def build_query(seg, mode):
    out = [seg["header"].rstrip(".") + "."]
    if mode == "findings":
        for s in ("Rhythm:", "Morphology:", "Signal notes:"):
            if seg.get(s):
                out.append(f"{s} {seg[s]}")
    if seg.get("Measurements (12sl):"):
        out.append(f"Measurements (12sl): {seg['Measurements (12sl):']}")
    return tidy(" ".join(out))


def vote(label_sets):
    c = Counter(l for labs in label_sets for l in labs)
    return c.most_common(1)[0][0] if c else None


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(ROOT / "data" / "vectordb" / "cardio_bundle"))
    ap.add_argument("--per-class", type=int, default=60, help="requetes par superclasse (+ 'multi')")
    ap.add_argument("--modes", default="meas,findings")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="eval_results/bundle_cases.json")
    args = ap.parse_args()

    bundle = Path(args.bundle)
    sys.path.insert(0, str(bundle))
    try:
        import rag_core
    except ImportError:
        sys.exit(f"rag_core.py introuvable dans {bundle} : copie-le depuis le bundle du notebook "
                 f"ou passe --bundle vers le bon dossier.")
    R = rag_core.RagRetriever.from_dir(bundle)
    spec = R.config["spec"]
    if spec["type"] == "rerank":
        spec = spec["base"]
    chs = rag_core.spec_channels(spec)

    chunks = R.chunks
    case_idx = [i for i, c in enumerate(chunks) if c["kind"] == "clinical_case"]
    ci = np.array(case_idx)
    segs = {i: split_case(chunks[i]["index_text"]) for i in case_idx}
    labs = {i: case_labels(segs[i]) for i in case_idx}
    usable = [i for i in case_idx if labs[i]]
    cnt = Counter(labs[i] for i in usable)
    N = len(usable)
    print(f"bundle : {len(chunks)} chunks | cas cliniques : {len(case_idx)} | labels lus : {N} "
          f"| non parses : {len(case_idx) - N} | spec : {spec['type']} {chs}")
    print("distribution :", {"+".join(sorted(k)): v for k, v in cnt.most_common(8)})
    if N == 0:
        sys.exit("Aucun label lu dans 'Diagnostic classes:' : envoie-moi un exemple de index_text d'un cas.")
    missing = [c for c, _ in CLASSES if not any(c in l for l in cnt)]
    if missing:
        print("ATTENTION : superclasses jamais lues :", missing, "(motif de texte a verifier)")

    base_any = lambda ql: sum(v for L, v in cnt.items() if L & ql) / N
    base_exact = lambda ql: cnt[ql] / N

    groups = defaultdict(list)
    for i in usable:
        groups[next(iter(labs[i])) if len(labs[i]) == 1 else "multi"].append(i)
    rng = random.Random(args.seed)
    queries = []
    for g in sorted(groups):
        queries += [(g, i) for i in rng.sample(groups[g], min(args.per_class, len(groups[g])))]
    print("requetes :", Counter(g for g, _ in queries), "\n")

    def rank_cases(query, self_idx):
        S = R.channels(query)
        sc = rag_core.fuse(spec, {c: np.asarray(S[c])[ci] for c in chs}, None)
        order = np.argsort(-sc, kind="stable")[: DEPTH + 1]
        return [int(ci[o]) for o in order if int(ci[o]) != self_idx][:DEPTH]

    results = {}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        rows, t0 = [], time.time()
        for n, (g, i) in enumerate(queries, 1):
            q, ql = build_query(segs[i], mode), labs[i]
            top = rank_cases(q, i)
            ra = [bool(labs[t] & ql) for t in top]
            re_ = [labs[t] == ql for t in top]
            pred = vote([labs[t] for t in top[:K]]) if len(ql) == 1 else None
            rows.append({
                "group": g, "chunk_id": chunks[i]["chunk_id"], "query": q, "labels": sorted(ql),
                "top_labels": ["+".join(sorted(labs[t])) or "?" for t in top[:K]],
                "p1": float(ra[0]), "p5": mean(ra[:K]), "hit5": float(any(ra[:K])),
                "mrr10": next((1 / (r + 1) for r, x in enumerate(ra) if x), 0.0),
                "p5_exact": mean(re_[:K]), "p5_base": base_any(ql), "p5_exact_base": base_exact(ql),
                "vote_ok": None if pred is None else float(pred == next(iter(ql))),
            })
            if n % 50 == 0:
                print(f"  [{mode}] {n}/{len(queries)}")
        lat = (time.time() - t0) / max(len(rows), 1)

        print(f"\n=== mode={mode} (n={len(rows)}, {lat:.2f}s/requete, echantillon equilibre par classe) ===")
        print(f"{'groupe':<7}{'n':>4}{'P@1':>7}{'P@5':>7}{'base':>7}{'Hit@5':>7}{'MRR':>7}{'P@5 str.':>9}{'base str.':>10}{'vote':>7}")
        for g in [*sorted(groups), "TOUS"]:
            r = [x for x in rows if g == "TOUS" or x["group"] == g]
            v = [x["vote_ok"] for x in r if x["vote_ok"] is not None]
            print(f"{g:<7}{len(r):>4}{mean(x['p1'] for x in r):>7.3f}{mean(x['p5'] for x in r):>7.3f}"
                  f"{mean(x['p5_base'] for x in r):>7.3f}{mean(x['hit5'] for x in r):>7.3f}"
                  f"{mean(x['mrr10'] for x in r):>7.3f}{mean(x['p5_exact'] for x in r):>9.3f}"
                  f"{mean(x['p5_exact_base'] for x in r):>10.3f}{(mean(v) if v else float('nan')):>7.3f}")
        single = [c for c, _ in CLASSES if c in groups]
        macro = mean(mean(x["vote_ok"] for x in rows if x["group"] == c) for c in single)
        print(f"vote kNN top-{K} : rappel macro = {macro:.3f}  (base : {1 / max(len(single), 1):.3f})")
        miss = [x for x in rows if x["hit5"] == 0][:3]
        for x in miss:
            print(f"  rate : {x['labels']} -> top5 {x['top_labels']} | {x['query'][:110]}")
        results[mode] = {"latence_s": lat, "details": rows}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {out}")
    print("P@5 = part des 5 cas retrouves partageant >= 1 superclasse ; 'base' = tirage aleatoire ;")
    print("'str.' = memes superclasses exactement. Un score n'a de sens QUE s'il depasse 'base'.")


if __name__ == "__main__":
    main()
