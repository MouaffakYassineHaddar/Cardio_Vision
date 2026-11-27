# rag_core.py - noyau de retrieval partage entre le notebook (evaluation) et l'installation locale.
# Ce qui est evalue dans le notebook est exactement ce qui est execute en local.
import re, json, unicodedata, hashlib, time
from pathlib import Path
import numpy as np

CORE_VERSION = "1.0"

# ----------------------------------------------------------------------------
# Texte : nettoyage, pliage des accents, tokenisation FR/EN
# ----------------------------------------------------------------------------
def clean_text(x):
    if x is None:
        return ""
    if isinstance(x, (dict, list)):
        x = json.dumps(x, ensure_ascii=False)
    x = str(x).replace("\x00", " ")
    return re.sub(r"\s+", " ", x).strip()


def fold(s):
    # minuscules + suppression des accents (frequence == fréquence)
    s = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in s if not unicodedata.combining(c))


STOPWORDS = set((
    "a an and are as at be by for from has have in is it its of on or that the this to was were with not "
    "au aux avec ce ces dans de des du elle en et est il je la le les leur lui ma mais me meme mes moi mon ne "
    "nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous "
    "quel quelle quels quelles comment pourquoi quoi s l d j n c"
).split())

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(s, drop_stop=True):
    toks = TOKEN_RE.findall(fold(clean_text(s)))
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


# Petit lexique FR -> EN pour l'expansion de requete (utile si corpus anglais et questions francaises)
FR_EN_ECG = {
    "frequence cardiaque": "heart rate",
    "fibrillation auriculaire": "atrial fibrillation",
    "flutter auriculaire": "atrial flutter",
    "bloc de branche gauche": "left bundle branch block",
    "bloc de branche droit": "right bundle branch block",
    "bloc de branche": "bundle branch block",
    "bloc auriculo-ventriculaire": "atrioventricular block av block",
    "bloc auriculoventriculaire": "atrioventricular block av block",
    "sus-decalage": "st elevation",
    "sus decalage": "st elevation",
    "sous-decalage": "st depression",
    "sous decalage": "st depression",
    "onde t": "t wave",
    "onde p": "p wave",
    "segment st": "st segment",
    "intervalle pr": "pr interval",
    "intervalle qt": "qt interval",
    "complexe qrs": "qrs complex",
    "hypertrophie ventriculaire gauche": "left ventricular hypertrophy",
    "infarctus du myocarde": "myocardial infarction",
    "infarctus": "infarction myocardial infarction",
    "ischemie": "ischemia",
    "tachycardie": "tachycardia",
    "bradycardie": "bradycardia",
    "arythmie": "arrhythmia",
    "extrasystole": "premature beat extrasystole",
    "rythme sinusal": "sinus rhythm",
    "stimulateur cardiaque": "pacemaker",
    "electrocardiogramme": "electrocardiogram ecg",
    "repolarisation": "repolarization",
    "depolarisation": "depolarization",
    "derivations": "leads",
    "derivation": "lead",
    "bloc": "block",
    "hyperkaliemie": "hyperkalemia",
    "hypokaliemie": "hypokalemia",
    "allongement": "prolongation",
    "preexcitation": "pre-excitation",
    "wolff-parkinson-white": "wpw wolff-parkinson-white",
    "critere": "criteria",
    "criteres": "criteria",
    "seuil": "threshold",
    "anomalie": "abnormality",
    "axe": "axis",
}
_FR_EN_PATTERNS = [
    (re.compile(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])"), v)
    for k, v in sorted(FR_EN_ECG.items(), key=lambda kv: -len(kv[0]))
]


def expand_query(q):
    f = fold(q)
    extras = [en for pat, en in _FR_EN_PATTERNS if pat.search(f)]
    return (q + " " + " ".join(extras)) if extras else q


# ----------------------------------------------------------------------------
# Index lexical : BM25 + TF-IDF (mots 1-2 grammes + caracteres 3-5 grammes)
# ----------------------------------------------------------------------------
class LexicalIndex:
    def __init__(self, texts):
        from rank_bm25 import BM25Okapi
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.n = len(texts)
        self.bm25 = BM25Okapi([tokenize(t) or ["_vide_"] for t in texts])
        self.tw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, preprocessor=fold,
                                  token_pattern=r"(?u)\b\w+\b")
        self.cw = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                  preprocessor=fold, max_features=400000)
        self.Xw = self.tw.fit_transform(texts)
        self.Xc = self.cw.fit_transform(texts)

    def scores(self, query):
        out = {}
        out["bm25"] = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        qx = expand_query(query)
        out["bm25x"] = (np.asarray(self.bm25.get_scores(tokenize(qx)), dtype=np.float32)
                        if qx != query else out["bm25"])
        qw = self.tw.transform([query])
        qc = self.cw.transform([query])
        tf = (self.Xw @ qw.T).toarray().ravel() + 0.35 * (self.Xc @ qc.T).toarray().ravel()
        out["tfidf"] = tf.astype(np.float32)
        return out


# ----------------------------------------------------------------------------
# Modele dense (sentence-transformers) : reste sur son device, pas d'aller-retour CPU/GPU
# ----------------------------------------------------------------------------
def _cached_sentence_transformer_path(hf_name):
    """Return a complete cached snapshot path without making a network call."""
    try:
        from huggingface_hub import try_to_load_from_cache

        modules_file = try_to_load_from_cache(hf_name, "modules.json")
        if not isinstance(modules_file, str):
            return None
        snapshot = Path(modules_file).parent
        has_weights = any((snapshot / name).is_file() for name in (
            "model.safetensors", "pytorch_model.bin",
            "model.safetensors.index.json", "pytorch_model.bin.index.json",
        ))
        if (snapshot / "config.json").is_file() and has_weights:
            return str(snapshot)
    except Exception:
        pass
    return None


class DenseModel:
    def __init__(self, name, hf_name, query_prefix="", passage_prefix="", device=None, half=True, max_len=512):
        from sentence_transformers import SentenceTransformer
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name, self.hf_name, self.qp, self.pp, self.device = name, hf_name, query_prefix, passage_prefix, device
        # Loading by repository ID makes recent HF Hub versions check the
        # network even when model weights are already cached. Prefer the
        # complete local snapshot so RAG works offline and starts reliably.
        local_model = _cached_sentence_transformer_path(hf_name)
        self.model = SentenceTransformer(local_model or hf_name, device=device)
        if device == "cuda" and half:
            try:
                self.model.half()
            except Exception:
                pass
        try:
            self.model.max_seq_length = min(max_len, int(self.model.max_seq_length or max_len))
        except Exception:
            pass

    def _enc(self, texts, prefix, batch_size, show):
        v = self.model.encode([prefix + t for t in texts], batch_size=batch_size, show_progress_bar=show,
                              normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(v, dtype=np.float32)

    def encode_queries(self, texts, batch_size=32):
        return self._enc(texts, self.qp, batch_size, False)

    def encode_passages(self, texts, batch_size=32, show_progress=True):
        return self._enc(texts, self.pp, batch_size, show_progress)


# ----------------------------------------------------------------------------
# Fusion de canaux. spec = dict JSON-serialisable :
#   {"type":"single","ch":"bm25"}
#   {"type":"rrf","chs":[...],"w":[...]|None,"k":60,"prior":{"clinical_case":0.7}|None}
#   {"type":"wsum","chs":[...],"w":[...],"prior":...}
#   {"type":"rerank","base":<spec>,"reranker":"nom","mode":"replace"|"rrf","candidate_k":50}
# canaux : bm25, bm25x, tfidf, dense:<nom>
# ----------------------------------------------------------------------------
def spec_channels(spec):
    t = spec["type"]
    if t == "single":
        return [spec["ch"]]
    if t == "rerank":
        return spec_channels(spec["base"])
    return list(spec["chs"])


def spec_dense_models(spec):
    return sorted({c.split(":", 1)[1] for c in spec_channels(spec) if c.startswith("dense:")})


def _minmax(v):
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo + 1e-9)


def prior_vec(kinds, prior):
    if not prior:
        return None
    return np.array([prior.get(k, 1.0) for k in kinds], dtype=np.float64)


def rrf_from_scores(vecs, weights=None, k=60, depth=200):
    out = np.zeros(len(vecs[0]), dtype=np.float64)
    for i, v in enumerate(vecs):
        w = 1.0 if weights is None else weights[i]
        order = np.argsort(-np.asarray(v), kind="stable")[:depth]
        out[order] += w / (k + np.arange(1, len(order) + 1))
    return out


def fuse(spec, S, kinds=None):
    t = spec["type"]
    if t == "single":
        return np.asarray(S[spec["ch"]], dtype=np.float64)
    vecs = [S[c] for c in spec["chs"]]
    w = spec.get("w")
    if t == "rrf":
        out = rrf_from_scores(vecs, w, spec.get("k", 60))
    elif t == "wsum":
        w = w or [1.0] * len(vecs)
        out = sum(wi * _minmax(np.asarray(v, dtype=np.float64)) for wi, v in zip(w, vecs))
    else:
        raise ValueError("type de fusion inconnu: %s" % t)
    pr = spec.get("prior")
    if pr and kinds is not None:
        out = out * prior_vec(kinds, pr)
    return out


def apply_rerank(base_order, rr_scores, mode="replace", k=60):
    base_order = list(base_order)
    rr = np.asarray(rr_scores, dtype=np.float64)
    pos_rr = np.argsort(-rr, kind="stable")
    if mode == "replace":
        return [base_order[i] for i in pos_rr], rr[pos_rr]
    rank_rr = np.empty(len(rr), dtype=int)
    rank_rr[pos_rr] = np.arange(1, len(rr) + 1)
    score = 1.0 / (k + np.arange(1, len(rr) + 1)) + 1.0 / (k + rank_rr)
    pos = np.argsort(-score, kind="stable")
    return [base_order[i] for i in pos], score[pos]


# ----------------------------------------------------------------------------
# Porte de domaine : mots-cles FR/EN (secours) + score de preuve calibre (dense)
# ----------------------------------------------------------------------------
_KW_RE = re.compile(
    r"(?<![a-z0-9])(?:ecgs?|ekgs?|electrocardio\w*|qrs|qtc?|pr interval|intervalle pr|st[- ]segment|segment st|"
    r"st[- ]elevation|st[- ]depression|sus[- ]decalage|sous[- ]decalage|fibrillation|flutter|bundle branch|"
    r"bloc de branche|av block|bloc auriculo\w*|atrioventricular|stemi|nstemi|ondes? [tp]|[tp][- ]waves?|"
    r"rythme|rhythm|sinus (?:rhythm|rythme|node|bradycardi\w*|tachycardi\w*|arrhythmi\w*)|rythme sinusal|"
    r"tachycardi\w*|bradycardi\w*|arythmi\w*|arrhythmi\w*|infarct\w*|infarction|ischemi\w*|repolari\w*|"
    r"depolari\w*|derivations?|hypertrophi\w*|extrasystol\w*|pacemaker|stimulateur cardiaque|"
    r"frequence cardiaque|heart rate|cardiaque|cardiac|cardio\w*|scp|ptb-?xl)"
)
_MEAS_RE = re.compile(r"\d+(?:[.,]\d+)?\s?(?:bpm|ms|mv)(?![a-z])")


def keyword_match(query):
    f = fold(query)
    return bool(_KW_RE.search(f) or _MEAS_RE.search(f))


def gate_combine(kw, score, threshold, mode):
    # mode : score | keyword | and | or
    ok_s = (score is not None and threshold is not None and score >= threshold)
    if mode == "keyword":
        return bool(kw)
    if mode == "and":
        return bool(kw and ok_s)
    if mode == "or":
        return bool(kw or ok_s)
    return bool(ok_s)


def gate_decision(query, evidence_score, threshold, mode="score"):
    kw = keyword_match(query)
    if evidence_score is None or threshold is None:
        mode = "keyword"
    return {"in_domain": gate_combine(kw, evidence_score, threshold, mode), "mode": mode, "keyword": kw,
            "score": None if evidence_score is None else float(evidence_score),
            "threshold": None if threshold is None else float(threshold)}


# ----------------------------------------------------------------------------
# Contexte pour un futur LLM LOCAL (aucun appel reseau ici)
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "Tu es un assistant documentaire specialise en electrocardiographie.\n"
    "Reponds en francais, clairement et avec prudence. Utilise exclusivement les elements du CONTEXTE.\n"
    "N'invente aucune recommandation, valeur, diagnostic, page ou reference.\n"
    "Distingue les faits documentes des incertitudes. Si les preuves sont insuffisantes ou contradictoires, "
    "dis-le explicitement et demande la precision minimale utile.\n"
    "Pour un cas clinique, decris les elements textuels documentes et les limites; ne pose pas de diagnostic individuel.\n"
    "Chaque affirmation medicale importante doit porter une citation [S1], [S2], etc.\n"
    "Les cas similaires [C1], [C2] sont illustratifs : ne les utilise jamais comme preuve de diagnostic.\n"
    "Structure : 1) reponse synthetique 2) elements pertinents 3) limites / informations manquantes 4) sources.\n"
)


def public_chunk(c, rank, score, cite):
    return {"citation": cite, "rank": rank, "score": float(score), "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"], "kind": c["kind"], "source": c["source"], "page": c.get("page"),
            "title": c.get("title", ""), "text": c["text"]}


def format_context(evidence, cases=None):
    def head(e, tag):
        page = ", p. %s" % e["page"] if e.get("page") is not None else ""
        return "[%s] %s type=%s | source=%s%s | id=%s\n%s" % (e["citation"], tag, e["kind"], e["source"], page,
                                                               e["doc_id"], e["text"])
    ctx = "\n\n".join(head(e, "") for e in evidence)
    if cases:
        ctx += "\n\n=== CAS SIMILAIRES (illustratifs uniquement, ne prouvent aucun diagnostic) ===\n\n"
        ctx += "\n\n".join(head(e, "CAS") for e in cases)
    return ctx


def build_messages(query, pkg):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "QUESTION:\n" + query + "\n\nCONTEXTE DOCUMENTAIRE:\n" + pkg["context"]}]


# ----------------------------------------------------------------------------
# Retriever complet (notebook et local)
# ----------------------------------------------------------------------------
class RagRetriever:
    def __init__(self, chunks, config, dense_models=None, dense_vectors=None, rerankers=None, lex=None):
        self.chunks = chunks
        self.config = config
        self.kinds = [c["kind"] for c in chunks]
        self.lex = lex or LexicalIndex([c["index_text"] for c in chunks])
        self.dense_models = dense_models or {}
        self.dense_vectors = dense_vectors or {}
        self.rerankers = rerankers or {}
        self._rr_cache = {}

    @classmethod
    def from_dir(cls, path, device=None, load_rerankers=True):
        path = Path(path)
        config = json.load(open(path / "rag_config.json", encoding="utf-8"))
        chunks = [json.loads(l) for l in open(path / "chunks.jsonl", encoding="utf-8") if l.strip()]
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        dm, dv = {}, {}
        for name, info in config.get("dense", {}).items():
            dm[name] = DenseModel(name, info["hf_name"], info.get("query_prefix", ""),
                                  info.get("passage_prefix", ""), device)
            dv[name] = np.load(path / info["vectors_file"])
        rr = {}
        if load_rerankers and config.get("rerankers"):
            from sentence_transformers import CrossEncoder
            for name, hf in config["rerankers"].items():
                rr[name] = CrossEncoder(hf, device=device, max_length=512)
        return cls(chunks, config, dm, dv, rr)

    # -- canaux
    def channels(self, query, extra_dense=()):
        S = self.lex.scores(query)
        need = set(spec_dense_models(self.config["spec"])) | set(extra_dense)
        for name in need:
            q = self.dense_models[name].encode_queries([query])[0]
            S["dense:" + name] = (self.dense_vectors[name] @ q).astype(np.float32)
        return S

    def _rr_scores(self, name, query, order):
        miss = [i for i in order if (name, query, i) not in self._rr_cache]
        if miss:
            preds = self.rerankers[name].predict([[query, self.chunks[i]["index_text"]] for i in miss],
                                                 batch_size=16, show_progress_bar=False)
            for i, p in zip(miss, preds):
                self._rr_cache[(name, query, i)] = float(p)
        return [self._rr_cache[(name, query, i)] for i in order]

    def rank_from_channels(self, query, S, spec, k=10):
        if spec["type"] == "rerank":
            ck = spec.get("candidate_k", 50)
            sc = fuse(spec["base"], S, self.kinds)
            order = [int(i) for i in np.argsort(-sc, kind="stable")[:ck]]
            rr = self._rr_scores(spec["reranker"], query, order)
            new_order, new_scores = apply_rerank(order, rr, spec.get("mode", "replace"))
            return [(int(i), float(s)) for i, s in zip(new_order[:k], new_scores[:k])]
        sc = fuse(spec, S, self.kinds)
        order = np.argsort(-sc, kind="stable")[:k]
        return [(int(i), float(sc[i])) for i in order]

    def rank(self, query, k=10):
        S = self.channels(query)
        return self.rank_from_channels(query, S, self.config["spec"], k)

    # -- paquet de preuves pour un LLM local
    def evidence(self, query, top_k=8, n_cases=3, cand_k=40):
        q = clean_text(query)
        if len(q) < 4:
            return {"status": "clarification_required", "query": q, "gate": None,
                    "evidence": [], "similar_cases": [], "context": ""}
        gm = self.config.get("gate", {}) or {}
        gname = gm.get("model")
        S = self.channels(q, extra_dense=[gname] if gname else [])
        score = float(np.max(S["dense:" + gname])) if gname else None
        gate = gate_decision(q, score, gm.get("threshold"), gm.get("mode", "score"))
        if not gate["in_domain"]:
            return {"status": "out_of_domain", "query": q, "gate": gate,
                    "evidence": [], "similar_cases": [], "context": ""}
        ranked = self.rank_from_channels(q, S, self.config["spec"], max(cand_k, top_k))
        ev, cases, seen = [], [], set()
        for idx, sc in ranked:
            c = self.chunks[idx]
            key = hashlib.sha1(fold(c["text"]).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            if c["kind"] == "clinical_case":
                if len(cases) < n_cases:
                    cases.append(public_chunk(c, len(cases) + 1, sc, "C%d" % (len(cases) + 1)))
            elif len(ev) < top_k:
                ev.append(public_chunk(c, len(ev) + 1, sc, "S%d" % (len(ev) + 1)))
        if not ev:
            return {"status": "insufficient_evidence", "query": q, "gate": gate,
                    "evidence": [], "similar_cases": cases, "context": ""}
        return {"status": "ok", "query": q, "gate": gate, "evidence": ev, "similar_cases": cases,
                "context": format_context(ev, cases)}
