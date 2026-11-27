# rag/query_translation.py
#
# Traduit la question (français) en anglais pour la recherche dans l'index
# guidelines (all-MiniLM-L6-v2 = modèle surtout anglais). Les reports
# (e5 multilingue) gardent la question d'origine.
#
# Modes (rag_config.GUIDELINES_TRANSLATE_QUERY, défaut "llm") :
#   "off"      -> question inchangée
#   "glossary" -> remplacement des abréviations/termes courants (0 token)
#   "llm"      -> glossaire + 1 appel court au modèle NVIDIA, mis en cache
# En cas d'échec du LLM on retombe sur le glossaire, jamais d'exception.

import os
import re
import threading

_cache: dict[str, str] = {}
_lock = threading.Lock()

# Ordre : expressions longues d'abord.
GLOSSARY = [
    (r"sus-?\s?décalage (du )?segment st", "ST-segment elevation"),
    (r"sous-?\s?décalage (du )?segment st", "ST-segment depression"),
    (r"bloc de branche gauche", "left bundle branch block (LBBB)"),
    (r"bloc de branche droit", "right bundle branch block (RBBB)"),
    (r"bloc auriculo-?ventriculaire", "atrioventricular block"),
    (r"fibrillation (auriculaire|atriale)", "atrial fibrillation"),
    (r"syndrome coronarien aigu", "acute coronary syndrome"),
    (r"infarctus du myocarde", "myocardial infarction"),
    (r"hypertrophie ventriculaire gauche", "left ventricular hypertrophy"),
    (r"intervalle qt", "QT interval"),
    (r"complexe qrs", "QRS complex"),
    (r"dérivations?", "leads"),
    (r"anticoagulation", "anticoagulation"),
    (r"durée normale", "normal duration"),
    (r"critères", "criteria"),
    (r"\bBBG\b", "LBBB"), (r"\bBBD\b", "RBBB"), (r"\bFA\b", "atrial fibrillation"),
    (r"\bSCA\b", "acute coronary syndrome"), (r"\bHVG\b", "left ventricular hypertrophy"),
    (r"\bBAV\b", "atrioventricular block"),
]


def glossary_translate(text: str) -> str:
    out = text
    for pat, rep in GLOSSARY:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return re.sub(r"\((\w+)\)\s*\(\1\)", r"(\1)", out)  # évite "(LBBB) (LBBB)"


def _llm_translate(text: str) -> str:
    from openai import OpenAI
    from config import NVIDIA_LIGHT_MODEL as LLM_FAST_MODEL, NVIDIA_BASE_URL
    key = os.getenv("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY manquante")
    client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=key, timeout=30.0, max_retries=0)
    msgs = [
        {"role": "system", "content": (
            "Translate the French cardiology question into a concise English "
            "search query using standard ESC/AHA terminology (e.g. LBBB, ST-segment "
            "elevation). Keep numbers and units. Output only the query.")},
        {"role": "user", "content": text},
    ]
    r = client.chat.completions.create(
        model=LLM_FAST_MODEL, messages=msgs, temperature=0, max_tokens=400
    )
    out = (r.choices[0].message.content or "").strip().strip('"')
    if not out:
        raise RuntimeError("traduction vide")
    return out


def translate_for_guidelines(question: str, mode: str = None) -> str:
    if mode is None:
        from rag import rag_config
        mode = getattr(rag_config, "GUIDELINES_TRANSLATE_QUERY", "llm")
    if mode == "off":
        return question
    key = f"{mode}|{question}"
    with _lock:
        if key in _cache:
            return _cache[key]
    pre = glossary_translate(question)
    result = pre
    if mode == "llm":
        try:
            result = _llm_translate(pre)
        except Exception as e:
            print(f"[query_translation] LLM indisponible ({e}) -> glossaire seul")
    with _lock:
        _cache[key] = result
    return result