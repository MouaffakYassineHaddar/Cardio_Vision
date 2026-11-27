# tools/rhythm_tool.py (v2 -- correction de la logique "morte")
#
# PROBLÈME CORRIGÉ : dans la version précédente, rhythm_pattern était
# construit à partir du texte produit par apply_ecg_rules() (ex.
# "tachycardie possible : ... fréquence cardiaque dans la plage normale
# ..."), qui ne contient JAMAIS de mots comme "wenckebach", "dissociation"
# ou "irregular". Résultat : les branches FA / Mobitz I / Mobitz II / BAV
# complet ne pouvaient jamais se déclencher en pratique -- seul le
# fallback sur la fréquence cardiaque fonctionnait réellement.
#
# CORRECTION : SignalAgent doit maintenant passer le TEXTE CLINIQUE
# ORIGINAL (la question posée par l'utilisateur) comme rhythm_pattern,
# et non plus les findings d'ecg_rules. C'est le texte clinique qui a des
# chances de contenir des descriptions de rythme ("rythme sinusal",
# "irrégulier", "fibrillation auriculaire", ...), pas les règles.
#
# Mots-clés français ajoutés en plus des anglais (le cas clinique de
# l'interface Streamlit est rédigé en français).
#
# pr_ms est maintenant réellement utilisé (détection de BAV du 1er degré),
# alors qu'il était présent dans la signature sans jamais être lu.

from typing import Optional


def rhythm_tool(
    heart_rate_bpm: Optional[float],
    rhythm_pattern: str = "",
    pr_ms: Optional[float] = None,
) -> dict:
    p = rhythm_pattern.lower()
    rhythm, severity, action = "Indéterminé", "NORMAL", "Surveillance standard"

    if any(k in p for k in [
        "no p wave", "irregular", "irrégulier", "irreguliere",
        "fibrillation auriculaire", "afib", "afib/afl",
    ]):
        rhythm, severity, action = (
            "Fibrillation Auriculaire (suspectée)",
            "ANORMAL",
            "Évaluer score CHA2DS2-VASc, avis cardiologique",
        )
    elif any(k in p for k in [
        "progressively lengthens", "wenckebach", "mobitz i", "mobitz 1",
        "allongement progressif",
    ]):
        rhythm, severity, action = (
            "BAV Mobitz I (Wenckebach)",
            "ANORMAL",
            "Surveillance, rarement symptomatique",
        )
    elif ("fixed pr" in p and "dropped" in p) or "mobitz ii" in p or "mobitz 2" in p:
        rhythm, severity, action = (
            "BAV Mobitz II",
            "ANORMAL",
            "Risque d'évolution vers BAV complet — avis rythmologie",
        )
    elif any(k in p for k in [
        "dissociation", "complete block", "bav complet", "bloc complet",
        "3e degré", "troisieme degre", "troisième degré",
    ]):
        rhythm, severity, action = (
            "BAV complet (3e degré)",
            "CRITIQUE",
            "Urgence — pacemaker souvent nécessaire",
        )
    elif pr_ms is not None and pr_ms > 200:
        # NOUVEAU : pr_ms était ignoré auparavant. C'est la seule règle du
        # fichier qui s'appuie sur une vraie valeur numérique plutôt que
        # sur un mot-clé texte -- donc la plus fiable des cinq.
        rhythm, severity, action = (
            "BAV du 1er degré (PR allongé)",
            "ANORMAL",
            "Surveillance, rarement symptomatique isolément",
        )
    elif ("sinus" in p or "sinusal" in p) and "normal" in p:
        rhythm, severity, action = ("Rythme sinusal normal", "NORMAL", "Aucune action requise")
    elif heart_rate_bpm is not None and heart_rate_bpm > 100:
        rhythm, severity, action = ("Tachycardie non spécifiée", "ANORMAL", "Caractériser le rythme")
    elif heart_rate_bpm is not None and heart_rate_bpm < 60:
        rhythm, severity, action = ("Bradycardie non spécifiée", "ANORMAL", "Caractériser le rythme")

    return {"rhythm": rhythm, "severity": severity, "action": action}