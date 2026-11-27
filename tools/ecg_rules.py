# tools/ecg_rules.py
#
# Moteur de règles ECG UNIQUE, partagé par toutes les branches de
# SignalAgent (PTB-XL, texte libre, signal 1D uploadé).
#
# AVANT : deux jeux de règles séparés existaient --
#   - apply_ecg_rules() ici, utilisé uniquement par la branche PTB-XL
#     (testait seulement hr_bpm et snr_db)
#   - des règles écrites en dur dans signal_agent.py, utilisées uniquement
#     par la branche "texte libre" (testait qrs_ms/qtc_ms/st_elevation_mm/
#     t_wave_negative), qui n'appelaient PAS cette fonction.
# Résultat : un cas texte avec FC anormale n'était jamais vérifié, un
# enregistrement PTB-XL avec QRS large n'était jamais vérifié non plus --
# chaque branche était "aveugle" aux critères que l'autre vérifiait.
#
# MAINTENANT : une seule fonction, qui accepte un dictionnaire "features"
# générique. Chaque branche de SignalAgent lui passe ce qu'elle a
# (features PTB-XL, valeurs extraites du texte, ou features d'un signal
# 1D uploadé) et récupère TOUJOURS le même jeu complet de règles.
#
# Seuils indicatifs de manuel (QRS >=120ms, QTc >450ms, PR >200ms/<120ms,
# FC >100/<60 bpm) -- à valider/affiner avec une guideline précise (ex.
# ESC) si ce projet doit dépasser le stade démo. Non certifié dispositif
# médical, ne remplace pas un avis clinique.

def apply_ecg_rules(features: dict) -> list[str]:
    '''
    Applique des règles ECG simples et explicables sur un dictionnaire de
    features générique. Chaque clé est optionnelle : seules les règles
    dont la feature correspondante est présente sont évaluées.

    Clés reconnues (toutes optionnelles) :
        hr_bpm, snr_db, qrs_ms, pr_ms, qtc_ms,
        st_elevation_mm, st_leads, t_wave_negative
    '''

    findings = []

    hr = features.get("hr_bpm")
    if hr is not None:
        if hr > 100:
            findings.append(f"Tachycardie possible : fréquence = {hr} bpm (>100 bpm).")
        elif hr < 60:
            findings.append(f"Bradycardie possible : fréquence = {hr} bpm (<60 bpm).")
        else:
            findings.append(f"Fréquence cardiaque dans la plage normale : {hr} bpm.")

    snr = features.get("snr_db")
    if snr is not None:
        if snr < 5:
            findings.append(f"Signal bruité : SNR = {snr} dB (<5 dB, interpréter avec prudence).")
        else:
            findings.append(f"Qualité du signal acceptable : SNR = {snr} dB.")

    qrs = features.get("qrs_ms")
    if qrs is not None:
        if qrs >= 120:
            findings.append(
                f"QRS élargi ({qrs} ms, seuil normal <120 ms) — évoquer bloc de branche "
                "ou rythme d'origine ventriculaire."
            )
        else:
            findings.append(f"Durée QRS normale ({qrs} ms).")

    pr = features.get("pr_ms")
    if pr is not None:
        if pr > 200:
            findings.append(f"PR allongé ({pr} ms, >200 ms) — évoquer BAV du 1er degré.")
        elif pr < 120:
            findings.append(
                f"PR court ({pr} ms, <120 ms) — évoquer une pré-excitation "
                "(ex. syndrome de Wolff-Parkinson-White) si le contexte est évocateur."
            )
        else:
            findings.append(f"Intervalle PR normal ({pr} ms).")

    qtc = features.get("qtc_ms")
    if qtc is not None:
        if qtc > 450:
            findings.append(
                f"QTc allongé ({qtc} ms, seuil indicatif 450 ms) — risque de torsades de pointes."
            )
        else:
            findings.append(f"QTc dans la plage normale ({qtc} ms).")

    st_elev = features.get("st_elevation_mm")
    if st_elev:
        leads = features.get("st_leads") or "dérivations non précisées"
        findings.append(
            f"Sus-décalage du segment ST de {st_elev} mm en {leads} — évoquer un STEMI, "
            "vérifier les critères ESC applicables."
        )

    if features.get("t_wave_negative"):
        findings.append(
            "Ondes T négatives rapportées — évoquer une ischémie sous-épicardique "
            "ou un syndrome coronarien."
        )

    if not findings:
        findings.append("Aucune règle ECG applicable : aucune feature exploitable n'a été fournie.")

    return findings