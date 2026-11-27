# tools/raw_signal_loader.py
#
# NOUVEAU FICHIER -- répond au problème identifié : l'interface Streamlit
# n'avait que 2 entrées (texte, image), donc signal_analysis.py /
# ecg_rules.py / rhythm_tool.py ne pouvaient JAMAIS analyser un vrai
# signal patient -- uniquement le fallback PTB-XL démo (record 0), qui
# n'a aucun rapport avec le cas décrit.
#
# Ce module permet à l'utilisateur d'uploader directement un signal ECG
# 1D (CSV), pour que le pipeline "feature extraction + règles + rythme"
# tourne enfin sur de vraies données.
#
# FORMAT CSV ATTENDU :
#   - une colonne par dérivation, ex: I,II,III,aVR,aVL,aVF,V1,V2,...,V6
#     (une seule colonne acceptée si une seule dérivation est disponible)
#   - une ligne d'en-tête avec le nom de chaque dérivation
#   - les valeurs en mV, une ligne = un échantillon
#
# La fréquence d'échantillonnage (fs) n'est PAS déductible d'un CSV brut
# -- elle doit être fournie séparément par l'utilisateur (cf. patch
# streamlit_app.py fourni à côté de ce fichier).

import io
from pathlib import Path

import pandas as pd


def load_uploaded_signal(csv_bytes: bytes, fs: int, filename: str = "uploaded_signal.csv") -> dict:
    '''
    Charge un signal ECG 1D uploadé par l'utilisateur et retourne un
    dictionnaire au MÊME FORMAT que ptbxl_loader.load_one_record(), pour
    rester compatible avec signal_analysis.extract_basic_features() sans
    aucune modification de ce dernier.
    '''

    if fs is None or fs <= 0:
        raise ValueError("La fréquence d'échantillonnage (fs) doit être un entier positif.")

    df = pd.read_csv(io.BytesIO(csv_bytes))

    if df.empty or df.shape[1] == 0:
        raise ValueError("Le fichier CSV ne contient aucune colonne exploitable.")

    # Ne garder que les colonnes numériques (ignore une éventuelle colonne
    # d'index ou de timestamp que l'utilisateur aurait laissée dans le CSV).
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] == 0:
        raise ValueError("Aucune colonne numérique détectée dans le CSV uploadé.")

    leads = list(numeric_df.columns)
    signal = numeric_df.to_numpy(dtype=float)

    if signal.shape[0] < 2:
        raise ValueError("Le signal uploadé contient trop peu d'échantillons pour être analysé.")

    return {
        "ecg_id": f"uploaded:{Path(filename).stem}",
        "record_path": filename,
        "signal": signal,
        "fs": int(fs),
        "leads": leads,
        "scp_codes": {},
        "age": None,
        "sex": None,
        "fold": None,
        "shape": signal.shape,
    }
