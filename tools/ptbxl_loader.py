import ast
from pathlib import Path

import pandas as pd
import wfdb

from config import PTBXL_DIR, PTBXL_CSV, USE_RECORDS


def check_ptbxl_available() -> bool:
    '''
    Vérifie que PTB-XL existe bien dans data/ptb-xl.
    '''

    if not PTBXL_DIR.exists():
        raise FileNotFoundError(f"Dossier PTB-XL introuvable : {PTBXL_DIR}")

    if not PTBXL_CSV.exists():
        raise FileNotFoundError(f"Fichier introuvable : {PTBXL_CSV}")

    records_dir = PTBXL_DIR / USE_RECORDS

    if not records_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {records_dir}")

    return True


def load_ptbxl_metadata() -> pd.DataFrame:
    '''
    Charge ptbxl_database.csv.
    Ce fichier contient :
    - ecg_id
    - filename_lr / filename_hr
    - scp_codes
    - âge, sexe
    - strat_fold
    '''

    check_ptbxl_available()

    df = pd.read_csv(PTBXL_CSV)
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    return df


def get_record_path(row) -> str:
    '''
    Retourne le chemin WFDB sans extension.
    wfdb.rdrecord attend un chemin sans .hea et sans .dat.
    '''

    if USE_RECORDS == "records100":
        relative_path = row["filename_lr"]
    else:
        relative_path = row["filename_hr"]

    return str(PTBXL_DIR / relative_path)


def load_one_record(index: int = 0) -> dict:
    '''
    Charge un ECG PTB-XL.
    '''

    df = load_ptbxl_metadata()
    row = df.iloc[index]

    record_path = get_record_path(row)
    record = wfdb.rdrecord(record_path)

    signal = record.p_signal

    return {
        "ecg_id": int(row["ecg_id"]),
        "record_path": record_path,
        "signal": signal,
        "fs": int(record.fs),
        "leads": list(record.sig_name),
        "scp_codes": row["scp_codes"],
        "age": row.get("age", None),
        "sex": row.get("sex", None),
        "fold": row.get("strat_fold", None),
        "shape": signal.shape,
    }
def load_record_by_keyword(keywords: list[str]) -> dict:
    df = load_ptbxl_metadata()
    # Parcourir les enregistrements pour trouver un label correspondant aux mots-clés
    for idx, row in df.iterrows():
        codes = row["scp_codes"]
        for kw in keywords:
            if any(kw.lower() in code.lower() for code in codes.keys()):
                return load_one_record(idx)
    # Fallback : premier enregistrement
    return load_one_record(0)

if __name__ == "__main__":
    sample = load_one_record(0)

    print("PTB-XL chargé avec succès")
    print("ECG ID :", sample["ecg_id"])
    print("Path :", sample["record_path"])
    print("Shape :", sample["shape"])
    print("FS :", sample["fs"])
    print("Leads :", sample["leads"])
    print("Labels :", sample["scp_codes"])
