# agents/signal_agent.py (v2 -- corrige les problèmes identifiés)
#
# CHANGEMENTS PAR RAPPORT A LA VERSION PRECEDENTE :
#
# 1. Règles unifiées : toutes les branches appellent désormais
#    ecg_rules.apply_ecg_rules(...) avec le dictionnaire de features dont
#    elles disposent, au lieu que la branche "texte" ait ses propres
#    règles écrites en dur (dupliquées, incohérentes avec la branche
#    PTB-XL).
#
# 2. rhythm_tool reçoit maintenant le TEXTE CLINIQUE ORIGINAL (question)
#    comme rhythm_pattern, et pr_ms quand disponible -- au lieu du texte
#    généré par ecg_rules qui ne contenait jamais les mots-clés attendus
#    (branches FA/Mobitz/BAV complet étaient fonctionnellement mortes).
#
# 3. La branche PTB-XL n'utilise plus systématiquement load_one_record(0)
#    (record fixe, sans rapport avec le cas) : elle tente d'abord
#    load_record_by_keyword() avec des mots-clés extraits du texte
#    clinique, et ne retombe sur le record 0 que si aucun mot-clé
#    n'a matché (déjà le comportement interne de load_record_by_keyword).
#
# 4. NOUVELLE branche : signal 1D uploadé directement par l'utilisateur
#    (raw_signal_loader), pour que ecg_rules / signal_analysis /
#    rhythm_tool cessent d'être des outils orphelins que l'utilisateur ne
#    peut jamais déclencher volontairement.
#
# ORDRE DE PRIORITE DES BRANCHES (mutuellement exclusives, inchangé dans
# l'esprit : la source la plus fiable/directe gagne) :
#   image ECG uploadée > signal 1D uploadé > valeurs texte > PTB-XL démo
#
# INTEGRATION REQUISE (côté SharedMemory / orchestrator, non fournis
# dans ce lot de fichiers) : ajouter un mécanisme get_input_signal() /
# set_input_signal() symétrique à get_input_image()/set_input_image(),
# qui retourne (csv_bytes, fs, filename) ou (None, None, None). Voir la
# note d'intégration Streamlit fournie à côté de ce fichier.

import re
import shutil
import tempfile
from pathlib import Path

from agents.base_agent import AgentBase
from tools.ptbxl_loader import load_one_record, load_record_by_keyword
from tools.signal_analysis import extract_basic_features
from tools.ecg_rules import apply_ecg_rules
from tools.rhythm_tool import rhythm_tool
from tools.raw_signal_loader import load_uploaded_signal
from tools.image_classifier_tool import (
    load_model as load_image_classifier_model,
    classify_ecg_image,
)
from config import IMAGE_CLASSIFIER_MODEL_PATH, IMAGE_CLASSIFIER_CLASSES_PATH


def _parse_text_ecg_values(question: str) -> dict:
    """Extrait les valeurs ECG écrites en texte libre dans le cas clinique
    (FC, PR, QRS, QT/QTc, sus-décalage ST, ondes T négatives). Utilisé
    quand aucune image et aucun signal 1D ne sont fournis."""
    q = question.lower().replace(",", ".")
    values = {}

    def _find(pattern):
        m = re.search(pattern, q)
        return float(m.group(1)) if m else None

    values["hr_bpm"] = _find(r"(?:fc|fréquence cardiaque|heart rate)\D{0,15}(\d+(?:\.\d+)?)\s*bpm")
    values["pr_ms"] = _find(r"\bpr\D{0,10}(\d+(?:\.\d+)?)\s*ms")
    values["qrs_ms"] = _find(r"qrs\D{0,10}(\d+(?:\.\d+)?)\s*ms")
    values["qtc_ms"] = _find(r"qtc\D{0,10}(\d+(?:\.\d+)?)\s*ms")

    st_match = re.search(r"sus-d[ée]calage.{0,40}?(\d+(?:\.\d+)?)\s*mm", q)
    values["st_elevation_mm"] = float(st_match.group(1)) if st_match else None
    leads_match = re.search(r"(?:en|leads?)\s+([a-z0-9,\s\-àéf/]{2,40}?)(?:,|\.|$)", q[st_match.end():st_match.end() + 60]) if st_match else None
    values["st_leads"] = leads_match.group(1).strip() if leads_match else None

    values["t_wave_negative"] = "onde t négative" in q or "ondes t négatives" in q or "t wave negative" in q

    return {k: v for k, v in values.items() if v is not None and v is not False}


def _extract_case_keywords(question: str) -> list[str]:
    """NOUVEAU. Mots-clés simples pour orienter load_record_by_keyword()
    vers un enregistrement PTB-XL pertinent au cas décrit, plutôt que de
    toujours charger le record 0. Mapping volontairement simple et
    transparent (pas de NLP) -- à étoffer si besoin."""
    q = question.lower()
    mapping = {
        "infarctus": "MI", "ischémie": "ISC", "ischemie": "ISC",
        "fibrillation": "AFIB", "bloc": "CD", "hypertrophie": "HYP",
        "tachycardie": "STACH", "bradycardie": "SBRAD",
    }
    return [code for kw, code in mapping.items() if kw in q]


class SignalAgent(AgentBase):
    def __init__(self, agent_id: str, llm, memory):
        super().__init__(agent_id, llm, memory)
        self._img_clf_model, self._img_clf_classes = load_image_classifier_model(
            IMAGE_CLASSIFIER_MODEL_PATH, IMAGE_CLASSIFIER_CLASSES_PATH
        )

    def _save_patient_record(self, patient_id, record: dict):
        """Sauvegarde un enregistrement dans PatientMemory, avec des clés
        cohérentes avec ce que patient_memory.summary() lit réellement
        (qtc_ms, class) -- BUG CORRIGÉ : la version précédente sauvegardait
        toujours {"hr_bpm": ..., "rhythm": ...}, alors que summary() lit
        rec.get('qtc_ms') et rec.get('class'). L'alerte "QTc +30ms entre
        deux consultations" ne pouvait donc jamais se déclencher, quel que
        soit le patient. Ici, chaque branche fournit les clés qu'elle a
        réellement (hr_bpm/rhythm toujours ; qtc_ms seulement si connu ;
        class seulement pour le mode image).
        N'écrit rien si patient_id est None, pour ne jamais mélanger
        l'historique de patients différents sous un identifiant fabriqué.
        """
        if not patient_id or not hasattr(self.memory, "patient_memory"):
            return
        self.memory.patient_memory.save(patient_id, record)
        self.memory.write_fact("patient_id", patient_id, self.agent_id)

    def _analyze_uploaded_image(self, image_bytes: bytes, image_filename: str, patient_id=None) -> str:
        work_dir = None
        try:
            work_dir = Path(tempfile.mkdtemp(prefix="signal_agent_img_"))
            image_path = work_dir / (image_filename or "ecg_image.png")
            image_path.write_bytes(image_bytes)

            classif_result = classify_ecg_image(
                image_path=image_path,
                model=self._img_clf_model,
                classes=self._img_clf_classes,
            )

            self.memory.write_fact("ptbxl_available", False, self.agent_id)
            self.memory.write_fact("input_source", "uploaded_image_direct_classification", self.agent_id)
            self.memory.write_fact("classification_result", classif_result, self.agent_id)

            self._save_patient_record(patient_id, {
                "class": ", ".join(classif_result.get("predicted_classes") or []) or None,
            })

            return f'''
Uploaded ECG image analyzed (file: {image_filename or "unknown"}).

Pipeline: DIRECT image classification with the finetuned InceptionV3 model
(multi-label, PhysioNet Challenge 2024 dsail model) — no digitization step.

MODEL PREDICTION (image classifier output, NOT a diagnosis and NOT an ECG measurement; classes NORM/Acute MI/Old MI/STTC/CD/HYP/PAC/PVC/AFIB-AFL/TACHY/BRADY):
Predicted classes: {classif_result.get("predicted_classes")}
Probabilities: {classif_result.get("probabilities")}
Threshold used: {classif_result.get("threshold_used")}
Fallback used (no class above threshold): {classif_result.get("fallback_used")}

MEASURED ECG FEATURES: none. In this mode the following are NOT MEASURED:
rhythm, heart rate, RR regularity, P waves, PR, QRS, QT/QTc, ST, axis.
Only the image-level classification above exists. Flag low-quality/poorly
cropped images to the clinician rather than presenting results with high
confidence.
'''
        except Exception as e:
            self.memory.write_fact("ptbxl_available", False, self.agent_id)
            return f'''
An ECG image was uploaded, but classification failed.
Error: {e}
'''
        finally:
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)

    def _analyze_uploaded_signal(self, csv_bytes: bytes, fs: int, filename: str, question: str, patient_id=None) -> str:
        """NOUVELLE branche : signal 1D réel uploadé par l'utilisateur.
        Réutilise exactement le même pipeline que la branche PTB-XL
        (extract_basic_features + apply_ecg_rules + rhythm_tool), mais
        sur des données patient réelles au lieu d'un enregistrement
        de démonstration."""
        try:
            sample = load_uploaded_signal(csv_bytes, fs=fs, filename=filename)
            features = extract_basic_features(sample)
            rules = apply_ecg_rules(features)

            # rhythm_pattern = texte clinique original (pas les findings
            # d'ecg_rules) : c'est le texte qui a une chance de contenir
            # des mots-clés de rythme ("irrégulier", "sinusal", ...).
            rhythm_result = rhythm_tool(
                heart_rate_bpm=features.get("hr_bpm"),
                rhythm_pattern=question,
                pr_ms=features.get("pr_ms"),
            )

            self.memory.write_fact("ptbxl_available", False, self.agent_id)
            self.memory.write_fact("input_source", "uploaded_raw_signal", self.agent_id)
            self.memory.write_fact("signal_features", features, self.agent_id)
            self.memory.write_fact("ecg_rules_findings", rules, self.agent_id)
            self.memory.write_fact("rhythm_result", rhythm_result, self.agent_id)

            self._save_patient_record(patient_id, {
                "hr_bpm": features.get("hr_bpm"),
                "rhythm": rhythm_result.get("rhythm"),
                # qtc_ms non disponible : signal_analysis.py ne détecte pas
                # l'onde T / la fin du QT sur un signal brut, seul le texte
                # clinique peut fournir cette valeur aujourd'hui.
            })

            return f'''
Signal ECG 1D uploadé par l'utilisateur, analysé directement (fichier : {filename}).

Dérivations : {sample["leads"]}
Fréquence d'échantillonnage : {sample["fs"]} Hz
Durée : {features.get("duration_s")} s

Extracted features:
{features}

Rule-based findings:
{rules}

Rhythm (keyword match on the case text, NOT measured from the signal):
{rhythm_result}

Note: pas de classification CNN automatique dans ce mode (uniquement
disponible pour les images ECG). Ces résultats proviennent d'une vraie
analyse de signal patient, contrairement au mode démo PTB-XL.
'''
        except Exception as e:
            self.memory.write_fact("ptbxl_available", False, self.agent_id)
            return f'''
A raw ECG signal file was uploaded, but analysis failed.
Error: {e}
'''

    def run(self, question: str, context: str = "") -> str:
        messages = self.get_messages()

        image_bytes, image_filename = self.memory.get_input_image()

        # NOUVEAU : lecture d'un éventuel signal 1D uploadé. get_input_signal
        # doit être ajouté à SharedMemory, symétriquement à get_input_image
        # (voir note d'intégration Streamlit). hasattr() protège le code si
        # cette méthode n'a pas encore été ajoutée à memory.
        signal_bytes = signal_fs = signal_filename = None
        if hasattr(self.memory, "get_input_signal"):
            signal_bytes, signal_fs, signal_filename = self.memory.get_input_signal()

        # NOUVEAU : identifiant patient optionnel (voir shared_memory.py /
        # streamlit_app.py), pour activer le suivi longitudinal même en
        # mode texte/image/signal, où il n'existe pas d'ecg_id PTB-XL
        # naturel.
        patient_id = None
        if hasattr(self.memory, "get_input_patient_id"):
            patient_id = self.memory.get_input_patient_id()

        text_values = _parse_text_ecg_values(question)

        if image_bytes is not None:
            summary = self._analyze_uploaded_image(image_bytes, image_filename, patient_id=patient_id)

        elif signal_bytes is not None:
            summary = self._analyze_uploaded_signal(signal_bytes, signal_fs, signal_filename, question, patient_id=patient_id)

        elif text_values:
            self.memory.write_fact("ptbxl_available", False, self.agent_id)
            self.memory.write_fact("input_source", "text_reported_values", self.agent_id)
            self.memory.write_fact("signal_features", text_values, self.agent_id)

            # Règles unifiées : plus de logique en dur ici, on appelle le
            # même moteur que la branche PTB-XL.
            findings = apply_ecg_rules(text_values)

            rhythm_result = rhythm_tool(
                heart_rate_bpm=text_values.get("hr_bpm"),
                rhythm_pattern=question,
                pr_ms=text_values.get("pr_ms"),
            )
            self.memory.write_fact("rhythm_result", rhythm_result, self.agent_id)

            # NOUVEAU : seule branche où qtc_ms peut être réellement connu
            # -> seule branche où l'alerte "QTc +30ms" de PatientMemory a
            # une chance de recevoir des données exploitables.
            self._save_patient_record(patient_id, {
                "hr_bpm": text_values.get("hr_bpm"),
                "rhythm": rhythm_result.get("rhythm"),
                "qtc_ms": text_values.get("qtc_ms"),
            })

            summary = f'''
No raw ECG signal or image was provided — analysis based on the numeric
values reported in the clinical text (not a PTB-XL demo record).

REPORTED IN TEXT (stated by the clinician, not measured by this system):
{text_values}

Rule-based findings:
{findings}

Rhythm (keyword match on the case text, NOT measured from the signal):
{rhythm_result}

Note: no automated CNN/rule-based classification model is run here, since
no actual signal or image was analyzed — only the clinician-reported text
values above. Do not present a demo classification as if it came from
real signal analysis.
'''
        else:
            try:
                keywords = _extract_case_keywords(question)
                sample = load_record_by_keyword(keywords) if keywords else load_one_record(0)
                features = extract_basic_features(sample)
                rules = apply_ecg_rules(features)

                rhythm_result = rhythm_tool(
                    heart_rate_bpm=features.get("hr_bpm"),
                    rhythm_pattern=question,
                    pr_ms=features.get("pr_ms"),
                )

                self.memory.write_fact("ptbxl_available", True, self.agent_id)
                self.memory.write_fact("input_source", "ptbxl_demo_record", self.agent_id)
                self.memory.write_fact("signal_features", features, self.agent_id)
                self.memory.write_fact("ecg_rules_findings", rules, self.agent_id)
                self.memory.write_fact("rhythm_result", rhythm_result, self.agent_id)

                # Si un vrai patient_id a été fourni par l'utilisateur, on
                # l'utilise (cohérence avec les autres branches). Sinon on
                # retombe sur l'ecg_id du record démo, comme avant --
                # explicitement labellisé comme démo pour ne pas confondre
                # cet historique avec un vrai suivi patient.
                effective_patient_id = patient_id or f"ptbxl-demo:{sample['ecg_id']}"
                self._save_patient_record(effective_patient_id, {
                    "hr_bpm": features.get("hr_bpm"),
                    "rhythm": rhythm_result.get("rhythm"),
                    # qtc_ms non disponible ici non plus (pas de détection
                    # d'onde T dans signal_analysis.py).
                })

                match_note = (
                    f"Enregistrement choisi via mots-clés {keywords} extraits du cas."
                    if keywords else
                    "Aucun mot-clé clinique détecté dans le texte — enregistrement de démonstration par défaut utilisé."
                )

                summary = f'''
PTB-XL ECG loaded (DEMO MODE — {match_note})
ECG ID: {sample["ecg_id"]}
Shape: {sample["shape"]}
Sampling frequency: {sample["fs"]} Hz
Leads: {sample["leads"]}
Labels SCP: {sample["scp_codes"]}

Extracted features:
{features}

Rule-based findings:
{rules}

Rhythm (keyword match on the case text, NOT measured from the signal):
{rhythm_result}

Note: this is a PTB-XL demonstration record, matched by keyword when
possible but NOT guaranteed to correspond exactly to the clinical case
described. No CNN classification is performed in this demo mode
(automated classification is only available for uploaded ECG images).
Treat this branch as illustrative, not as a real analysis of the patient
described, unless a real signal/image was actually provided.
'''
            except Exception as e:
                self.memory.write_fact("ptbxl_available", False, self.agent_id)
                summary = f'''
PTB-XL not available or loading failed.
Error: {e}

Using demo mode. No real ECG signal was analyzed.
'''

        # Données réellement disponibles : lues par le CriticAgent (no_unsupported_claims)
        self.memory.write_fact("signal_evidence", summary, self.agent_id)

        prompt = f'''
You are an ECG signal analysis agent.

Question:
{question}

Messages received:
{messages}

Signal summary:
{summary}

STRICT RULES (anti-hallucination):
- Use ONLY information present in the Signal summary above. Rhythm, heart rate, RR regularity, P waves, PR, QRS, QT/QTc, ST and axis that are absent from the summary must be written "NOT MEASURED". Never infer, estimate or recall them.
- A classifier probability is a MODEL PREDICTION, not a measurement and not a diagnosis: write "the model suggests ...", never "the patient has ...".
- Values coming from the clinical text are "REPORTED IN TEXT", not measured by this system.
- If the summary contains no usable data, say so instead of describing a typical ECG.
- A rhythm line marked "keyword match" comes from the wording of the case text, not from the signal: report it as "suggested by the case text", never as measured.
- If the messages above contain Critic feedback, fix the listed points.
- Use model class names exactly as given. STTC means ST/T abnormality, NOT specifically ST elevation; Acute MI and Old MI are separate classes. Never rename a class into a more specific finding.

Explain:
1. What signal was analyzed
2. Main extracted features
3. Classification result and its confidence (if available)
4. Rhythm analysis result and its clinical significance (if available)
5. Possible limitations
6. What the ClinicalAgent should verify
'''

        response = self._invoke([
            {"role": "system", "content": "You are an ECG signal analysis agent."},
            {"role": "user", "content": prompt}
        ])

        if "ST elevation" in response or "STEMI" in response:
            self.send_message(
                "clinical_agent",
                "SignalAgent detected possible ST elevation/STEMI terminology. Please verify ESC STEMI criteria.",
                "request",
            )

        self.save_output(response)
        return response