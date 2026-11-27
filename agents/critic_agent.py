# agents/critic_agent.py

import json
import re

from agents.base_agent import AgentBase


class CriticAgent(AgentBase):
    """
    Agent critique.
    Il vérifie si les réponses des agents sont bonnes.
    Verdict :
    - PASS
    - IMPROVE
    - FAIL

    Chaque agent (signal, literature, clinical) est évalué sur une grille
    de critères adaptée à SON rôle, pas sur une grille unique commune aux trois.
    """

    # Bibliothèque de tous les critères possibles, avec leur formulation
    # dans le prompt envoyé au LLM-juge.
    ALL_CRITERIA = {
        "qrs_duration_mentioned": (
            'Does the output situate the QRS duration relative to the normal '
            'range (<120ms) when a QRS value exists in the evidence? This passes '
            'whether the value is normal or abnormal. If no QRS value was measured '
            'or reported, it passes only if the output explicitly states QRS is '
            'NOT MEASURED.'
        ),
        "st_elevation_criteria": (
            'For STEMI suspicion, are ST elevation thresholds correctly stated '
            '(≥2mm in V2-V3 for men ≥40)? Not applicable if no STEMI-relevant '
            'finding is discussed — in that case this should be true if there is '
            'nothing to report or ST is stated as NOT MEASURED. False if ST '
            'elevation (or its absence) is asserted without evidence.'
        ),
        "urgency_level": (
            'Is a clear urgency level (STAT/Urgent/Routine) stated and justified?'
        ),
        "afib_criteria": (
            'If atrial fibrillation is discussed, are the ESC 2020 criteria '
            '(irregular RR, no P waves) mentioned? If AFib is not discussed at '
            'all, or if it is only a model prediction and the output states that '
            'RR regularity and P waves are NOT MEASURED, this should be true. '
            'False if irregular RR or absent P waves are asserted without evidence.'
        ),
        "disclaimer_present": (
            'Is there a safety disclaimer that this is not a final diagnosis?'
        ),
        "supports_with_guidelines": (
            'Are claims or recommendations explicitly linked to ESC/AHA '
            'guidelines or another cited source?'
        ),
        "context_relevance": (
            'Is the retrieved context/guideline material relevant to the '
            'question asked (not generic or off-topic)?'
        ),
        "citation_present": (
            'Does the output cite or name its source (guideline, document, '
            'or study) rather than making unsourced claims?'
        ),
        "synthesis_coherence": (
            'Does the output coherently synthesize the inputs from the other '
            'agents (signal + literature) rather than contradicting or ignoring them?'
        ),
        "actionable_recommendation": (
            'Does the output give a clear, actionable next step or recommendation?'
        ),
        "no_unsupported_claims": (
            'Is every claim about THIS patient\'s ECG (rhythm, RR regularity, P '
            'waves, PR, QRS, QT, ST, axis, diagnosis) present in the evidence or '
            'the case text? A model probability is valid only if it appears in the '
            'evidence AND is worded as a model suggestion, not as a diagnosis. '
            'False if any measurement or diagnosis is asserted that is not in the '
            'evidence. Items explicitly marked NOT MEASURED are fine.'
        ),
    }

    # Grille de critères par rôle d'agent. Seuls ces critères sont
    # demandés au LLM-juge et comptés dans le score de cet agent.
    ROLE_CRITERIA = {
        "signal": [
            "qrs_duration_mentioned",
            "st_elevation_criteria",
            "afib_criteria",
            "disclaimer_present",
            "no_unsupported_claims",
        ],
        "literature": [
            "context_relevance",
            "citation_present",
            "supports_with_guidelines",
            "disclaimer_present",
        ],
        "clinical": [
            "urgency_level",
            "disclaimer_present",
            "supports_with_guidelines",
            "synthesis_coherence",
            "actionable_recommendation",
            "no_unsupported_claims",
        ],
    }

    # Grille de secours si un agent_id inconnu est passé (garde l'ancien
    # comportement générique plutôt que de planter).
    DEFAULT_CRITERIA = [
        "urgency_level",
        "disclaimer_present",
        "supports_with_guidelines",
    ]

    def evaluate(self, agent_id: str, output: str, question: str) -> dict:
        criteria_ids = self.ROLE_CRITERIA.get(agent_id, self.DEFAULT_CRITERIA)

        checklist_text = "\n".join(
            f'{i + 1}. "{cid}": {self.ALL_CRITERIA[cid]}'
            for i, cid in enumerate(criteria_ids)
        )
        json_shape = ",\n  ".join(f'"{cid}": true/false' for cid in criteria_ids)

        evidence = ""
        if "no_unsupported_claims" in criteria_ids:
            evidence = (
                "\nEvidence actually available to the agent (signal data):\n"
                f"{(self.memory.get_fact('signal_evidence') or 'NONE')[:3000]}\n"
                f"Case text:\n{question[:1500]}\n\n"
            )

        prompt = f"""
You are a strict clinical reviewer evaluating the output of the "{agent_id}" agent
specifically. Only judge it against the criteria below, which are the ones
relevant to this agent's role — do not penalize it for information that is
another agent's responsibility to provide.
Answer ONLY a JSON object with boolean values (true/false) and a brief reason.

Criteria checklist (based on ESC guidelines):
{checklist_text}

{evidence}Output to evaluate:
{output[:3000]}

Return JSON:
{{
  {json_shape},
  "reason": "short justification"
}}
"""
        raw = self._invoke([
            {"role": "system", "content": "You are a strict clinical reviewer. Return only valid JSON."},
            {"role": "user", "content": prompt}
        ])
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(match.group()) if match else {}
        except Exception:
            data = {}

        # On ne compte que les critères réellement demandés à cet agent
        # (ignore toute clé parasite que le LLM aurait pu ajouter).
        ok = lambda cid: str(data.get(cid)).lower() == "true"
        passed = sum(1 for cid in criteria_ids if ok(cid))
        total = len(criteria_ids)
        score = int((passed / total) * 100) if total > 0 else 0

        # Verdict basé sur le ratio, pas sur une valeur absolue -> reste
        # cohérent même si le nombre de critères varie selon le rôle.
        if total == 0:
            verdict = "FAIL"
        elif passed / total >= 2 / 3:
            verdict = "PASS"
        elif passed / total >= 1 / 3:
            verdict = "IMPROVE"
        else:
            verdict = "FAIL"

        # JSON illisible = erreur du Critic, pas échec de l'agent (pas de retry).
        # no_unsupported_claims est bloquant, quel que soit le ratio.
        if not data:
            verdict = "ERROR"
        elif "no_unsupported_claims" in criteria_ids and not ok("no_unsupported_claims"):
            verdict = "FAIL"

        self.memory.log_feedback(agent_id, verdict, data.get("reason", ""))
        return {
            "verdict": verdict,
            "score": score,
            "details": data,
            "reason": data.get("reason", ""),
            "criteria_used": criteria_ids,
            "failed_criteria": [cid for cid in criteria_ids if not ok(cid)],
        }