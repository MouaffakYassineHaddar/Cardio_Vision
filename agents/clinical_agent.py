# agents/clinical_agent.py

from .base_agent import AgentBase
from rag.rag_context import build_rag_context


class ClinicalAgent(AgentBase):
    def __init__(self, agent_id: str, llm, memory):
        super().__init__(agent_id, llm, memory)
       

    def _get_rag_context(self, question: str) -> str:
        """Construit le contexte RAG selon RAG_MODE (guidelines et/ou
        reports), avec troncature pour éviter les prompts trop longs
        (cf. rag/rag_context.py et rag/rag_config.py)."""
        context, _n_docs_found = build_rag_context(
            question,
            self.memory,
            guidelines_query_prefix="ESC ECG diagnosis ",
        )
        return context

    def run(self, question: str, context: str = "") -> str:
        messages = self.get_messages()
        messages_text = "\n".join(m["content"] for m in messages) or "None"
        signal_output = self.read_output("signal_agent")
        literature_output = self.read_output("literature_agent")

        guidelines_context = self._get_rag_context(question)

        # Challenge C : historique inter-consultations du patient (si un
        # ecg_id a été identifié par SignalAgent dans ce run).
        patient_history = "Aucun historique patient disponible."
        patient_id = self.memory.get_fact("patient_id")
        if patient_id and hasattr(self.memory, "patient_memory"):
            patient_history = self.memory.patient_memory.summary(patient_id)

        prompt = f"""
You are a cardiology clinical agent.

Question: {question}

SignalAgent output: {signal_output}
LiteratureAgent output: {literature_output}
Guidelines context: {guidelines_context}

Patient history (previous consultations, Challenge C):
{patient_history}

Messages from other agents / Critic feedback to address (if any):
{messages_text}

RULES:
- Distinguish MODEL PREDICTION (classifier output, not a diagnosis), MEASURED or REPORTED ECG data, and DIAGNOSIS. Never turn a model probability into a diagnosis: write "the model suggests ...".
- Anything marked NOT MEASURED stays not measured: do not assume rhythm, RR regularity, P waves, PR, QRS, QT or ST.
- If the data are insufficient to support a diagnosis, answer UNDETERMINED and list what is missing. Do NOT conclude "Routine" in that case: urgency is UNDETERMINED (physician review required).
- Use model class names exactly as given. STTC means ST/T abnormality, NOT specifically ST elevation; Acute MI and Old MI are separate classes. Never rename a class into a more specific finding.

Give:
1. Diagnostic impression (a diagnosis ONLY if supported by the data, otherwise UNDETERMINED) and applicable ECG criteria
2. Urgency level: STAT / Urgent / Routine, or UNDETERMINED if the data are insufficient
3. What is supported by guidelines
4. Whether the patient history reveals a concerning trend (e.g. changing classification, worsening rhythm)
5. What requires physician validation
6. Safety disclaimer
"""

        response = self._invoke([
            {"role": "system", "content": "You are a cardiology clinical agent."},
            {"role": "user", "content": prompt}
        ])

        if "STAT" in response.upper() or "STEMI" in response.upper():
            self.memory.write_fact("clinical_urgency", "STAT_OR_URGENT", self.agent_id)

        self.save_output(response)
        return response