# agents/synthesizer_agent.py

from agents.base_agent import AgentBase


class SynthesizerAgent(AgentBase):
    """
    Agent de synthèse.
    Il fusionne les réponses des agents et résout les contradictions.
    """

    def synthesize(self, question: str, agent_outputs: dict, feedbacks: list[dict]) -> str:
        signal = agent_outputs.get("signal", "")
        literature = agent_outputs.get("literature", "")
        clinical = agent_outputs.get("clinical", "")
        code = agent_outputs.get("code", "")
        web = agent_outputs.get("web_search", "")

        # Allègement du prompt (Groq TPM 8000)
        signal, literature, clinical = signal[:3000], literature[:2000], clinical[:3500]
        code, web = code[:800], web[:800]
        latest = {f["agent"]: f for f in feedbacks}   # dernier verdict par agent
        feedbacks_txt = [
            {"agent": a, "verdict": f["verdict"], "failed": f.get("failed_criteria", [])}
            for a, f in latest.items()
        ]

        prompt = f'''
You are the final ECG multi-agent synthesizer.

Question: {question}

Agent outputs:
- Signal: {signal}
- Literature: {literature}
- Clinical: {clinical}
- Code: {code}
- Web: {web}

Critic feedback: {feedbacks_txt}

Generate a **concise, direct answer** that specifically addresses the user's question.
Start with the most important finding supported by the data.
Add a one-sentence safety disclaimer at the end.
Do not list sections like "Signal result", "RAG result", etc. Just provide a coherent answer.
Answer in the same language as the question.

EVIDENCE RULES:
- Report only what the agent outputs support. A model probability is a suggestion, never a diagnosis.
- Use model class names exactly as given. STTC means ST/T abnormality, NOT specifically ST elevation; Acute MI and Old MI are separate classes. Never rename a class into a more specific finding.
- Anything marked NOT MEASURED stays not measured.
- If model probabilities contradict each other or the case (e.g. high STTC with a very low Acute MI), state the contradiction instead of choosing one.
- Give the urgency from the Clinical output; if it is UNDETERMINED or absent, say so. Never default to Routine.
- If an agent's latest critic verdict is FAIL or ERROR, treat its content as unverified.

CRITICAL OUTPUT RULE: Produce exactly ONE final answer, written directly.
Do NOT draft multiple versions or alternatives. Do NOT show your reasoning,
planning, or intermediate attempts. Do NOT label or introduce any version
with headings such as "Concise answer", "Structured answer", "Final
version", "Ultra-concise version", "Simplified version", or similar — no
matter the language. Write only the final text itself, nothing before it
and nothing after it.
'''
        response = self._invoke([
    {"role": "system", "content": "You are the final ECG multi-agent synthesizer. Always respond entirely in the same language as the user's question — never mix languages. You output exactly one final answer with no drafts, no alternate versions, and no meta-labels like 'final version' or 'concise version'."},
    {"role": "user", "content": prompt}
])
        self.save_output(response)
        return response