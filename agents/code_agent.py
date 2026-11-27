# agents/code_agent.py

from .base_agent import AgentBase


class CodeAgent(AgentBase):
    """
    Agent code.
    Il propose du code PyTorch / traitement signal si la question demande de l'implémentation.
    """

    def run(self, question: str, context: str = "") -> str:
        signal_features = self.memory.get_fact("signal_features")

        prompt = f'''
You are a Python and PyTorch ECG engineer.

Question:
{question}

Signal features from SharedMemory:
{signal_features}

Generate a practical implementation plan.
If code is needed, provide clean PyTorch code for PTB-XL 5-class classification:
NORM, MI, STTC, CD, HYP.

Keep it concise but technically correct.
'''

        # MODIFICATION ICI : self.llm.invoke() → self._invoke()
        response = self._invoke([
            {"role": "system", "content": "You are a Python and PyTorch ECG engineer."},
            {"role": "user", "content": prompt}
        ])

        if "CNN" in response.upper():
            self.memory.write_fact("suggested_model", "1D-CNN", self.agent_id)

        self.save_output(response)
        return response