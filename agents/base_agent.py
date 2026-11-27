# agents/base_agent.py

class AgentBase:
    def __init__(self, agent_id: str, llm, memory):
        self.agent_id = agent_id
        self.llm = llm  # Peut être ChatGroq OU dict NVIDIA
        self.memory = memory

    def _invoke(self, messages):
        """Appelle le LLM (Groq ou NVIDIA)"""
        from orchestrator.graph import invoke_llm

        # CHANGEMENT : on dérive un nom d'agent "court" (signal, clinical,
        # critic, synthesizer...) depuis agent_id (ex: "clinical_agent" ->
        # "clinical") pour permettre à invoke_llm() de choisir le bon modèle
        # Groq de fallback (fort pour les agents critiques, léger sinon) et
        # d'annoter les messages d'erreur avec la bonne source.
        short_name = self.agent_id.replace("_agent", "")

        response = invoke_llm(self.llm, messages, agent_name=short_name)
        # Garde-fou : ne jamais renvoyer None (timeout/erreur absorbée).
        if response is None:
            return f"[ERREUR LLM] Aucune réponse reçue du modèle pour l'agent {self.agent_id}."
        return response

    def get_messages(self):
        return self.memory.get_messages(self.agent_id)

    def send_message(self, to_agent: str, content: str, msg_type: str = "request"):
        self.memory.post_message(self.agent_id, to_agent, content, msg_type)

    def read_output(self, agent_id: str) -> str:
        return self.memory.get_output(agent_id)

    def save_output(self, output: str):
        self.memory.save_output(self.agent_id, output)
        self.memory.add_context(self.agent_id, output[:600])

    def run(self, question: str, context: str = "") -> str:
        raise NotImplementedError