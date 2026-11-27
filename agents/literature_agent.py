## agents/literature_agent.py

from agents.base_agent import AgentBase
from rag.rag_context import build_rag_context
from tools.web_search import WebSearchTool


class LiteratureAgent(AgentBase):
    def __init__(self, agent_id: str, llm, memory):
        super().__init__(agent_id, llm, memory)


        self.web_tool = WebSearchTool()

    def _get_rag_context(self, query: str):
        """Construit le contexte RAG selon RAG_MODE, avec troncature
        (cf. rag/rag_context.py), et retourne aussi le nb de docs trouvés
        (utilisé plus bas pour déterminer literature_source)."""
        return build_rag_context(query, self.memory)

    def run(self, question: str, context: str = "") -> str:
        messages = self.get_messages()

        extra_queries = [msg["content"] for msg in messages if msg["type"] != "feedback"]
        feedback_text = "\n".join(msg["content"] for msg in messages if msg["type"] == "feedback")
        query = question
        if extra_queries:
            query += "\n" + "\n".join(extra_queries)

        # 1. RAG (guidelines / reports / both selon RAG_MODE)
        rag_context, n_docs_found = self._get_rag_context(query)

        # 2. Recherche web complémentaire (si la question contient "recent" ou "latest")
        web_context = ""
        used_web = (
            "recent" in question.lower()
            or "latest" in question.lower()
            or "2024" in question
            or "2025" in question
        )
        if used_web:
            web_result = self.web_tool.search(query + " ECG cardiology")
            web_context = f"\n\nRésultats web récents :\n{web_result}"

        # Challenge D : trace la source réellement utilisée pour ce run,
        # pour permettre à literature_cascade_benchmark.py de compter les
        # déclenchements rag_only / rag_plus_web / web_fallback_no_rag.
        if used_web and n_docs_found > 0:
            literature_source = "rag_plus_web"
        elif used_web and n_docs_found == 0:
            literature_source = "web_fallback_no_rag"
        else:
            literature_source = "rag_only"
        self.memory.write_fact("literature_source", literature_source, self.agent_id)

        prompt = f'''
You are a medical literature agent specialized in ECG and cardiology.

Use the retrieved context and, if available, recent web results.
If information is missing, say it is missing.

Question:
{question}

Critic feedback to address (if any):
{feedback_text}

Retrieved context from RAG:
{rag_context}

{web_context}

Answer with:
1. Key literature findings (from RAG and web)
2. Sources/pages if available
3. Missing information
'''

        response = self._invoke([
            {"role": "system", "content": "You are a medical literature agent specialized in ECG and cardiology."},
            {"role": "user", "content": prompt}
        ])

        self.memory.write_fact("literature_done", True, self.agent_id)
        self.save_output(response)

        return response