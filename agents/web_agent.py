# agents/web_agent.py (ou web_search_agent.py)
from agents.base_agent import AgentBase
from tools.academic_search import pubmed_search, arxiv_search, doaj_search

class WebSearchAgent(AgentBase):
    def run(self, question: str, context: str = "") -> str:
        # Utiliser PubMed par défaut, puis arXiv, DOAJ, DuckDuckGo en fallback
        sources = [
            ("PubMed", pubmed_search),
            ("arXiv", arxiv_search),
            ("DOAJ", doaj_search)
        ]
        results = []
        for name, func in sources:
            try:
                titles = func(question)
                if titles:
                    results.append(f"[{name}] " + "; ".join(titles))
                    break  # on s'arrête au premier qui donne des résultats
            except Exception:
                continue
        if not results:
            # fallback DuckDuckGo
            from tools.web_search import WebSearchTool
            web = WebSearchTool()
            raw = web.search(question)
            results.append(f"[DuckDuckGo] {raw[:500]}")

        # Appeler le LLM pour synthétiser
        prompt = f"Résume les informations suivantes pour répondre à la question : {question}\n\n{chr(10).join(results)}"
        response = self._invoke([{"role": "user", "content": prompt}])
        self.save_output(response)
        return response