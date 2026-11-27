# tools/web_search.py
from langchain_community.tools import DuckDuckGoSearchRun
from typing import Optional

class WebSearchTool:
    """
    Outil de recherche web utilisant DuckDuckGo.
    """
    def __init__(self):
        self.search_engine = DuckDuckGoSearchRun()

    def search(self, query: str, max_results: int = 5) -> str:
        """
        Effectue une recherche et retourne les résultats bruts.
        """
        try:
            raw = self.search_engine.run(query)
            # On peut tronquer pour éviter les longs textes
            return raw[:4000]
        except Exception as e:
            return f"Erreur de recherche web : {e}"