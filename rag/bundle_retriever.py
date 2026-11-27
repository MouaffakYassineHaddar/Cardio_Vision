
from rag import rag_config
from rag.rag_core import RagRetriever


class BundleRetriever:
    def __init__(self, top_k: int = None, n_cases: int = None):
        self.top_k = top_k or rag_config.BUNDLE_TOP_K
        self.n_cases = (
            rag_config.BUNDLE_N_CASES if n_cases is None else n_cases
        )

        print(f"[BundleRetriever] Chargement du bundle : {rag_config.BUNDLE_DIR}")

        # Ne pas charger les anciens rerankers du bundle.
        self.rag = RagRetriever.from_dir(
            rag_config.BUNDLE_DIR,
            load_rerankers=False
        )

        # Récupérer la configuration de base sans ancien reranker.
        base_spec = self.rag.config["spec"]

        while base_spec["type"] == "rerank":
            base_spec = base_spec["base"]

        rr_name = getattr(rag_config, "BUNDLE_RERANKER", None)

        if rr_name:
            from sentence_transformers import CrossEncoder

            print(f"[BundleRetriever] Reranker activé : {rr_name}")

            self.rag.rerankers["rr"] = CrossEncoder(
                rr_name,
                max_length=512
            )

            self.rag.config["spec"] = {
                "type": "rerank",
                "base": base_spec,
                "reranker": "rr",
                "mode": "rrf",
                "candidate_k": getattr(
                    rag_config, "BUNDLE_RERANK_CANDIDATES", 30
                ),
            }
        else:
            # Aucun reranker pour bundle-base et bundle-tr.
            self.rag.config["spec"] = base_spec
            self.rag.rerankers.clear()

        print(
            f"[BundleRetriever] {len(self.rag.chunks)} chunks "
            f"| spec : {self.rag.config['spec']['type']}"
        )

    def _build_query(self, question: str) -> str:
        if not getattr(rag_config, "BUNDLE_LLM_TRANSLATE", False):
            return question

        try:
            from rag.query_translation import translate_for_guidelines

            en = translate_for_guidelines(question)

            if en and en.strip() != question.strip():
                return question + "\n" + en

        except Exception as e:
            print(f"[BundleRetriever] traduction ignorée ({e})")

        return question

    def retrieve(self, question: str) -> dict:
        if len(self.rag._rr_cache) > 5000:
            self.rag._rr_cache.clear()

        return self.rag.evidence(
            self._build_query(question),
            top_k=self.top_k,
            n_cases=self.n_cases
        )
