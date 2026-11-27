import time
from rag import rag_config
from rag.retriever_manager import get_bundle_retriever, reset_retrievers_for_tests

rag_config.RAG_MODE = "bundle"
Q = ["Quels sont les critères ECG d'un bloc de branche gauche ?",
     "Patient : fréquence 110 bpm, PR 220 ms, QRS 130 ms. Que décrit l'ECG ?",
     "Quelle est la recette de la tarte aux pommes ?"]

VARIANTES = [
    ("bundle",           None,                     False),
    ("bundle+rerank",    "BAAI/bge-reranker-base", False),
    ("bundle+llm",       None,                     True),
    ("bundle+rerank+llm","BAAI/bge-reranker-base", True),
]

for name, rr, tr in VARIANTES:
    rag_config.BUNDLE_RERANKER = rr
    rag_config.BUNDLE_LLM_TRANSLATE = tr
    reset_retrievers_for_tests()
    r = get_bundle_retriever()
    r.retrieve(Q[0])                      # warmup
    print("\n=====", name)
    for q in Q:
        t = time.time(); pkg = r.retrieve(q); dt = time.time() - t
        print(f"  {dt:5.2f}s [{pkg['status']}] {q[:45]}")
        for e in pkg["evidence"][:3]:
            print(f"      {e['citation']} {e['source'][:30]} p.{e['page']}")