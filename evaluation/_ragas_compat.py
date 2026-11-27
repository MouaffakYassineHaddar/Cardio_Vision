# evaluation/_ragas_compat.py
"""
Contournement du bug ragas <-> langchain-community :
ragas/llms/base.py fait `from langchain_community.chat_models.vertexai import
ChatVertexAI`, un sous-module supprimé dans les versions récentes de
langchain-community (ChatVertexAI a été déplacé vers langchain-google-vertexai).

On ne s'en sert pas ici (LLM = NVIDIA via ragas.llms.llm_factory), donc on
fournit un stub pour satisfaire l'import sans installer/downgrader quoi que
ce soit.

IMPORTANT : ce module doit être importé AVANT tout `import ragas` /
`from ragas...` (peu importe où), sinon le patch arrive trop tard.
"""
import os
import sys
import types


def patch_gitpython_missing_git() -> None:
    """
    ragas importe GitPython (ragas/experiment.py) pour une fonctionnalité de
    tracking d'expériences qu'on n'utilise pas. GitPython plante à l'import
    si l'exécutable `git` n'est pas trouvable (courant sur Windows si Git
    n'est pas installé / pas dans le PATH). On le fait taire plutôt que de
    lever une exception.
    """
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")


def patch_langchain_community_vertexai() -> None:
    module_name = "langchain_community.chat_models.vertexai"

    if module_name in sys.modules:
        return  # déjà patché (ou déjà présent nativement)

    try:
        import langchain_community.chat_models as cm
    except Exception:
        # Si même langchain_community.chat_models n'est pas importable,
        # ragas échouera de toute façon plus loin pour une autre raison.
        return

    stub = types.ModuleType(module_name)

    class ChatVertexAI:  # stub non fonctionnel, juste pour satisfaire l'import
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "ChatVertexAI indisponible : stub de compatibilité ragas / "
                "langchain-community (Vertex AI n'est pas utilisé dans ce projet)."
            )

    stub.ChatVertexAI = ChatVertexAI
    sys.modules[module_name] = stub
    cm.vertexai = stub  # au cas où quelque chose fait getattr(chat_models, "vertexai")


# Les patches s'appliquent dès l'import de ce fichier
patch_gitpython_missing_git()
patch_langchain_community_vertexai()