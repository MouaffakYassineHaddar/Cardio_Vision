# rag/retriever_manager.py
#
# NOUVEAU FICHIER.
#
# Problème résolu : ClinicalAgent et LiteratureAgent instanciaient chacun
# LEUR PROPRE MedicalRetriever et ClinicalReportsRetriever dans __init__.
# Résultat au démarrage de l'orchestrateur, en RAG_MODE="both" :
#   - 2x chargement de intfloat/multilingual-e5-large (guidelines)
#   - 2x chargement de intfloat/multilingual-e5-large (reports)
#   - 2x chargement de BAAI/bge-reranker-base
#   - 2x connexion ChromaDB (guidelines + reports)
# Ces modèles sont identiques d'un agent à l'autre : rien ne justifie de
# les charger deux fois. C'est du temps de démarrage et de la mémoire
# gaspillés pour rien.
#
# Ce module fournit un singleton paresseux et thread-safe par type de
# retriever : le premier agent qui en a besoin déclenche le chargement,
# tous les suivants réutilisent la même instance déjà chargée.
#
# Usage (dans un agent) :
#   from rag.retriever_manager import get_guidelines_retriever, get_reports_retriever
#   self.guidelines_retriever = get_guidelines_retriever()
#   self.reports_retriever = get_reports_retriever()
# Chacune de ces fonctions renvoie None si RAG_MODE ne concerne pas cette
# source (comportement identique à l'ancien code des agents).
#
# CORRECTIF IMPORTANT (suite à l'analyse du rapport de comparaison BOTH vs
# REPORTS) : la première version de ce fichier faisait
# `from rag.rag_config import RAG_MODE`, qui COPIE la valeur au moment de
# l'import. Si un script de benchmark enchaîne plusieurs runs dans le même
# process Python en modifiant rag_config.RAG_MODE entre chaque run (ex:
# "both" puis "reports"), ce module reste en cache dans sys.modules et son
# RAG_MODE local ne se met JAMAIS à jour -> un run nominalement "reports"
# peut silencieusement continuer à charger/retourner le retriever
# guidelines chargé lors du run "both" précédent. C'est très probablement
# la cause du run "REPORTS #2" qui affichait Precision@5/MRR (métriques
# normalement impossibles en mode "reports" pur, cf. rapport section 3.4)
# — signe que le retriever guidelines était en réalité encore actif.
#
# Fix : on importe le MODULE (pas la valeur), et on relit
# rag_config.RAG_MODE à chaque appel, pour toujours refléter l'état
# courant même si un autre run a modifié la config entre-temps.

import threading

from rag import rag_config

_lock = threading.Lock()
_guidelines_retriever = None
_reports_retriever = None
_bundle_retriever = None


def get_guidelines_retriever():
    """Retourne l'instance partagée de MedicalRetriever (guidelines ESC/AHA),
    ou None si RAG_MODE ne l'inclut pas. Chargée une seule fois au total,
    quel que soit le nombre d'agents qui l'utilisent. Relit rag_config.RAG_MODE
    à chaque appel (voir note ci-dessus) pour ne jamais servir un mode
    obsolète."""
    global _guidelines_retriever

    if rag_config.RAG_MODE not in ("guidelines", "both"):
        return None

    if _guidelines_retriever is None:
        with _lock:
            # Double vérification : un autre thread a pu charger le
            # retriever pendant qu'on attendait le verrou.
            if _guidelines_retriever is None:
                from rag.retriever import MedicalRetriever
                print("[retriever_manager] Chargement du retriever guidelines (une seule fois, partagé entre agents)...")
                _guidelines_retriever = MedicalRetriever(k=5)

    return _guidelines_retriever


def get_reports_retriever():
    """Retourne l'instance partagée de ClinicalReportsRetriever (cas
    cliniques PTB-XL), ou None si RAG_MODE ne l'inclut pas. Charge le
    modèle d'embedding + le reranker une seule fois au total."""
    global _reports_retriever

    if rag_config.RAG_MODE not in ("reports", "both"):
        return None

    if _reports_retriever is None:
        with _lock:
            if _reports_retriever is None:
                from rag.reports_retriever import ClinicalReportsRetriever
                print("[retriever_manager] Chargement du retriever reports (une seule fois, partagé entre agents)...")
                _reports_retriever = ClinicalReportsRetriever(k=5)

    return _reports_retriever


def get_bundle_retriever():
    """Retourne l'instance partagée du retriever bundle (BM25 + multilingual-e5),
    ou None si RAG_MODE != "bundle". Chargée une seule fois, partagée entre agents.
    Relit rag_config.RAG_MODE à chaque appel (voir note ci-dessus)."""
    global _bundle_retriever

    if rag_config.RAG_MODE != "bundle":
        return None

    if _bundle_retriever is None:
        with _lock:
            if _bundle_retriever is None:
                from rag.bundle_retriever import BundleRetriever
                print("[retriever_manager] Chargement du retriever bundle (une seule fois, partagé entre agents)...")
                _bundle_retriever = BundleRetriever()

    return _bundle_retriever


def reset_retrievers_for_tests():
    """Utilitaire pour les tests unitaires uniquement : force le
    rechargement au prochain appel de get_*_retriever(). Ne pas appeler en
    production."""
    global _guidelines_retriever, _reports_retriever, _bundle_retriever
    with _lock:
        _guidelines_retriever = None
        _reports_retriever = None
        _bundle_retriever = None