# orchestrator/graph.py

import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from config import (
    MAX_PARALLEL_WORKERS,
    MAX_FEEDBACK_ITERATIONS,
    NVIDIA_MODEL,
    AGENT_ROUTES,
)
from orchestrator.llm_router import call as router_call, route_label, usage_report
from memory.shared_memory import SharedMemory
from agents.literature_agent import LiteratureAgent
from agents.signal_agent import SignalAgent
from agents.clinical_agent import ClinicalAgent
from agents.code_agent import CodeAgent
from agents.web_agent import WebSearchAgent
from agents.critic_agent import CriticAgent
from agents.synthesizer_agent import SynthesizerAgent


load_dotenv()

# Conservé car langgraph_orchestrator.py l'importe pour l'appel logprobs (NVIDIA direct).
NVIDIA_MAX_CONCURRENT = int(os.getenv("NVIDIA_MAX_CONCURRENT", str(MAX_PARALLEL_WORKERS)))
_nvidia_semaphore = threading.Semaphore(NVIDIA_MAX_CONCURRENT)


# ------------------------------------------------------------------
# CHANGEMENT #6 : max_tokens différencié par agent.
#
# Avant : max_tokens=2500 fixe pour TOUS les agents (Groq direct, fallback
# Groq, ET NVIDIA), y compris le synthesizer qui doit produire la réponse
# la plus longue et la plus soignée du pipeline. Résultat observé : la
# réponse finale est coupée net en plein mot ("Infarctus du myocarde de
# type ST élev...") parce que le modèle (surtout en mode "detailed
# thinking on" pour nemotron) génère plusieurs brouillons successifs
# avant la version finale et épuise le budget de tokens avant de la
# terminer.
#
# On donne plus de marge aux agents "lourds" (clinical, critic,
# synthesizer) qui doivent produire une sortie plus longue/structurée.
# Les agents légers gardent 2500.
# ------------------------------------------------------------------
MAX_TOKENS_BY_AGENT = {
    "synthesizer": int(os.getenv("MAX_TOKENS_SYNTHESIZER", "5000")),
    "clinical": int(os.getenv("MAX_TOKENS_CLINICAL", "3500")),
    "critic": int(os.getenv("MAX_TOKENS_CRITIC", "3000")),
}
MAX_TOKENS_DEFAULT = int(os.getenv("MAX_TOKENS_DEFAULT", "2500"))

# NVIDIA : le juge (critic) et le synthesizer doivent être déterministes et sans
# "thinking" (reproductibilité du verdict, pas de brouillons, pas de budget de
# tokens consommé en raisonnement). Autres agents : comportement inchangé (0.6 + thinking).
NVIDIA_TEMP_BY_AGENT = {"critic": 0.0, "synthesizer": 0.0}
NVIDIA_THINKING_OFF = {"critic", "synthesizer"}


def _max_tokens_for(agent_name: str) -> int:
    return MAX_TOKENS_BY_AGENT.get(agent_name, MAX_TOKENS_DEFAULT)




def build_llm(agent_name: str):
    """Descripteur de route OpenRouter pour un agent (le vrai appel est dans llm_router)."""
    if agent_name not in AGENT_ROUTES:
        raise ValueError(f"Agent inconnu dans AGENT_ROUTES: {agent_name}")
    return {"type": "router", "agent": agent_name, "route": route_label(agent_name)}


def invoke_llm(llm, messages, agent_name: str = None):
    """Appelle le LLM de l'agent via OpenRouter (provider principal, puis secours)."""
    name = agent_name or (llm.get("agent") if isinstance(llm, dict) else None)
    try:
        return router_call(name, messages, _max_tokens_for(name))
    except Exception as e:
        print(f"⚠️ Erreur LLM ({name}): {e}")
        return f"[ERREUR LLM - {name or '?'}] Tous les providers ont échoué : {e}"


def choose_agents(question: str) -> list[str]:
    q = question.lower()
    agents = ["signal", "literature", "clinical"]
    if "code" in q or "pytorch" in q or "cnn" in q:
        agents.append("code")
    if "recent" in q or "latest" in q or "2024" in q or "2025" in q:
        agents.append("web_search")
    return agents


def run_one_agent(agent_name, agent, question: str, context: str):
    # DIAGNOSTIC : le "Temps moyen" du résumé final ne correspondait pas à
    # la somme des durées NVIDIA affichées (ex: 709s mesurés vs 2262s
    # annoncés) -> il manque du temps invisible ailleurs (appels Groq non
    # chronométrés, chargement des retrievers RAG, etc.). On chronomètre
    # maintenant CHAQUE agent, pas seulement ceux qui passent par NVIDIA.
    _t0 = time.time()
    output = agent.run(question, context)
    elapsed = time.time() - _t0
    print(f"⏱️  [{agent_name}] terminé en {elapsed:.1f}s")
    return agent_name, output


class MultiAgentOrchestrator:
    def __init__(self):
        self.memory = SharedMemory()

        print("\n🔧 Configuration LLM:")

        self.llms = {}
        for name in ["signal", "literature", "clinical", "code", "web_search", "critic", "synthesizer"]:
            self.llms[name] = build_llm(name)
            print(f"  - {name}: {self.llms[name]['route']}")

        self.agents = {
            "signal": SignalAgent("signal_agent", self.llms["signal"], self.memory),
            "literature": LiteratureAgent("literature_agent", self.llms["literature"], self.memory),
            "clinical": ClinicalAgent("clinical_agent", self.llms["clinical"], self.memory),
            "code": CodeAgent("code_agent", self.llms["code"], self.memory),
            "web_search": WebSearchAgent("web_search_agent", self.llms["web_search"], self.memory),
        }

        self.critic = CriticAgent("critic_agent", self.llms["critic"], self.memory)
        self.synthesizer = SynthesizerAgent("synthesizer_agent", self.llms["synthesizer"], self.memory)

    def run_parallel_wave(self, agent_names: list[str], question: str) -> dict:
        outputs = {}
        context = self.memory.get_context_summary()
        max_workers = min(MAX_PARALLEL_WORKERS, len(agent_names))

        if max_workers <= 0:
            return outputs

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(run_one_agent, name, self.agents[name], question, context): name
                for name in agent_names
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    agent_name, output = future.result()
                    outputs[agent_name] = output
                except Exception as e:
                    outputs[name] = f"[ERROR] {e}"

        return outputs

    def run(self, question: str) -> dict:
        self.memory.write_fact("user_question", question, "orchestrator")
        selected = choose_agents(question)
        outputs = {}

        wave1 = [a for a in selected if a in ["signal", "literature", "code", "web_search"]]
        _t_wave1 = time.time()
        outputs.update(self.run_parallel_wave(wave1, question))
        print(f"⏱️  [Vague 1 - parallèle] terminée en {time.time() - _t_wave1:.1f}s")

        if "clinical" in selected:
            _t_clinical = time.time()
            outputs["clinical"] = self.agents["clinical"].run(question, self.memory.get_context_summary())
            print(f"⏱️  [clinical - séquentiel] terminé en {time.time() - _t_clinical:.1f}s")

        feedbacks = []
        _t_critic_loop = time.time()
        for _ in range(MAX_FEEDBACK_ITERATIONS):
            needs_rerun = []
            for agent_name, output in outputs.items():
                if agent_name in ["web_search", "code"]:
                    continue
                _t_eval = time.time()
                feedback = self.critic.evaluate(agent_name, output, question)
                print(f"⏱️  [critic evalue {agent_name}] terminé en {time.time() - _t_eval:.1f}s")
                feedbacks.append({"agent": agent_name, **feedback})
                if feedback["verdict"] in ["IMPROVE", "FAIL"]:
                    needs_rerun.append(agent_name)
            if not needs_rerun:
                break
            print(f"🔁 Ré-exécution nécessaire pour: {needs_rerun}")
            outputs.update(self.run_parallel_wave(needs_rerun, question))
        print(f"⏱️  [Boucle critic complète] terminée en {time.time() - _t_critic_loop:.1f}s")

        _t_synth = time.time()
        final_answer = self.synthesizer.synthesize(question, outputs, feedbacks)
        print(f"⏱️  [synthesizer] terminé en {time.time() - _t_synth:.1f}s")

        # CHANGEMENT #5 : on expose retrieved_docs dans le retour de run(),
        # sinon RAGAS reste vide en permanence dans agent_evaluator.py
        # (result.get('retrieved_docs', []) tombait toujours sur []).
        retrieved_docs = []
        if hasattr(self.memory, "get_retrieved_docs"):
            retrieved_docs = self.memory.get_retrieved_docs()

        return {
            "question": question,
            "selected_agents": selected,
            "agent_outputs": outputs,
            "feedbacks": feedbacks,
            "final_answer": final_answer,
            "memory_status": self.memory.status(),
            "retrieved_docs": retrieved_docs,
        }