# orchestrator/langgraph_orchestrator.py

import operator
import math
import requests
import os
import time
from typing import List, Dict, Any, TypedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

from langgraph.graph import StateGraph, END

from config import MAX_FEEDBACK_ITERATIONS, MAX_PARALLEL_WORKERS, NVIDIA_MODEL
from memory.shared_memory import SharedMemory
from agents.signal_agent import SignalAgent
from agents.literature_agent import LiteratureAgent
from agents.clinical_agent import ClinicalAgent
from agents.code_agent import CodeAgent
from agents.web_agent import WebSearchAgent
from agents.critic_agent import CriticAgent
from agents.synthesizer_agent import SynthesizerAgent

from orchestrator.graph import build_llm, _nvidia_semaphore


# ---- Définition de l'état ----
class OrchestratorState(TypedDict):
    question: str
    selected_agents: List[str]
    agent_outputs: Dict[str, str]
    feedbacks: List[Dict[str, Any]]
    iteration: int
    memory: SharedMemory
    final_answer: str
    needs_rerun: List[str]
    final_answer_entropy: float      # NOUVEAU
    final_answer_confidence: float   # NOUVEAU


# ---- Orchestrateur ----
class LangGraphOrchestrator:
    def __init__(self, max_feedback_iterations: int = None):
        # Permet de surcharger MAX_FEEDBACK_ITERATIONS par instance, sans
        # toucher a config.py, pour lancer facilement l'experience "max_retries=2"
        # vs. la config actuelle (cf. scripts/run_latency_experiment.py).
        self.max_feedback_iterations = (
            max_feedback_iterations if max_feedback_iterations is not None else MAX_FEEDBACK_ITERATIONS
        )
        self.memory = SharedMemory()
        # Construction des LLM et agents
        self.llms = {}
        for name in ["signal", "literature", "clinical", "code", "web_search", "critic", "synthesizer"]:
            self.llms[name] = build_llm(name)

        self.agents = {
            "signal": SignalAgent("signal_agent", self.llms["signal"], self.memory),
            "literature": LiteratureAgent("literature_agent", self.llms["literature"], self.memory),
            "clinical": ClinicalAgent("clinical_agent", self.llms["clinical"], self.memory),
            "code": CodeAgent("code_agent", self.llms["code"], self.memory),
            "web_search": WebSearchAgent("web_search_agent", self.llms["web_search"], self.memory),
        }
        self.critic = CriticAgent("critic_agent", self.llms["critic"], self.memory)
        self.synthesizer = SynthesizerAgent("synthesizer_agent", self.llms["synthesizer"], self.memory)

        # Construction du graphe
        self.graph = self._build_graph()

        # ============================================
        # PROFILING DE LATENCE (Tache 3.1)
        # ============================================
        # Historique des passages de chaque noeud pour le run en cours.
        # Reinitialise a chaque appel de run(). Permet de tracer ou passe le
        # temps total (ex: les ~307s observes) et de compter combien de fois
        # la boucle run_parallel_agents/run_clinical <-> critic_evaluation
        # a tourne avant la synthese finale.
        self.node_timings: List[Dict[str, Any]] = []
        self._loop_pass = 0

    def _timed_node(self, node_name, fn, state):
        """Enveloppe un noeud du graphe pour mesurer sa duree d'execution."""
        start = time.time()
        new_state = fn(state)
        duration = time.time() - start
        self.node_timings.append({
            "node": node_name,
            "start": start,
            "end": start + duration,
            "duration": duration,
            "loop_pass": self._loop_pass,
        })
        return new_state

    def _build_graph(self):
        builder = StateGraph(OrchestratorState)

        # Noeuds (enveloppes avec _timed_node pour le profiling de latence)
        builder.add_node("select_agents", lambda s: self._timed_node("select_agents", self._select_agents, s))
        builder.add_node("run_parallel_agents", lambda s: self._timed_node("run_parallel_agents", self._run_parallel_agents, s))
        builder.add_node("run_clinical", lambda s: self._timed_node("run_clinical", self._run_clinical, s))
        builder.add_node("critic_evaluation", lambda s: self._timed_node("critic_evaluation", self._critic_evaluation, s))
        builder.add_node("synthesize", lambda s: self._timed_node("synthesize", self._synthesize, s))

        # Arêtes
        builder.set_entry_point("select_agents")
        builder.add_edge("select_agents", "run_parallel_agents")
        builder.add_conditional_edges(
            "run_parallel_agents",
            self._should_run_clinical,
            {
                True: "run_clinical",
                False: "critic_evaluation"
            }
        )
        builder.add_edge("run_clinical", "critic_evaluation")
        builder.add_conditional_edges(
            "critic_evaluation",
            self._should_continue_or_synthesize,
            {
                True: "run_parallel_agents",
                False: "synthesize"
            }
        )
        builder.add_edge("synthesize", END)

        return builder.compile()

    # ----- Nœuds -----

    def _select_agents(self, state: OrchestratorState) -> OrchestratorState:
        question = state["question"]
        selected = self._choose_agents(question)
        state["selected_agents"] = selected
        state["iteration"] = state.get("iteration", 0) + 1
        state["needs_rerun"] = []
        self.memory.write_fact("user_question", question, "orchestrator")
        return state

    def _run_parallel_agents(self, state: OrchestratorState) -> OrchestratorState:
        # FIX: avant, needs_rerun était utilisé tel quel (non filtré). Si
        # "clinical" y figurait, il était exécuté ICI en parallèle, PUIS
        # de nouveau via le nœud run_clinical juste après (car
        # _should_run_clinical se basait sur selected_agents, qui contient
        # toujours "clinical"). Résultat : clinical tournait deux fois pour
        # rien sur un retry. On le filtre maintenant comme dans le cas normal.
        if state.get("needs_rerun"):
            agent_names = [a for a in state["needs_rerun"] if a in ["signal", "literature", "code", "web_search"]]
        else:
            agent_names = [a for a in state["selected_agents"] if a in ["signal", "literature", "code", "web_search"]]

        if not agent_names:
            return state

        question = state["question"]
        context = self.memory.get_context_summary()
        outputs = {}
        max_workers = min(MAX_PARALLEL_WORKERS, len(agent_names))

        def run_one(name):
            return name, self.agents[name].run(question, context)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(run_one, name): name
                for name in agent_names
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    agent_name, output = future.result()
                    outputs[agent_name] = output
                except Exception as e:
                    outputs[name] = f"[ERREUR] {e}"

        state["agent_outputs"].update(outputs)
        return state

    def _run_clinical(self, state: OrchestratorState) -> OrchestratorState:
        question = state["question"]
        context = self.memory.get_context_summary()
        output = self.agents["clinical"].run(question, context)
        state["agent_outputs"]["clinical"] = output
        return state

    def _critic_evaluation(self, state: OrchestratorState) -> OrchestratorState:
        outputs = state["agent_outputs"]
        question = state["question"]
        feedbacks = state.get("feedbacks", [])
        needs_rerun = []

        # Filtrer les agents à évaluer (comme avant : web_search et code exclus)
        agents_to_evaluate = [
            (agent_name, output)
            for agent_name, output in outputs.items()
            if agent_name not in ["web_search", "code"]
        ]

        if not agents_to_evaluate:
            state["feedbacks"] = feedbacks
            state["needs_rerun"] = needs_rerun
            return state

        # PARALLÉLISATION : chaque appel critic.evaluate() part dans son propre
        # thread au lieu de s'exécuter l'un après l'autre. C'est ce qui explique
        # la grosse variance de temps observée (jusqu'à 130s d'écart entre questions).
        max_workers = min(MAX_PARALLEL_WORKERS, len(agents_to_evaluate))

        def evaluate_one(agent_name, output):
            return agent_name, self.critic.evaluate(agent_name, output, question)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(evaluate_one, agent_name, output): agent_name
                for agent_name, output in agents_to_evaluate
            }
            for future in as_completed(futures):
                agent_name = futures[future]
                try:
                    agent_name, feedback = future.result()
                    feedbacks.append({"agent": agent_name, **feedback})
                    if feedback["verdict"] in ["IMPROVE", "FAIL"]:
                        needs_rerun.append(agent_name)
                        # Réinjection : le feedback arrive à l'agent via le message_bus
                        self.memory.post_message(
                            "critic_agent", f"{agent_name}_agent",
                            f"CRITIC {feedback['verdict']} - failed criteria: "
                            f"{', '.join(feedback.get('failed_criteria', []))}. "
                            f"Reason: {feedback.get('reason', '')} "
                            "Fix these points; remove any claim not supported by the "
                            "available data (write NOT MEASURED instead).",
                            "feedback",
                        )
                except Exception as e:
                    # Un agent en erreur ne doit pas faire planter toute
                    # l'évaluation critique des autres agents.
                    feedbacks.append({
                        "agent": agent_name,
                        "verdict": "FAIL",
                        "score": 0,
                        "reason": f"Critic evaluation crashed: {e}",
                        "correction": ""
                    })
                    needs_rerun.append(agent_name)

        state["feedbacks"] = feedbacks
        state["needs_rerun"] = needs_rerun
        # Compte le nombre de passages dans la boucle generateur <-> critique
        # (utilise par le profiling de latence, cf. self.node_timings).
        self._loop_pass += 1
        # AJOUT: incrémenter ici aussi. _select_agents n'est appelé qu'une fois
        # au tout début (pas à chaque retry), donc sans cette ligne, si
        # MAX_FEEDBACK_ITERATIONS était un jour augmenté au-dessus de 1,
        # la boucle run_parallel_agents <-> critic_evaluation pourrait tourner
        # indéfiniment tant que needs_rerun reste non vide. Avec
        # MAX_FEEDBACK_ITERATIONS=1 actuel, ça ne change rien au comportement
        # présent (la boucle s'arrête déjà après le premier passage).
        state["iteration"] = state.get("iteration", 0) + 1
        return state

    def _synthesize(self, state: OrchestratorState) -> OrchestratorState:
        """
        Génère la réponse finale en utilisant le SynthesizerAgent,
        puis appelle le LLM avec logprobs pour obtenir l'entropie et la confiance.
        """
        question = state["question"]
        outputs = state["agent_outputs"]
        feedbacks = state["feedbacks"]

        # 1. Obtenir la réponse finale via le synthétiseur (sans logprobs)
        final_text = self.synthesizer.synthesize(question, outputs, feedbacks)
        state["final_answer"] = final_text

        # 2. Récupérer les métriques d'entropie/confiance en refaisant un appel avec logprobs
        #    On utilise le même prompt que celui utilisé par le synthétiseur (on le reconstruit)
        prompt = self._build_synthesizer_prompt(question, outputs, feedbacks)
        entropy, confidence = self._call_llm_with_logprobs(prompt)

        state["final_answer_entropy"] = entropy
        state["final_answer_confidence"] = confidence

        return state

    def _build_synthesizer_prompt(self, question: str, outputs: Dict[str, str], feedbacks: List[Dict]) -> str:
        """
        Reconstruit le prompt utilisé par SynthesizerAgent pour une évaluation ultérieure.

        FIX: le prompt était en français alors que les questions/références de test
        sont en anglais. Cela ne change rien aux métriques entropie/confiance en
        elles-mêmes, mais si SynthesizerAgent s'inspire d'un prompt similaire pour
        produire la réponse finale, ce mismatch de langue casse ROUGE/BLEU
        (le BERTScore reste correct car il est plus tolérant aux différences
        de surface). On aligne donc ce prompt sur la langue de la question.
        """
        prompt = f"Question: {question}\n\n"
        prompt += "Agent outputs:\n"
        for agent, out in outputs.items():
            prompt += f"- {agent}: {out[:300]}...\n"
        prompt += "\nCritic feedback:\n"
        for fb in feedbacks:
            prompt += f"- {fb.get('agent')}: {fb.get('feedback', '')} (score: {fb.get('score', 0)})\n"
        prompt += "\nSynthesize a clear, precise, and clinically relevant final answer, in the same language as the question."
        return prompt

    # APRÈS (NVIDIA NIM — fonctionne)
    def _call_llm_with_logprobs(self, prompt: str) -> tuple:
        nvidia_key = os.getenv("NVIDIA_API_KEY")
        if not nvidia_key:
            return 0.0, 0.0

        try:
            from openai import OpenAI
            from config import NVIDIA_MODEL as _nv_model   # relu à chaque appel (évite une valeur périmée après modif de config.py)
            client = OpenAI(
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=nvidia_key,
                timeout=90.0,        # FIX2: ce prompt (logprobs) reste plus court que
                                     # le prompt clinical/literature complet (résumé
                                     # tronqué à 300 car. par agent), donc pas besoin
                                     # des 120s de graph.py, mais 45s restait risqué
                                     # sous la même file d'attente du semaphore
                                     # NVIDIA partagé (1 seul appel concurrent).
                max_retries=1,
            )
            # FIX: on réutilise le même semaphore que graph.py pour ne jamais
            # cumuler cet appel avec ceux des agents (cause du timeout
            # systématique observé à 4 requêtes NVIDIA concurrentes).
            with _nvidia_semaphore:
                response = client.chat.completions.create(
                    model=_nv_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=100,      # réduit de 500 à 100 : on n'a besoin que
                                         # des logprobs, pas d'un texte complet.
                                         # Coupe le temps de cet appel redondant
                                         # sans perdre la métrique entropie/confiance.
                    logprobs=True,       # supporté nativement sur NVIDIA NIM
                    top_logprobs=5,      # pour entropie de Shannon
                    timeout=90.0,        # FIX2: aligné sur le nouveau timeout client
                )
            logprobs = response.choices[0].logprobs
            if not logprobs:
                return 0.0, 0.0

            token_logprobs = [tok.logprob for tok in logprobs.content]
            probs = [math.exp(lp) for lp in token_logprobs if lp is not None and lp > -100]
            if not probs:
                return 0.0, 0.0

            entropy    = -sum(p * math.log(p) for p in probs if p > 0) / len(probs)
            confidence = sum(probs) / len(probs)
            return entropy, confidence
        except Exception as e:
            print(f"⚠️ Erreur NVIDIA logprobs ({locals().get('_nv_model', '?')}): {e}")
            return 0.0, 0.0

    # ----- Fonctions de décision -----

    def _choose_agents(self, question: str) -> List[str]:
        q = question.lower()
        agents = ["signal", "literature", "clinical"]
        if "code" in q or "pytorch" in q or "cnn" in q:
            agents.append("code")
        if "recent" in q or "latest" in q or "2024" in q or "2025" in q:
            agents.append("web_search")
        return agents

    def _should_run_clinical(self, state: OrchestratorState) -> bool:
        # FIX: sur un retry, ne redéclencher clinical que s'il est vraiment
        # dans needs_rerun (sinon il tournait à chaque passage de la boucle,
        # même quand le critic l'avait validé). Sur le premier passage
        # (needs_rerun vide), on garde le comportement original.
        if state.get("needs_rerun"):
            return "clinical" in state["needs_rerun"]
        return "clinical" in state["selected_agents"]

    def _should_continue_or_synthesize(self, state: OrchestratorState) -> bool:
        if self._loop_pass >= self.max_feedback_iterations:
            return False
        if not state.get("needs_rerun"):
            return False
        return True

    # ----- Exécution -----

    def run(
        self,
        question: str,
        image_bytes: bytes = None,
        image_filename: str = None,
        signal_bytes: bytes = None,
        signal_fs: int = None,
        signal_filename: str = None,
        patient_id: str = None,
    ) -> Dict[str, Any]:
        # Reinitialisation du profiling pour ce run (Tache 3.1)
        self.node_timings = []
        self._loop_pass = 0
        self.memory.reset_run()

        # NOUVEAU : image ECG optionnelle pour ce run. On appelle
        # set_input_image() systématiquement (même avec None) pour ne
        # jamais laisser l'image d'un run précédent fuiter vers une
        # question suivante qui n'en fournit pas. SignalAgent la lira via
        # self.memory.get_input_image() — voir memory/shared_memory.py
        # pour le détail de ce choix de conception (pas de changement de
        # signature sur les autres agents).
        self.memory.set_input_image(image_bytes, image_filename)

        # NOUVEAU : signal ECG 1D optionnel (CSV), même logique que
        # l'image ci-dessus. SignalAgent le lira via
        # self.memory.get_input_signal() et le priorisera sur le mode
        # texte/PTB-XL démo (voir agents/signal_agent.py).
        self.memory.set_input_signal(signal_bytes, signal_fs, signal_filename)

        # NOUVEAU : identifiant patient optionnel, pour le suivi
        # longitudinal (PatientMemory) même en mode texte/image, où il
        # n'existe pas d'ecg_id PTB-XL naturel. Voir memory/shared_memory.py.
        self.memory.set_input_patient_id(patient_id)

        initial_state: OrchestratorState = {
            "question": question,
            "selected_agents": [],
            "agent_outputs": {},
            "feedbacks": [],
            "iteration": 0,
            "memory": self.memory,
            "final_answer": "",
            "needs_rerun": [],
            "final_answer_entropy": 0.0,
            "final_answer_confidence": 0.0,
        }
        run_start = time.time()
        try:
            final_state = self.graph.invoke(initial_state)
        except Exception as e:
            # FIX: une erreur réseau/timeout sur UNE question (ex. le
            # KeyboardInterrupt observé sur un appel LLM bloqué) ne doit pas
            # interrompre tout le run_full_test.py / evaluate_batch. On
            # retourne un état d'erreur exploitable et on laisse
            # agent_evaluator.py décider comment le comptabiliser.
            print(f"⚠️ Échec de l'orchestrateur sur la question '{question[:60]}...': {e}")
            total_duration = time.time() - run_start
            return {
                "question": question,
                "selected_agents": initial_state["selected_agents"],
                "agent_outputs": initial_state["agent_outputs"],
                "feedbacks": initial_state["feedbacks"],
                "final_answer": "",
                "memory_status": self.memory.status(),
                "final_answer_entropy": 0.0,
                "final_answer_confidence": 0.0,
                "total_duration": total_duration,
                "time_by_node": {},
                "node_timings": self.node_timings,
                "num_critic_loop_iterations": self._loop_pass,
                "retrieved_docs": self.memory.get_retrieved_docs(),
                "error": str(e),
            }
        total_duration = time.time() - run_start

        # Agregation du temps par noeud (utile pour le graphique de latence)
        time_by_node: Dict[str, float] = {}
        for entry in self.node_timings:
            time_by_node[entry["node"]] = time_by_node.get(entry["node"], 0.0) + entry["duration"]

        return {
            "question": question,
            "selected_agents": final_state["selected_agents"],
            "agent_outputs": final_state["agent_outputs"],
            "feedbacks": final_state["feedbacks"],
            "final_answer": final_state["final_answer"],
            "memory_status": self.memory.status(),
            "final_answer_entropy": final_state.get("final_answer_entropy", 0.0),
            "final_answer_confidence": final_state.get("final_answer_confidence", 0.0),
            "total_duration": total_duration,
            "time_by_node": time_by_node,
            "node_timings": self.node_timings,
            "num_critic_loop_iterations": self._loop_pass,
            # FIX: absent auparavant -> agent_evaluator.py faisait
            # result.get('retrieved_docs', []) qui retombait toujours sur []
            # -> RAGAS (faithfulness/answer_relevancy) toujours à 0.
            "retrieved_docs": self.memory.get_retrieved_docs(),
        }

    # ----- Méthode pour dessiner le graphe -----

    def draw_graph(self, output_file: str = "ecg_orchestrator") -> None:
        graph = self.graph.get_graph()
        mermaid_code = graph.draw_mermaid()
        with open(f"{output_file}.mmd", "w") as f:
            f.write(mermaid_code)
        print(f"✅ Diagramme Mermaid sauvegardé dans {output_file}.mmd")
        try:
            img_data = graph.draw_mermaid_png()
            with open(f"{output_file}.png", "wb") as f:
                f.write(img_data)
            print(f"✅ Image PNG sauvegardée dans {output_file}.png")
        except Exception as e:
            print(f"⚠️ Impossible de générer PNG: {e}. Installez pygraphviz (pip install pygraphviz).")