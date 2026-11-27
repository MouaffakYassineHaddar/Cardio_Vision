import time
import uuid
import threading
from collections import deque
from typing import Any, Optional

from memory.patient_memory import PatientMemory  # Challenge C du tutoriel


class SharedMemory:
    '''
    Mémoire partagée thread-safe.

    Rôle :
    - stocker les faits extraits par les agents ;
    - stocker les messages entre agents ;
    - stocker les sorties des agents ;
    - stocker les feedbacks du CriticAgent ;
    - exposer une mémoire patient inter-consultations (Challenge C, via
      self.patient_memory), distincte du reste qui ne vit qu'un seul run ;
    - stocker l'image ECG uploadée pour ce run (NOUVEAU, voir
      set_input_image/get_input_image), lue par SignalAgent au lieu de
      transiter par la signature run(question, context) de chaque agent.
    '''

    def __init__(self):
        self._lock = threading.Lock()
        self.session_id = str(uuid.uuid4())[:8]

        self.knowledge_base: dict[str, Any] = {}
        self.message_bus: dict[str, deque] = {}
        self.agent_outputs: dict[str, str] = {}
        self.feedback_log: list[dict] = []
        self.context_window: list[dict] = []

        self.message_count = 0
        self.fact_count = 0

        # Challenge RAGAS : trace des chunks RAG effectivement récupérés
        # pendant ce run (alimenté par ClinicalAgent/LiteratureAgent via
        # add_retrieved_docs), pour permettre à agent_evaluator.py de calculer
        # faithfulness/answer_relevancy sur le contexte réellement utilisé.
        self.retrieved_docs: list[str] = []

        # Challenge C : mémoire patient persistante entre les runs de
        # l'orchestrateur (tant que l'objet SharedMemory/orchestrateur vit).
        self.patient_memory = PatientMemory()

        # NOUVEAU : image ECG (bytes bruts) uploadée pour le run courant,
        # ou None si la question est purement textuelle. Volontairement
        # remise à None au début de chaque run() de l'orchestrateur (voir
        # orchestrator/langgraph_orchestrator.py) pour ne jamais faire
        # fuiter l'image d'une question précédente vers une question qui
        # n'en a pas fourni.
        self.input_image_bytes: Optional[bytes] = None
        self.input_image_filename: Optional[str] = None

        # NOUVEAU : signal ECG 1D (CSV brut) uploadé pour le run courant,
        # symétrique à input_image_bytes ci-dessus. Même logique : remis à
        # None au début de chaque run() de l'orchestrateur pour ne jamais
        # faire fuiter le signal d'une question précédente.
        self.input_signal_bytes: Optional[bytes] = None
        self.input_signal_fs: Optional[int] = None
        self.input_signal_filename: Optional[str] = None

        # NOUVEAU : identifiant patient optionnel pour ce run, permet le
        # suivi longitudinal (Challenge C / PatientMemory) même en mode
        # texte ou image, où il n'existe pas d'ecg_id PTB-XL naturel.
        # Sans cet identifiant, SignalAgent ne sauvegarde PAS dans
        # patient_memory pour éviter de mélanger l'historique de patients
        # différents sous un identifiant fabriqué arbitrairement.
        self.input_patient_id: Optional[str] = None

    def reset_run(self):
        """Vide les données propres à un run. Conserve patient_memory."""
        with self._lock:
            self.knowledge_base = {}
            self.message_bus = {}
            self.agent_outputs = {}
            self.feedback_log = []
            self.context_window = []
            self.retrieved_docs = []
            self.message_count = 0
            self.fact_count = 0

    def write_fact(self, key: str, value: Any, author: str = "system"):
        with self._lock:
            self.knowledge_base[key] = {
                "value": value,
                "author": author,
                "timestamp": time.time(),
            }
            self.fact_count += 1

    def get_fact(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self.knowledge_base.get(key)
            if not item:
                return None
            return item["value"]

    def query_facts(self, keyword: str) -> list[dict]:
        keyword = keyword.lower()
        with self._lock:
            results = []
            for key, meta in self.knowledge_base.items():
                value_text = str(meta["value"]).lower()
                if keyword in key.lower() or keyword in value_text:
                    results.append({"key": key, **meta})
            return results

    def post_message(
        self,
        from_agent: str,
        to_agent: str,
        content: str,
        msg_type: str = "request",
    ):
        with self._lock:
            if to_agent not in self.message_bus:
                self.message_bus[to_agent] = deque()

            message = {
                "id": str(uuid.uuid4())[:8],
                "from": from_agent,
                "to": to_agent,
                "content": content,
                "type": msg_type,
                "timestamp": time.time(),
            }

            self.message_bus[to_agent].append(message)
            self.message_count += 1

    def get_messages(self, agent_id: str) -> list[dict]:
        with self._lock:
            if agent_id not in self.message_bus:
                return []
            messages = list(self.message_bus[agent_id])
            self.message_bus[agent_id].clear()
            return messages

    def save_output(self, agent_id: str, output: str):
        with self._lock:
            self.agent_outputs[agent_id] = output

    def get_output(self, agent_id: str) -> str:
        with self._lock:
            return self.agent_outputs.get(agent_id, "")

    def add_context(self, agent_id: str, content: str):
        with self._lock:
            self.context_window.append({
                "agent": agent_id,
                "content": content,
                "timestamp": time.time(),
            })

    def get_context_summary(self, max_chars: int = 2500) -> str:
        with self._lock:
            lines = []
            for item in self.context_window[-12:]:
                lines.append(f"[{item['agent']}] {item['content'][:200]}")
            return "\n".join(lines)[:max_chars]

    def log_feedback(self, agent_id: str, verdict: str, reason: str):
        with self._lock:
            self.feedback_log.append({
                "agent": agent_id,
                "verdict": verdict,
                "reason": reason,
                "timestamp": time.time(),
            })

    def add_retrieved_docs(self, docs: list[str]):
        with self._lock:
            self.retrieved_docs.extend(docs)

    def get_retrieved_docs(self) -> list[str]:
        with self._lock:
            return list(self.retrieved_docs)

    # ------------------------------------------------------------------
    # NOUVEAU : image ECG d'entrée pour le run courant.
    #
    # Pourquoi passer par SharedMemory plutôt que par la signature
    # run(question, context) de chaque agent : tous les agents (literature,
    # clinical, critic...) partagent déjà cette même signature, définie
    # dans AgentBase.run(). Ajouter un paramètre image partout obligerait à
    # modifier CHAQUE agent, y compris ceux qui n'en ont jamais besoin.
    # Ici, seul SignalAgent lit l'image (via get_input_image()) ; les
    # autres agents n'ont rien à changer.
    # ------------------------------------------------------------------

    def set_input_image(self, image_bytes: Optional[bytes], filename: Optional[str] = None):
        """Définit l'image ECG à utiliser pour le run courant. Appeler avec
        None efface toute image d'un run précédent (fait automatiquement
        par l'orchestrateur au début de chaque run())."""
        with self._lock:
            self.input_image_bytes = image_bytes
            self.input_image_filename = filename

    def get_input_image(self) -> tuple[Optional[bytes], Optional[str]]:
        """Retourne (image_bytes, filename) pour le run courant, ou
        (None, None) si aucune image n'a été fournie."""
        with self._lock:
            return self.input_image_bytes, self.input_image_filename

    def has_input_image(self) -> bool:
        with self._lock:
            return self.input_image_bytes is not None

    # ------------------------------------------------------------------
    # NOUVEAU : signal ECG 1D d'entrée pour le run courant (même logique
    # que set_input_image/get_input_image ci-dessus, voir la note
    # d'architecture juste au-dessus).
    # ------------------------------------------------------------------

    def set_input_signal(
        self,
        signal_bytes: Optional[bytes],
        fs: Optional[int] = None,
        filename: Optional[str] = None,
    ):
        """Définit le signal ECG 1D (CSV) à utiliser pour le run courant.
        Appeler avec None efface tout signal d'un run précédent (fait
        automatiquement par l'orchestrateur au début de chaque run())."""
        with self._lock:
            self.input_signal_bytes = signal_bytes
            self.input_signal_fs = fs
            self.input_signal_filename = filename

    def get_input_signal(self) -> tuple[Optional[bytes], Optional[int], Optional[str]]:
        """Retourne (signal_bytes, fs, filename) pour le run courant, ou
        (None, None, None) si aucun signal n'a été fourni."""
        with self._lock:
            return self.input_signal_bytes, self.input_signal_fs, self.input_signal_filename

    def has_input_signal(self) -> bool:
        with self._lock:
            return self.input_signal_bytes is not None

    def set_input_patient_id(self, patient_id: Optional[str]):
        with self._lock:
            self.input_patient_id = patient_id or None

    def get_input_patient_id(self) -> Optional[str]:
        with self._lock:
            return self.input_patient_id

    def status(self) -> dict:
        with self._lock:
            return {
                "session_id": self.session_id,
                "facts": len(self.knowledge_base),
                "messages_sent": self.message_count,
                "outputs": list(self.agent_outputs.keys()),
                "feedbacks": len(self.feedback_log),
                "has_input_image": self.input_image_bytes is not None,
                "has_input_signal": self.input_signal_bytes is not None,
            }