# memory/patient_memory.py
from typing import Dict, List

class PatientMemory:
    """Stocke l'historique des consultations par patient."""
    def __init__(self):
        self._store: Dict[str, List[Dict]] = {}

    def save(self, patient_id: str, record: Dict):
        if patient_id not in self._store:
            self._store[patient_id] = []
        self._store[patient_id].append(record)

    def summary(self, patient_id: str) -> str:
        history = self._store.get(patient_id, [])
        if not history:
            return "Aucun historique disponible pour ce patient."
        lines = []
        for i, rec in enumerate(history, 1):
            lines.append(f"Consultation {i}: QTc={rec.get('qtc_ms', '?')}ms, classe={rec.get('class', '?')}")
        # Alerte si le QTc a augmenté de plus de 30 ms entre le premier et le dernier
        if len(history) >= 2:
            first_qtc = history[0].get('qtc_ms')
            last_qtc = history[-1].get('qtc_ms')
            if first_qtc is not None and last_qtc is not None and (last_qtc - first_qtc) > 30:
                lines.append("⚠️ Alerte : augmentation du QTc de plus de 30 ms.")
        return "\n".join(lines)