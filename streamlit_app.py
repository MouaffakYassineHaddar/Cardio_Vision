# streamlit_app.py
#


import io
import os
import sys
import time
import contextlib

import streamlit as st

st.set_page_config(
    page_title="CardioVision IA",
    page_icon="🫀",
    layout="wide",
)


# ------------------------------------------------------------------
if "force_groq_only" not in st.session_state:
    st.session_state.force_groq_only = False  # NVIDIA activé par défaut

os.environ["FORCE_GROQ_ONLY"] = "1" if st.session_state.force_groq_only else "0"

sys.path.insert(0, os.getcwd())


@st.cache_resource(show_spinner="Chargement du moteur (LLMs, retrievers RAG)...")
def get_orchestrator():
    """
    Construit l'orchestrateur une seule fois par session (les retrievers
    RAG et clients LLM sont coûteux à charger). Rechargé uniquement si
    on vide le cache via le bouton 'Réinitialiser le moteur'.
    """
    from orchestrator.langgraph_orchestrator import LangGraphOrchestrator
    return LangGraphOrchestrator()


def run_question(
    question: str,
    image_bytes: bytes = None,
    image_filename: str = None,
    signal_bytes: bytes = None,
    signal_fs: int = None,
    signal_filename: str = None,
    patient_id: str = None,
):
    """Exécute une question (+ image ECG, signal 1D et/ou identifiant
    patient optionnels) et
    capture tous les logs console (print) émis par le pipeline pendant
    l'exécution, pour affichage ultérieur dans l'onglet 'Logs bruts'
    (sinon invisibles dans Streamlit)."""
    orchestrator = get_orchestrator()
    log_buffer = io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(log_buffer):
        result = orchestrator.run(
            question,
            image_bytes=image_bytes,
            image_filename=image_filename,
            signal_bytes=signal_bytes,
            signal_fs=signal_fs,
            signal_filename=signal_filename,
            patient_id=patient_id,
        )
    elapsed = time.time() - start
    return result, log_buffer.getvalue(), elapsed


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ Configuration")

    force_groq = st.checkbox(
        "Forcer Groq uniquement (désactive NVIDIA)",
        value=st.session_state.force_groq_only,
        help="À activer si NVIDIA est instable/lent. Nécessite de réinitialiser le moteur pour prendre effet.",
    )
    if force_groq != st.session_state.force_groq_only:
        st.session_state.force_groq_only = force_groq
        st.warning("Changement pris en compte après réinitialisation du moteur ⬇️")

    if st.button("🔄 Réinitialiser le moteur", use_container_width=True):
        get_orchestrator.clear()
        st.success("Moteur réinitialisé — sera rechargé à la prochaine question.")

    st.divider()

    st.subheader("Quota Groq")
    if st.button("🔍 Vérifier le quota Groq", use_container_width=True):
        from orchestrator.graph import check_groq_quota
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = check_groq_quota()
        if ok:
            st.success("Quota disponible ✅")
        else:
            st.error("Quota indisponible 🛑")
        st.code(buf.getvalue() or "(aucune sortie)")

    st.divider()
    st.caption(
        "Astuce : un cas clinique complet (âge, antécédents, signes vitaux, "
        "détails ECG) donne les meilleurs résultats — le pipeline est conçu "
        "pour analyser des cas structurés, pas de simples questions génériques."
    )


# ============================================================
# ZONE PRINCIPALE
# ============================================================
st.title("🫀 CardioVision IA")
st.caption("Système multi-agent d'analyse ECG (SignalAgent · LiteratureAgent · ClinicalAgent · CriticAgent · SynthesizerAgent)")

EXAMPLE_CASE = (
    "Patiente de 68 ans, antécédents d'hypertension et diabète type 2, se présente "
    "aux urgences pour douleur thoracique oppressive irradiant au bras gauche depuis "
    "45 minutes, associée à des sueurs et des nausées. Signes vitaux : FC 98 bpm, "
    "TA 145/92 mmHg, SpO2 96%. ECG : rythme sinusal, durée QRS 110 ms, sus-décalage "
    "du segment ST de 3mm en V2-V3-V4, ondes T négatives en D3 et aVF, intervalle "
    "QTc 440 ms. Génère un rapport clinique complet avec diagnostic ECG probable, "
    "niveau d'urgence, critères ESC applicables, et recommandations de prise en charge."
)

patient_id = st.text_input(
    "🆔 Identifiant patient (optionnel, active le suivi longitudinal)",
    value=st.session_state.get("patient_id_text", ""),
    placeholder="ex: patient-042",
)

col_input, col_btn = st.columns([5, 1])
with col_input:
    question = st.text_area(
        "Cas clinique / question :",
        value=st.session_state.get("question_text", ""),
        height=160,
        placeholder="Décris le cas (âge, antécédents, signes vitaux, indices ECG...) ou pose une question directe.",
    )
with col_btn:
    st.write("")
    st.write("")
    if st.button("📋 Exemple", use_container_width=True):
        st.session_state.question_text = EXAMPLE_CASE
        st.rerun()

uploaded_image = st.file_uploader(
    "🖼️ Image ECG (tracé, optionnel)",
    type=["png", "jpg", "jpeg"],
    help="Photo ou capture d'un tracé ECG. Complète le texte du cas clinique ci-dessus ; n'est pas obligatoire.",
)
image_bytes = None
if uploaded_image is not None:
    image_bytes = uploaded_image.getvalue()
    st.image(image_bytes, caption=uploaded_image.name, width=300)
.
uploaded_signal = st.file_uploader(
    "📈 Signal ECG 1D (CSV, optionnel)",
    type=["csv"],
    help=(
        "Une colonne par dérivation (ex: I,II,III,...), une ligne d'en-tête, "
        "valeurs en mV. Alternative à l'image ci-dessus."
    ),
)
signal_bytes = None
signal_fs = None
if uploaded_signal is not None:
    signal_bytes = uploaded_signal.getvalue()
    signal_fs = st.number_input(
        "Fréquence d'échantillonnage du signal (Hz)",
        min_value=50, max_value=2000, value=500, step=50,
        help="Non déductible du CSV — indique-la ici (ex: 500 Hz).",
    )

run_clicked = st.button(
    "▶️ Lancer l'analyse",
    type="primary",
    disabled=not question.strip(),
    help=None if question.strip() else "Renseigne au moins le texte du cas clinique (l'image seule ne suffit pas).",
)

if run_clicked:
    st.session_state.question_text = question
    with st.spinner("Exécution du pipeline en cours — peut prendre plusieurs minutes selon la charge NVIDIA/Groq..."):
        try:
            result, logs, elapsed = run_question(
                question,
                image_bytes=image_bytes,
                image_filename=uploaded_image.name if uploaded_image is not None else None,
                signal_bytes=signal_bytes,
                signal_fs=int(signal_fs) if signal_bytes is not None else None,
                signal_filename=uploaded_signal.name if uploaded_signal is not None else None,
                patient_id=patient_id.strip() or None,
            )
            st.session_state.patient_id_text = patient_id
            st.session_state.last_result = result
            st.session_state.last_logs = logs
            st.session_state.last_elapsed = elapsed
        except Exception as e:
            st.error(f"Erreur pendant l'exécution : {e}")
            st.session_state.last_result = None

# ============================================================
# RÉSULTATS
# ============================================================
result = st.session_state.get("last_result")
if result:
    if result.get("error"):
        st.error(f"⚠️ L'orchestrateur a rencontré une erreur : {result['error']}")

    has_image = result.get("memory_status", {}).get("has_input_image", False)
    has_signal = result.get("memory_status", {}).get("has_input_signal", False)
    image_note = " · 🖼️ image ECG prise en compte" if has_image else ""
    signal_note = " · 📈 signal 1D pris en compte" if has_signal else ""
    st.success(f"Terminé en {st.session_state.last_elapsed:.1f}s{image_note}{signal_note}")

    tab_final, tab_agents, tab_critic, tab_perf, tab_logs = st.tabs(
        ["📄 Réponse finale", "🤖 Détail par agent", "👨‍⚖️ Feedback critique", "⏱️ Performance", "🪵 Logs bruts"]
    )

    with tab_final:
        st.markdown(result.get("final_answer") or "_Aucune réponse générée._")
        c1, c2, c3 = st.columns(3)
        c1.metric("Entropie", f"{result.get('final_answer_entropy', 0.0):.3f}")
        c2.metric("Confiance", f"{result.get('final_answer_confidence', 0.0):.3f}")
        c3.metric("Itérations critic", result.get("num_critic_loop_iterations", "—"))

    with tab_agents:
        agent_outputs = result.get("agent_outputs", {})
        if not agent_outputs:
            st.info("Aucune sortie d'agent disponible.")
        for agent_name, output in agent_outputs.items():
            is_error = "[ERROR]" in str(output) or "[ERREUR" in str(output)
            icon = "❌" if is_error else "✅"
            with st.expander(f"{icon} {agent_name}"):
                st.markdown(output)

    with tab_critic:
        feedbacks = result.get("feedbacks", [])
        if not feedbacks:
            st.info("Aucun feedback critique disponible.")
        for fb in feedbacks:
            verdict = fb.get("verdict", "?")
            badge = {"PASS": "🟢", "IMPROVE": "🟡", "FAIL": "🔴"}.get(verdict, "⚪")
            st.markdown(f"**{badge} {fb.get('agent', '?')}** — verdict `{verdict}` — score `{fb.get('score', 0)}`")
            if fb.get("reason"):
                st.caption(fb["reason"])
            st.divider()

    with tab_perf:
        time_by_node = result.get("time_by_node", {})
        if time_by_node:
            st.bar_chart(time_by_node)
            st.dataframe(
                [{"Nœud": k, "Durée (s)": round(v, 1)} for k, v in time_by_node.items()],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Pas de détail de timing par nœud disponible pour ce run.")

        node_timings = result.get("node_timings", [])
        if node_timings:
            with st.expander("Détail brut par passage (node_timings)"):
                st.dataframe(node_timings, use_container_width=True, hide_index=True)

        n_docs = len(result.get("retrieved_docs", []))
        st.metric("Documents RAG récupérés (total)", n_docs)

    with tab_logs:
        st.code(st.session_state.get("last_logs", "") or "(aucun log)", language="text")

else:
    st.info("Renseigne un cas clinique ci-dessus et clique sur *Lancer l'analyse*.")
