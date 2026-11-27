# evaluation/agent_evaluator.py

import time
import json
from typing import List, Dict, Any
from orchestrator.langgraph_orchestrator import LangGraphOrchestrator
from evaluation.metrics import Metrics, AgentMetrics, SystemMetrics

class AgentEvaluator:
    """Évalue les performances des agents avec métriques enrichies (METEOR, entropie, confiance)"""

    def __init__(self):
        self.orchestrator = LangGraphOrchestrator()
        self.results = []
    def _extract_clinical_section(self, final_answer: str) -> str:
        """Extrait la première phrase ou deux qui répondent directement."""
        # On prend les deux premières phrases (séparées par .)
        sentences = final_answer.split('.')
        if len(sentences) >= 2:
            return sentences[0] + '.' + sentences[1] + '.'
        elif sentences:
            return sentences[0] + '.'
        return final_answer


    def evaluate_question(self, question: str, reference: str = None) -> Dict[str, Any]:
        """Évalue une question unique"""
        print(f"\n📝 Évaluation: {question[:60]}...")

        start_time = time.time()

        try:
            result = self.orchestrator.run(question)
            elapsed = time.time() - start_time

            # Métriques de texte (incluant METEOR)
            if reference:
                comparable_answer = self._extract_clinical_section(result['final_answer'])
                text_metrics = Metrics.compute_all(reference, comparable_answer)
            else:
                text_metrics = {}

            # Métriques des agents
            agent_metrics = AgentMetrics.compute_agent_metrics(result['agent_outputs'])

            # Métriques système (incluant les feedbacks)
            system_metrics = SystemMetrics.compute_system_metrics(result)
            contexts = result.get('retrieved_docs', [])  # liste de textes
            if contexts:
                ragas = Metrics.ragas_score(question, result['final_answer'], contexts)
            else:
                ragas = {}
            # Récupérer entropie et confiance depuis l'orchestrateur (si présentes)
            entropy = result.get('final_answer_entropy', 0.0)
            confidence = result.get('final_answer_confidence', 0.0)

            evaluation = {
                'question': question,
                'reference': reference,
                'success': True,
                'time': elapsed,
                'text_metrics': text_metrics,
                'agent_metrics': agent_metrics,
                'system_metrics': system_metrics,
                'selected_agents': result['selected_agents'],
                'final_answer': result['final_answer'][:500] + '...',
                'entropy': entropy,
                'confidence': confidence
                
            }
            evaluation['ragas'] = ragas

            self.results.append(evaluation)
            return evaluation

        except Exception as e:
            print(f"❌ Erreur: {e}")
            self.results.append({
                'question': question,
                'success': False,
                'error': str(e),
                'time': time.time() - start_time
            })
            return {
                'question': question,
                'success': False,
                'error': str(e)
            }

    def evaluate_batch(self, questions: List[Dict[str, str]]) -> Dict[str, Any]:
        """Évalue un lot de questions"""
        print("\n" + "="*60)
        print("📊 ÉVALUATION DES AGENTS - BATCH")
        print("="*60)

        for item in questions:
            question = item['question']
            reference = item.get('reference', None)
            self.evaluate_question(question, reference)

        return self.summarize()

    def summarize(self) -> Dict[str, Any]:
        """Résume tous les résultats avec les nouvelles métriques"""
        successful = [r for r in self.results if r.get('success', False)]

        if not successful:
            return {'error': 'Aucun test réussi'}

        summary = {
            'total_tests': len(self.results),
            'successful': len(successful),
            'failed': len(self.results) - len(successful),
            'average_time': sum(r['time'] for r in successful) / len(successful),

            # Métriques de texte
            'average_rouge1': 0,
            'average_rouge2': 0,
            'average_rougeL': 0,
            'average_bleu': 0,
            'average_bertscore': 0,
            'average_meteor': 0,          # NOUVEAU

            # Métriques des agents
            'average_agent_success_rate': 0,
            'average_feedback_score': 0,

            # Scores RAGAS (calculés par question dans evaluate_question,
            # mais jamais agrégés jusqu'ici -> toujours invisibles dans le résumé)
            'average_faithfulness': 0,
            'average_answer_relevancy': 0,

            # Métriques de confiance / entropie
            'average_entropy': 0,
            'average_confidence': 0,

            'details': []
        }

        # Calcul des moyennes des métriques de texte
        text_metrics = [r.get('text_metrics', {}) for r in successful if r.get('text_metrics')]
        if text_metrics:
            summary['average_rouge1'] = sum(r.get('rouge1', 0) for r in text_metrics) / len(text_metrics)
            summary['average_rouge2'] = sum(r.get('rouge2', 0) for r in text_metrics) / len(text_metrics)
            summary['average_rougeL'] = sum(r.get('rougeL', 0) for r in text_metrics) / len(text_metrics)
            summary['average_bleu'] = sum(r.get('bleu', 0) for r in text_metrics) / len(text_metrics)
            summary['average_bertscore'] = sum(r.get('bertscore', 0) for r in text_metrics) / len(text_metrics)
            summary['average_meteor'] = sum(r.get('meteor', 0) for r in text_metrics) / len(text_metrics)

        # Métriques des agents
        agent_metrics = [r.get('agent_metrics', {}) for r in successful]
        if agent_metrics:
            success_rates = []
            for m in agent_metrics:
                total = m.get('total_agents', 0)
                successful_agents = m.get('successful_agents', 0)
                if total > 0:
                    success_rates.append(successful_agents / total)
            if success_rates:
                summary['average_agent_success_rate'] = sum(success_rates) / len(success_rates)

        # Feedback scores
        system_metrics = [r.get('system_metrics', {}).get('feedback_analysis', {}) for r in successful]
        if system_metrics:
            scores = [s.get('average_score', 0) for s in system_metrics if s.get('average_score', 0) > 0]
            if scores:
                summary['average_feedback_score'] = sum(scores) / len(scores)

        # RAGAS (faithfulness / answer_relevancy) : n'existent que pour les
        # questions où retrieved_docs était non vide -> on ne moyenne que
        # sur celles-ci, pas sur l'ensemble des questions.
        ragas_scores = [r.get('ragas', {}) for r in successful if r.get('ragas')]
        faithfulness_scores = [r.get('faithfulness') for r in ragas_scores if r.get('faithfulness') is not None]
        relevancy_scores = [r.get('answer_relevancy') for r in ragas_scores if r.get('answer_relevancy') is not None]
        if faithfulness_scores:
            summary['average_faithfulness'] = sum(faithfulness_scores) / len(faithfulness_scores)
        if relevancy_scores:
            summary['average_answer_relevancy'] = sum(relevancy_scores) / len(relevancy_scores)

        # Entropie / Confiance
        entropies = [r.get('entropy', 0) for r in successful]
        confidences = [r.get('confidence', 0) for r in successful]
        if entropies:
            summary['average_entropy'] = sum(entropies) / len(entropies)
        if confidences:
            summary['average_confidence'] = sum(confidences) / len(confidences)

        # Détails
        for r in self.results:
            summary['details'].append({
                'question': r.get('question', ''),
                'success': r.get('success', False),
                'time': r.get('time', 0),
                'agents': r.get('selected_agents', []),
                'error': r.get('error', None),
                'entropy': r.get('entropy', 0),
                'confidence': r.get('confidence', 0)
            })

        return summary

    def save_results(self, filename: str = "evaluation_agent_results.json"):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"\n📁 Résultats sauvegardés dans {filename}")