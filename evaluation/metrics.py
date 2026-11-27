from evaluation import _ragas_compat  # noqa
# evaluation/metrics.py
import os
import asyncio
import nltk
from nltk.translate.meteor_score import meteor_score
import numpy as np
from typing import List, Dict, Any

try:
    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from bert_score import BERTScorer
except ImportError:
    print("⚠️  Installation des dépendances nécessaires...")
    print("   pip install rouge-score nltk bert-score sacrebleu")


# Singleton BERTScorer
_BERT_SCORER = None

def _get_bert_scorer():
    global _BERT_SCORER
    if _BERT_SCORER is None:
        _BERT_SCORER = BERTScorer(lang="en", rescale_with_baseline=False)
    return _BERT_SCORER


class Metrics:
    """Classe de métriques pour évaluer les réponses"""

    @staticmethod
    def rouge(reference: str, candidate: str) -> Dict[str, float]:
        try:
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            scores = scorer.score(reference, candidate)
            return {
                'rouge1': scores['rouge1'].fmeasure,
                'rouge2': scores['rouge2'].fmeasure,
                'rougeL': scores['rougeL'].fmeasure
            }
        except Exception as e:
            print(f"⚠️ Erreur ROUGE : {e}")
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}

    @staticmethod
    def bleu(reference: str, candidate: str) -> float:
        try:
            reference_tokens = reference.split()
            candidate_tokens = candidate.split()
            smoothing = SmoothingFunction().method1
            return sentence_bleu([reference_tokens], candidate_tokens,
                                smoothing_function=smoothing)
        except Exception as e:
            print(f"⚠️ Erreur BLEU : {e}")
            return 0.0

    @staticmethod
    def bert_score_single(reference: str, candidate: str) -> float:
        try:
            scorer = _get_bert_scorer()
            P, R, F1 = scorer.score([candidate], [reference])
            return float(F1.mean())
        except Exception as e:
            print(f"⚠️ Erreur BERTScore : {e}")
            return 0.0

    @staticmethod
    def meteor(reference: str, candidate: str) -> float:
        try:
            ref_tokens = nltk.word_tokenize(reference.lower())
            cand_tokens = nltk.word_tokenize(candidate.lower())
            return meteor_score([ref_tokens], cand_tokens)
        except Exception as e:
            print(f"⚠️ Erreur METEOR : {e}")
            return 0.0

    @staticmethod
    def ragas_score(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
        from evaluation.ragas_quick_check import score_ragas, prepare_contexts

        try:
            result = score_ragas(
                question,
                answer,
                prepare_contexts(contexts),
                "groq",
                None,
            )
            if result.get("errors"):
                print("⚠️ RAGAS :", result["errors"])
            return {
                key: result[key]
                for key in ("faithfulness", "answer_relevancy")
                if result.get(key) is not None
            }
        except Exception as e:
            print(f"⚠️ Erreur RAGAS : {e}")
            return {}

    @staticmethod
    def compute_all(reference: str, candidate: str) -> Dict[str, float]:
        rouge_scores = Metrics.rouge(reference, candidate)
        return {
            'rouge1': rouge_scores['rouge1'],
            'rouge2': rouge_scores['rouge2'],
            'rougeL': rouge_scores['rougeL'],
            'bleu': Metrics.bleu(reference, candidate),
            'bertscore': Metrics.bert_score_single(reference, candidate),
            'meteor': Metrics.meteor(reference, candidate)
        }


class AgentMetrics:
    """Métriques pour les agents"""

    @staticmethod
    def compute_agent_metrics(agent_outputs: Dict[str, str]) -> Dict[str, Any]:
        metrics = {
            'total_agents': len(agent_outputs),
            'successful_agents': 0,
            'failed_agents': 0,
            'average_length': 0,
            'agent_details': {}
        }

        total_length = 0

        for agent_name, output in agent_outputs.items():
            is_error = any(t in str(output).lower() for t in ('error', 'erreur'))

            if is_error:
                metrics['failed_agents'] += 1
                status = 'FAILED'
            else:
                metrics['successful_agents'] += 1
                status = 'SUCCESS'
                total_length += len(str(output))

            metrics['agent_details'][agent_name] = {
                'status': status,
                'length': len(str(output)),
                'has_error': is_error
            }

        if metrics['successful_agents'] > 0:
            metrics['average_length'] = total_length / metrics['successful_agents']

        return metrics


class SystemMetrics:
    """Métriques système"""

    @staticmethod
    def compute_system_metrics(result: Dict[str, Any]) -> Dict[str, Any]:
        memory_status = result.get('memory_status', {})
        feedbacks = result.get('feedbacks', [])

        return {
            'memory': {
                'facts': memory_status.get('facts', 0),
                'messages_sent': memory_status.get('messages_sent', 0),
                'feedbacks': memory_status.get('feedbacks', 0)
            },
            'feedback_analysis': {
                'total_feedbacks': len(feedbacks),
                'pass_count': sum(1 for f in feedbacks if f.get('verdict') == 'PASS'),
                'improve_count': sum(1 for f in feedbacks if f.get('verdict') == 'IMPROVE'),
                'fail_count': sum(1 for f in feedbacks if f.get('verdict') == 'FAIL'),
                'average_score': np.mean([f.get('score', 0) for f in feedbacks]) if feedbacks else 0
            },
            'agents_used': result.get('selected_agents', [])
        }