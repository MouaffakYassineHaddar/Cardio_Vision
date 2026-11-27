# evaluation/llm_evaluator.py

import os
import time
import json
import math
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from openai import OpenAI
from typing import Dict, Any
from config import NVIDIA_MODEL, NVIDIA_BASE_URL

class LLMEvaluator:
    """Compare les performances des LLM (Groq vs NVIDIA) avec métriques de confiance et entropie"""

    def __init__(self):
        load_dotenv()
        #self.groq_key = os.getenv("GROQ_API_KEY")
        self.nvidia_key = os.getenv("NVIDIA_API_KEY")
        self.nvidia_base = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self.nvidia_base = NVIDIA_BASE_URL

    def _compute_entropy_confidence(self, logprobs_list):
        """
        Calcule l'entropie moyenne et la confiance moyenne à partir d'une liste de log-probabilités.
        Retourne (entropy, avg_confidence)
        """
        if not logprobs_list:
            return 0.0, 0.0
        # Convertir les logprobs en probabilités
        probs = [math.exp(lp) for lp in logprobs_list if lp is not None and lp > -100]
        if not probs:
            return 0.0, 0.0
        # Entropie moyenne (normalisée par le nombre de tokens)
        entropy = -sum(p * math.log(p) for p in probs if p > 0) / len(probs)
        # Confiance moyenne = probabilité moyenne du token choisi
        avg_conf = sum(probs) / len(probs)
        return entropy, avg_conf

    # NOTE: Groq a été retiré de ce comparatif (self.groq_key n'est plus
    # défini dans __init__). Seul NVIDIA est testé désormais — voir
    # test_nvidia(), compare() et compare_batch() ci-dessous.

    def test_nvidia(self, prompt: str) -> Dict[str, Any]:
        """Teste NVIDIA avec logprobs pour calculer entropie et confiance"""
        try:
            if not self.nvidia_key:
                return {"success": False, "error": "NVIDIA_API_KEY manquante"}

            client = OpenAI(
                base_url=self.nvidia_base,
                api_key=self.nvidia_key
            )

            messages = [{"role": "user", "content": prompt}]
            start = time.time()
            try:
                response = client.chat.completions.create(
                    model=NVIDIA_MODEL,
                    messages=messages,
                    temperature=0.6,
                    max_tokens=500,
                    logprobs=True,
                    top_logprobs=5,
                )
            except Exception:
                # Certains modèles/endpoints NVIDIA ne prennent pas en charge logprobs.
                response = client.chat.completions.create(
                    model=NVIDIA_MODEL,
                    messages=messages,
                    temperature=0.6,
                    max_tokens=500,
                )
            elapsed = time.time() - start

            content = response.choices[0].message.content
            # Récupération des logprobs
            logprobs = response.choices[0].logprobs
            if logprobs:
                token_logprobs = [token.logprob for token in logprobs.content]
            else:
                token_logprobs = []
            entropy, avg_conf = self._compute_entropy_confidence(token_logprobs)

            return {
                "success": True,
                "time": elapsed,
                "response": content,
                "provider": "NVIDIA",
                "model": NVIDIA_MODEL,
                "entropy": entropy,
                "confidence": avg_conf
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def compare(self, prompt: str) -> Dict[str, Any]:
        print(f"\n🔬 Comparaison LLM: {prompt[:50]}...")
        print("-"*40)
        nvidia_result = self.test_nvidia(prompt)
        print(f"🟢 NVIDIA: {nvidia_result.get('time', 0):.2f}s - {'✅' if nvidia_result.get('success') else '❌'}")
        if not nvidia_result.get("success"):
            print("   erreur :", nvidia_result.get("error"))
        return {"prompt": prompt, "nvidia": nvidia_result}

    def compare_batch(self, prompts: list) -> Dict[str, Any]:
        """Compare sur un lot de prompts (NVIDIA uniquement, Groq désactivé)"""
        results = {
            "total": len(prompts),
            "nvidia_success": 0,
            "nvidia_times": [],
            "nvidia_entropies": [],
            "nvidia_confidences": [],
            "details": []
        }

        for prompt in prompts:
            comparison = self.compare(prompt)

            if comparison["nvidia"].get("success"):
                results["nvidia_success"] += 1
                results["nvidia_times"].append(comparison["nvidia"]["time"])
                results["nvidia_entropies"].append(comparison["nvidia"].get("entropy", 0))
                results["nvidia_confidences"].append(comparison["nvidia"].get("confidence", 0))

            results["details"].append(comparison)

        # Statistiques
        for key in ["nvidia"]:
            if results[f"{key}_times"]:
                results[f"{key}_avg_time"] = sum(results[f"{key}_times"]) / len(results[f"{key}_times"])
                results[f"{key}_fastest"] = min(results[f"{key}_times"])
                results[f"{key}_slowest"] = max(results[f"{key}_times"])
            if results[f"{key}_entropies"]:
                results[f"{key}_avg_entropy"] = sum(results[f"{key}_entropies"]) / len(results[f"{key}_entropies"])
            if results[f"{key}_confidences"]:
                results[f"{key}_avg_confidence"] = sum(results[f"{key}_confidences"]) / len(results[f"{key}_confidences"])

        return results

    def save_results(self, results: Dict, filename: str = "llm_comparison.json"):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n📁 Résultats sauvegardés dans {filename}")