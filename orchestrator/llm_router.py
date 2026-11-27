# orchestrator/llm_router.py
"""
Routeur LLM : chaque "route" = un modèle chez un provider (Groq direct, NVIDIA direct,
ou OpenRouter si tu ajoutes "providers" dans la route).

- Chaque agent a une route principale et une route de secours (AUTRE provider) :
  si un provider est à court de tokens (429) ou ne répond pas, l'agent bascule.
- Chaque route suit sa consommation de tokens (fenêtre 60 s + compteur journalier)
  et peut être bridée via "tpm" / "tpd" dans config.ROUTES.
- Les routes d'un même "group" (ex. nvidia) partagent la même limite de concurrence,
  puisqu'elles utilisent la même clé API.
"""

import os
import time
import threading
from collections import deque

from openai import OpenAI, RateLimitError

from config import ROUTES, AGENT_ROUTES, AGENT_REASONING, TEMP_BY_AGENT

MAX_ROUNDS = int(os.getenv("LLM_MAX_ROUNDS", "4"))   # tours d'essai (avec attente) avant d'abandonner


class MissingKeyError(Exception):
    pass


_clients: dict = {}
_clients_lock = threading.Lock()


def _get_client(cfg: dict) -> OpenAI:
    key_env, base = cfg["api_key_env"], cfg["base_url"]
    with _clients_lock:
        if (base, key_env) not in _clients:
            api_key = os.getenv(key_env)
            if not api_key:
                raise MissingKeyError(f"{key_env} manquante dans .env")
            _clients[(base, key_env)] = OpenAI(
                base_url=base, api_key=api_key, timeout=300.0, max_retries=0
            )
        return _clients[(base, key_env)]


_group_sems: dict = {}


def _sem_for(name: str, cfg: dict) -> threading.Semaphore:
    group = cfg.get("group", name)
    if group not in _group_sems:
        _group_sems[group] = threading.Semaphore(cfg.get("max_concurrent", 2))
    return _group_sems[group]


class _Route:
    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = cfg
        self.sem = _sem_for(name, cfg)
        self.lock = threading.Lock()
        self.window = deque()          # (timestamp, tokens) sur 60 s
        self.day_tokens = 0
        self.day_start = time.time()
        self.cooldown_until = 0.0
        self.dead = False              # route inutilisable (404/401/403/clé absente)
        self.total_tokens = 0
        self.calls = 0

    def _purge(self, now: float):
        while self.window and now - self.window[0][0] > 60:
            self.window.popleft()
        if now - self.day_start > 86400:
            self.day_start, self.day_tokens = now, 0

    def available(self) -> bool:
        now = time.time()
        with self.lock:
            self._purge(now)
            if self.dead or now < self.cooldown_until:
                return False
            tpd = self.cfg.get("tpd")
            return not (tpd and self.day_tokens >= tpd)

    def wait_for_budget(self, estimate: int):
        """Bloque tant que la fenêtre 60 s dépasserait le plafond tpm."""
        tpm = self.cfg.get("tpm")
        if not tpm:
            return
        while True:
            with self.lock:
                now = time.time()
                self._purge(now)
                used = sum(t for _, t in self.window)
                if used + estimate <= tpm or not self.window:
                    return
                wait = 60 - (now - self.window[0][0]) + 0.5
            print(f"⏳ [{self.name}] plafond TPM atteint, attente {wait:.0f}s")
            time.sleep(max(wait, 0.5))

    def record(self, tokens: int):
        with self.lock:
            self.window.append((time.time(), tokens))
            self.day_tokens += tokens
            self.total_tokens += tokens
            self.calls += 1

    def cool_down(self, seconds: float):
        with self.lock:
            self.cooldown_until = time.time() + seconds


_routes = {name: _Route(name, cfg) for name, cfg in ROUTES.items()}


def usage_report() -> dict:
    """Consommation par route (utile à la fin d'un batch d'éval)."""
    return {
        n: {"calls": r.calls, "tokens": r.total_tokens, "day_tokens": r.day_tokens}
        for n, r in _routes.items()
    }


def route_label(agent_name: str) -> str:
    primary, fallback = AGENT_ROUTES[agent_name]
    return f"{primary} (secours: {fallback})"


def _extra_body(route: _Route, agent_name: str) -> dict:
    cfg = route.cfg
    r = AGENT_REASONING.get(agent_name, {})
    body: dict = {}
    style = cfg.get("reasoning_style")
    if style == "effort":            # gpt-oss sur Groq : reasoning_effort low|medium|high
        body["reasoning_effort"] = r.get("effort", "low")
    elif style == "nemotron":        # Nemotron 3 sur NVIDIA : thinking on/off
        body["chat_template_kwargs"] = {"enable_thinking": r.get("enabled", True)}
    elif style == "openrouter" and r:
        body["reasoning"] = r
    if cfg.get("providers"):         # uniquement si la route passe par OpenRouter
        body["provider"] = {"order": cfg["providers"], "allow_fallbacks": False}
    return body


def _call_route(route: _Route, agent_name: str, messages, max_tokens: int) -> str:
    client = _get_client(route.cfg)
    prompt_chars = sum(len(m.get("content", "") or "") for m in messages)
    prompt_est = int(prompt_chars / 3.5 * 1.15)   # marge 15 %
    tpm = route.cfg.get("tpm")
    if tpm:
        max_tokens = max(512, min(max_tokens, tpm - prompt_est - 200))
    estimate = prompt_est + max_tokens
    route.wait_for_budget(estimate)

    with route.sem:
        t0 = time.time()
        resp = client.chat.completions.create(
            model=route.cfg["model"],
            messages=messages,
            temperature=TEMP_BY_AGENT.get(agent_name, 0.2),
            max_tokens=max_tokens,
            timeout=float(route.cfg.get("timeout", 300)),
            extra_body=_extra_body(route, agent_name) or None,
        )
    elapsed = time.time() - t0

    usage = getattr(resp, "usage", None)
    used = getattr(usage, "total_tokens", None) or estimate
    route.record(used)

    reasoning_tok = 0
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        reasoning_tok = getattr(details, "reasoning_tokens", 0) or 0
    print(
        f"✅ [{route.name}] {agent_name}: {used} tokens "
        f"(dont raisonnement {reasoning_tok}) en {elapsed:.1f}s — "
        f"cumul route: {route.total_tokens}"
    )

    choice = resp.choices[0]
    if choice.finish_reason == "length":
        print(f"⚠️ [{route.name}] {agent_name}: réponse coupée (max_tokens={max_tokens}). "
              f"Le raisonnement compte dans max_tokens : baisse l'effort ou augmente MAX_TOKENS_*.")
    return choice.message.content or ""


def call(agent_name: str, messages, max_tokens: int) -> str:
    order = list(AGENT_ROUTES[agent_name])      # [principale, secours]
    last_err = None

    for round_no in range(1, MAX_ROUNDS + 1):
        alive = [r for r in order if not _routes[r].dead]
        if not alive:
            break
        ready = [r for r in alive if _routes[r].available()]
        if not ready:
            nxt = min(alive, key=lambda r: _routes[r].cooldown_until)
            wait = max(_routes[nxt].cooldown_until - time.time(), 0)
            print(f"⏳ {agent_name}: routes en pause, attente {wait:.0f}s (tour {round_no}/{MAX_ROUNDS})")
            time.sleep(min(wait, 120) + 0.5)
            ready = [r for r in alive if _routes[r].available()] or alive

        for rname in ready:
            route = _routes[rname]
            try:
                return _call_route(route, agent_name, messages, max_tokens)
            except MissingKeyError as e:
                last_err = e
                route.dead = True
                print(f"❌ [{rname}] route DÉSACTIVÉE : {e}")
            except RateLimitError as e:
                last_err = e
                msg = str(e).lower()
                retry_after = None
                try:
                    retry_after = float(e.response.headers.get("retry-after"))
                except Exception:
                    pass
                daily = "per day" in msg or "(tpd)" in msg or "daily" in msg
                route.cool_down(3600 if daily else (retry_after or 20))
                print(f"🛑 [{rname}] 429 {'(quota journalier)' if daily else '(limite par minute / surcharge)'} "
                      f"-> autre provider / nouvel essai")
            except Exception as e:
                last_err = e
                status = getattr(e, "status_code", None)
                if status in (401, 403, 404):
                    # 404 = modèle introuvable chez ce provider ; 401/403 = clé refusée
                    route.dead = True
                    print(f"❌ [{rname}] route DÉSACTIVÉE (HTTP {status}). Vérifie le modèle / la clé "
                          f"dans config.ROUTES : {str(e)[:250]}")
                else:
                    route.cool_down(600 if status == 402 else 15)
                    print(f"⚠️ [{rname}] erreur {status or type(e).__name__}: {str(e)[:200]} -> bascule")

    raise last_err if last_err else RuntimeError(f"Aucune route LLM utilisable pour {agent_name}")