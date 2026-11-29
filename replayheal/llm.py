"""Minimal LLM client with caching, retries, and cost accounting.

Backends:
  gemini  Google AI Studio (free tier) via ``google-genai``; needs GEMINI_API_KEY
  openai  any OpenAI-compatible server (OPENAI_BASE_URL, OPENAI_API_KEY), e.g. vLLM/Ollama
  fake    deterministic canned replies, for tests without network access

Every call's prompt+reply is cached on disk (keyed by model and prompt hash), so
re-running an experiment costs nothing and gives identical results. Dollar cost
is computed from list prices even on the free tier, to report what a paid
deployment would cost.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import random
import time
from dataclasses import dataclass, field

# USD per 1M tokens (input, output). List prices; used for reporting only.
PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "default": (0.50, 2.00),
}

# Hard spending cap across all LLM objects in this process (list-price dollars, uncached calls only).
BUDGET_USD = float(os.environ.get("RH_BUDGET_USD", "inf"))
_SPENT = {"usd": 0.0}


class BudgetExceeded(RuntimeError):
    pass


CACHE_DIR = pathlib.Path(os.environ.get("RH_CACHE_DIR", pathlib.Path(__file__).resolve().parents[1] / ".llm_cache"))


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    dollars: float = 0.0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "Usage"):
        self.calls += other.calls
        self.cached_calls += other.cached_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.dollars += other.dollars


@dataclass
class LLM:
    model: str
    backend: str = "gemini"
    temperature: float = 0.0
    max_output_tokens: int = 2048
    usage: Usage = field(default_factory=Usage)
    use_cache: bool = True

    # ---------------------------------------------------------------- public
    def complete(self, prompt: str, system: str = "") -> tuple[str, Usage]:
        key = hashlib.sha256(json.dumps([self.backend, self.model, self.temperature, system, prompt]).encode()).hexdigest()
        path = CACHE_DIR / f"{key}.json"
        if self.use_cache and path.exists():
            d = json.loads(path.read_text())
            u = Usage(calls=1, cached_calls=1, input_tokens=d["in"], output_tokens=d["out"], dollars=self._price(d["in"], d["out"]))
            self.usage.add(u)
            return d["text"], u
        if _SPENT["usd"] >= BUDGET_USD:
            raise BudgetExceeded(f"spent ${_SPENT['usd']:.2f} of RH_BUDGET_USD=${BUDGET_USD:.2f}")
        text, tin, tout = self._call_with_retries(prompt, system)
        _SPENT["usd"] += self._price(tin, tout)
        if self.use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "in": tin, "out": tout, "model": self.model}))
        u = Usage(calls=1, input_tokens=tin, output_tokens=tout, dollars=self._price(tin, tout))
        self.usage.add(u)
        return text, u

    # --------------------------------------------------------------- private
    def _price(self, tin: int, tout: int) -> float:
        pin, pout = PRICES.get(self.model, PRICES["default"])
        return (tin * pin + tout * pout) / 1e6

    def _call_with_retries(self, prompt, system, tries: int = 8):
        delay = 2.0
        for attempt in range(tries):
            try:
                return self._call(prompt, system)
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                retryable = any(s in msg for s in ("429", "resource_exhausted", "rate", "500", "503", "unavailable", "timeout", "deadline"))
                if not retryable or attempt == tries - 1:
                    raise
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def _call(self, prompt, system):
        if self.backend == "fake":
            if "CANDIDATES" in prompt:
                text = "Reason: closest match.\nAnswer: 0"
            elif "VERDICT" in prompt:
                text = "VERDICT: yes"
            else:
                text = "Thought: nothing to do.\nAction: noop()"
            return text, len(prompt) // 4, len(text) // 4
        if self.backend == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            # Gemini 3.5 models think by default; "low" keeps cost down for these short decisions.
            thinking = types.ThinkingConfig(thinking_level="low") if self.model.startswith("gemini-3.5") else None
            cfg = types.GenerateContentConfig(
                temperature=self.temperature, max_output_tokens=self.max_output_tokens,
                system_instruction=system or None, thinking_config=thinking,
            )
            r = client.models.generate_content(model=self.model, contents=prompt, config=cfg)
            m = r.usage_metadata
            tin = m.prompt_token_count or 0
            tout = (m.candidates_token_count or 0) + (getattr(m, "thoughts_token_count", 0) or 0)
            return r.text or "", tin, tout
        if self.backend == "openai":
            from openai import OpenAI

            client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"), api_key=os.environ.get("OPENAI_API_KEY", "x"))
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            r = client.chat.completions.create(model=self.model, messages=msgs, temperature=self.temperature,
                                               max_tokens=self.max_output_tokens)
            u = r.usage
            return r.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens
        raise ValueError(f"unknown backend {self.backend}")


def make_llm(kind: str = "cheap") -> LLM:
    backend = os.environ.get("RH_BACKEND", "gemini")
    if kind == "cheap":
        model = os.environ.get("RH_CHEAP_MODEL", "gemini-3.1-flash-lite")
    else:
        model = os.environ.get("RH_STRONG_MODEL", "gemini-3.5-flash")
    return LLM(model=model, backend=backend)
