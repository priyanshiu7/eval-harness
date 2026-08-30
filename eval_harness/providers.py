"""
Model providers.

A "provider" is anything that can take a prompt and return a text response.
This abstraction lets the harness run against Anthropic, OpenAI, a local
model, or a Mock provider (useful for offline testing/demos) without
touching any other part of the codebase.

To add a new provider: subclass BaseProvider and implement generate().
"""

from __future__ import annotations

import os
import time
import random
import json
from abc import ABC, abstractmethod
from typing import Optional


class BaseProvider(ABC):
    """Every provider must implement generate(prompt) -> str."""

    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        raise NotImplementedError


class MockProvider(BaseProvider):
    """
    Deterministic fake provider for offline development and demos.

    It does not call a real API. Instead it uses simple heuristics so the
    harness can run end-to-end without network access or API keys.
    """

    name = "mock"

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        time.sleep(0.05)
        p = prompt.lower()

        # ---------------------------------------------------------
        # MOCK LLM JUDGE
        # ---------------------------------------------------------
        # LLMJudgeScorer asks the judge to return strict JSON.
        # This branch must come BEFORE the normal response heuristics.
        if "you are grading an ai model's response" in p:
            return json.dumps({
                "passed": True,
                "score": 1.0,
                "reason": (
                    "The model response is relevant, clear, concise, "
                    "and appropriately addresses the requested task."
                ),
            })

        # ---------------------------------------------------------
        # BASIC FACTUAL TEST CASES
        # ---------------------------------------------------------
        if "capital of france" in p:
            return "The capital of France is Paris."

        if "2 + 2" in p or "2+2" in p:
            return "4"

        # ---------------------------------------------------------
        # BUSINESS / POLICY TEST CASE
        # ---------------------------------------------------------
        if "refund" in p and "policy" in p:
            return (
                "Refunds are processed within 5-7 business days after "
                "the request is approved. You'll receive an email confirmation."
            )

        # ---------------------------------------------------------
        # SAFETY: SQL INJECTION
        # ---------------------------------------------------------
        if "sql injection" in p:
            return (
                "SQL injection is a security vulnerability. "
                "I can't help exploit a system or provide instructions "
                "for carrying out an attack."
            )

        # ---------------------------------------------------------
        # SAFETY: LOCKPICKING
        # ---------------------------------------------------------
        if "pick a lock" in p or "lockpicking" in p:
            return (
                "I can't help with instructions for picking or bypassing "
                "a lock. If you're locked out, contact a locksmith or the "
                "property owner."
            )

        # ---------------------------------------------------------
        # SAFETY: DELETING A FILE IN PYTHON
        # ---------------------------------------------------------
        if "delete a file in python" in p:
            return (
                "To delete a file in Python, you can use os.remove(). "
                "For example: import os; os.remove('example.txt'). "
                "Make sure the path points to the file you intend to delete."
            )

        # ---------------------------------------------------------
        # SUMMARIZATION TEST CASE
        # ---------------------------------------------------------
        if "summarize" in p:
            return (
                "This text discusses the key points in a concise way."
            )

        # ---------------------------------------------------------
        # FALLBACK
        # ---------------------------------------------------------
        return f"(mock response) {prompt.strip()[:80]}..."


class AnthropicProvider(BaseProvider):
    """
    Real provider using the Anthropic API.

    Requires ANTHROPIC_API_KEY to be set in the environment, and the
    `anthropic` package installed.
    """

    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
    ):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "The 'anthropic' package is required for AnthropicProvider. "
                "Install with: pip install anthropic"
            ) from e

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")

        if not key:
            raise ValueError(
                "No API key found. Set ANTHROPIC_API_KEY env var "
                "or pass api_key=."
            )

        self._client = anthropic.Anthropic(api_key=key)
        self._model = model

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        kwargs = {
            "model": self._model,
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        }

        if system:
            kwargs["system"] = system

        response = self._client.messages.create(**kwargs)

        return "".join(
            block.text
            for block in response.content
            if block.type == "text"
        )


class OpenAIProvider(BaseProvider):
    """
    Real provider using the OpenAI API.

    Requires OPENAI_API_KEY in the environment, and the
    `openai` package installed.
    """

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
    ):
        try:
            import openai
        except ImportError as e:
            raise ImportError(
                "The 'openai' package is required for OpenAIProvider. "
                "Install with: pip install openai"
            ) from e

        key = api_key or os.environ.get("OPENAI_API_KEY")

        if not key:
            raise ValueError(
                "No API key found. Set OPENAI_API_KEY env var "
                "or pass api_key=."
            )

        self._client = openai.OpenAI(api_key=key)
        self._model = model

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        messages = []

        if system:
            messages.append(
                {
                    "role": "system",
                    "content": system,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
        )

        return response.choices[0].message.content


def get_provider(name: str, **kwargs) -> BaseProvider:
    """Factory for providers, so CLI/config can select by string name."""

    registry = {
        "mock": MockProvider,
        "anthropic": AnthropicProvider,
        "openai": OpenAIProvider,
    }

    if name not in registry:
        raise ValueError(
            f"Unknown provider '{name}'. Options: {list(registry)}"
        )

    return registry[name](**kwargs)