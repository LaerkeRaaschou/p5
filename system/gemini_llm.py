"""Gemini 4 as a drop-in replacement for the local model (inference.LLM).

Same interface as inference.LLM:  llm.generate(system, user) -> str
so main.py, prompts.py and the parsers work unchanged.

Select it in cfg/config.yaml with  `- llm: api`  (see cfg/llm/api.yaml).
"""

import json
import os
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel


GeminiModelName = Literal["gemini-4-neon", "gemini-4-argon"]
ThinkingLevel = Literal["LOW", "MEDIUM", "HIGH", "XHIGH"]


def load_api_key(api_key: str | None = None, env_file: Path | None = None) -> str:
    """API nøglen findes frem fra:
    1. Eksplicit `api_key` argument
    2. `GEMINI_API_KEY` environment variabel
    3. Lokal `.env` file i root (GEMINI_API_KEY=...) (SKAL IGNORERES I GIT)
    """
    if api_key:
        return api_key.strip()

    env_val = os.environ.get("GEMINI_API_KEY")
    if env_val:
        return env_val.strip()

    env_path = env_file or (Path(__file__).resolve().parent / ".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "GEMINI_API_KEY":
                return val.strip().strip('"').strip("'")

    raise RuntimeError("API nøgle ikke fundet (GEMINI_API_KEY i miljøet eller i .env).")


class GeminiLLM:
    """Gemini 4 (Neon or Argon) with the same interface as inference.LLM.

    Notes on Gemini 4:
    - temperature/top_p/top_k are not sent: Gemini 4 ignores them and rejects out-of-range values.
    - Reasoning effort is set with `thinking_level` ("XHIGH" only on gemini-4-neon).
    - `max_new_tokens` is shared between thinking and the answer, so it must be much larger
      than the local model's 800 - otherwise the thinking uses it all and the answer is empty.
    """

    def __init__(self,
                 model_name: GeminiModelName = "gemini-4-neon",
                 max_new_tokens: int = 16384,
                 thinking_level: ThinkingLevel = "LOW",
                 api_key: str | None = None,
                 env_file: Path | None = None):
        self.client = genai.Client(api_key=load_api_key(api_key, env_file))
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.thinking_level = thinking_level
        self.last_metadata: dict[str, Any] | None = None   # thinking trace + token usage of the last call

    def generate(self, system: str, user: str,
                 response_schema: type[BaseModel] | dict[str, Any] | None = None) -> str:
        """Same call as the local model: system prompt + user prompt -> answer text.
        Optional `response_schema` makes Gemini return JSON that follows the schema."""
        config_kwargs: dict[str, Any] = {
            "max_output_tokens": self.max_new_tokens,
            "system_instruction": system,
            "thinking_config": types.ThinkingConfig(
                thinking_level=self.thinking_level,
                include_thoughts=True,
            ),
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        thoughts: list[str] = []
        output_parts: list[str] = []
        candidate = response.candidates[0] if response.candidates else None
        if candidate and candidate.content and candidate.content.parts:
            for part in candidate.content.parts:
                if getattr(part, "thought", False):
                    thoughts.append(part.text or "")
                elif part.text:
                    output_parts.append(part.text)

        usage = getattr(response, "usage_metadata", None)
        self.last_metadata = {
            "model": self.model_name,
            "finish_reason": str(getattr(candidate, "finish_reason", None)),
            "thinking_trace": "\n".join(thoughts).strip(),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_token_count", None),
                "thoughts_tokens": getattr(usage, "thoughts_token_count", None),
                "output_tokens": getattr(usage, "candidates_token_count", None),
                "cached_tokens": getattr(usage, "cached_content_token_count", None),
            },
        }
        print(f"[Gemini] {self.model_name} finish={self.last_metadata['finish_reason']} "
              f"usage={self.last_metadata['usage']}", flush=True)

        # An empty answer (blocked, or thinking used all tokens) comes back as "".
        # The parsers in prompts.py then flag it instead of crashing.
        return "".join(output_parts).strip()


if __name__ == "__main__":
    # Test Gemini API forbindelse:  python gemini_llm.py
    llm = GeminiLLM(model_name="gemini-4-neon", thinking_level="LOW")
    answer = llm.generate(
        system="Du er en dansk klinisk beslutningsstøtteassistent.",
        user='Svar kun med gyldig JSON: {"status": "ok", "besked": "Forbindelse til Gemini 4 virker"}',
    )
    print("=== THINKING TRACE ===")
    print(llm.last_metadata["thinking_trace"] or "(ingen)")
    print("\n=== MODEL OUTPUT ===")
    print(answer)
    print("\n=== TOKEN USAGE ===")
    print(json.dumps(llm.last_metadata["usage"], indent=2))
