"""Pluggable multi-agent ModelRouter supporting Gemini (google-genai), LiteLLM, and offline mocks."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from codev.config.schema import ModelsConfig
from codev.observability import RunLedger
from codev.tools.caveman import caveman_system_directive

T = TypeVar("T", bound=BaseModel)
AgentRole = Literal["intake", "planner", "coder", "reviewer"]


class ModelInvocationError(RuntimeError):
    """Raised when primary and fallback model invocations fail."""


def _extract_json_payload(raw_text: str) -> str:
    """Extract JSON object/array from raw text or fenced markdown code block."""
    stripped = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fence_match:
        return fence_match.group(1).strip()
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return stripped[first_brace : last_brace + 1]
    return stripped


class ModelRouter:
    """Role-aware model router with structured output parsing, fallbacks, and RunLedger tracking."""

    def __init__(
        self,
        config: ModelsConfig | None = None,
        ledger: RunLedger | None = None,
        mock_handler: Callable[[AgentRole, str, str, type[BaseModel] | None], Any] | None = None,
    ) -> None:
        self.config = config or ModelsConfig()
        self.ledger = ledger or RunLedger()
        self._mock_handler = mock_handler
        self._unavailable_models: set[str] = set()
        self._discovered_gemini_models: list[str] | None = None

    def model_for_role(self, role: AgentRole) -> str:
        return getattr(self.config.roles, role)

    def _candidate_models_for_role(self, role: AgentRole) -> list[str]:
        raw = [self.model_for_role(role), *self.config.fallbacks]
        deduped = list(dict.fromkeys(raw))
        active = [m for m in deduped if m not in self._unavailable_models]
        return active or deduped

    def _discover_available_gemini_models(self) -> list[str]:
        if self._discovered_gemini_models is not None:
            return self._discovered_gemini_models
        if self.config.provider != "gemini" or self._mock_handler is not None:
            self._discovered_gemini_models = []
            return []
        try:
            from google import genai

            api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip().strip("'\"")
            if not api_key:
                self._discovered_gemini_models = []
                return []
            client = genai.Client(api_key=api_key)
            names: list[str] = []
            for m in client.models.list():
                mname = str(getattr(m, "name", "") or "").removeprefix("models/")
                actions = getattr(m, "supported_actions", None) or []
                if not mname.startswith("gemini"):
                    continue
                if any(tag in mname for tag in ("tts", "image", "embedding", "live", "audio", "veo", "imagen")):
                    continue
                if actions and "generateContent" not in actions:
                    continue
                names.append(mname)
            self._discovered_gemini_models = names
            return names
        except Exception:
            self._discovered_gemini_models = []
            return []

    def generate_text(
        self,
        *,
        role: AgentRole,
        prompt: str,
        system_prompt: str = "",
        use_caveman: bool = True,
        temperature: float | None = None,
    ) -> str:
        self.ledger.check_budget()
        full_system = (
            f"{system_prompt}\n\n{caveman_system_directive()}".strip()
            if use_caveman
            else system_prompt.strip()
        )
        temp = self.config.temperature if temperature is None else temperature

        candidates = self._candidate_models_for_role(role)
        errors: list[str] = []

        idx = 0
        while idx < len(candidates):
            model_name = candidates[idx]
            idx += 1
            t0 = time.monotonic()
            try:
                text, in_tok, out_tok = self._call_backend(
                    role=role,
                    model_name=model_name,
                    prompt=prompt,
                    system_prompt=full_system,
                    temperature=temp,
                    response_schema=None,
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self.ledger.record_model_call(
                    role=role,
                    model=model_name,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    duration_ms=elapsed_ms,
                )
                return text
            except Exception as exc:
                if exc.__class__.__name__ == "BudgetExceededError":
                    raise
                err_str = str(exc)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    self._unavailable_models.add(model_name)
                    if idx == len(candidates):
                        for disc in self._discover_available_gemini_models():
                            if disc not in candidates and disc not in self._unavailable_models:
                                candidates.append(disc)
                errors.append(f"{model_name}: {exc}")

        raise ModelInvocationError(f"All model candidates failed for role '{role}': {'; '.join(errors)}")

    def generate_structured(
        self,
        *,
        role: AgentRole,
        prompt: str,
        schema: type[T],
        system_prompt: str = "",
        use_caveman: bool = True,
        temperature: float | None = None,
    ) -> T:
        """Generate and validate a typed Pydantic response for an agent role."""
        self.ledger.check_budget()
        full_system = (
            f"{system_prompt}\n\n{caveman_system_directive()}".strip()
            if use_caveman
            else system_prompt.strip()
        )
        temp = self.config.temperature if temperature is None else temperature

        candidates = self._candidate_models_for_role(role)
        errors: list[str] = []

        idx = 0
        while idx < len(candidates):
            model_name = candidates[idx]
            idx += 1
            t0 = time.monotonic()
            try:
                raw_or_obj, in_tok, out_tok = self._call_backend(
                    role=role,
                    model_name=model_name,
                    prompt=prompt,
                    system_prompt=full_system,
                    temperature=temp,
                    response_schema=schema,
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self.ledger.record_model_call(
                    role=role,
                    model=model_name,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    duration_ms=elapsed_ms,
                )
                if isinstance(raw_or_obj, schema):
                    return raw_or_obj
                if isinstance(raw_or_obj, dict):
                    return schema.model_validate(raw_or_obj)
                payload = _extract_json_payload(str(raw_or_obj))
                return schema.model_validate_json(payload)
            except Exception as exc:
                if exc.__class__.__name__ == "BudgetExceededError":
                    raise
                err_str = str(exc)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    self._unavailable_models.add(model_name)
                    if idx == len(candidates):
                        for disc in self._discover_available_gemini_models():
                            if disc not in candidates and disc not in self._unavailable_models:
                                candidates.append(disc)
                errors.append(f"{model_name}: {exc}")

        raise ModelInvocationError(
            f"All structured model candidates failed for role '{role}' ({schema.__name__}): {'; '.join(errors)}"
        )

    def _call_backend(
        self,
        *,
        role: AgentRole,
        model_name: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        response_schema: type[BaseModel] | None,
    ) -> tuple[Any, int, int]:
        if self.config.provider == "mock" or self._mock_handler is not None:
            if self._mock_handler is None:
                raise ModelInvocationError("Provider is 'mock' but no mock_handler was supplied.")
            result = self._mock_handler(role, prompt, system_prompt, response_schema)
            est_in = max(1, (len(prompt) + len(system_prompt)) // 4)
            est_out = max(1, len(str(result)) // 4)
            return result, est_in, est_out

        if self.config.provider == "gemini" and model_name.startswith("gemini"):
            return self._call_google_genai(
                model_name=model_name,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                response_schema=response_schema,
            )

        return self._call_litellm(
            model_name=model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            response_schema=response_schema,
        )

    def _call_google_genai(
        self,
        *,
        model_name: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        response_schema: type[BaseModel] | None,
    ) -> tuple[Any, int, int]:
        from google import genai
        from google.genai import types

        api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip().strip("'\"")
        use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
        if use_vertex:
            client = genai.Client(vertexai=True)
        else:
            if not api_key:
                raise ModelInvocationError(
                    "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable for Gemini provider."
                )
            client = genai.Client(api_key=api_key)

        cfg_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": 65536,
        }
        if system_prompt:
            cfg_kwargs["system_instruction"] = system_prompt
        if response_schema is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_schema"] = response_schema

        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

        parsed = getattr(resp, "parsed", None)
        if response_schema is not None and parsed is not None:
            return parsed, in_tok, out_tok
        return (resp.text or ""), in_tok, out_tok

    def _call_litellm(
        self,
        *,
        model_name: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        response_schema: type[BaseModel] | None,
    ) -> tuple[Any, int, int]:
        import litellm

        messages: list[dict[str, str]] = []
        if system_prompt:
            sys_content = system_prompt
            if response_schema is not None:
                schema_json = json.dumps(response_schema.model_json_schema())
                sys_content += (
                    f"\n\nRespond ONLY with valid JSON conforming to this JSON Schema:\n{schema_json}"
                )
            messages.append({"role": "system", "content": sys_content})
        elif response_schema is not None:
            schema_json = json.dumps(response_schema.model_json_schema())
            messages.append(
                {
                    "role": "system",
                    "content": f"Respond ONLY with valid JSON conforming to this JSON Schema:\n{schema_json}",
                }
            )
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if response_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        resp = litellm.completion(**kwargs)
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return content, in_tok, out_tok
