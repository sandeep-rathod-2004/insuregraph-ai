import json
import time
from threading import Lock
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from .config import OPENAI_API_KEY, OPENAI_MAX_RETRIES, OPENAI_MODEL, OPENAI_TIMEOUT_SECONDS


class ProviderError(RuntimeError):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class ProviderNotConfigured(ProviderError):
    def __init__(self):
        super().__init__("provider_not_configured", "OpenAI is not configured. Set OPENAI_API_KEY on the backend.")


class StructuredOutputError(ProviderError):
    def __init__(self, message: str):
        super().__init__("invalid_structured_output", message)


class OpenAIProvider:
    def __init__(self, client: Any = None):
        self._client = client
        self._usage_lock = Lock()
        self._usage_totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    @property
    def usage_totals(self) -> dict[str, int]:
        with self._usage_lock:
            return self._usage_totals.copy()

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        with self._usage_lock:
            self._usage_totals["requests"] += 1
            if usage is None:
                return
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = getattr(usage, name, 0)
                if isinstance(value, int) and value >= 0:
                    self._usage_totals[name] += value

    @property
    def configured(self) -> bool:
        return bool(OPENAI_API_KEY)

    def status(self) -> dict[str, Any]:
        if not self.configured:
            return {"provider": "openai", "configured": False, "model": OPENAI_MODEL, "status": "missing_api_key"}
        if not OPENAI_API_KEY.startswith("sk-"):
            return {"provider": "openai", "configured": False, "model": OPENAI_MODEL, "status": "invalid_key_format"}
        return {"provider": "openai", "configured": True, "model": OPENAI_MODEL, "status": "configured"}

    def validate_credentials(self) -> dict[str, Any]:
        try:
            self._request(lambda client: client.models.retrieve(OPENAI_MODEL))
            return {"provider": "openai", "valid": True, "model": OPENAI_MODEL, "status": "valid"}
        except ProviderNotConfigured:
            return {"provider": "openai", "valid": False, "model": OPENAI_MODEL, "status": "missing_api_key"}
        except ProviderError as exc:
            return {"provider": "openai", "valid": False, "model": OPENAI_MODEL, "status": exc.code}

    def _get_client(self):
        if not self.configured:
            raise ProviderNotConfigured()
        if not OPENAI_API_KEY.startswith("sk-"):
            raise ProviderError("invalid_key_format", "OPENAI_API_KEY has an invalid format.")
        if self._client is None:
            self._client = OpenAI(
                api_key=OPENAI_API_KEY,
                timeout=OPENAI_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return self._client

    def _request(self, operation):
        client = self._get_client()
        for attempt in range(OPENAI_MAX_RETRIES + 1):
            try:
                return operation(client)
            except AuthenticationError as exc:
                raise ProviderError("invalid_credentials", "OpenAI rejected the configured credentials. Verify or rotate OPENAI_API_KEY.") from exc
            except PermissionDeniedError as exc:
                raise ProviderError("provider_permission_denied", "The configured OpenAI project cannot access this model.") from exc
            except RateLimitError as exc:
                if attempt < OPENAI_MAX_RETRIES:
                    response = getattr(exc, "response", None)
                    headers = getattr(response, "headers", {})
                    retry_after = headers.get("retry-after")
                    try:
                        delay = float(retry_after) if retry_after else 2 ** attempt
                    except (TypeError, ValueError):
                        delay = 2 ** attempt
                    time.sleep(min(max(delay, 0), 30))
                    continue
                raise ProviderError("rate_limited", "OpenAI rate limit persisted after retries. Retry later.", True) from exc
            except (APITimeoutError, APIConnectionError, InternalServerError) as exc:
                if attempt < OPENAI_MAX_RETRIES:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise ProviderError("provider_unavailable", "OpenAI request timed out or remained unavailable after retries.", True) from exc
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError("provider_request_failed", f"OpenAI request failed ({type(exc).__name__}).") from exc
        raise ProviderError("provider_request_failed", "OpenAI request did not complete.")

    def answer(self, question: str, context: str) -> str:
        if not context.strip():
            return "I could not find supporting information in the indexed documents."
        response = self._request(lambda client: client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": "Answer only from supplied evidence. If it does not support an answer, state that explicitly. Cite only source labels present in the evidence."},
                {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{context}\n\nGive a concise answer with citations."},
            ],
        ))
        self._record_usage(response)
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ProviderError("empty_provider_response", "OpenAI returned an empty answer.")
        return content.strip()

    def structured(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        schema_json = schema.model_json_schema()
        retry_prompt = prompt
        for attempt in range(2):
            response = self._request(lambda client: client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": f"Return only a JSON object matching this schema: {schema_json}"},
                    {"role": "user", "content": retry_prompt},
                ],
            ))
            self._record_usage(response)
            content = response.choices[0].message.content or ""
            try:
                parsed = json.loads(content)
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                if attempt == 0:
                    retry_prompt = (
                        f"{prompt}\n\nThe previous response was invalid. Return a corrected JSON object "
                        "that satisfies the schema exactly. Do not add fields or omit required fields."
                    )
                    continue
                raise StructuredOutputError(
                    "OpenAI response did not match the requested structured schema after one correction attempt."
                ) from exc
        raise StructuredOutputError("OpenAI did not return valid structured output.")


provider = OpenAIProvider()
