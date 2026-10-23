"""Ways to run the judge. Uses only the standard library (no extra packages).

  AnthropicBackend         Claude via the Messages API. Needs ANTHROPIC_API_KEY.
  OpenAICompatibleBackend  Any OpenAI-style /chat/completions server: OpenAI, Groq, OpenRouter,
                           Gemini's compatible endpoint, or FREE local models with Ollama.
                           Needs JUDGE_BASE_URL, JUDGE_MODEL (and JUDGE_API_KEY if the server wants one).
  RuleBasedBackend         No network, no LLM: simple heuristics (llm_judge/rules.py).

The API keys are read from environment variables and are never printed or saved.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

# Many services sit behind a firewall that blocks Python's default client name ("Python-urllib")
# with "403 error code 1010", so we always announce ourselves with our own name.
USER_AGENT = "sdlc-agent-roi-judge/1.0"

RETRY_STATUS = {429, 500, 502, 503, 529}
FATAL_STATUS = {401, 403, 404}
MAX_ATTEMPTS = 3


class JudgeBackendError(Exception):
    """Raised when the model API cannot be used. `fatal` errors (bad key, unknown model) are not retried."""

    def __init__(self, message: str, status: Optional[int] = None, fatal: bool = False):
        super().__init__(message)
        self.status = status
        self.fatal = fatal


def _post_json(url: str, headers: Dict[str, str], body: Optional[Dict[str, Any]], timeout: int = 90) -> Dict[str, Any]:
    """POST a JSON body (or GET when body is None) and return the parsed JSON reply, with retries."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"User-Agent": USER_AGENT, **headers}
    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        wait = 2 ** attempt
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            hint = ""
            if e.code == 403 and "1010" in detail:
                hint = " (the service's firewall blocked this request; this is NOT necessarily a wrong key)"
            last_error = JudgeBackendError(f"HTTP {e.code}: {detail}{hint}", status=e.code, fatal=e.code in FATAL_STATUS)
            if e.code not in RETRY_STATUS:
                raise last_error
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after:  # the service tells us how long to wait (common on free tiers)
                try:
                    wait = min(60.0, max(0.0, float(retry_after)))
                except ValueError:
                    pass
            else:  # some services only say it in the message: "Please try again in 17.7s"
                m = re.search(r"try again in ([0-9.]+)s", detail)
                if m:
                    wait = min(60.0, float(m.group(1)) + 1.0)
        except (urllib.error.URLError, TimeoutError) as e:
            last_error = JudgeBackendError(f"Network error: {e}")
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(wait)
    raise last_error


def parse_json_text(text: str) -> Dict[str, Any]:
    """Parse a JSON object from model text, tolerating markdown code fences."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output")
    return json.loads(text[start:end + 1])


class RuleBasedBackend:
    name = "rule_based"
    model = None
    is_rule_based = True


class AnthropicBackend:
    name = "anthropic"
    is_rule_based = False
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, max_tokens: int = 1500):
        self.model = model or os.environ.get("JUDGE_MODEL") or "claude-haiku-5-5"
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens
        if not self.api_key:
            raise JudgeBackendError("ANTHROPIC_API_KEY is not set (put it in the .env file: python run_judge.py --init-env)", fatal=True)

    def review(self, system: str, user: str, tool: Dict[str, Any]) -> Dict[str, Any]:
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": 0, "system": system,
                "messages": [{"role": "user", "content": user}],
                "tools": [tool], "tool_choice": {"type": "tool", "name": tool["name"]}}
        try:
            data = _post_json(self.URL, headers, body)
        except JudgeBackendError as e:
            # Some models reject the temperature setting: retry once without it.
            if e.status == 400 and "temperature" in str(e).lower():
                body.pop("temperature")
                data = _post_json(self.URL, headers, body)
            else:
                raise
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                return block["input"]
        for block in data.get("content", []):
            if block.get("type") == "text":
                return parse_json_text(block["text"])
        raise ValueError("Model reply had no tool call and no text")


class OpenAICompatibleBackend:
    name = "openai_compatible"
    is_rule_based = False

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None):
        self.base_url = (base_url or os.environ.get("JUDGE_BASE_URL") or "").rstrip("/")
        self.model = model or os.environ.get("JUDGE_MODEL")
        self.api_key = api_key or os.environ.get("JUDGE_API_KEY") or "none"
        if not self.base_url or not self.model:
            raise JudgeBackendError("JUDGE_BASE_URL and JUDGE_MODEL must be set (put them in the .env file: python run_judge.py --init-env)", fatal=True)

    def review(self, system: str, user: str, tool: Dict[str, Any]) -> Dict[str, Any]:
        names = tool["input_schema"]["properties"]["criteria"]["items"]["properties"]["name"]["enum"]
        example = {
            "criteria": [{"name": n, "score": 3, "rationale": "one short sentence"} for n in names],
            "summary": "one sentence", "strengths": ["..."], "risks": ["..."], "suggested_fix": "",
            "missing_evidence": ["..."], "judge_confidence": 50}
        sys2 = system.replace(
            "Return your review ONLY by calling the submit_review tool.",
            "Reply with ONLY one JSON object, no other text. Scores are whole numbers from 1 to 5. "
            "Include EVERY criterion in the criteria list, using exactly these names: " + ", ".join(names) + ".\n"
            "Example of the exact shape:\n" + json.dumps(example))
        body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": sys2}, {"role": "user", "content": user}]}
        headers = {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        url = f"{self.base_url}/chat/completions"
        try:
            data = _post_json(url, headers, body)
        except JudgeBackendError as e:
            # Some models do not support JSON mode: retry once without it (the prompt already asks for JSON).
            if e.status == 400 and "json" in str(e).lower():
                body.pop("response_format")
                data = _post_json(url, headers, body)
            else:
                raise
        return parse_json_text(data["choices"][0]["message"]["content"])


def list_models(base_url: Optional[str] = None, api_key: Optional[str] = None) -> list:
    """Model names the OpenAI-style service accepts (GET {base_url}/models)."""
    base_url = (base_url or os.environ.get("JUDGE_BASE_URL") or "").rstrip("/")
    api_key = api_key or os.environ.get("JUDGE_API_KEY") or "none"
    if not base_url:
        raise JudgeBackendError("JUDGE_BASE_URL is not set (put it in the .env file: python run_judge.py --init-env)",
                                fatal=True)
    data = _post_json(f"{base_url}/models", {"Authorization": f"Bearer {api_key}"}, None)
    return sorted(m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m)


def make_backend(kind: str = "auto", model: Optional[str] = None):
    """kind: auto | anthropic | openai_compatible | rule_based"""
    if kind == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            kind = "anthropic"
        elif os.environ.get("JUDGE_BASE_URL"):
            kind = "openai_compatible"
        else:
            kind = "rule_based"
    if kind == "anthropic":
        return AnthropicBackend(model=model)
    if kind == "openai_compatible":
        return OpenAICompatibleBackend(model=model)
    if kind == "rule_based":
        return RuleBasedBackend()
    raise ValueError(f"Unknown backend '{kind}'")
