"""LLM providers: a deterministic stub and any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from src.config import Settings
from src.retrieval.models import JobPosting

from .grounding import explain
from .parsing import parse_message
from .schemas import AgentAnswer, PreferencePatch, Preferences, SearchJobsArgs

Message = dict[str, Any]  # OpenAI chat message shape
PREFERENCES_MARKER = "CURRENT_PREFERENCES="


class ProviderError(RuntimeError):
    """The model endpoint failed or returned something unusable."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON, validated by the agent


@dataclass(frozen=True)
class Completion:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, messages: list[Message], *, final: bool) -> Completion:
        """Tool-calling step, or (``final``) the structured AgentAnswer without tools."""


def tool_specs() -> list[dict[str, Any]]:
    def spec(name: str, description: str, schema: type[BaseModel]) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": name, "description": description, "parameters": schema.model_json_schema()}}

    return [
        spec("update_preferences",
             "Record job preferences stated or changed in the latest user message.",
             PreferencePatch),
        spec("search_jobs",
             "Hybrid search over job postings. Stored location, remote and salary preferences "
             "are applied automatically.", SearchJobsArgs),
    ]


class StubProvider:
    """Rule-based stand-in that speaks the same tool-calling protocol as a real model."""

    name = "stub"
    model = "stub-rules-v1"

    def complete(self, messages: list[Message], *, final: bool) -> Completion:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        results = {m["name"]: json.loads(m["content"])
                   for m in messages[last_user:] if m["role"] == "tool"}
        stored = Preferences.model_validate_json(
            messages[0]["content"].split(PREFERENCES_MARKER, 1)[1].splitlines()[0])
        prefs = stored
        if "update_preferences" in results:
            prefs = Preferences.model_validate(results["update_preferences"]["preferences"])
        if final:
            return Completion(content=self._answer(results, prefs).model_dump_json())

        patch, _ = parse_message(messages[last_user]["content"], stored)
        if not results and not patch.is_empty():
            return self._call("update_preferences", patch)
        if "search_jobs" not in results:
            query = self._query([m["content"] for m in messages if m["role"] == "user"], prefs)
            if query:
                return self._call("search_jobs", SearchJobsArgs(query=query[:500]))
        return Completion(content="ready")

    @staticmethod
    def _call(name: str, args: BaseModel) -> Completion:
        body = args.model_dump_json(exclude_defaults=True)
        return Completion(tool_calls=[ToolCall(f"call_{name}", name, body)])

    @staticmethod
    def _query(user_messages: list[str], prefs: Preferences) -> str:
        """Roles and skills plus leftover topic words since the role last changed."""
        topics: list[str] = []
        for text in user_messages:
            patch, leftover = parse_message(text)
            if patch.roles or "roles" in patch.clear:
                topics = []
            topics += leftover.split()
        words = [*prefs.roles, *prefs.skills, *dict.fromkeys(topics)]
        # Filters alone ("remote in Berlin") are still a valid search.
        return " ".join(words) or " ".join(prefs.locations) or ("job" if not prefs.is_empty() else "")

    @staticmethod
    def _answer(results: dict[str, Any], prefs: Preferences) -> AgentAnswer:
        if "search_jobs" not in results:
            return AgentAnswer(
                reply="Tell me the role, skills, location, remote preference or minimum salary "
                      "you want, and I will search.", matches=[])
        found = results["search_jobs"]
        jobs = [JobPosting.model_validate(job) for job in found["jobs"]]
        if not jobs:
            return AgentAnswer(
                reply="No postings satisfy your location, remote and salary preferences together. "
                      "Try relaxing one of them.", matches=[])
        noun = "match" if len(jobs) == 1 else "matches"
        return AgentAnswer(
            reply=f"Here {'is' if len(jobs) == 1 else 'are'} {len(jobs)} {noun} from "
                  f"{found['eligible_jobs']:,} postings that meet your filters. "
                  f"The top result is {jobs[0].title} at {jobs[0].company}.",
            matches=[explain(job, prefs, found["query"]) for job in jobs],
        )


class OpenAICompatibleProvider:
    """Any ``/chat/completions`` server: OpenAI, Ollama, vLLM, LM Studio, llama.cpp."""

    def __init__(
        self, name: str, model: str, base_url: str, api_key: str | None = None,
        timeout: float = 60.0, transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name, self.model = name, model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport)

    def complete(self, messages: list[Message], *, final: bool) -> Completion:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if final:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "agent_answer", "strict": True, "schema": AgentAnswer.model_json_schema()}}
        else:
            body["tools"] = tool_specs()
        try:
            response = self._client.post("/chat/completions", json=body)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            calls = [
                ToolCall(str(c.get("id") or f"call_{i}"), c["function"]["name"],
                         c["function"].get("arguments") or "{}")
                for i, c in enumerate(message.get("tool_calls") or [])
            ]
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"model endpoint returned HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"model endpoint unreachable: {type(exc).__name__}") from exc
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise ProviderError("model endpoint returned an unexpected response shape") from exc
        return Completion(content=message.get("content"), tool_calls=calls)


def build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "stub":
        return StubProvider()
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("LLM_PROVIDER=openai needs OPENAI_API_KEY")
        return OpenAICompatibleProvider(
            "openai", settings.llm_model or "gpt-4o-mini",
            settings.llm_base_url or "https://api.openai.com/v1",
            settings.openai_api_key, settings.llm_timeout)
    # The OpenAI key is deliberately not forwarded to a local server.
    return OpenAICompatibleProvider(
        "local", settings.llm_model or "llama3.1",
        settings.llm_base_url or "http://localhost:11434/v1", None, settings.llm_timeout)
