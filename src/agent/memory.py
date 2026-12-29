"""Per-session conversation memory: in-process, bounded and expiring."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

from src.retrieval.taxonomy import canonical_location, canonical_skill

from .schemas import ChatMessage, PreferencePatch, Preferences

MAX_MESSAGES = 40


def merge_preferences(current: Preferences, patch: PreferencePatch) -> Preferences:
    """Apply a patch without mutating ``current``: clear, then replace, then add/remove."""
    values = current.model_dump()
    blank = Preferences().model_dump()
    for name in patch.clear:
        values[name] = blank[name]
    if patch.roles is not None:
        values["roles"] = _unique(patch.roles)
    if patch.locations is not None:
        values["locations"] = _unique(canonical_location(p) for p in patch.locations)
    removed = {canonical_skill(s).lower() for s in patch.remove_skills}
    skills = _unique([*values["skills"], *(canonical_skill(s) for s in patch.add_skills)])
    values["skills"] = [s for s in skills if s.lower() not in removed]
    if patch.remote is not None:
        values["remote"] = patch.remote
    if patch.min_salary is not None:
        values["min_salary"] = patch.min_salary
    return Preferences.model_validate(values)


def _unique(items) -> list[str]:
    seen: dict[str, str] = {}
    for item in items:
        seen.setdefault(item.lower(), item)
    return list(seen.values())


@dataclass
class Session:
    id: str
    created_at: float
    updated_at: float
    messages: list[ChatMessage] = field(default_factory=list)
    preferences: Preferences = field(default_factory=Preferences)
    last_match_ids: list[str] = field(default_factory=list)
    turns: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def commit(
        self, user: str, reply: str, preferences: Preferences, match_ids: list[str], now: float
    ) -> None:
        self.messages += [
            ChatMessage(role="user", content=user), ChatMessage(role="assistant", content=reply)
        ]
        del self.messages[:-MAX_MESSAGES]
        self.preferences = preferences
        self.last_match_ids = match_ids
        self.turns += 1
        self.updated_at = now


class SessionStore:
    def __init__(
        self, max_sessions: int = 1000, ttl_seconds: float = 3600,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.max_sessions, self.ttl, self.clock = max_sessions, ttl_seconds, clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def _evict(self) -> None:
        cutoff = self.clock() - self.ttl
        for key in [k for k, s in self._sessions.items() if s.updated_at < cutoff]:
            del self._sessions[key]
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            self._evict()
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str | None = None) -> Session:
        with self._lock:
            now = self.clock()
            key = session_id or uuid4().hex
            session = self._sessions.get(key)
            if session is None or session.updated_at < now - self.ttl:
                session = Session(key, now, now)
                self._sessions[key] = session
            session.updated_at = now
            self._sessions.move_to_end(key)
            self._evict()
            return session

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            self._evict()
            return len(self._sessions)
