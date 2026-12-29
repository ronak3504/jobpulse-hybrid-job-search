"""FastAPI application. Run with ``uvicorn src.api.app:app``."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.agent.agent import JobAgent
from src.agent.memory import SessionStore
from src.agent.providers import LLMProvider, ProviderError, build_provider
from src.config import ROOT, Settings
from src.eval.harness import FrozenSetError, build_eval_engine, load_latest, run_eval, save_report
from src.eval.schemas import EvalReport
from src.retrieval.dataset import generate_jobs, load_jobs, write_jobs
from src.retrieval.embeddings import EmbedderChoice, load_embedder
from src.retrieval.engine import HybridSearchEngine
from src.retrieval.models import SearchResult

from .schemas import (
    ChatLatency,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    EvalRunRequest,
    HealthResponse,
    SearchRequest,
    SessionId,
    SessionResponse,
)

log = logging.getLogger(__name__)
WEB = ROOT / "web"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


class State:
    """Everything the endpoints need, built once at startup."""

    def __init__(self, settings: Settings, provider: LLMProvider | None = None) -> None:
        self.settings = settings
        self.provider = provider or build_provider(settings)
        if not settings.data_path.exists():
            log.info("generating postings at %s", settings.data_path)
            write_jobs(generate_jobs(), settings.data_path)
        self.choice: EmbedderChoice = load_embedder(settings.embedding_provider)
        self.fusion = {"bm25_weight": settings.bm25_weight, "dense_weight": settings.dense_weight,
                       "rrf_k": settings.rrf_k}
        self.engine = HybridSearchEngine(
            load_jobs(settings.data_path), self.choice, cache_dir=settings.cache_dir, **self.fusion)
        self.sessions = SessionStore()
        self.agent = JobAgent(self.engine, self.provider)
        self.eval_lock = threading.Lock()
        self._eval_engine: HybridSearchEngine | None = None

    def eval_engine(self) -> HybridSearchEngine:
        """Built on first use; callers hold ``eval_lock``."""
        if self._eval_engine is None:
            self._eval_engine = build_eval_engine(
                self.choice, self.settings.cache_dir, **self.fusion)
        return self._eval_engine


def create_app(settings: Settings | None = None, provider: LLMProvider | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.jobpulse = State(settings or Settings.from_env(), provider)
        yield

    app = FastAPI(
        title="JobPulse", version="1.0.0", lifespan=lifespan,
        description="Hybrid semantic job search with a stateful, grounded LLM agent.")

    def state(request: Request) -> State:
        return request.app.state.jobpulse

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.exception_handler(ProviderError)
    async def provider_error(_: Request, exc: ProviderError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        s = state(request)
        return HealthResponse(
            status="ok", corpus_size=len(s.engine.jobs),
            embedding_provider=s.choice.embedder.name, embedding_requested=s.choice.requested,
            embedding_fallback=s.choice.fallback_reason,
            llm_provider=s.provider.name, llm_model=s.provider.model,
            active_sessions=len(s.sessions))

    @app.post("/search", response_model=SearchResult)
    def search(body: SearchRequest, request: Request) -> SearchResult:
        s = state(request)
        effective = [
            default if given is None else given
            for given, default in ((body.bm25_weight, s.engine.bm25_weight),
                                   (body.dense_weight, s.engine.dense_weight))]
        if body.mode == "hybrid" and not any(effective):
            raise HTTPException(422, "bm25_weight and dense_weight cannot both be zero")
        return s.engine.search(
            body.query, top_k=body.top_k, filters=body.filters, mode=body.mode,
            bm25_weight=body.bm25_weight, dense_weight=body.dense_weight, rrf_k=body.rrf_k)

    @app.post("/chat", response_model=ChatResponse, responses={502: {"model": ErrorResponse}})
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        s = state(request)
        session = s.sessions.get_or_create(body.session_id)
        turn = s.agent.chat(session, body.message, s.sessions.clock())
        return ChatResponse(
            session_id=session.id, turn=turn.number, reply=turn.reply,
            preferences=turn.preferences, matches=turn.matches, tool_calls=turn.tools,
            schema_report=turn.schema_report, grounding=turn.grounding,
            latency=ChatLatency(search=turn.search.latency if turn.search else None,
                                llm_ms=turn.llm_ms, total_ms=turn.total_ms),
            llm_provider=s.provider.name, llm_model=s.provider.model)

    not_found = {404: {"model": ErrorResponse}}

    @app.get("/sessions/{session_id}", response_model=SessionResponse, responses=not_found)
    def get_session(session_id: Annotated[SessionId, Path()], request: Request) -> SessionResponse:
        session = state(request).sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "session not found")
        with session.lock:
            return SessionResponse(
                session_id=session.id, created_at=_iso(session.created_at),
                updated_at=_iso(session.updated_at), turns=session.turns,
                preferences=session.preferences, messages=list(session.messages),
                last_match_ids=session.last_match_ids)

    @app.delete("/sessions/{session_id}", status_code=204, responses=not_found)
    def delete_session(session_id: Annotated[SessionId, Path()], request: Request) -> Response:
        if not state(request).sessions.delete(session_id):
            raise HTTPException(404, "session not found")
        return Response(status_code=204)

    @app.get("/eval/latest", response_model=EvalReport, responses=not_found)
    def eval_latest(request: Request) -> EvalReport:
        try:
            report = load_latest(state(request).settings.results_dir)
        except ValueError as exc:
            log.warning("unreadable evaluation report: %s", exc)
            raise HTTPException(500, "latest evaluation report is unreadable; re-run it") from exc
        if report is None:
            raise HTTPException(404, "no evaluation report yet; POST /eval/run to create one")
        return report

    @app.post("/eval/run", response_model=EvalReport,
              responses={409: {"model": ErrorResponse}, 502: {"model": ErrorResponse}})
    def eval_run(request: Request, body: EvalRunRequest | None = None) -> EvalReport:
        s = state(request)
        if not s.eval_lock.acquire(blocking=False):
            raise HTTPException(409, "an evaluation is already running")
        try:
            report = run_eval(s.eval_engine(), s.provider, body.limit if body else None)
            save_report(report, s.settings.results_dir)
            return report
        except FrozenSetError as exc:
            raise HTTPException(500, str(exc)) from exc
        finally:
            s.eval_lock.release()

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(WEB / "index.html", headers={
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                                       "frame-ancestors 'none'; base-uri 'none'"})

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds")


app = create_app()
