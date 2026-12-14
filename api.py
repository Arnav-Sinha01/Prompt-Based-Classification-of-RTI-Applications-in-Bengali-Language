"""
REST API: route an RTI application (English or Bengali) to the central public authority that should answer it.

    uvicorn api:app --host 127.0.0.1 --port 8000          # OpenAPI docs at /docs

Low-confidence routings are flagged `needs_review` instead of being sent to a possibly wrong office. The threshold
comes from artifacts/router_meta.json, where it was chosen on validation data (see reports/eval.md).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from rti_router import __version__
from rti_router.labels import AUTHORITIES
from rti_router.models import HybridRouter, detect_language, route

ROOT = Path(__file__).resolve().parent
ARTIFACT = Path(os.environ.get("RTI_ARTIFACT", ROOT / "artifacts" / "router.joblib"))
META = ARTIFACT.with_name("router_meta.json")
MAX_CHARS = int(os.environ.get("RTI_MAX_CHARS", "2000"))
MAX_BATCH = int(os.environ.get("RTI_MAX_BATCH", "64"))

logger = logging.getLogger("rti.api")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")


class RouterService:
    """Loads the router once, on first use (the encoder is about 470 MB), and is thread-safe."""

    def __init__(self) -> None:
        self._router = None
        self._lock = threading.Lock()
        self.meta: dict = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
        self.threshold = float(os.environ.get("RTI_REVIEW_THRESHOLD", self.meta.get("threshold", 0.2)))

    @property
    def loaded(self) -> bool:
        return self._router is not None

    def get(self):
        if self._router is None:
            with self._lock:
                if self._router is None:
                    if not ARTIFACT.exists():
                        raise HTTPException(503, "Model artifact missing. Run `python -m rti_router.evaluate` first.")
                    started = time.perf_counter()
                    self._router = HybridRouter.load(ARTIFACT)
                    self._router.predict_proba(["warm-up"])  # pulls the encoder into memory now, not on a user request
                    logger.info("router loaded in %.1fs", time.perf_counter() - started)
        return self._router


service = RouterService()


def get_service() -> RouterService:
    return service


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.environ.get("RTI_PRELOAD", "0") == "1":
        await run_in_threadpool(service.get)
    yield


app = FastAPI(
    title="RTI Router API",
    version=__version__,
    description="Routes Right to Information applications written in English or Bengali to the right central public authority.",
    lifespan=lifespan,
)


# ── Schemas ──────────────────────────────────────────────────────────────────


class RouteRequest(BaseModel):
    text: str = Field(..., min_length=1, examples=["আমার আধার কার্ডে নামের বানান ভুল আছে।"])
    top_k: int = Field(3, ge=1, le=5)

    @field_validator("text")
    @classmethod
    def _has_words(cls, v: str) -> str:
        v = v.strip()
        if detect_language(v) == "unknown":
            raise ValueError("text must contain English or Bengali words")
        return v


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=5)


class Alternative(BaseModel):
    label: str
    authority: str
    confidence: float


class RouteResponse(BaseModel):
    label: str
    authority: str
    confidence: float
    language: Literal["en", "bn", "unknown"]
    needs_review: bool = Field(description="True when confidence is below the review threshold: send to a human.")
    alternatives: list[Alternative]


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    model: str | None
    model_loaded: bool
    review_threshold: float


# ── Middleware ───────────────────────────────────────────────────────────────


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    response.headers["x-process-time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


# ── Routes ───────────────────────────────────────────────────────────────────


@app.get("/health", response_model=Health, tags=["ops"])
def health(svc: RouterService = Depends(get_service)) -> Health:
    return Health(
        status="ok", version=__version__, model=svc.meta.get("model"), model_loaded=svc.loaded, review_threshold=svc.threshold
    )


@app.get("/v1/authorities", tags=["routing"])
def authorities() -> list[dict]:
    return [{"label": a.id, "authority": a.name, "description": a.description} for a in AUTHORITIES]


def _route(svc: RouterService, texts: list[str], k: int) -> list[RouteResponse]:
    router = svc.get()
    return [RouteResponse(**vars(r)) for r in route(router, texts, threshold=svc.threshold, k=k)]


@app.post("/v1/route", response_model=RouteResponse, tags=["routing"])
async def route_one(req: RouteRequest, svc: RouterService = Depends(get_service)) -> RouteResponse:
    if len(req.text) > MAX_CHARS:
        raise HTTPException(413, f"Text longer than {MAX_CHARS} characters.")
    return (await run_in_threadpool(_route, svc, [req.text], req.top_k))[0]


@app.post("/v1/route/batch", response_model=list[RouteResponse], tags=["routing"])
async def route_batch(req: BatchRequest, svc: RouterService = Depends(get_service)) -> list[RouteResponse]:
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"At most {MAX_BATCH} texts per batch.")
    texts = [t.strip() for t in req.texts]
    bad = [i for i, t in enumerate(texts) if detect_language(t) == "unknown" or len(t) > MAX_CHARS]
    if bad:
        raise HTTPException(422, f"Texts at positions {bad} are empty, have no English/Bengali words, or are too long.")
    return await run_in_threadpool(_route, svc, texts, req.top_k)
