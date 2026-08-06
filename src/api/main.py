"""
FastAPI app — docs/03-app-flow.md. Startup never blocks on a model existing
(docs/02-trd.md §10): the process comes up, serves /health honestly, reaps
any orphaned training job from a previous crash, and accepts /train.
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src import config
from src.api.logging_config import configure_logging, request_id_var
from src.api.routers import health, metrics, models, predict, similar, status, train
from src.store import db
from src.store.loader import loader

configure_logging()
logger = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.apply_schema()
    reaped = db.reap_orphans()
    if reaped:
        logger.warning("reaped %d orphaned training job(s) from a previous run", reaped)
    state = loader.reload()
    logger.info("startup complete: model status=%s reason=%s", state.status, state.reason)
    yield


app = FastAPI(title="Trending Content Prediction API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[config.CORS_ALLOW_ORIGIN],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    incoming = request.headers.get("X-Request-ID")
    rid = incoming or str(uuid.uuid4())
    token = request_id_var.set(rid)
    start = time.monotonic()
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = rid
    elapsed_ms = (time.monotonic() - start) * 1000
    logger.info("%s %s -> %s (%.1fms)", request.method, request.url.path,
                getattr(response, "status_code", "?"), elapsed_ms)
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    fields = {}
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"] if p != "body")
        fields[loc or "body"] = err["msg"]
    return JSONResponse(
        status_code=422,
        content={"error": "validation_error", "fields": fields, "request_id": request_id_var.get()},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    detail = exc.detail
    if isinstance(detail, dict):
        body = {**detail, "request_id": request_id_var.get()}
    else:
        body = {"error": "http_error", "detail": str(detail), "request_id": request_id_var.get()}
    return JSONResponse(status_code=exc.status_code, content=body)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    rid = request_id_var.get()
    logger.exception("unhandled exception on %s %s (request_id=%s)", request.method, request.url.path, rid)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": "an unexpected error occurred", "request_id": rid},
    )


app.include_router(health.router, tags=["health"])
app.include_router(train.router, tags=["train"])
app.include_router(status.router, tags=["status"])
app.include_router(predict.router, tags=["predict"])
app.include_router(similar.router, tags=["similar"])
app.include_router(metrics.router, tags=["metrics"])
app.include_router(models.router, tags=["models"])
