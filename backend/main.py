import json
import logging
import sqlite3
from collections import deque
from contextlib import asynccontextmanager
from hmac import compare_digest
from math import ceil
from threading import Lock
from time import monotonic

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Settings
from .database import Database
from .eml import parse_eml
from .predictor import Predictor
from .schemas import Analytics, BatchInput, EmailInput, EmlPrediction, History, Prediction

logger = logging.getLogger("uvicorn.error")


class PredictionRequests:
    def __init__(self, app, limits, secret, rate_limit):
        self.app = app
        self.limits = limits
        self.authorization = b"Bearer " + secret.encode("utf-8") if secret else None
        self.rate_limit = rate_limit
        self.requests = deque()
        self.lock = Lock()

    def reserve(self):
        with self.lock:
            now = monotonic()
            while self.requests and now - self.requests[0] >= 60:
                self.requests.popleft()
            if len(self.requests) >= self.rate_limit:
                return max(1, ceil(60 - (now - self.requests[0])))
            self.requests.append(now)
            return 0

    async def __call__(self, scope, receive, send):
        limit = self.limits.get(scope.get("path")) if scope.get("method") == "POST" else None
        if limit is None:
            await self.app(scope, receive, send)
            return
        if self.authorization is not None:
            authorization = [value for name, value in scope["headers"] if name == b"authorization"]
            if len(authorization) != 1 or not compare_digest(authorization[0], self.authorization):
                response = JSONResponse({"detail": "Unauthorized."}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
            retry = self.reserve()
            if retry:
                response = JSONResponse({"detail": "The demo is busy. Try again in a minute."}, status_code=429,
                                        headers={"Retry-After": str(retry)})
                await response(scope, receive, send)
                return
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                response = JSONResponse({"detail": "Request exceeds the size limit."}, status_code=413)
                await response(scope, receive, send)
                return
            body.extend(chunk)
            more = message.get("more_body", False)

        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(settings=None):
    settings = settings or Settings()
    database = None if settings.demo_mode else Database(settings.db_path)

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        try:
            if database is not None:
                await run_in_threadpool(database.initialize)
            app.state.predictor = await run_in_threadpool(Predictor)
        except Exception as exc:
            logger.error(json.dumps({"event": "startup_failed", "error_type": type(exc).__name__}))
        else:
            logger.info(json.dumps({"event": "model_ready", "version": app.state.predictor.metadata["model_version"]}))
        yield

    app = FastAPI(title="Email Spam Detection System", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None if settings.demo_mode else "/openapi.json",
                  redirect_slashes=not settings.demo_mode)
    if not settings.demo_mode:
        app.mount("/swagger-assets", StaticFiles(directory=ROOT / "backend" / "swagger"), name="swagger-assets")
    json_row_limit = settings.max_chars * 12 + 256
    app.add_middleware(PredictionRequests, secret=settings.api_secret, rate_limit=settings.rate_limit, limits={
        "/predict": json_row_limit,
        "/predict/batch": (json_row_limit + 1) * settings.max_batch + 64,
        "/predict/eml": settings.max_upload + 65536,
    })

    def ready():
        if app.state.predictor is None:
            raise HTTPException(503, "Prediction service is unavailable.")
        return app.state.predictor

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(status_code=422, content={
            "detail": "Invalid input. Supply a non-empty subject or body using text fields, "
                      "or check the upload and pagination parameters."
        })

    @app.exception_handler(sqlite3.Error)
    async def storage_error(request, exc):
        logger.error(json.dumps({"event": "storage_failed", "error_type": type(exc).__name__}))
        return JSONResponse({"detail": "Prediction storage is temporarily unavailable."}, status_code=503)

    def classify(texts, source):
        if any(len(text) > settings.max_chars for text in texts):
            raise HTTPException(413, f"An email exceeds the {settings.max_chars:,}-character limit.")
        predictions = ready().predict(texts, source)
        if database is not None:
            database.insert(predictions)
            logger.info(json.dumps({"event": "predictions_saved", "source": source, "count": len(predictions)}))
        return predictions

    @app.get("/docs", include_in_schema=False)
    def swagger_docs():
        if settings.demo_mode:
            raise HTTPException(404, "API documentation is available in the local app.")
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=f"{app.title} - API Documentation",
            swagger_js_url="/swagger-assets/swagger-ui-bundle.js",
            swagger_css_url="/swagger-assets/swagger-ui.css",
            swagger_favicon_url="/swagger-assets/favicon-32x32.png",
            swagger_ui_parameters={"validatorUrl": None},
        )

    @app.get("/health")
    def health():
        ready()
        return {"status": "ready"}

    @app.get("/model-info")
    def model_info():
        return {
            **ready().metadata,
            "demo_mode": settings.demo_mode,
            "limits": {"max_chars": settings.max_chars, "max_batch": settings.max_batch,
                       "max_upload": settings.max_upload},
        }

    @app.post("/predict", response_model=Prediction)
    def predict(email: EmailInput):
        return classify([email.text], "manual")[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def batch(payload: BatchInput):
        if not payload.emails:
            raise HTTPException(422, "Supply at least one email.")
        if len(payload.emails) > settings.max_batch:
            raise HTTPException(413, f"A batch can contain up to {settings.max_batch} emails.")
        return classify([email.text for email in payload.emails], "CSV")

    @app.post("/predict/eml", response_model=EmlPrediction)
    async def eml(file: UploadFile = File(...)):
        if not (file.filename or "").lower().endswith(".eml"):
            raise HTTPException(415, "Only .eml files are supported.")
        raw = await file.read(settings.max_upload + 1)
        if len(raw) > settings.max_upload:
            raise HTTPException(413, "The EML file exceeds the upload size limit.")
        try:
            subject, body = await run_in_threadpool(parse_eml, raw)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        email = EmailInput(subject=subject, body=body)
        results = await run_in_threadpool(classify, [email.text], "EML")
        return {"prediction": results[0], "subject": subject, "body": body}

    @app.get("/history", response_model=History)
    def history(page: int = Query(1, ge=1, le=1_000_000), page_size: int = Query(20, ge=1, le=100)):
        if database is None:
            raise HTTPException(404, "Shared prediction history is disabled in demo mode.")
        ready()
        return database.history(page, page_size)

    @app.get("/analytics", response_model=Analytics)
    def analytics():
        if database is None:
            raise HTTPException(404, "Shared analytics are disabled in demo mode.")
        ready()
        return database.analytics()

    return app


app = create_app()
