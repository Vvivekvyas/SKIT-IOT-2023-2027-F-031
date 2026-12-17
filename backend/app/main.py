"""
App entrypoint. Wires CORS, rate limiting, request IDs, error handling
and versioned routers.
Run with: uvicorn app.main:app --reload
Before first run: python -m app.db.seed
"""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import auth, datasets, predict, model, autoencoder, live, combined
from app.core.config import settings
from app.core.deps import CurrentUser, get_current_user
from app.core.errors import register_error_handlers
from app.core.limiter import limiter
from app.core.middleware import RequestIDMiddleware
from app.db.schema import ensure_schema
from app.ml.response_validator import ModelResponseError
from app.services.predictor import prediction_service

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Make sure tables and newer columns exist before the first request.
    ensure_schema()
    # Load the prediction model once. Never raises; if it fails, /predict answers 503.
    prediction_service.load()
    yield


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
app.state.limiter = limiter
register_error_handlers(app)


@app.exception_handler(ModelResponseError)
async def model_response_error_handler(request, exc):
    # Details go to the log only. The user gets a safe, generic message.
    logging.getLogger("ids.model").error("Invalid model output: %s", exc)
    return JSONResponse(
        status_code=502, content={"detail": "Model returned an invalid response"}
    )


app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)

app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
app.include_router(datasets.router, prefix=settings.API_V1_PREFIX)
app.include_router(predict.router, prefix=settings.API_V1_PREFIX)
app.include_router(model.router, prefix=settings.API_V1_PREFIX)
app.include_router(autoencoder.router, prefix=settings.API_V1_PREFIX)
app.include_router(live.router, prefix=settings.API_V1_PREFIX)
app.include_router(combined.router, prefix=settings.API_V1_PREFIX)


@app.get("/health")
def health():
    """Public - no auth required."""
    return {"status": "ok"}


@app.get(f"{settings.API_V1_PREFIX}/me")
def read_current_user(user: CurrentUser = Depends(get_current_user)):
    return {"username": user.username, "role": user.role}