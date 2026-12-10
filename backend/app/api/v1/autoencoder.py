import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.v1.model import _name, role_required
from app.core.limiter import limiter
from app.ml.autoencoder_service import autoencoder_manager
from app.schemas.autoencoder_schemas import AutoencoderRequest, AutoencoderResponse

logger = logging.getLogger("ids.autoencoder")
router = APIRouter(prefix="/autoencoder", tags=["Autoencoder"])


@router.get("/info")
@limiter.limit("60/minute")
def autoencoder_info(
    request: Request, user=Depends(role_required("viewer", "analyst", "admin"))
):
    s = autoencoder_manager.current()
    return {
        "model_version": s.version,
        "num_features": s.num_features,
        "threshold": s.threshold,
    }


@router.post("/predict", response_model=AutoencoderResponse)
@limiter.limit("30/minute")
def autoencoder_predict(
    request: Request,
    body: AutoencoderRequest,
    user=Depends(role_required("analyst", "admin")),
):
    try:
        version, threshold, results = autoencoder_manager.score(body.features)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    logger.info("autoencoder by=%s rows=%d version=%s", _name(user), len(body.features), version)
    return {"model_version": version, "threshold": threshold, "results": results}