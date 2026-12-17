import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.v1.model import _name, role_required
from app.core.limiter import limiter
from app.ml.combined_service import combined_predictor
from app.schemas.combined_schemas import CombinedRequest, CombinedResponse

logger = logging.getLogger("ids.combined")
router = APIRouter(prefix="/combined", tags=["Combined Prediction"])


@router.post("/predict", response_model=CombinedResponse)
@limiter.limit("30/minute")
def combined_predict(
    request: Request,
    body: CombinedRequest,
    user=Depends(role_required("analyst", "admin")),
):
    try:
        out = combined_predictor.predict(body.features)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    logger.info(
        "combined by=%s rows=%d version=%s",
        _name(user),
        len(body.features),
        out["model_version"],
    )
    return out