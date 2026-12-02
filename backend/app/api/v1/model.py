import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.limiter import limiter
from app.core.deps import get_current_user
from app.ml import model_registry
from app.ml.model_service import model_manager
from app.schemas.model_schemas import (
    PredictRequest,
    PredictResponse,
    VersionRegisterRequest,
)

logger = logging.getLogger("ids.model")
router = APIRouter(prefix="/model", tags=["Model"])


def _role(user):
    return getattr(user, "role", None) or (user.get("role") if isinstance(user, dict) else None)


def _name(user):
    return getattr(user, "username", None) or "unknown"


def role_required(*roles):
    def checker(user=Depends(get_current_user)):
        role = _role(user)
        if hasattr(role, "value"):
            role = role.value
        if role not in roles:
            raise HTTPException(status_code=403, detail="Not enough permissions")
        return user

    return checker


@router.get("/info")
@limiter.limit("60/minute")
def model_info(request: Request, user=Depends(role_required("viewer", "analyst", "admin"))):
    service = model_manager.current()
    return {"active_version": service.version, **service.info}


@router.post("/predict", response_model=PredictResponse)
@limiter.limit("30/minute")
def predict(
    request: Request,
    body: PredictRequest,
    user=Depends(role_required("analyst", "admin")),
):
    try:
        version, results = model_manager.predict(body.features)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    logger.info("predict by=%s rows=%d version=%s", _name(user), len(body.features), version)
    return {"model_version": version, "predictions": results}


@router.get("/versions")
@limiter.limit("30/minute")
def versions(request: Request, user=Depends(role_required("analyst", "admin"))):
    return model_registry.list_versions()


@router.post("/versions", status_code=201)
@limiter.limit("10/minute")
def register_version(
    request: Request,
    body: VersionRegisterRequest,
    user=Depends(role_required("admin")),
):
    try:
        model_registry.register_version(
            body.version, body.description, body.num_features, body.labels
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logger.info("register version=%s by=%s", body.version, _name(user))
    return {"message": f"Version {body.version} registered"}


@router.post("/versions/{version}/activate")
@limiter.limit("10/minute")
def activate_version(
    request: Request, version: str, user=Depends(role_required("admin"))
):
    try:
        model_registry.set_active_version(version)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    logger.info("activate version=%s by=%s", version, _name(user))
    return {"message": f"Version {version} is now active"}