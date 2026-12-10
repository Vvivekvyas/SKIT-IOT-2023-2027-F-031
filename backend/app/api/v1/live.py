import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api.v1.model import _name, role_required
from app.core.limiter import limiter
from app.ml.autoencoder_service import autoencoder_manager
from app.ml.live_monitor import live_monitor
from app.ml.model_service import model_manager
from app.schemas.autoencoder_schemas import LiveIngestRequest

logger = logging.getLogger("ids.live")
router = APIRouter(prefix="/live", tags=["Live Detection"])


def _severity(is_attack: bool, is_anomaly: bool) -> str:
    if is_attack and is_anomaly:
        return "high"
    if is_attack or is_anomaly:
        return "medium"
    return "none"


@router.post("/ingest")
@limiter.limit("120/minute")
def ingest(
    request: Request,
    body: LiveIngestRequest,
    user=Depends(role_required("analyst", "admin")),
):
    rows = [f.features for f in body.flows]
    try:
        version, preds = model_manager.predict(rows)
        _, threshold, ae_results = autoencoder_manager.score(rows)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    benign_label = model_manager.current().info["labels"][0]
    events = []
    flagged = 0
    for flow, p, a in zip(body.flows, preds, ae_results):
        is_attack = p["label"] != benign_label
        is_anomaly = a["is_anomaly"]
        event = {
            "src_ip": flow.src_ip,
            "dst_ip": flow.dst_ip,
            "src_port": flow.src_port,
            "dst_port": flow.dst_port,
            "protocol": flow.protocol,
            "label": p["label"],
            "confidence": p["confidence"],
            "reconstruction_error": a["reconstruction_error"],
            "anomaly_score": a["anomaly_score"],
            "is_attack": is_attack,
            "is_anomaly": is_anomaly,
            "severity": _severity(is_attack, is_anomaly),
            "model_version": version,
        }
        events.append(live_monitor.add(event))
        if is_attack or is_anomaly:
            flagged += 1

    logger.info("live ingest by=%s flows=%d flagged=%d", _name(user), len(events), flagged)
    return {
        "model_version": version,
        "processed": len(events),
        "flagged": flagged,
        "events": events,
    }


@router.get("/alerts")
@limiter.limit("120/minute")
def alerts(
    request: Request,
    since_id: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    user=Depends(role_required("viewer", "analyst", "admin")),
):
    return live_monitor.alerts(since_id=since_id, limit=limit)


@router.get("/stats")
@limiter.limit("120/minute")
def stats(request: Request, user=Depends(role_required("viewer", "analyst", "admin"))):
    return live_monitor.stats()