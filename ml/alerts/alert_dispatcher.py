"""
Real-Time Alert Dispatcher for SIEM and SOC Webhooks.
Formats and dispatches high-priority intrusion alerts.

Author: Nancy (Machine Learning & ML Backend Lead)
"""
import json
import time
from typing import Any, Callable, Dict, List, Optional


class AlertNotification:
    """Standardized security alert payload for SIEM ingestion."""

    def __init__(
        self,
        alert_id: str,
        classification: str,
        severity: str,
        confidence: float,
        anomaly_score: float,
        src_ip: str,
        dst_ip: str,
        timestamp: float,
        action: str,
    ):
        self.alert_id = alert_id
        self.classification = classification
        self.severity = severity
        self.confidence = confidence
        self.anomaly_score = anomaly_score
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.timestamp = timestamp
        self.action = action

    def to_dict(self) -> Dict[str, Any]:
        """Serializes alert into standard JSON schema."""
        return {
            "alert_id": self.alert_id,
            "classification": self.classification,
            "severity": self.severity,
            "confidence": round(self.confidence, 4),
            "anomaly_score": round(self.anomaly_score, 4),
            "source_ip": self.src_ip,
            "destination_ip": self.dst_ip,
            "timestamp": self.timestamp,
            "recommended_action": self.action,
        }


class RealTimeAlertDispatcher:
    """Dispatches real-time security alerts based on severity filtering."""

    SEVERITY_PRIORITY = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "ZERO_DAY_SUSPECT": 4, "CRITICAL": 5}

    def __init__(self, min_severity: str = "MEDIUM"):
        self.min_priority = self.SEVERITY_PRIORITY.get(min_severity, 2)
        self.subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self.alert_history: List[Dict[str, Any]] = []

    def subscribe(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Registers a callback or webhook sender for alert notifications."""
        self.subscribers.append(callback)

    def dispatch(self, alert: AlertNotification) -> bool:
        """Evaluates priority and broadcasts alert to all registered subscribers."""
        priority = self.SEVERITY_PRIORITY.get(alert.severity, 1)
        if priority < self.min_priority:
            return False

        payload = alert.to_dict()
        self.alert_history.append(payload)

        for callback in self.subscribers:
            try:
                callback(payload)
            except Exception:
                pass
        return True
