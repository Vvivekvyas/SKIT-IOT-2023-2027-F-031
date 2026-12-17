"""
Unit Tests for Real-Time Alert Dispatcher & Severity Routing.
Validates payload serialization, minimum severity filtering, and error handling.

Author: Nancy (Machine Learning & ML Backend Lead)
"""
import pytest
from ml.alerts.alert_dispatcher import AlertNotification, RealTimeAlertDispatcher


def test_alert_notification_serialization():
    """Validates serialization of AlertNotification into standard JSON schema."""
    alert = AlertNotification(
        alert_id="ALT-101",
        classification="DDoS",
        severity="CRITICAL",
        confidence=0.9654,
        anomaly_score=0.8821,
        src_ip="10.0.0.5",
        dst_ip="192.168.1.1",
        timestamp=1700000000.0,
        action="BLOCK_IMMEDIATE",
    )
    d = alert.to_dict()
    assert d["alert_id"] == "ALT-101"
    assert d["classification"] == "DDoS"
    assert d["severity"] == "CRITICAL"
    assert d["confidence"] == 0.9654
    assert d["anomaly_score"] == 0.8821
    assert d["source_ip"] == "10.0.0.5"
    assert d["destination_ip"] == "192.168.1.1"
    assert d["recommended_action"] == "BLOCK_IMMEDIATE"


def test_alert_dispatcher_filtering():
    """Verifies low-severity alerts are filtered out according to min_severity cutoff."""
    dispatcher = RealTimeAlertDispatcher(min_severity="HIGH")
    received = []
    dispatcher.subscribe(lambda payload: received.append(payload))

    low_alert = AlertNotification(
        "ALT-01", "BENIGN", "LOW", 0.99, 0.05, "1.1.1.1", "2.2.2.2", 1000.0, "ALLOW"
    )
    dispatched_low = dispatcher.dispatch(low_alert)
    assert dispatched_low is False
    assert len(received) == 0

    crit_alert = AlertNotification(
        "ALT-02", "Bot", "CRITICAL", 0.94, 0.91, "3.3.3.3", "4.4.4.4", 1001.0, "ISOLATE"
    )
    dispatched_crit = dispatcher.dispatch(crit_alert)
    assert dispatched_crit is True
    assert len(received) == 1
    assert received[0]["alert_id"] == "ALT-02"
    assert received[0]["severity"] == "CRITICAL"


def test_alert_dispatcher_subscriber_error_tolerance():
    """Verifies that an error in one subscriber callback does not crash the dispatcher."""
    dispatcher = RealTimeAlertDispatcher(min_severity="LOW")

    def broken_callback(p):
        raise RuntimeError("Simulated network timeout during webhook push")

    successful = []
    dispatcher.subscribe(broken_callback)
    dispatcher.subscribe(lambda p: successful.append(p))

    alert = AlertNotification("ALT-03", "PortScan", "MEDIUM", 0.70, 0.4, "1.1.1.1", "2.2.2.2", 1002.0, "MONITOR")
    dispatched = dispatcher.dispatch(alert)
    assert dispatched is True
    assert len(successful) == 1
    assert successful[0]["alert_id"] == "ALT-03"
    assert len(dispatcher.alert_history) == 1
