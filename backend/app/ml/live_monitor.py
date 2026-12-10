import threading
from collections import deque
from datetime import datetime, timezone


class LiveMonitor:
    """Keeps recent alerts in memory. Cleared when the server restarts."""

    def __init__(self, max_events: int = 500):
        self._lock = threading.Lock()
        self._events = deque(maxlen=max_events)
        self._next_id = 1
        self.total = 0
        self.attacks = 0
        self.anomalies = 0
        self.last_seen = None

    def add(self, event: dict) -> dict:
        with self._lock:
            event["id"] = self._next_id
            self._next_id += 1
            event["time"] = datetime.now(timezone.utc).isoformat()
            self.total += 1
            if event["is_attack"]:
                self.attacks += 1
            if event["is_anomaly"]:
                self.anomalies += 1
            if event["is_attack"] or event["is_anomaly"]:
                self._events.append(event)
            self.last_seen = event["time"]
            return event

    def alerts(self, since_id: int = 0, limit: int = 50):
        with self._lock:
            items = [e for e in self._events if e["id"] > since_id]
        return list(reversed(items))[:limit]

    def stats(self):
        with self._lock:
            return {
                "total_flows": self.total,
                "attacks": self.attacks,
                "anomalies": self.anomalies,
                "alerts_stored": len(self._events),
                "last_seen": self.last_seen,
            }


live_monitor = LiveMonitor()