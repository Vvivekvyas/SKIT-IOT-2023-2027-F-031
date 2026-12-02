import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
REGISTRY_FILE = MODELS_DIR / "registry.json"
VERSION_PATTERN = re.compile(r"^v\d+(\.\d+)*$")
_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _default_registry():
    return {
        "active": "v1",
        "versions": {
            "v1": {
                "description": "Prototype placeholder model",
                "created_at": _now(),
                "num_features": 10,
                "labels": ["BENIGN", "ATTACK"],
                "artifact": None,
            }
        },
    }


def _read():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not REGISTRY_FILE.exists():
        _write(_default_registry())
    with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _write(data):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(REGISTRY_FILE)


def check_version_name(version: str):
    if not VERSION_PATTERN.match(version):
        raise ValueError("Version must look like v1, v2 or v1.1")


def list_versions():
    with _lock:
        data = _read()
    return [
        {"version": v, "is_active": v == data["active"], **info}
        for v, info in data["versions"].items()
    ]


def get_active_version() -> str:
    with _lock:
        return _read()["active"]


def get_version_info(version: str) -> dict:
    check_version_name(version)
    with _lock:
        data = _read()
    if version not in data["versions"]:
        raise KeyError(f"Version {version} not found")
    return data["versions"][version]


def register_version(version, description, num_features, labels, artifact=None):
    check_version_name(version)
    with _lock:
        data = _read()
        if version in data["versions"]:
            raise ValueError(f"Version {version} already exists")
        data["versions"][version] = {
            "description": description,
            "created_at": _now(),
            "num_features": num_features,
            "labels": labels,
            "artifact": artifact,
        }
        _write(data)


def set_active_version(version: str):
    check_version_name(version)
    with _lock:
        data = _read()
        if version not in data["versions"]:
            raise KeyError(f"Version {version} not found")
        data["active"] = version
        _write(data)