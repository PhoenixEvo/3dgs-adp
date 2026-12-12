"""Locate user-provided run files and audit their SHA-256 digests."""
import hashlib
import json
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
CACHE = Path(os.environ.get("ADP_MODELS", ROOT / ".cache/orbit/models"))
PLY = Path("point_cloud/iteration_30000/point_cloud.ply")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def locate(method, name):
    relative = PLY if name == PLY.name else Path(name)
    local = ROOT / "model_bicycle" / relative
    if "ADP_MODELS" not in os.environ and method == "baseline" and local.is_file():
        return local
    return CACHE / SOURCES[method]["run"] / relative
