"""
GENIE-Forensics — Shared Utilities
Provides SHA-256 file hashing, canonical JSON serialization, UTC timestamps, and deterministic seeding.
"""

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_bytes(canonical(value))


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
