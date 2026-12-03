"""
GENIE-Forensics — Dataset & Manifest Loader
Validates CSV dataset manifests for source-group leakage and integrity, and provides MediaDataset.
"""

import csv
from pathlib import Path
from torch.utils.data import Dataset
from .common import digest
from .media import decode, modality


def manifest(path, verify: bool = True):
    path = Path(path).resolve()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"path", "label", "source_id", "split", "family", "sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing manifest columns: " + str(sorted(required)))
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest")
    groups, hashes, paths = {}, {}, set()
    for row in rows:
        row["path"] = str((path.parent / row["path"]).resolve())
        row["label"] = int(row["label"])
        if row["label"] not in (0, 1) or row["split"] not in {"train", "val", "test", "holdout"}:
            raise ValueError("Invalid label/split")
        if not row["source_id"].strip():
            raise ValueError("Missing source group")
        if row["label"] == 1 and not row["family"].strip():
            raise ValueError("Stego family required")
        if groups.setdefault(row["source_id"], row["split"]) != row["split"]:
            raise ValueError("Source-group leakage")
        if verify:
            actual = digest(row["path"])
            if actual != row["sha256"]:
                raise ValueError("Media hash mismatch")
            if hashes.setdefault(actual, row["split"]) != row["split"]:
                raise ValueError("Identical bytes cross split boundaries")
        if row["path"] in paths:
            raise ValueError("Duplicate path")
        paths.add(row["path"])
        row["modality"] = modality(row["path"])
    return rows


class MediaDataset(Dataset):
    def __init__(self, rows, config, families):
        self.rows, self.config, self.families = rows, config, families

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        units, _ = decode(row["path"], self.config)
        family = self.families.index(row["family"]) if row["label"] and row["family"] in self.families else -1
        return units, row["label"], family
