import csv
import pytest
from PIL import Image
from genie.common import digest
from genie.data import manifest


def test_manifest_source_leakage(tmp_path):
    rows = []
    for index, split in enumerate(["train", "test"]):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (32, 32), (index * 50, 0, 0)).save(path)
        rows.append({"path": path.name, "source_id": "same", "split": split,
                     "label": index, "family": "test", "sha256": digest(path)})
    table = tmp_path / "manifest.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="leakage"):
        manifest(table)
