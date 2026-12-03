"""Independent manifest validator for GENIE-Forensics v0.3.0 datasets.

Validates CSV manifests against the frozen v0.3.0 schema without importing
``genie.data``. Designed to be run as:

    py -m tools.validate_manifest --manifest <path>
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import struct
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from genie.common import digest

REQUIRED_COLUMNS: tuple[str, ...] = (
    "path",
    "label",
    "source_id",
    "split",
    "family",
    "sha256",
    "payload_bits",
    "strength",
    "cover_id",
    "cover_source",
)
VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test", "holdout"})
REQUIRED_SPLITS: tuple[str, ...] = ("train", "val", "test")
VALID_STEGO_PAYLOAD_BITS: frozenset[int] = frozenset({32, 128, 512})


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a GENIE-Forensics v0.3.0 manifest CSV."""

    passed: bool
    errors: list[str]
    summary: str


def _parse_int(raw: str) -> int | None:
    """Parse an integer string strictly without accepting floats or underscores."""
    text = raw.strip()
    if not text or "_" in text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def validate_manifest(manifest_path: str | Path) -> ValidationResult:
    """Run all v0.3.0 manifest integrity checks and collect every failure."""
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file():
        return ValidationResult(
            passed=False,
            errors=[f"[Manifest file] Manifest file not found: {manifest_file}"],
            summary="",
        )

    errors: list[str] = []
    try:
        with manifest_file.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fieldnames = list(reader.fieldnames) if reader.fieldnames is not None else None
            rows = list(reader) if fieldnames is not None else []
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return ValidationResult(
            passed=False,
            errors=[f"[CSV read] Failed to read manifest CSV {manifest_file}: {exc}"],
            summary="",
        )

    if fieldnames is None:
        return ValidationResult(
            passed=False,
            errors=["[Column presence] Manifest CSV is empty or missing header row"],
            summary="",
        )

    header_counts = Counter(fieldnames)
    duplicate_headers = [col for col, count in header_counts.items() if count > 1]
    if duplicate_headers:
        errors.append(
            f"[Column presence] Duplicate column names in header: {', '.join(duplicate_headers)}"
        )

    field_set = set(fieldnames)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in field_set]
    if missing_cols:
        errors.append(
            f"[Column presence] Missing required columns: {', '.join(missing_cols)}"
        )

    if not rows:
        errors.append("[Manifest non-empty] Manifest contains 0 data rows")

    path_occurrences: dict[str, list[tuple[int, str]]] = defaultdict(list)
    dimensions: list[tuple[int, str, tuple[int, int]]] = []
    source_splits: dict[str, set[str]] = defaultdict(set)
    source_rows: dict[str, list[tuple[int, str]]] = defaultdict(list)
    split_counts: Counter[str] = Counter()
    split_labels: dict[str, set[int]] = defaultdict(set)
    family_counts: Counter[str] = Counter()
    payload_counts: Counter[int] = Counter()
    cover_keys: set[tuple[str, str, str]] = set()
    stego_link_checks: list[tuple[int, str, str, str | None, str]] = []
    source_cover_sources: dict[str, str] = {}
    cover_source_counts: Counter[str] = Counter()
    n_covers = 0
    n_stego = 0

    has_path = "path" in field_set
    has_label = "label" in field_set
    has_source_id = "source_id" in field_set
    has_split = "split" in field_set
    has_family = "family" in field_set
    has_sha256 = "sha256" in field_set
    has_payload_bits = "payload_bits" in field_set
    has_strength = "strength" in field_set
    has_cover_id = "cover_id" in field_set
    has_cover_source = "cover_source" in field_set

    for row_num, row in enumerate(rows, start=1):
        line_num = row_num + 1
        if None in row:
            errors.append(
                f"[CSV format] Row {row_num} (line {line_num}) has extra columns beyond header"
            )

        missing_row_fields = [
            col for col in REQUIRED_COLUMNS if col in field_set and row.get(col) is None
        ]
        if missing_row_fields:
            errors.append(
                f"[CSV format] Row {row_num} (line {line_num}) is missing field(s) for column(s): "
                f"{', '.join(missing_row_fields)}"
            )

        # Parse label first because several checks depend on cover vs. stego.
        label_val: int | None = None
        if has_label and row.get("label") is not None:
            parsed_label = _parse_int(row["label"])
            if parsed_label not in (0, 1):
                errors.append(
                    f"[Label] Row {row_num}: invalid label {row['label']!r} (expected 0 or 1)"
                )
            else:
                label_val = parsed_label
                if label_val == 0:
                    n_covers += 1
                else:
                    n_stego += 1

        # Parse split.
        split_val: str | None = None
        if has_split and row.get("split") is not None:
            raw_split = row["split"]
            if raw_split not in VALID_SPLITS:
                errors.append(
                    f"[Split] Row {row_num}: invalid split {raw_split!r} "
                    f"(expected one of {sorted(VALID_SPLITS)})"
                )
            else:
                split_val = raw_split
                split_counts[split_val] += 1
                if label_val is not None:
                    split_labels[split_val].add(label_val)

        # Check 5: Source-disjoint splits (collect per-row mappings).
        if has_source_id and row.get("source_id") is not None:
            source_id = row["source_id"]
            if not source_id.strip():
                errors.append(
                    f"[Source-disjoint splits] Row {row_num}: empty 'source_id'"
                )
            elif split_val is not None:
                source_splits[source_id].add(split_val)
                source_rows[source_id].append((row_num, split_val))

        # Check 9: Stego family non-empty.
        if has_family and row.get("family") is not None and label_val == 1:
            family_val = row["family"].strip()
            if not family_val:
                errors.append(
                    f"[Stego family] Row {row_num}: stego row (label=1) has empty 'family'"
                )
            else:
                family_counts[family_val] += 1

        # Check 10: payload_bits values.
        if has_payload_bits and row.get("payload_bits") is not None:
            bits_val = _parse_int(row["payload_bits"])
            if bits_val is None:
                errors.append(
                    f"[payload_bits] Row {row_num}: non-integer payload_bits {row['payload_bits']!r}"
                )
            else:
                payload_counts[bits_val] += 1
                if label_val == 0 and bits_val != 0:
                    errors.append(
                        f"[payload_bits] Row {row_num}: cover row (label=0) must have "
                        f"payload_bits=0, got {bits_val}"
                    )
                elif label_val == 1 and bits_val not in VALID_STEGO_PAYLOAD_BITS:
                    errors.append(
                        f"[payload_bits] Row {row_num}: stego row (label=1) must have "
                        f"payload_bits in {{32, 128, 512}}, got {bits_val}"
                    )

        # Validate strength parses as a finite non-negative float.
        if has_strength and row.get("strength") is not None:
            raw_strength = row["strength"].strip()
            try:
                strength_val = float(raw_strength)
            except ValueError:
                errors.append(
                    f"[strength] Row {row_num}: non-numeric strength {row['strength']!r}"
                )
            else:
                if not math.isfinite(strength_val) or strength_val < 0.0:
                    errors.append(
                        f"[strength] Row {row_num}: invalid strength {row['strength']!r}"
                    )

        # Check 12: cover_source present and consistent per source_id.
        cover_source_val: str | None = None
        if has_cover_source and row.get("cover_source") is not None:
            raw_cover_source = row["cover_source"]
            if not raw_cover_source.strip():
                errors.append(
                    f"[cover_source] Row {row_num}: empty 'cover_source'"
                )
            else:
                cover_source_val = raw_cover_source.strip()
                cover_source_counts[cover_source_val] += 1
                raw_source_id = (row.get("source_id") or "").strip()
                if raw_source_id:
                    known_source = source_cover_sources.setdefault(
                        raw_source_id, cover_source_val
                    )
                    if known_source != cover_source_val:
                        errors.append(
                            f"[cover_source] Row {row_num}: source_id={raw_source_id!r} "
                            f"has conflicting cover_source values "
                            f"({known_source!r} vs {cover_source_val!r})"
                        )

        # Check 6: Cover-stego linkage (collect cover keys and stego links).
        if has_cover_id and row.get("cover_id") is not None:
            cover_id = row["cover_id"]
            if not cover_id.strip():
                errors.append(
                    f"[Cover-stego linkage] Row {row_num}: empty 'cover_id'"
                )
            elif label_val == 0 and split_val is not None:
                cover_keys.add((cover_source_val or "", cover_id, split_val))
            elif label_val == 1:
                stego_link_checks.append(
                    (
                        row_num,
                        cover_source_val or "",
                        cover_id,
                        split_val,
                        row.get("path") or "",
                    )
                )

        # Checks 2, 3, 4, 7, 11: File path, existence, PNG codec, SHA-256, dimensions.
        if has_path and row.get("path") is not None:
            raw_path = row["path"]
            if not raw_path.strip():
                errors.append(f"[File existence] Row {row_num}: empty 'path'")
                continue

            resolved_path = (manifest_file.parent / raw_path).resolve()
            norm_key = os.path.normcase(str(resolved_path))
            path_occurrences[norm_key].append((row_num, str(resolved_path)))

            if not resolved_path.is_file():
                errors.append(
                    f"[File existence] Row {row_num}: missing file {resolved_path}"
                )
                continue

            if resolved_path.suffix.lower() != ".png":
                errors.append(
                    f"[PNG codec] Row {row_num}: non-.png extension {resolved_path}"
                )

            try:
                with Image.open(resolved_path) as img:
                    if img.format != "PNG":
                        errors.append(
                            f"[PNG codec] Row {row_num}: expected PNG format, got "
                            f"{img.format!r} for {resolved_path}"
                        )
                    img.load()
                    dimensions.append((row_num, str(resolved_path), img.size))
            except (
                OSError,
                UnidentifiedImageError,
                Image.DecompressionBombError,
                SyntaxError,
                ValueError,
                EOFError,
                zlib.error,
                struct.error,
            ) as exc:
                errors.append(
                    f"[PNG codec] Row {row_num}: unreadable/corrupt PNG "
                    f"({exc}): {resolved_path}"
                )

            if has_sha256 and row.get("sha256") is not None:
                expected_sha = row["sha256"]
                actual_sha = digest(resolved_path)
                if actual_sha != expected_sha:
                    errors.append(
                        f"[SHA-256] Row {row_num}: hash mismatch for {resolved_path} "
                        f"(expected {expected_sha!r}, got {actual_sha!r})"
                    )

    # Check 11: No duplicate paths.
    for occs in path_occurrences.values():
        if len(occs) > 1:
            row_list = ", ".join(str(r) for r, _ in occs)
            errors.append(
                f"[Duplicate paths] File {occs[0][1]} referenced {len(occs)} times "
                f"(rows {row_list})"
            )

    # Check 5: Source-disjoint splits.
    for source_id in sorted(source_splits):
        splits = source_splits[source_id]
        if len(splits) > 1:
            detail = ", ".join(f"row {r}={s}" for r, s in source_rows[source_id])
            errors.append(
                f"[Source-disjoint splits] source_id={source_id!r} appears in multiple "
                f"splits ({', '.join(sorted(splits))}): {detail}"
            )

    # Check 6: Cover-stego linkage.
    for row_num, cover_source, cover_id, split_val, raw_path in stego_link_checks:
        if split_val is None or (cover_source, cover_id, split_val) not in cover_keys:
            errors.append(
                f"[Cover-stego linkage] Row {row_num}: orphaned stego row "
                f"(cover_source={cover_source!r}, cover_id={cover_id!r}, "
                f"split={split_val!r}, path={raw_path!r}) "
                f"has no matching cover row (label=0) in the same split"
            )

    # Check 7: Identical dimensions across all images.
    if dimensions:
        dim_counts = Counter(dim for _, _, dim in dimensions)
        expected_dim = dim_counts.most_common(1)[0][0]
        for row_num, path_str, dim in dimensions:
            if dim != expected_dim:
                errors.append(
                    f"[Identical dimensions] Row {row_num}: {dim[0]}x{dim[1]} != "
                    f"expected {expected_dim[0]}x{expected_dim[1]} ({path_str})"
                )

    # Check 8: Class balance per split (train, val, test non-empty with both 0 and 1).
    for req_split in REQUIRED_SPLITS:
        if split_counts[req_split] == 0:
            errors.append(
                f"[Class balance] Required split {req_split!r} is missing or empty"
            )
        else:
            missing_lbls = [
                lbl for lbl in (0, 1) if lbl not in split_labels[req_split]
            ]
            if missing_lbls:
                errors.append(
                    f"[Class balance] Split {req_split!r} is missing label(s) {missing_lbls}"
                )

    if errors:
        return ValidationResult(passed=False, errors=errors, summary="")

    split_parts = [f"{s}={split_counts[s]}" for s in REQUIRED_SPLITS]
    if split_counts.get("holdout", 0) > 0:
        split_parts.append(f"holdout={split_counts['holdout']}")
    splits_str = " ".join(split_parts)
    families_dict = {k: family_counts[k] for k in sorted(family_counts)}
    payload_dict = {k: payload_counts[k] for k in sorted(payload_counts)}
    sources_dict = {k: cover_source_counts[k] for k in sorted(cover_source_counts)}
    summary = (
        f"PASS: {len(rows)} rows ({n_covers} covers, {n_stego} stego), "
        f"splits: {splits_str}, "
        f"families: {families_dict}, "
        f"payload_bits: {payload_dict}, "
        f"cover_sources: {sources_dict}"
    )
    return ValidationResult(passed=True, errors=[], summary=summary)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``py -m tools.validate_manifest --manifest <path>``."""
    parser = argparse.ArgumentParser(
        description="Validate GENIE-Forensics v0.3.0 dataset manifest."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to the manifest CSV file to validate.",
    )
    args = parser.parse_args(argv)

    result = validate_manifest(args.manifest)
    if result.passed:
        print(result.summary)
        return 0

    print(f"FAIL: {len(result.errors)} validation failure(s) detected:")
    for err in result.errors:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
