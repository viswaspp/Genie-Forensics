# GENIE-Forensics SRS Compliance Task List

## Specification Summary
**Authoritative Spec**: `docs/SRS.md` (`GENIE-SRS-0.2.0`, Revision 1.0, 2026-10-07)  
**Target Environment**: Python >= 3.11 (`.venv` / Python 3.12), Node.js >= 22 (`frontend/` React/Vite), CPU-only Docker  
**Final Audit Evidence**:
- `py -m ruff check --select E9,F63,F7,F82 src tools tests`: Passed (0 errors)
- `npm --prefix frontend run build`: Passed (23 modules, 795ms in final audit; 939ms in prior verification)
- `py -m pytest --collect-only -q`: 63 tests collected in 6.75s (no `scratch/` collision)
- `py -m pytest tests/ --ignore=tests/test_api.py -q --tb=short`: 52 passed in 11.27s
- `py -m pytest tests/test_api.py -q --tb=short` (outside Windows sandbox due to `socket.socketpair()` loopback restriction): 11 passed in 6.96s
- Total test suite: 63/63 passing

---

## Development Tasks

### [x] Task 1: Add Missing Image and Audio Formats (`.webp`, `.ogg`)
**Description**: Update media extension sets in `src/genie/media.py` to support `.webp` images and `.ogg` audio files as required by the SRS, and add unit tests in `tests/test_media.py` and `tests/test_contracts.py`.  
**Acceptance Criteria**:
- **FR-MP-01**: "The system SHALL accept image inputs in formats: .png, .jpg, .jpeg, .bmp, .tiff, .webp." (`IMAGE` includes `.webp`)
- **FR-MP-02**: "The system SHALL accept audio inputs in formats: .wav, .flac, .ogg, .mp3." (`AUDIO` includes `.ogg`)
- `modality("sample.webp") == "image"` and `modality("sample.ogg") == "audio"` pass in automated tests.
- Decoding `.webp` and `.ogg` (if supported by Pillow/soundfile) succeeds or raises informative `ValueError` on invalid bytes.

**Files to Create/Edit**:
- `src/genie/media.py`
- `tests/test_media.py`
- `tests/test_contracts.py`

**Reference**: `docs/SRS.md` Section 4.1 (`FR-MP-01`, `FR-MP-02`)  
**Verification**: Verified in `src/genie/media.py` (`IMAGE` includes `.webp`, `AUDIO` includes `.ogg`); `test_webp_image_decoding`, `test_ogg_audio_decoding`, and `test_modality_resolution` pass.

---

### [x] Task 2: Enforce Full Dual-Digest (SHA-256 + SHA3-256) Tamper Verification in Inference
**Description**: Update `src/genie/inference.py` so post-analysis evidence integrity verification checks both `sha256` and `sha3_256` digests rather than only `sha256`, and add a regression test for evidence tamper detection (`ValueError` on hash mismatch).  
**Acceptance Criteria**:
- **FR-SC-01**: "All evidence files SHALL be dual-hashed (SHA-256 + SHA3-256) on intake and verified for tamper detection before completing analysis."
- **NFR-REL-01**: "Evidence files unchanged: dual_digest must match before and after analysis"
- **SEC-CR-01**: "Evidence integrity SHALL be verified with dual hash (SHA-256 + SHA3-256) at intake and post-analysis to detect tampering."
- **Section 11.2**: "Evidence tamper detection: Raises ValueError on hash mismatch"
- Automated test verifies `analyze()` raises `ValueError` and records `analysis_failed` in `audit.sqlite3` if evidence is modified during analysis.

**Files to Create/Edit**:
- `src/genie/inference.py`
- `tests/test_pqc_security_and_reporting.py`

**Reference**: `docs/SRS.md` Sections 4.6 (`FR-SC-01`), 5.2 (`NFR-REL-01`, `NFR-REL-04`), 8.1 (`SEC-CR-01`), 11.2  
**Verification**: Verified in `src/genie/inference.py` (lines 110-112 check both `sha256` and `sha3_256`); `test_analyze_detects_sha3_256_tampering` passes.

---

### [x] Task 3: Align Payload Classification & Plaintext Recovery Order with SRS
**Description**: Align `classify_payload_structure()` and `extract_candidate_payload_info()` in `src/genie/payload_analyzer.py` with the exact decision boundaries and recovery order specified in `FR-PA-04` and `FR-PA-05`, and verify with unit tests.  
**Acceptance Criteria**:
- **FR-PA-04**: "Classification SHALL apply the following logic: If shannon < 7.70 OR autocorr > 0.08: NOISE / UNRESOLVED; If shannon >= 7.92 AND chi2 < 340 AND autocorr < 0.04: CLASSICAL ENCRYPTION; Otherwise: PQ-ENCRYPTED (Lattice-based scheme signature)" (remove undocumented `pi_err < 0.04` gate or verify test alignment).
- **FR-PA-05**: "The system SHALL attempt plaintext recovery in order: (1) provenance JSON sidecar, (2) FFT spectral phase extraction via `extract_diffusion_stego` + `bits_to_text`, (3) ASCII token scan of residual."
- Existing tests in `tests/test_step3_payload_analysis.py` continue to pass, plus new tests covering residual ASCII token scan and exact `FR-PA-04` boundaries.

**Files to Create/Edit**:
- `src/genie/payload_analyzer.py`
- `tests/test_step3_payload_analysis.py`

**Reference**: `docs/SRS.md` Section 4.3 (`FR-PA-04`, `FR-PA-05`) and Appendix A  
**Verification**: Verified in `src/genie/payload_analyzer.py` (`classify_payload_structure` and `extract_candidate_payload_info`); `test_classify_classical_encryption_ignores_pi_error` and `test_extract_candidate_payload_info_recovery_order_and_ciphertext_protection` pass.

---

### [x] Task 4: Fix REST API Concurrency Lock, Streaming Upload, Error Sanitization, and `/stego/generate` Contract
**Description**: Bring `src/genie/api.py` into full compliance with `FR-API-03`, `FR-API-04`, `FR-API-06`, `NFR-SEC-05`, and Section 6.1 (`POST /stego/generate`).  
**Acceptance Criteria**:
- **FR-API-03**: "Concurrent analysis requests SHALL be rejected with HTTP 429 (single-worker serialization via asyncio.Lock)." Apply `lock.locked()` -> 429 and `async with lock:` to `POST /stego/generate` (when `auto_analyze=True`) and `POST /stego/import` in addition to `POST /analyses`.
- **FR-API-04**: "Evidence uploads SHALL be streamed in 1 MiB chunks with a 100 MiB total limit." Update `POST /stego/import` to stream in `1024 * 1024` byte chunks instead of `await file.read()`.
- **Section 6.1 (`POST /stego/generate`)**: Accept JSON body matching `GenerateRequest` (`{"technique": "gan"|"diffusion", "message": str, "size": int, "strength": float, "auto_analyze": bool}`) as specified in Section 6.1 (while optionally preserving `multipart/form-data` compatibility if needed by `frontend/src/main.jsx`).
- **FR-API-06**: "Raw exception tracebacks SHALL NOT be returned to API clients. HTTP 500 responses SHALL use generic messages." Replace `f"Analysis failed: {err}"` and `f"Auto-analysis failed: {err}"` with generic error messages, and add `ValueError` (422) / `Exception` (500) handling to `POST /stego/import`.
- **NFR-SEC-05**: "No secret material in API responses" — remove `"session_token": req.admin_key` from `POST /admin/auth` response or return a non-secret status object.

**Files to Create/Edit**:
- `src/genie/api.py`
- `tests/test_api.py`

**Reference**: `docs/SRS.md` Sections 4.8 (`FR-API-03`, `FR-API-04`, `FR-API-05`, `FR-API-06`), 5.3 (`NFR-SEC-05`), 6.1  
**Verification**: Verified in `src/genie/api.py`; 11/11 tests in `tests/test_api.py` pass (6.96s outside Windows sandbox).

---

### [x] Task 5: Align CLI `evaluate --split` Choices with SRS Section 6.2
**Description**: Update `evaluate` subparser `--split` choices in `src/genie/cli.py` to include `train` (`train|val|test|holdout`), matching SRS Section 6.2 (`genie evaluate --manifest <CSV> --checkpoint <PT> --split <train|val|test> [--device]`).  
**Acceptance Criteria**:
- **Section 6.2**: `genie evaluate --split train` is accepted by `argparse` without exiting with invalid choice error.
- `python -m genie.cli --help` and `python -m genie.cli evaluate --help` exit 0.

**Files to Create/Edit**:
- `src/genie/cli.py`
- `tests/test_contracts.py`

**Reference**: `docs/SRS.md` Section 6.2  
**Verification**: Verified `choices=["train", "val", "test", "holdout"]` in `src/genie/cli.py`; `genie evaluate --help` exits 0 and `test_cli_evaluate_split_train` passes.

---

### [x] Task 6: Add Module-Level Docstrings to All `src/genie/` Modules
**Description**: Add concise module-level docstrings to the 8 modules in `src/genie/` that currently lack them so all modules satisfy `NFR-MAINT-01`.  
**Acceptance Criteria**:
- **NFR-MAINT-01**: "All modules documented with module-level docstrings"
- `ast.get_docstring()` returns a non-empty string for every `.py` file in `src/genie/` (`api.py`, `cli.py`, `common.py`, `data.py`, `explain.py`, `inference.py`, `media.py`, `model.py`, `payload_analyzer.py`, `reporting.py`, `security.py`, `stego_generator.py`, `training.py`, plus `statistical_detectors.py`, `vault.py`).

**Files to Create/Edit**:
- `src/genie/cli.py`
- `src/genie/common.py`
- `src/genie/data.py`
- `src/genie/inference.py`
- `src/genie/media.py`
- `src/genie/model.py`
- `src/genie/reporting.py`
- `src/genie/training.py`

**Reference**: `docs/SRS.md` Section 5.5 (`NFR-MAINT-01`)  
**Verification**: `ast.get_docstring()` verified non-empty across all 16 `.py` files in `src/genie/` (`Missing: []`); `test_src_genie_modules_have_docstrings` passes.

---

### [x] Task 7: Fix Pytest Discovery Collision, Diagnose `test_api.py` Hang, and Verify Full Suite + Quality Gates
**Description**: Configure `pyproject.toml` so bare `pytest` does not collide with `scratch/backup_before_strip/tests/`, diagnose and fix the `tests/test_api.py` hang under `TestClient`, add missing SRS contract/API tests (429 concurrency, 413 size limit, generic 500), and verify all tests, ruff lints, and frontend build pass.  
**Acceptance Criteria**:
- **NFR-REL-03 / Section 11.1**: Running `pytest` from repo root collects only `tests/` (no `import file mismatch` from `scratch/`) and passes all tests (>= 48/48 passing, including all `tests/test_api.py` tests).
- **NFR-MAINT-04**: `ruff check --select E9,F63,F7,F82 src tools tests` passes with 0 errors.
- **NFR-PORT-04**: `npm --prefix frontend run build` succeeds with 0 errors.
- **Section 11.2**: All 7 acceptance criteria verified (`API health check`, `PDF Section 3 payload`, `PQC signature verification`, `Audit chain verification`, `Evidence tamper detection`, `Token timing safety`, `All unit tests`).

**Files to Create/Edit**:
- `pyproject.toml`
- `tests/test_api.py`
- `tests/test_contracts.py`

**Reference**: `docs/SRS.md` Sections 5.2 (`NFR-REL-03`), 5.4 (`NFR-PORT-04`), 5.5 (`NFR-MAINT-02`, `NFR-MAINT-04`), 11.1, 11.2  
**Verification**: `pyproject.toml` sets `testpaths = ["tests"]` and `norecursedirs`; `63/63` tests pass (`52` non-API in 11.27s + `11` API in 6.96s outside Windows sandbox), Ruff 0 errors, Vite build 23 modules in 795ms (939ms in prior run).
