# Research security boundaries

This is local research software, not production forensic infrastructure. Do not expose its ports publicly. Use only media you are authorized to analyze. Avoid sensitive real evidence until the system has undergone independent review.

| Boundary | Limitation and required work |
|---|---|
| Authentication | A shared bearer token does not establish investigator identity, per-case authorization, or RBAC. Add OIDC and independently verified user identities. |
| Intake | Extension and decoder validation are not a hardened sandbox. HTTP multipart handling may spool before application byte limits. Enforce proxy body/time limits and sandbox decoders in isolated resource-bounded jobs. |
| Resource limits | Bounded frame/audio counts do not eliminate malformed-codec risks or guarantee CPU time. Add worker process timeouts, quotas, queue backpressure, and cancellation. |
| Audit | SQLite hash chaining detects some edits, not total rewrite, tail deletion, rollback, or admin compromise. Anchor roots independently and use WORM storage and access controls. |
| Evidence | API temporary originals are deleted. Preserve originals independently, record transfers and custody, and rehash originals when verifying reports. |
| Signing | Optional file-based keys are research-only. Use trusted key distribution, access separation, rotation/revocation, backups, and a reviewed provider. Possession of a public key in an artifact does not establish trust. |
| Timestamp | Verify supplied trust roots, TSA policy, certificate validity and revocation according to lab policy. Ordinary RFC 3161 does not imply PQC signatures. No network timestamp in an air gap without an approved process. |
| Integrity | Manifest hashes do not demonstrate detection truth. The model checkpoint is hashed but not automatically signed. Supply-chain signatures and checkpoint approval gates remain necessary. |
| Privacy | Reports expose analyst/case metadata to anyone holding the shared token. UI stores token only in memory; protect local browser sessions. |
| Encryption | No ML-KEM/AES evidence envelope, encrypted object store, hybrid TLS, or disk encryption is implemented. Provision a reviewed solution externally; do not invent your own protocol. |
| Model trust | Only load approved local weights. `weights_only=True` reduces pickle risk but is not a complete sandbox against resource exhaustion. |
| Sampling | Cropping, mono resampling, FFT/STFT, frame seeking and compression can erase or alter signals. Store preprocessing configuration and validate each representation. |

The PDF and JSON are hashed externally in manifest.json, avoiding a self-referential report hash. A detached signature covers exact manifest bytes and indirectly covers listed artifacts. The verifier checks the supplied trusted public-key fingerprint and artifact hashes, not original evidence bytes or timestamp tokens. Verify those separately. The report remains historically accurate about its initial unsigned state even after a detached signature is added.

Failure artifacts may remain under work/ for diagnostics. Do not mistake a partially written bundle for a completed analysis; completion is reflected by the audit event and returned result. No simulated score is returned when decoding or model loading fails.
