"""
GENIE-Forensics — Operational Research API & High-Security Administration Service
==================================================================================
Includes:
  * Multimodal forensic evidence ingestion & dual-branch neural steganalysis
  * Post-quantum lattice encryption payload classification & Grad-CAM explainability
  * Synthetic stego generation lab (GAN / Diffusion / DiffStego)
  * High-Security Admin Vault (AES-256-GCM encrypted database for all reports & images)
  * Tamper-evident NIST SP 800-86 hash-chained audit logging with SHA-256 + SHA3-256 dual anchors
"""

import asyncio
import json
import os
import secrets
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from .inference import analyze
from .media import AUDIO, IMAGE, VIDEO
from .vault import AdminVault

ROOT = Path(os.environ.get("GENIE_WORK", "work")).resolve()
CHECKPOINT = os.environ.get("GENIE_CHECKPOINT", "runs/baseline/best.pt")
TOKEN = os.environ.get("GENIE_API_TOKEN", "genie-forensics-secret-token-32-chars-min")
ADMIN_KEY = os.environ.get("GENIE_ADMIN_KEY", "GENIE-ADMIN-CLASSIFIED-VAULT-KEY-2026-FIPS")
LIMIT = 100 * 1024 * 1024

bearer = HTTPBearer(auto_error=False)
lock = asyncio.Lock()
admin_vault: AdminVault | None = None


def get_vault() -> AdminVault:
    global admin_vault
    if admin_vault is None:
        ROOT.mkdir(parents=True, exist_ok=True)
        admin_vault = AdminVault(ROOT, master_passphrase=ADMIN_KEY)
    return admin_vault


@asynccontextmanager
async def lifespan(app: FastAPI):
    if len(TOKEN) < 32:
        raise RuntimeError("Set GENIE_API_TOKEN to a random secret of at least 32 characters")
    v = get_vault()
    v.log_event("SYSTEM_STARTUP", {"service": "GENIE-Forensics API", "checkpoint": CHECKPOINT})
    yield
    v.log_event("SYSTEM_SHUTDOWN", {"service": "GENIE-Forensics API"})


app = FastAPI(
    title="GENIE-Forensics Intelligence Platform",
    description="Multimodal Steganalysis, PQC Cryptographic Classification & High-Security Vault",
    version="0.2.0",
    lifespan=lifespan
)


def authenticate(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    token: str | None = None
) -> str:
    provided = credentials.credentials if credentials else token
    if not provided or not secrets.compare_digest(provided, TOKEN):
        raise HTTPException(status_code=401, detail="Invalid API token")
    return "authorized-forensic-analyst"


def authenticate_admin(
    credentials: HTTPAuthorizationCredentials = Depends(bearer)
) -> str:
    vault = get_vault()
    if not credentials or not vault.verify_admin_key(credentials.credentials):
        raise HTTPException(status_code=403, detail="Administrative access denied. Invalid Admin Vault Security Key.")
    return "admin-forensic-officer"


def archive_analysis_to_vault(report: dict, root: Path):
    """Securely seals analysis report and PDF into the AES-256-GCM Admin Vault."""
    try:
        vault = get_vault()
        report_id = report.get("id")
        rep_dir = root / report_id
        rep_json_bytes = json.dumps(report, indent=2).encode("utf-8")
        vault.store_evidence(
            record_id=f"rep-{report_id}",
            category="forensic_report",
            origin="analysis_pipeline",
            title=f"Forensic Report: {report.get('case_id', 'case')} ({report.get('prediction', 'unknown').upper()})",
            media_type="application/json",
            raw_data=rep_json_bytes,
            metadata={
                "case_id": report.get("case_id"),
                "analyst": report.get("analyst"),
                "prediction": report.get("prediction"),
                "stego_score": report.get("stego_score_uncalibrated"),
                "evidence_sha256": report.get("evidence_sha256"),
                "evidence_sha3_256": report.get("evidence_sha3_256"),
                "signature": report.get("signature")
            }
        )
        pdf_path = rep_dir / "report.pdf"
        if pdf_path.is_file():
            vault.store_evidence(
                record_id=f"pdf-{report_id}",
                category="forensic_report",
                origin="analysis_pipeline",
                title=f"Official PDF Bundle: {report.get('case_id', 'case')}",
                media_type="application/pdf",
                raw_data=pdf_path.read_bytes(),
                metadata={
                    "case_id": report.get("case_id"),
                    "report_id": report_id,
                    "evidence_sha256": report.get("evidence_sha256")
                }
            )
    except Exception as err:
        get_vault().log_event("VAULT_AUTO_ARCHIVE_ERROR", {"error": str(err)})



@app.get("/health")
def health():
    return {
        "status": "research_service",
        "service": "GENIE-Forensics Multimodal Platform",
        "version": "0.2.0",
        "model_configured": Path(CHECKPOINT).is_file(),
        "checkpoint": Path(CHECKPOINT).name,
        "vault_active": admin_vault is not None
    }


@app.post("/analyses", dependencies=[Depends(authenticate)])
async def submit(file: UploadFile = File(...), case_id: str = Form("case-investigation")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE | AUDIO | VIDEO:
        raise HTTPException(status_code=415, detail="Unsupported media modality")
    if not Path(CHECKPOINT).is_file():
        raise HTTPException(status_code=503, detail="Trained checkpoint is not configured")
    if lock.locked():
        raise HTTPException(status_code=429, detail="Research worker busy; please retry")

    async with lock:
        path = None
        evidence_bytes = bytearray()
        try:
            with tempfile.NamedTemporaryFile(dir=ROOT, suffix=suffix, delete=False) as stream:
                path = Path(stream.name)
                total = 0
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > LIMIT:
                        raise HTTPException(status_code=413, detail="Evidence exceeds 100 MiB limit")
                    stream.write(chunk)
                    evidence_bytes.extend(chunk)

            report = await run_in_threadpool(analyze, path, CHECKPOINT, ROOT, "authorized-forensic-analyst", case_id)
            
            if admin_vault:
                admin_vault.store_evidence(
                    record_id=f"evid-{report['id']}",
                    category="imported_evidence",
                    origin="imported",
                    title=f"Evidence File: {file.filename or 'upload'}",
                    media_type=file.content_type or f"image/{suffix.strip('.')}",
                    raw_data=bytes(evidence_bytes),
                    metadata={
                        "filename": file.filename,
                        "case_id": case_id,
                        "analysis_id": report["id"],
                        "prediction": report.get("prediction"),
                        "evidence_sha256": report.get("evidence_sha256")
                    }
                )
                archive_analysis_to_vault(report, ROOT)

            return report
        except HTTPException:
            raise
        except ValueError as err:
            raise HTTPException(status_code=422, detail=f"Analysis rejected: {err}")
        except Exception:
            raise HTTPException(status_code=500, detail="Analysis failed")
        finally:
            await file.close()
            if path is not None:
                path.unlink(missing_ok=True)


@app.get("/analyses", dependencies=[Depends(authenticate)])
def list_analyses(limit: int = 50):
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be 1..100")
    files = sorted(ROOT.glob("*/report.json"), key=lambda path: path.stat().st_mtime, reverse=True)[:limit]
    return [json.loads(path.read_text(encoding="utf-8")) for path in files]


@app.get("/analyses/{identifier}/{artifact}", dependencies=[Depends(authenticate)])
def artifact(identifier: str, artifact: str):
    try:
        if str(UUID(identifier)) != identifier:
            raise ValueError()
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid analysis identifier")
    if artifact not in {"report.json", "report.pdf", "manifest.json", "influence.png", "signature.json"}:
        raise HTTPException(status_code=404, detail="Artifact not found")
    path = ROOT / identifier / artifact
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path, filename=artifact)



class GenerateRequest(BaseModel):
    technique: str = "gan"
    message: str | None = None
    size: int = 256
    strength: float = 1.0
    auto_analyze: bool = True


@app.post("/stego/generate", dependencies=[Depends(authenticate)])
async def generate_stego(request: Request):
    content_type = request.headers.get("content-type", "").lower()
    cover_image: UploadFile | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        technique = str(form.get("technique", "gan"))
        raw_message = form.get("message")
        message = str(raw_message) if isinstance(raw_message, str) and raw_message != "" else None
        try:
            size = int(form.get("size", 256))
            strength = float(form.get("strength", 1.0))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="Invalid numeric parameter in generate form")
        raw_auto = form.get("auto_analyze", "true")
        if isinstance(raw_auto, bool):
            auto_analyze = raw_auto
        else:
            auto_analyze = str(raw_auto).strip().lower() in {"true", "1", "yes"}
        raw_cover = form.get("cover_image")
        if hasattr(raw_cover, "read") and getattr(raw_cover, "filename", None):
            cover_image = raw_cover
    else:
        try:
            payload = await request.json()
            req_data = GenerateRequest.model_validate(payload)
        except (ValidationError, ValueError, TypeError):
            raise HTTPException(status_code=422, detail="Invalid generate request payload")
        technique = req_data.technique
        message = req_data.message
        size = req_data.size
        strength = req_data.strength
        auto_analyze = req_data.auto_analyze

    if technique not in {"gan", "diffusion", "diffstego"}:
        raise HTTPException(status_code=422, detail="Technique must be 'gan' or 'diffusion'")
    if not (32 <= size <= 512):
        raise HTTPException(status_code=422, detail="Size must be between 32 and 512")

    from .stego_generator import generate_stego_pair
    gen_dir = ROOT / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    gen_size = size
    if auto_analyze and Path(CHECKPOINT).is_file():
        try:
            import torch as _torch
            _cfg = _torch.load(CHECKPOINT, map_location="cpu", weights_only=True).get("config", {})
            gen_size = max(size, int(_cfg.get("size", 64)))
        except Exception:
            pass

    cover_path = None
    tmp_cover: Path | None = None
    try:
        if cover_image is not None:
            suffix = Path(cover_image.filename or "").suffix or ".png"
            with tempfile.NamedTemporaryFile(dir=gen_dir, suffix=suffix, delete=False) as stream:
                tmp_cover = Path(stream.name)
                total = 0
                while chunk := await cover_image.read(1024 * 1024):
                    total += len(chunk)
                    if total > LIMIT:
                        raise HTTPException(status_code=413, detail="Cover image exceeds 100 MiB limit")
                    stream.write(chunk)
            cover_path = tmp_cover

        provenance = await run_in_threadpool(
            generate_stego_pair,
            gen_dir,
            technique,
            message,
            cover_path,
            gen_size,
            strength
        )
    finally:
        if cover_image is not None:
            await cover_image.close()
        if tmp_cover is not None:
            tmp_cover.unlink(missing_ok=True)

    v = get_vault()
    for kind in ("cover", "stego", "residual_amplified"):
        img_path = Path(provenance["files"].get(kind, ""))
        if img_path.is_file():
            cover_source = f"user_upload:{cover_image.filename}" if cover_image and cover_image.filename else "synthetic_procedural"
            v.store_evidence(
                record_id=f"gen-{provenance['id']}-{kind}",
                category="generated_image",
                origin="self_generated",
                title=f"Synthesized {kind.replace('_', ' ').title()} ({technique.upper()})",
                media_type="image/png",
                raw_data=img_path.read_bytes(),
                metadata={
                    "generator_id": provenance["id"],
                    "kind": kind,
                    "technique": technique,
                    "message_hint": (message or "DEFAULT")[:20],
                    "size": gen_size,
                    "strength": strength,
                    "cover_source": cover_source
                }
            )

    analysis_result = None
    if auto_analyze:
        if not Path(CHECKPOINT).is_file():
            raise HTTPException(status_code=503, detail="Trained checkpoint is not configured for auto-analysis")
        if lock.locked():
            raise HTTPException(status_code=429, detail="Research worker busy; please retry")
        stego_path = Path(provenance["files"]["stego"])
        async with lock:
            try:
                analysis_result = await run_in_threadpool(
                    analyze, stego_path, CHECKPOINT, ROOT, "authorized-forensic-analyst", f"gen-{provenance['id']}"
                )
                archive_analysis_to_vault(analysis_result, ROOT)
            except ValueError as err:
                raise HTTPException(status_code=422, detail=f"Auto-analysis rejected: {err}")
            except Exception:
                raise HTTPException(status_code=500, detail="Auto-analysis failed")

    return {"provenance": provenance, "analysis": analysis_result}


@app.get("/stego/preview/{image_id}/{kind}", dependencies=[Depends(authenticate)])
def preview_stego(image_id: str, kind: str):
    if kind not in {"cover", "stego", "residual"}:
        raise HTTPException(status_code=404, detail="Unknown preview kind")
    gen_dir = ROOT / "generated"
    filename = f"{image_id}-cover.png" if kind == "cover" else (
        f"{image_id}-stego.png" if kind == "stego" else f"{image_id}-residual-amplified.png"
    )
    path = gen_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact preview not found")
    return FileResponse(path, media_type="image/png")


@app.post("/stego/import", dependencies=[Depends(authenticate)])
async def import_stego(
    file: UploadFile = File(...),
    claimed_technique: str = Form("gan"),
    claimed_family: str = Form("unknown"),
    notes: str = Form("")
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE:
        raise HTTPException(status_code=415, detail="Imported file must be an image (.png, .jpg, etc.)")
    if not Path(CHECKPOINT).is_file():
        raise HTTPException(status_code=503, detail="Trained checkpoint is not configured")
    if lock.locked():
        raise HTTPException(status_code=429, detail="Research worker busy; please retry")

    import_dir = ROOT / "imported"
    import_dir.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    evidence_bytes = bytearray()

    async with lock:
        try:
            with tempfile.NamedTemporaryFile(dir=import_dir, suffix=suffix, delete=False) as stream:
                temp_path = Path(stream.name)
                total = 0
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > LIMIT:
                        raise HTTPException(status_code=413, detail="Imported evidence exceeds 100 MiB")
                    stream.write(chunk)
                    evidence_bytes.extend(chunk)

            case_id = f"import-{claimed_technique}"
            analysis_result = await run_in_threadpool(
                analyze, temp_path, CHECKPOINT, ROOT, "authorized-forensic-analyst", case_id
            )
            analysis_result["import_metadata"] = {
                "claimed_technique": claimed_technique,
                "claimed_family": claimed_family,
                "notes": notes,
                "original_filename": file.filename
            }

            v = get_vault()
            v.store_evidence(
                record_id=f"imp-{analysis_result['id']}",
                category="imported_evidence",
                origin="imported",
                title=f"Imported Media: {file.filename}",
                media_type=file.content_type or "image/png",
                raw_data=bytes(evidence_bytes),
                metadata={
                    "claimed_technique": claimed_technique,
                    "claimed_family": claimed_family,
                    "notes": notes,
                    "original_filename": file.filename,
                    "analysis_id": analysis_result["id"],
                    "prediction": analysis_result.get("prediction")
                }
            )
            archive_analysis_to_vault(analysis_result, ROOT)

            return analysis_result
        except HTTPException:
            raise
        except ValueError as err:
            raise HTTPException(status_code=422, detail=f"Imported evidence rejected: {err}")
        except Exception:
            raise HTTPException(status_code=500, detail="Imported evidence analysis failed")
        finally:
            await file.close()
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)



class AdminAuthRequest(BaseModel):
    admin_key: str


@app.post("/admin/auth")
def admin_login(req: AdminAuthRequest):
    vault = get_vault()
    if not vault.verify_admin_key(req.admin_key):
        raise HTTPException(status_code=401, detail="Invalid Admin Vault Security Key")
    vault.log_event("ADMIN_AUTH_SUCCESS", {"role": "vault_administrator"})
    return {
        "authenticated": True,
        "role": "vault_administrator",
        "vault_status": "UNLOCKED",
    }


@app.get("/admin/vault/status", dependencies=[Depends(authenticate_admin)])
def admin_vault_status():
    return get_vault().get_vault_summary()


@app.get("/admin/vault/logs", dependencies=[Depends(authenticate_admin)])
def admin_vault_logs(limit: int = 100):
    return get_vault().get_audit_logs(limit=limit)


@app.post("/admin/vault/verify-chain", dependencies=[Depends(authenticate_admin)])
def admin_vault_verify_chain():
    vault = get_vault()
    result = vault.verify_audit_chain()
    vault.log_event("VAULT_CHAIN_VERIFICATION_PERFORMED", {"is_valid": result["valid"], "total_blocks": result["total_blocks"]})
    return result


@app.get("/admin/vault/records", dependencies=[Depends(authenticate_admin)])
def admin_vault_records(
    category: str | None = None,
    origin: str | None = None,
    query: str | None = None,
    limit: int = 100
):
    return get_vault().list_records(category=category, origin=origin, query=query, limit=limit)


@app.get("/admin/vault/records/{record_id}/decrypt", dependencies=[Depends(authenticate_admin)])
def admin_vault_decrypt_download(record_id: str):
    rec = get_vault().retrieve_evidence(record_id, decrypt=True)
    if not rec:
        raise HTTPException(status_code=404, detail="Vault record not found")

    m_type = rec["media_type"]
    ext = ".bin"
    if "image/png" in m_type: ext = ".png"
    elif "image/jpeg" in m_type or "image/jpg" in m_type: ext = ".jpg"
    elif "application/pdf" in m_type: ext = ".pdf"
    elif "application/json" in m_type: ext = ".json"

    filename = f"{record_id}{ext}"
    return Response(
        content=rec["raw_bytes"],
        media_type=m_type,
        headers={
            "Content-Disposition": f"attachment; filename=\"{filename}\"",
            "X-Evidence-SHA256": rec["evidence_sha256"],
            "X-Evidence-SHA3": rec["evidence_sha3_256"]
        }
    )


@app.get("/admin/vault/records/{record_id}/preview", dependencies=[Depends(authenticate_admin)])
def admin_vault_preview(record_id: str):
    rec = get_vault().retrieve_evidence(record_id, decrypt=True)
    if not rec:
        raise HTTPException(status_code=404, detail="Vault record not found")
    return Response(content=rec["raw_bytes"], media_type=rec["media_type"])
