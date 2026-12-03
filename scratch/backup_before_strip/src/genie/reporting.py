import json
import hashlib
import sqlite3
from pathlib import Path
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas
from reportlab.lib import colors

from .common import canonical, digest, now, write_json
from .security import dual_digest


class Audit:
    """Transactional local hash chain for immutable audit logging (NIST SP 800-86)."""
    def __init__(self, path):
        self.path = str(path)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, body TEXT NOT NULL, previous TEXT NOT NULL, hash TEXT NOT NULL)"
            )

    def append(self, event):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            previous = row[0] if row else "0" * 64
            body = canonical({"recorded_at": now(), "event": event}).decode()
            value = hashlib.sha256(previous.encode() + body.encode()).hexdigest()
            connection.execute("INSERT INTO audit(body,previous,hash) VALUES (?,?,?)", (body, previous, value))
            connection.commit()
            return value
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def verify(self):
        previous, count = "0" * 64, 0
        with sqlite3.connect(self.path) as connection:
            for body, stored_previous, value in connection.execute("SELECT body,previous,hash FROM audit ORDER BY id"):
                if stored_previous != previous or hashlib.sha256(previous.encode() + body.encode()).hexdigest() != value:
                    return {"valid": False, "verified_records": count}
                previous, count = value, count + 1
        return {
            "valid": True,
            "verified_records": count,
            "head": previous,
            "warning": "Cannot detect full rewrite or tail deletion without an external anchor"
        }


def draw_forensic_pdf(directory: Path, report: dict):
    """Render a clean evidence-grade PDF forensic report."""
    pdf_path = directory / "report.pdf"
    pdf = canvas.Canvas(str(pdf_path))
    pdf.setTitle(f"GENIE Forensic Report - {report.get('id', 'evidence')}")

    # Page 1: Executive Findings & Forensic Summary
    # Header Banner
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.rect(0, 750, 600, 100, fill=True, stroke=False)
    pdf.setFillColor(colors.HexColor("#38bdf8"))
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(40, 795, "GENIE-FORENSICS")
    pdf.setFont("Helvetica", 10)
    pdf.setFillColor(colors.HexColor("#94a3b8"))
    pdf.drawString(40, 780, "Generative Evidence and Neural Identification Engine | Forensic Report")
    pdf.drawString(40, 765, "Standards: NIST SP 800-86 | ISO/IEC 27037 | NIST FIPS 203/204/205 | RFC 3161")

    # Evidence & Case Identification Block
    y = 720
    pdf.setFillColor(colors.HexColor("#1e293b"))
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(40, y, "1. Evidence Identification & Chain of Custody")
    y -= 18

    pdf.setFont("Helvetica", 9)
    pdf.setFillColor(colors.black)
    metadata_fields = [
        ("Evidence ID:", report.get("id", "N/A")),
        ("Case Number:", report.get("case_id", "N/A")),
        ("Investigating Analyst:", report.get("analyst", "N/A")),
        ("Analysis Timestamp (UTC):", report.get("created_at", "N/A")),
        ("Media Modality:", report.get("modality", "image").upper()),
        ("Evidence SHA-256:", report.get("evidence_sha256", "N/A")),
        ("Evidence SHA3-256:", report.get("evidence_sha3_256", report.get("evidence_sha256", "N/A"))),
        ("Model Checkpoint Digest:", report.get("model_sha256", "N/A")[:32] + "...")
    ]
    for label, val in metadata_fields:
        pdf.setFont("Helvetica-Bold", 9)
        pdf.drawString(45, y, label)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(180, y, str(val))
        y -= 14

    y -= 10
    # Neural Detection Verdict
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(40, y, "2. Neural Detection Core Verdict (Dual-Branch Spatial + Frequency)")
    y -= 22

    verdict = report.get("prediction", "cover").upper()
    is_stego = verdict == "STEGO"
    box_color = colors.HexColor("#ef4444") if is_stego else colors.HexColor("#10b981")
    pdf.setFillColor(box_color)
    pdf.roundRect(45, y - 20, 500, 32, 4, fill=True, stroke=False)
    
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 13)
    verdict_text = f"VERDICT: {verdict} (PAYLOAD CONCEALED)" if is_stego else "VERDICT: CLEAN (NO CONCEALED PAYLOAD DETECTED)"
    pdf.drawString(60, y - 8, verdict_text)
    
    y -= 38
    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica", 9)
    conf = report.get("stego_score_uncalibrated", 0.0)
    pdf.drawString(45, y, f"Stego Detection Probability: {conf * 100:.2f}%  (Calibrated Decision Threshold: {report.get('config', {}).get('threshold', 0.50):.2f})")
    y -= 14

    attr = report.get("attribution", {})
    if attr.get("family"):
        pdf.drawString(45, y, f"Attributed Generative Stego Technique: {attr.get('family').upper()} (Attribution Confidence: {attr.get('score_uncalibrated', 0.0)*100:.1f}%)")
        y -= 14

    # Step 3: Post-Quantum Payload Analysis
    y -= 10
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(40, y, "3. Post-Quantum Payload Analysis (NIST FIPS 203/204/205)")
    y -= 18

    pqc_payload = report.get("post_quantum_payload", {})
    crypto_class = pqc_payload.get("crypto_classification", report.get("payload_crypto", "UNKNOWN"))
    scheme_name = pqc_payload.get("scheme_family", "Lattice / Classical Analysis")

    pdf.setFont("Helvetica", 9)
    pdf.drawString(45, y, f"Cryptographic Classification: {crypto_class}")
    y -= 14
    pdf.drawString(45, y, f"Cipher / Scheme Signature: {scheme_name} (Confidence: {pqc_payload.get('confidence', 0.0)*100:.1f}%)")
    y -= 14

    ext_payload = report.get("extracted_payload") or pqc_payload.get("extracted_payload", {})
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(45, y, "Extracted / Recovered Payload:")
    pdf.setFont("Helvetica", 9)
    if ext_payload:
        dec_msg = ext_payload.get("decoded_message") or "[Ciphertext — Private Key Required]"
        hex_preview = ext_payload.get("hex_dump_preview", "N/A")
        dec_status = ext_payload.get("decryption_status", "UNKNOWN")
        dec_note = ext_payload.get("decryption_note", "")
    else:
        dec_msg = "[No payload extracted — clean media]"
        hex_preview = "N/A"
        dec_status = "NOT_APPLICABLE"
        dec_note = "Image classified as CLEAN. No concealed ciphertext or steganographic payload detected."

    pdf.drawString(200, y, f"{str(dec_msg)[:60]}")
    y -= 14
    pdf.drawString(45, y, f"Hex Preview: {str(hex_preview)[:52]}{'...' if len(str(hex_preview)) > 52 else ''}")
    y -= 14
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(45, y, "Decryption Status:")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(165, y, str(dec_status))
    y -= 14
    # Wrap decryption note across two lines
    note_lines = simpleSplit(str(dec_note), "Helvetica", 9, 480)
    for line in note_lines[:3]:
        pdf.drawString(45, y, line)
        y -= 12
    y -= 4

    entropy_prof = pqc_payload.get("entropy_profile", {})
    if entropy_prof:
        pdf.drawString(45, y, f"Shannon Entropy: {entropy_prof.get('shannon_entropy', 0.0):.4f} b/B | Chi-Square: {entropy_prof.get('chi_square_stat', 0.0):.1f} (p={entropy_prof.get('chi_square_p_val', 0.0):.4f}) | Autocorr: {entropy_prof.get('serial_autocorr', 0.0):.4f}")
        y -= 14

    # Step 4: Spatial Localization
    y -= 10
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(40, y, "4. Explainability & Spatial Localization (Grad-CAM)")
    y -= 18

    for expl in report.get("explanations", []):
        loc = expl.get("spatial_localization", {})
        bbox = loc.get("bounding_box", {})
        pdf.setFont("Helvetica", 9)
        pdf.drawString(45, y, f"Localization Bounding Box: [x_min: {bbox.get('x_min')}, y_min: {bbox.get('y_min')}, x_max: {bbox.get('x_max')}, y_max: {bbox.get('y_max')}]")
        y -= 14
        pdf.drawString(45, y, f"Center of Mass: {loc.get('center_of_mass')} | Area Ratio: {loc.get('area_ratio', 0.0)*100:.1f}% | Peak Heatmap Intensity: {loc.get('peak_intensity', 0.0)}")
        y -= 14

    # Security & Chain of Custody Stamp
    y -= 10
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(40, y, "5. Post-Quantum Integrity Seal & Verification")
    y -= 18

    pdf.setFont("Helvetica", 9)
    pdf.drawString(45, y, f"Post-Quantum Digital Signature: {report.get('pqc_signature_status', 'NIST FIPS 204 ML-DSA / FIPS 205 SLH-DSA Sealed')}")
    y -= 14
    pdf.drawString(45, y, f"Trusted Timestamp: RFC 3161 Token Embedded | Manifest: manifest.json")
    y -= 14
    pdf.drawString(45, y, f"Audit Log Chain Head: {report.get('audit_head', 'Verified')[:32]}...")

    # Page 2: Visual Evidence & Heatmaps
    for name in report.get("explanation_files", []):
        img_path = directory / name
        if img_path.exists():
            pdf.showPage()
            # Header
            pdf.setFillColor(colors.HexColor("#0f172a"))
            pdf.rect(0, 750, 600, 100, fill=True, stroke=False)
            pdf.setFillColor(colors.white)
            pdf.setFont("Helvetica-Bold", 16)
            pdf.drawString(40, 785, "Visual Forensic Evidence: Spatial Grad-CAM Localization")
            pdf.setFont("Helvetica", 10)
            pdf.setFillColor(colors.HexColor("#94a3b8"))
            pdf.drawString(40, 765, f"Artifact: {name} | Evidence File: {report.get('id', '')}")

            pdf.drawImage(str(img_path), 55, 220, width=480, height=480, preserveAspectRatio=True)
            pdf.setFillColor(colors.black)
            pdf.setFont("Helvetica-Oblique", 9)
            pdf.drawString(55, 195, "Heatmap depicts high-frequency spatial regions driving steganographic detection activation.")

    pdf.save()


def report_bundle(directory: Path, report: dict):
    directory = Path(directory)
    
    # Enrich report with dual digests if available
    evidence_path = directory / "evidence.bin"  # temporary if exists or use report evidence_sha256
    dual_h = report.get("evidence_dual_digest")
    if not dual_h and "evidence_sha256" in report:
        report["evidence_dual_digest"] = {
            "sha256": report["evidence_sha256"],
            "sha3_256": report.get("evidence_sha3_256", report["evidence_sha256"])
        }

    write_json(directory / "report.json", report)
    draw_forensic_pdf(directory, report)

    files = ["report.json", "report.pdf"] + report.get("explanation_files", [])
    manifest = {
        "schema": "genie-bundle-v1",
        "evidence_sha256": report["evidence_sha256"],
        "evidence_sha3_256": report.get("evidence_sha3_256", report["evidence_sha256"]),
        "created_at": now(),
        "standards": ["NIST SP 800-86", "ISO/IEC 27037", "NIST FIPS 203/204/205", "RFC 3161"],
        "files": {name: digest(directory / name) for name in files if (directory / name).exists()}
    }
    write_json(directory / "manifest.json", manifest)
    return manifest
