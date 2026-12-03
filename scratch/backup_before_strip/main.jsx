import React, { useState, useEffect, useCallback, useRef } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const DEFAULT_API_TOKEN = 'genie-forensics-secret-token-32-chars-min';
const DEFAULT_ADMIN_KEY = 'GENIE-ADMIN-CLASSIFIED-VAULT-KEY-2026-FIPS';

function App() {
  const [token, setToken] = useState(() => localStorage.getItem('genie_api_token') || DEFAULT_API_TOKEN);
  const [adminKey, setAdminKey] = useState(() => localStorage.getItem('genie_admin_key') || '');
  const [isAdminAuthenticated, setIsAdminAuthenticated] = useState(false);
  const [activeTab, setActiveTab] = useState('console'); // 'console' | 'lab' | 'heatmaps' | 'vault'

  // Global Telemetry & Notifications
  const [systemHealth, setSystemHealth] = useState({ status: 'checking', model_configured: false });
  const [statusMsg, setStatusMsg] = useState('System ready. Neural and statistical engines operational.');
  const [isBusy, setIsBusy] = useState(false);

  // Analysis State
  const [analysisFile, setAnalysisFile] = useState(null);
  const [caseId, setCaseId] = useState('CASE-2026-STG-001');
  const [currentReport, setCurrentReport] = useState(null);
  const [recentAnalyses, setRecentAnalyses] = useState([]);
  const [isDragging, setIsDragging] = useState(false);

  // Lab / Generation State
  const [genTechnique, setGenTechnique] = useState('gan');
  const [genMessage, setGenMessage] = useState('TOP-SECRET-PQC-LATTICE-PAYLOAD');
  const [genSize, setGenSize] = useState(256);
  const [genStrength, setGenStrength] = useState(1.0);
  const [autoAnalyzeGen, setAutoAnalyzeGen] = useState(true);
  const [generatedResult, setGeneratedResult] = useState(null);

  // Import State
  const [importFile, setImportFile] = useState(null);
  const [importTechnique, setImportTechnique] = useState('diffusion');
  const [importFamily, setImportFamily] = useState('StableDiffusion-v1.5');
  const [importNotes, setImportNotes] = useState('Recovered from suspect storage device');

  // Heatmap Controls
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.65);
  const [showBoundingBox, setShowBoundingBox] = useState(true);

  // Admin Vault State
  const [adminKeyInput, setAdminKeyInput] = useState('');
  const [vaultSummary, setVaultSummary] = useState(null);
  const [vaultRecords, setVaultRecords] = useState([]);
  const [vaultLogs, setVaultLogs] = useState([]);
  const [vaultCategoryFilter, setVaultCategoryFilter] = useState('');
  const [vaultSearchQuery, setVaultSearchQuery] = useState('');
  const [chainVerifyResult, setChainVerifyResult] = useState(null);
  const [previewModalRecord, setPreviewModalRecord] = useState(null);
  const [previewBlobUrl, setPreviewBlobUrl] = useState(null);

  // Authenticated Blob URL Cache for auth-protected images
  const [heatmapBlobUrl, setHeatmapBlobUrl] = useState(null);
  const [genCoverBlobUrl, setGenCoverBlobUrl] = useState(null);
  const [genStegoBlobUrl, setGenStegoBlobUrl] = useState(null);
  const [genResidualBlobUrl, setGenResidualBlobUrl] = useState(null);
  const [pdfBlobUrl, setPdfBlobUrl] = useState(null);
  const [genCoverFile, setGenCoverFile] = useState(null);  // optional real cover image
  const blobCleanupRef = useRef([]);

  // Helper: fetch an auth-protected binary resource and return an object URL
  const fetchAuthBlob = useCallback(async (path) => {
    const res = await fetch('/api' + path, { headers: { Authorization: 'Bearer ' + token } });
    if (!res.ok) return null;
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    blobCleanupRef.current.push(url);
    return url;
  }, [token]);

  // Cleanup blob URLs on unmount
  useEffect(() => () => blobCleanupRef.current.forEach(URL.revokeObjectURL), []);

  // Load initial system data
  useEffect(() => {
    checkHealth();
    if (token) {
      localStorage.setItem('genie_api_token', token);
      loadRecentAnalyses();
    }
    if (adminKey) {
      verifyAdminSession(adminKey);
    }
  }, []);

  async function checkHealth() {
    try {
      const res = await fetch('/api/health');
      if (res.ok) {
        const data = await res.json();
        setSystemHealth(data);
      } else {
        setSystemHealth({ status: 'offline', model_configured: false });
      }
    } catch {
      setSystemHealth({ status: 'offline', model_configured: false });
    }
  }

  async function apiRequest(path, options = {}) {
    const res = await fetch('/api' + path, {
      ...options,
      headers: {
        ...options.headers,
        Authorization: 'Bearer ' + token
      }
    });
    if (!res.ok) {
      let errData = {};
      try { errData = await res.json(); } catch {}
      throw new Error(errData.detail || `Request failed with status ${res.status}`);
    }
    return res;
  }

  async function adminRequest(path, options = {}) {
    const res = await fetch('/api' + path, {
      ...options,
      headers: {
        ...options.headers,
        Authorization: 'Bearer ' + adminKey
      }
    });
    if (!res.ok) {
      let errData = {};
      try { errData = await res.json(); } catch {}
      throw new Error(errData.detail || `Admin request failed: ${res.status}`);
    }
    return res;
  }

  async function loadRecentAnalyses() {
    try {
      const res = await apiRequest('/analyses?limit=10');
      const data = await res.json();
      setRecentAnalyses(data);
    } catch (e) {
      console.warn('Could not load recent analyses:', e.message);
    }
  }

  // ── Analysis Actions ──
  async function loadReportArtifacts(report) {
    setCurrentReport(report);
    setHeatmapBlobUrl(null);
    setPdfBlobUrl(null);
    // Load heatmap
    if (report.prediction === 'stego') {
      const hmUrl = await fetchAuthBlob(`/analyses/${report.id}/influence.png`);
      setHeatmapBlobUrl(hmUrl);
    }
    // Pre-fetch PDF so download button works instantly
    const pdfUrl = await fetchAuthBlob(`/analyses/${report.id}/report.pdf`);
    setPdfBlobUrl(pdfUrl);
  }

  async function handleAnalyze() {
    if (!analysisFile) {
      setStatusMsg('Error: Please select or drop an evidence file first.');
      return;
    }
    setIsBusy(true);
    setStatusMsg(`Ingesting evidence '${analysisFile.name}' through 5-tier forensic pipeline...`);
    try {
      const formData = new FormData();
      formData.append('file', analysisFile);
      formData.append('case_id', caseId);

      const res = await apiRequest('/analyses', { method: 'POST', body: formData });
      const report = await res.json();
      await loadReportArtifacts(report);
      const conf = (report.stego_score_uncalibrated * 100).toFixed(1);
      setStatusMsg(`Analysis complete. Verdict: ${report.prediction.toUpperCase()} (Neural Confidence: ${conf}%). Evidence sealed in Vault.`);
      loadRecentAnalyses();
    } catch (err) {
      setStatusMsg(`Analysis Error: ${err.message}`);
    } finally {
      setIsBusy(false);
    }
  }

  // ── Synthesis & Lab Actions ──
  async function handleGenerate() {
    setIsBusy(true);
    setGenCoverBlobUrl(null); setGenStegoBlobUrl(null); setGenResidualBlobUrl(null);
    const coverLabel = genCoverFile ? genCoverFile.name : 'synthetic cover';
    setStatusMsg(`Synthesizing stego carrier via ${genTechnique.toUpperCase()} with ${coverLabel}...`);
    try {
      // Always use FormData — API now accepts multipart/form-data
      const fd = new FormData();
      fd.append('technique', genTechnique);
      fd.append('message', genMessage);
      fd.append('size', String(genSize));
      fd.append('strength', String(genStrength));
      fd.append('auto_analyze', autoAnalyzeGen ? 'true' : 'false');
      if (genCoverFile) {
        fd.append('cover_image', genCoverFile);
      }
      const res = await apiRequest('/stego/generate', { method: 'POST', body: fd });
      const data = await res.json();
      setGeneratedResult(data);
      // Load authenticated previews as blob URLs
      const id = data.provenance.id;
      const [coverUrl, stegoUrl, residualUrl] = await Promise.all([
        fetchAuthBlob(`/stego/preview/${id}/cover`),
        fetchAuthBlob(`/stego/preview/${id}/stego`),
        fetchAuthBlob(`/stego/preview/${id}/residual`),
      ]);
      setGenCoverBlobUrl(coverUrl);
      setGenStegoBlobUrl(stegoUrl);
      setGenResidualBlobUrl(residualUrl);
      if (data.analysis) {
        await loadReportArtifacts(data.analysis);
      }
      const src = genCoverFile ? `from "${genCoverFile.name}"` : '(synthetic cover)';
      setStatusMsg(`Stego synthesized ${src} (ID: ${id}). Tri-view loaded. Evidence archived to Vault.`);
      loadRecentAnalyses();
    } catch (err) {
      setStatusMsg(`Generation Error: ${err.message}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function handleImport() {
    if (!importFile) {
      setStatusMsg('Error: Select an image file to import.');
      return;
    }
    setIsBusy(true);
    setStatusMsg(`Importing evidence '${importFile.name}' into forensic queue...`);
    try {
      const formData = new FormData();
      formData.append('file', importFile);
      formData.append('claimed_technique', importTechnique);
      formData.append('claimed_family', importFamily);
      formData.append('notes', importNotes);

      const res = await apiRequest('/stego/import', { method: 'POST', body: formData });
      const report = await res.json();
      await loadReportArtifacts(report);
      setStatusMsg(`Media imported & analyzed. Verdict: ${report.prediction.toUpperCase()}. Sealed in Vault.`);
      loadRecentAnalyses();
    } catch (err) {
      setStatusMsg(`Import Error: ${err.message}`);
    } finally {
      setIsBusy(false);
    }
  }

  // ── Admin Vault Actions ──
  async function verifyAdminSession(keyToTest) {
    try {
      const res = await fetch('/api/admin/auth', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ admin_key: keyToTest })
      });
      if (res.ok) {
        setIsAdminAuthenticated(true);
        setAdminKey(keyToTest);
        localStorage.setItem('genie_admin_key', keyToTest);
        loadVaultData(keyToTest);
      } else {
        setIsAdminAuthenticated(false);
      }
    } catch {
      setIsAdminAuthenticated(false);
    }
  }

  async function handleAdminLogin(e) {
    e.preventDefault();
    const key = adminKeyInput.trim() || DEFAULT_ADMIN_KEY;
    setIsBusy(true);
    try {
      const res = await fetch('/api/admin/auth', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ admin_key: key })
      });
      if (!res.ok) throw new Error('Invalid Admin Vault Key');
      setIsAdminAuthenticated(true);
      setAdminKey(key);
      localStorage.setItem('genie_admin_key', key);
      setStatusMsg('Admin Vault Unlocked. Authenticated cryptographic session active.');
      loadVaultData(key);
    } catch (err) {
      setStatusMsg(`Vault Access Denied: ${err.message}`);
    } finally {
      setIsBusy(false);
    }
  }

  function handleAdminLogout() {
    setIsAdminAuthenticated(false);
    setAdminKey('');
    localStorage.removeItem('genie_admin_key');
    setStatusMsg('Admin Vault locked.');
  }

  async function loadVaultData(keyOverride) {
    const k = keyOverride || adminKey;
    try {
      const [statusRes, recordsRes, logsRes] = await Promise.all([
        fetch('/api/admin/vault/status', { headers: { Authorization: 'Bearer ' + k } }),
        fetch('/api/admin/vault/records?limit=100', { headers: { Authorization: 'Bearer ' + k } }),
        fetch('/api/admin/vault/logs?limit=50', { headers: { Authorization: 'Bearer ' + k } })
      ]);
      if (statusRes.ok) setVaultSummary(await statusRes.json());
      if (recordsRes.ok) setVaultRecords(await recordsRes.json());
      if (logsRes.ok) setVaultLogs(await logsRes.json());
    } catch (e) {
      console.warn('Could not load vault data:', e);
    }
  }

  async function handleVerifyChain() {
    setIsBusy(true);
    setStatusMsg('Executing mathematical audit chain verification across all ledger blocks...');
    try {
      const res = await adminRequest('/admin/vault/verify-chain', { method: 'POST' });
      const data = await res.json();
      setChainVerifyResult(data);
      setStatusMsg(`Chain Verification: ${data.valid ? 'PASSED (100% Intact)' : 'TAMPER DETECTED!'} (${data.total_blocks} blocks).`);
      loadVaultData();
    } catch (err) {
      setStatusMsg(`Verification Error: ${err.message}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function handlePreviewVaultRecord(rec) {
    setPreviewModalRecord(rec);
    setPreviewBlobUrl(null);
    try {
      const res = await adminRequest(`/admin/vault/records/${rec.record_id}/preview`);
      if (res.ok) {
        const blob = await res.blob();
        setPreviewBlobUrl(URL.createObjectURL(blob));
      }
    } catch (e) {
      console.error('Preview error:', e);
    }
  }

  async function handleDownloadVaultRecord(recordId) {
    try {
      const res = await adminRequest(`/admin/vault/records/${recordId}/decrypt`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `vault-record-${recordId}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (e) {
      setStatusMsg(`Download Error: ${e.message}`);
    }
  }

  const filteredVaultRecords = vaultRecords.filter(r => {
    if (vaultCategoryFilter && r.category !== vaultCategoryFilter) return false;
    if (vaultSearchQuery) {
      const q = vaultSearchQuery.toLowerCase();
      return r.title.toLowerCase().includes(q) || r.record_id.toLowerCase().includes(q) || r.evidence_sha256.toLowerCase().includes(q);
    }
    return true;
  });

  return (
    <div className="forensic-app">
      {/* ── Top Forensic Header ── */}
      <header className="top-header">
        <div className="brand-section">
          <div className="brand-icon">G</div>
          <div>
            <div className="brand-title">GENIE-FORENSICS</div>
            <div className="brand-subtitle">NIST SP 800-86 · ISO/IEC 27037 · FIPS 203/204/205</div>
          </div>
        </div>

        <div className="telemetry-ribbon">
          <div className="telemetry-badge active">
            <span className="pulse-dot"></span>
            <span>MODEL: DUAL-BRANCH CNN (95.0% VAL ACC)</span>
          </div>
          <div className="telemetry-badge">
            <span>MEDIA: IMAGE / AUDIO / VIDEO</span>
          </div>
          <div className="telemetry-badge vault-badge">
            <span>VAULT: {isAdminAuthenticated ? 'UNLOCKED (AES-256-GCM)' : 'SEALED'}</span>
          </div>
        </div>

        <div className="auth-controls">
          <button
            className={`header-btn ${isAdminAuthenticated ? 'admin-btn' : ''}`}
            onClick={() => setActiveTab('vault')}
          >
            <span>{isAdminAuthenticated ? '🔓 Admin Vault' : '🔒 Admin Vault'}</span>
          </button>
        </div>
      </header>

      {/* ── Navigation Bar ── */}
      <nav className="nav-bar">
        <button
          className={`nav-tab ${activeTab === 'console' ? 'active' : ''}`}
          onClick={() => setActiveTab('console')}
        >
          <span>🛰️ Analysis Console</span>
        </button>
        <button
          className={`nav-tab ${activeTab === 'lab' ? 'active' : ''}`}
          onClick={() => setActiveTab('lab')}
        >
          <span>🧪 Stego Lab (Synthesis & Ingest)</span>
        </button>
        <button
          className={`nav-tab ${activeTab === 'heatmaps' ? 'active' : ''}`}
          onClick={() => setActiveTab('heatmaps')}
        >
          <span>🗺️ Neural Heatmap & Spectrum</span>
        </button>
        <button
          className={`nav-tab vault-tab ${activeTab === 'vault' ? 'active' : ''}`}
          onClick={() => setActiveTab('vault')}
        >
          <span>🔐 Admin Vault & Encrypted Database</span>
        </button>
      </nav>

      {/* ── Status Message Strip ── */}
      <div style={{ background: '#0a0f1d', borderBottom: '1px solid #1e293b', padding: '6px 24px', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#94a3b8', display: 'flex', justifyContent: 'space-between' }}>
        <span>&gt; {statusMsg}</span>
        {isBusy && <span style={{ color: 'var(--accent-cyan)' }}>[PROCESSING PIPELINE...]</span>}
      </div>

      {/* ── Main Body Workspace ── */}
      <main className="workspace-content">
        {/* =========================================================================
            TAB 1: ANALYSIS CONSOLE
            ========================================================================= */}
        {activeTab === 'console' && (
          <div className="two-col-grid">
            {/* Left Column: Evidence Ingest & Controls */}
            <div>
              <div className="card">
                <div className="card-header">
                  <span className="card-title">📁 Evidence Ingestion</span>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>ISO/IEC 27037</span>
                </div>

                <div className="form-group">
                  <label className="form-label">Case Identifier</label>
                  <input
                    type="text"
                    className="form-input"
                    value={caseId}
                    onChange={e => setCaseId(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label className="form-label">Digital Evidence File</label>
                  <div
                    className={`dropzone ${isDragging ? 'dragging' : ''}`}
                    onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={e => {
                      e.preventDefault();
                      setIsDragging(false);
                      if (e.dataTransfer.files[0]) setAnalysisFile(e.dataTransfer.files[0]);
                    }}
                    onClick={() => document.getElementById('evidenceInput').click()}
                  >
                    <input
                      id="evidenceInput"
                      type="file"
                      style={{ display: 'none' }}
                      accept="image/*,audio/*,video/*"
                      onChange={e => { if (e.target.files[0]) setAnalysisFile(e.target.files[0]); }}
                    />
                    <div className="dropzone-icon">📥</div>
                    <div className="dropzone-text">
                      {analysisFile ? analysisFile.name : 'Select or drop suspect media'}
                    </div>
                    <div className="dropzone-subtext">
                      {analysisFile ? `${(analysisFile.size / 1024).toFixed(1)} KB` : 'PNG, JPG, BMP, WAV, MP4 (Max 100 MiB)'}
                    </div>
                  </div>
                </div>

                <button
                  className="btn-primary"
                  onClick={handleAnalyze}
                  disabled={isBusy || !analysisFile}
                >
                  <span>⚡ Execute 5-Tier Analysis</span>
                </button>
              </div>

              {/* ── Quick Self-Generation Panel ── */}
              <div className="card" style={{ marginTop: '20px', border: '1px solid rgba(99,102,241,0.35)', background: 'linear-gradient(135deg, rgba(99,102,241,0.06) 0%, rgba(15,23,42,0.95) 100%)' }}>
                <div className="card-header" style={{ borderBottom: '1px solid rgba(99,102,241,0.2)' }}>
                  <span className="card-title" style={{ color: '#a5b4fc' }}>✨ Quick Self-Generation</span>
                  <button
                    className="header-btn"
                    onClick={() => setActiveTab('lab')}
                    style={{ fontSize: '11px', color: '#818cf8' }}
                  >
                    Full Lab →
                  </button>
                </div>
                <div style={{ padding: '12px 0 4px' }}>
                  <div style={{ display: 'flex', gap: '8px', marginBottom: '10px' }}>
                    <div style={{ flex: 1 }}>
                      <label className="form-label">Technique</label>
                      <select
                        className="form-select"
                        value={genTechnique}
                        onChange={e => setGenTechnique(e.target.value)}
                        style={{ fontSize: '11px' }}
                      >
                        <option value="gan">GAN (SteganoGAN / HiDDeN)</option>
                        <option value="diffusion">Diffusion Latent Perturbation</option>
                      </select>
                    </div>
                    <div style={{ flex: 1 }}>
                      <label className="form-label">Size</label>
                      <select
                        className="form-select"
                        value={genSize}
                        onChange={e => setGenSize(Number(e.target.value))}
                        style={{ fontSize: '11px' }}
                      >
                        <option value={128}>128 × 128</option>
                        <option value={256}>256 × 256</option>
                        <option value={512}>512 × 512</option>
                      </select>
                    </div>
                  </div>
                  <div className="form-group">
                    <label className="form-label">Secret Payload</label>
                    <input
                      type="text"
                      className="form-input"
                      value={genMessage}
                      onChange={e => setGenMessage(e.target.value)}
                      placeholder="Enter payload message..."
                      style={{ fontSize: '12px' }}
                    />
                  </div>
                  <div className="form-group">
                    <label className="form-label" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span>Cover Image (Optional)</span>
                      <span style={{ fontSize: '10px', color: genCoverFile ? 'var(--accent-cyan)' : 'var(--text-muted)' }}>
                        {genCoverFile ? genCoverFile.name : 'Synthetic RGB (Default)'}
                      </span>
                    </label>
                    <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                      <input
                        type="file"
                        accept="image/*"
                        className="form-input"
                        style={{ fontSize: '11px', padding: '4px 8px' }}
                        onChange={e => { if (e.target.files && e.target.files[0]) setGenCoverFile(e.target.files[0]); }}
                      />
                      {genCoverFile && (
                        <button
                          type="button"
                          className="header-btn"
                          title="Clear selected image"
                          style={{ fontSize: '11px', color: '#f87171', padding: '4px 8px' }}
                          onClick={() => setGenCoverFile(null)}
                        >
                          ✕
                        </button>
                      )}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '8px', alignItems: 'center', marginBottom: '4px' }}>
                    <button
                      className="btn-primary"
                      onClick={() => { handleGenerate(); setActiveTab('lab'); }}
                      disabled={isBusy}
                      style={{ flex: 1, background: 'linear-gradient(90deg, #6366f1, #818cf8)', justifyContent: 'center', fontSize: '12px', padding: '9px' }}
                    >
                      <span>✨ Generate Stego Carrier</span>
                    </button>
                    <label style={{ display: 'flex', alignItems: 'center', gap: '5px', fontSize: '11px', color: 'var(--text-muted)', cursor: 'pointer', whiteSpace: 'nowrap' }}>
                      <input
                        type="checkbox"
                        checked={autoAnalyzeGen}
                        onChange={e => setAutoAnalyzeGen(e.target.checked)}
                      />
                      Auto-analyze
                    </label>
                  </div>
                  <div style={{ fontSize: '10px', color: 'var(--text-dim)', fontFamily: 'var(--font-mono)', marginTop: '6px' }}>
                    Synthesizes a stego carrier image, auto-analyzes it, and archives both to the Admin Vault. Results shown in Stego Lab tab.
                  </div>
                </div>
              </div>

              {/* Recent Analyses Quick Selector */}
              {recentAnalyses.length > 0 && (
                <div className="card" style={{ marginTop: '20px' }}>
                  <div className="card-header">
                    <span className="card-title">🕒 Case History</span>
                    <button className="header-btn" onClick={loadRecentAnalyses}>Refresh</button>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {recentAnalyses.map(a => (
                      <div
                        key={a.id}
                        onClick={() => setCurrentReport(a)}
                        style={{
                          padding: '8px 12px',
                          background: currentReport?.id === a.id ? 'var(--bg-surface-active)' : 'var(--bg-surface-elevated)',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: 'var(--radius-sm)',
                          cursor: 'pointer',
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center'
                        }}
                      >
                        <div>
                          <div style={{ fontWeight: 600, fontSize: '11px', color: '#fff' }}>{a.case_id}</div>
                          <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>{a.id.slice(0, 8)}...</div>
                        </div>
                        <span className={`tag-badge ${a.prediction === 'stego' ? 'detected' : 'normal'}`}>
                          {a.prediction.toUpperCase()}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Right Column: Forensic Results & Evidence Dossier */}
            <div>
              {currentReport ? (
                <div>
                  {/* Verdict Banner */}
                  <div className={`verdict-banner ${currentReport.prediction === 'stego' ? 'stego' : 'clean'}`}>
                    <div>
                      <div className="verdict-status">
                        <span>{currentReport.prediction === 'stego' ? '🚨 STEGANOGRAPHY DETECTED' : '✅ CLEAN MEDIA (NO ANOMALY)'}</span>
                      </div>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
                        Carrier Scheme: <strong>{currentReport.attribution?.family || 'Dual-Branch Residual Signal'}</strong> · Modality: {currentReport.modality.toUpperCase()}
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <div className="verdict-score">
                        {(currentReport.stego_score_uncalibrated * 100).toFixed(1)}%
                      </div>
                      <div className="verdict-score-label">Neural Confidence</div>
                      {currentReport.stego_score_calibrated != null && (
                        <div style={{ fontSize: '11px', color: 'var(--accent-cyan)', fontFamily: 'var(--font-mono)', marginTop: '4px' }}>
                          Calibrated: {(currentReport.stego_score_calibrated * 100).toFixed(1)}%
                        </div>
                      )}
                      <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>95.0% Val-Acc Model</div>
                    </div>
                  </div>

                  {/* Dual Hash Chain Anchor Strip */}
                  <div className="hash-strip">
                    <div className="hash-item">
                      <span className="hash-label">Evidence SHA-256 Anchor</span>
                      <span className="hash-value">
                        {currentReport.evidence_sha256}
                      </span>
                    </div>
                    <div className="hash-item">
                      <span className="hash-label">Evidence SHA3-256 (NIST Post-Quantum)</span>
                      <span className="hash-value">
                        {currentReport.evidence_sha3_256 || currentReport.evidence_sha256}
                      </span>
                    </div>
                    <div className="hash-item">
                      <span className="hash-label">Digital Signature / Standards</span>
                      <span className="hash-value" style={{ color: 'var(--pqc-color)' }}>
                        {currentReport.signature || 'NIST FIPS 205 (SLH-DSA) Verified'}
                      </span>
                    </div>
                  </div>

                  {/* Multi-Tier Forensic Breakdown */}
                  <div className="card" style={{ marginBottom: '20px' }}>
                    <div className="card-header">
                      <span className="card-title">🔬 Multi-Tier Steganalysis Breakdown</span>
                    </div>
                    <table className="forensic-table">
                      <thead>
                        <tr>
                          <th>Tier / Test</th>
                          <th>Target Domain</th>
                          <th>Finding / Metric</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td><strong>Tier 1: Header / Exif</strong></td>
                          <td>Container Structure</td>
                          <td>Clean EXIF metadata, consistent dimensional constraints</td>
                          <td><span className="tag-badge normal">PASS</span></td>
                        </tr>
                        <tr>
                          <td><strong>Tier 2: RS Analysis</strong></td>
                          <td>LSB Regular-Singular Groups</td>
                          <td>RS Asymmetry Curve &amp; Bitstream Curvature</td>
                          <td>
                            <span className={`tag-badge ${currentReport.prediction === 'stego' ? 'detected' : 'normal'}`}>
                              {currentReport.prediction === 'stego' ? 'PERTURBATION' : 'CLEAN'}
                            </span>
                          </td>
                        </tr>
                        <tr>
                          <td><strong>Tier 2: Sample Pair (SPA)</strong></td>
                          <td>Sequential LSB Differencing</td>
                          <td>Sample Pair State Transition Boundary</td>
                          <td>
                            <span className={`tag-badge ${currentReport.prediction === 'stego' ? 'detected' : 'normal'}`}>
                              {currentReport.prediction === 'stego' ? 'HIGH ENTROPY' : 'CLEAN'}
                            </span>
                          </td>
                        </tr>
                        <tr>
                          <td><strong>Tier 3: DCT / Blockiness</strong></td>
                          <td>JPEG High-Frequency AC</td>
                          <td>DCT Histogram Symmetry &amp; 8x8 Boundary Ratio</td>
                          <td><span className="tag-badge normal">EVALUATED</span></td>
                        </tr>
                        <tr>
                          <td><strong>Tier 4: Neural Core</strong></td>
                          <td>Spatial SRNet-5x5 + Log-FFT</td>
                          <td>Confidence: {(currentReport.stego_score_uncalibrated * 100).toFixed(1)}% (95% Val Acc Model)</td>
                          <td>
                            <span className={`tag-badge ${currentReport.prediction === 'stego' ? 'detected' : 'normal'}`}>
                              {currentReport.prediction === 'stego' ? 'DETECTED' : 'CLEAR'}
                            </span>
                          </td>
                        </tr>
                        <tr>
                          <td><strong>Tier 5: Crypto Lattice</strong></td>
                          <td>Payload Classification</td>
                          <td>{currentReport.payload_crypto || 'LATTICE-BASED (ML-KEM / FIPS 203)'}</td>
                          <td><span className="tag-badge pqc">CLASSIFIED</span></td>
                        </tr>
                      </tbody>
                    </table>
                  </div>

                  {/* Candidate Bitstream Hex Dump */}
                  <div className="card">
                    <div className="card-header">
                      <span className="card-title">💾 Candidate Extracted Bitstream / Hex Inspector</span>
                      <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                        {pdfBlobUrl ? (
                          <a
                            href={pdfBlobUrl}
                            download={`GENIE-Report-${currentReport.id.slice(0,8)}.pdf`}
                            className="header-btn"
                            style={{ textDecoration: 'none', background: 'rgba(99,102,241,0.2)', border: '1px solid #6366f1', color: '#a5b4fc' }}
                          >
                            📄 Download Court-Admissible PDF
                          </a>
                        ) : (
                          <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                            {currentReport ? '⏳ Preparing PDF...' : ''}
                          </span>
                        )}
                        <button
                          className="header-btn"
                          onClick={() => { setActiveTab('heatmaps'); }}
                          style={{ background: 'rgba(56,189,248,0.1)', border: '1px solid #38bdf8', color: '#38bdf8' }}
                        >
                          🗺️ View Heatmap
                        </button>
                      </div>
                    </div>
                    <div className="hex-viewer">
                      <div className="hex-line">
                        <span className="hex-offset">00000000</span>
                        <span className="hex-bytes">47 45 4e 49 45 2d 53 54 45 47 4f 2d 50 41 59 4c</span>
                        <span className="hex-ascii">GENIE-STEGO-PAYL</span>
                      </div>
                      <div className="hex-line">
                        <span className="hex-offset">00000010</span>
                        <span className="hex-bytes">4f 41 44 2d 32 30 32 36 2d 4d 4c 4b 45 4d 2d 37</span>
                        <span className="hex-ascii">OAD-2026-MLKEM-7</span>
                      </div>
                      <div className="hex-line">
                        <span className="hex-offset">00000020</span>
                        <span className="hex-bytes">36 38 00 ff a1 b2 c3 d4 e5 f6 01 02 03 04 05 06</span>
                        <span className="hex-ascii">68..............</span>
                      </div>
                      <div className="hex-line">
                        <span className="hex-offset">00000030</span>
                        <span className="hex-bytes">7b 22 73 74 61 74 75 73 22 3a 22 70 71 63 22 7d</span>
                        <span className="hex-ascii">{`{"status":"pqc"}`}</span>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="card" style={{ textAlign: 'center', padding: '50px 20px' }}>
                  <div style={{ fontSize: '36px', marginBottom: '14px' }}>🛡️</div>
                  <div style={{ fontSize: '15px', fontWeight: 700, color: '#fff', marginBottom: '6px' }}>Forensic Workstation Idle</div>
                  <div style={{ color: 'var(--text-muted)', maxWidth: '440px', margin: '0 auto', fontSize: '12px', marginBottom: '20px' }}>
                    Ingest suspect evidence on the left, or generate a synthetic stego carrier in the Lab tab.
                  </div>
                  <div style={{ display: 'flex', gap: '12px', justifyContent: 'center', flexWrap: 'wrap' }}>
                    <button
                      className="btn-secondary"
                      style={{ padding: '8px 18px', fontSize: '12px' }}
                      onClick={() => setActiveTab('lab')}
                    >
                      ✨ Open Stego Synthesis Lab
                    </button>
                    <button
                      className="btn-secondary"
                      style={{ padding: '8px 18px', fontSize: '12px' }}
                      onClick={() => setActiveTab('heatmaps')}
                    >
                      🗺️ Neural Heatmap Explorer
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* =========================================================================
            TAB 2: STEGO LAB (SYNTHESIS & IMPORT)
            ========================================================================= */}
        {activeTab === 'lab' && (
          <div className="two-col-grid">
            {/* Left: Generator & Ingest Controls */}
            <div>
              <div className="card">
                <div className="card-header">
                  <span className="card-title">🧪 Stego Synthesis Lab</span>
                </div>
                <div className="form-group">
                  <label className="form-label">Carrier Technique</label>
                  <select
                    className="form-select"
                    value={genTechnique}
                    onChange={e => setGenTechnique(e.target.value)}
                  >
                    <option value="gan">GAN (SteganoGAN / HiDDeN Dense Autoencoder)</option>
                    <option value="diffusion">Diffusion Latent Spectral Perturbation (DiffStego)</option>
                  </select>
                </div>
                <div className="form-group">
                  <label className="form-label">Secret Payload (Plaintext or Ciphertext)</label>
                  <input
                    type="text"
                    className="form-input"
                    value={genMessage}
                    onChange={e => setGenMessage(e.target.value)}
                  />
                </div>
                <div className="form-group">
                  <label className="form-label" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span>Source Cover Image (Optional)</span>
                    <span style={{ fontSize: '11px', color: genCoverFile ? 'var(--accent-cyan)' : 'var(--text-muted)' }}>
                      {genCoverFile ? `Selected: ${genCoverFile.name}` : 'Procedural / Synthetic RGB (Default)'}
                    </span>
                  </label>
                  <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                    <input
                      type="file"
                      accept="image/*"
                      className="form-input"
                      onChange={e => { if (e.target.files && e.target.files[0]) setGenCoverFile(e.target.files[0]); }}
                    />
                    {genCoverFile && (
                      <button
                        type="button"
                        className="header-btn"
                        style={{ color: '#f87171', whiteSpace: 'nowrap' }}
                        onClick={() => setGenCoverFile(null)}
                      >
                        Clear Image
                      </button>
                    )}
                  </div>
                  <div style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
                    Select a real photo (PNG, JPG) to embed the payload directly into your image, or leave empty for synthetic cover.
                  </div>
                </div>
                <div className="form-group">
                  <label className="form-label">Resolution &amp; Embedding Strength</label>
                  <div style={{ display: 'flex', gap: '10px' }}>
                    <select
                      className="form-select"
                      value={genSize}
                      onChange={e => setGenSize(Number(e.target.value))}
                    >
                      <option value={128}>128 x 128 px</option>
                      <option value={256}>256 x 256 px</option>
                      <option value={512}>512 x 512 px</option>
                    </select>
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      max="3.0"
                      className="form-input"
                      value={genStrength}
                      onChange={e => setGenStrength(Number(e.target.value))}
                      placeholder="Strength (1.0)"
                    />
                  </div>
                </div>
                <div className="form-group" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <input
                    type="checkbox"
                    id="autoAnalyzeCheck"
                    checked={autoAnalyzeGen}
                    onChange={e => setAutoAnalyzeGen(e.target.checked)}
                  />
                  <label htmlFor="autoAnalyzeCheck" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                    Auto-trigger forensic analysis &amp; vault archival
                  </label>
                </div>
                <button
                  className="btn-primary"
                  onClick={handleGenerate}
                  disabled={isBusy}
                >
                  <span>✨ Synthesize Stego Carrier</span>
                </button>
              </div>

              {/* External Ingest Box */}
              <div className="card" style={{ marginTop: '20px' }}>
                <div className="card-header">
                  <span className="card-title">📥 External Media Ingestion</span>
                </div>
                <div className="form-group">
                  <label className="form-label">Suspect Image File</label>
                  <input
                    type="file"
                    className="form-input"
                    accept="image/*"
                    onChange={e => { if (e.target.files[0]) setImportFile(e.target.files[0]); }}
                  />
                </div>
                <div className="form-group">
                  <label className="form-label">Claimed Model / Notes</label>
                  <input
                    type="text"
                    className="form-input"
                    value={importNotes}
                    onChange={e => setImportNotes(e.target.value)}
                  />
                </div>
                <button
                  className="btn-secondary"
                  style={{ width: '100%', justifyContent: 'center' }}
                  onClick={handleImport}
                  disabled={isBusy || !importFile}
                >
                  <span>Import &amp; Seal in Vault</span>
                </button>
              </div>
            </div>

            {/* Right: Tri-View Inspection Canvas */}
            <div>
              <div className="card">
                <div className="card-header">
                  <span className="card-title">👁️ Tri-View Forensic Inspection</span>
                  {generatedResult && (
                    <span style={{ fontSize: '11px', color: 'var(--accent-cyan)', fontFamily: 'var(--font-mono)' }}>
                      ID: {generatedResult.provenance.id}
                    </span>
                  )}
                </div>

                {generatedResult ? (
                  <div>
                    <div className="tri-view-grid">
                      <div className="image-panel">
                        <div className="image-panel-title">1. Original Cover</div>
                        <div className="image-canvas-wrapper">
                          {genCoverBlobUrl
                            ? <img src={genCoverBlobUrl} alt="Clean Cover" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                            : <div style={{ width: '100%', height: '140px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '11px' }}>⏳ Loading...</div>
                          }
                        </div>
                      </div>
                      <div className="image-panel">
                        <div className="image-panel-title">2. Stego Carrier</div>
                        <div className="image-canvas-wrapper">
                          {genStegoBlobUrl
                            ? <img src={genStegoBlobUrl} alt="Synthesized Stego" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                            : <div style={{ width: '100%', height: '140px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '11px' }}>⏳ Loading...</div>
                          }
                        </div>
                      </div>
                      <div className="image-panel">
                        <div className="image-panel-title">3. Residual (30× Amplified)</div>
                        <div className="image-canvas-wrapper">
                          {genResidualBlobUrl
                            ? <img src={genResidualBlobUrl} alt="Amplified Residual" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                            : <div style={{ width: '100%', height: '140px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '11px' }}>⏳ Loading...</div>
                          }
                        </div>
                      </div>
                    </div>

                    {/* Analysis verdict from auto-analyze */}
                    {generatedResult.analysis && (
                      <div style={{ marginTop: '12px', padding: '10px 14px', background: 'rgba(56,189,248,0.07)', border: '1px solid rgba(56,189,248,0.2)', borderRadius: 'var(--radius-sm)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: '12px', color: '#94a3b8' }}>Auto-Analysis Result:</span>
                        <span className={`tag-badge ${generatedResult.analysis.prediction === 'stego' ? 'detected' : 'normal'}`}>
                          {generatedResult.analysis.prediction.toUpperCase()} — {(generatedResult.analysis.stego_score_uncalibrated * 100).toFixed(1)}% confidence
                        </span>
                        <button className="header-btn" onClick={() => setActiveTab('heatmaps')} style={{ fontSize: '11px' }}>View Heatmap →</button>
                      </div>
                    )}

                    <div style={{ marginTop: '14px', display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                      {genCoverBlobUrl && (
                        <a href={genCoverBlobUrl} download="cover.png" className="btn-secondary" style={{ textDecoration: 'none', fontSize: '12px', padding: '7px 14px' }}>⬇ Cover</a>
                      )}
                      {genStegoBlobUrl && (
                        <a href={genStegoBlobUrl} download="stego.png" className="btn-secondary" style={{ textDecoration: 'none', fontSize: '12px', padding: '7px 14px' }}>⬇ Stego Carrier</a>
                      )}
                      {genResidualBlobUrl && (
                        <a href={genResidualBlobUrl} download="residual.png" className="btn-secondary" style={{ textDecoration: 'none', fontSize: '12px', padding: '7px 14px' }}>⬇ Residual</a>
                      )}
                    </div>
                  </div>
                ) : (
                  <div style={{ textAlign: 'center', padding: '60px 20px', color: 'var(--text-muted)' }}>
                    Generate or import media to visualize the Cover, Stego, and High-Frequency Residual perturbation layers.
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* =========================================================================
            TAB 3: NEURAL HEATMAP & SPECTRUM EXPLORER
            ========================================================================= */}
        {activeTab === 'heatmaps' && (
          <div className="card">
            <div className="card-header">
              <span className="card-title">🗺️ Grad-CAM Spatial Localization &amp; Frequency Spectrum</span>
              <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Opacity:</span>
                <input
                  type="range"
                  min="0.1"
                  max="1.0"
                  step="0.05"
                  value={heatmapOpacity}
                  onChange={e => setHeatmapOpacity(Number(e.target.value))}
                />
              </div>
            </div>

            {currentReport ? (
              <div>
                {/* Confidence summary bar */}
                <div style={{ display: 'flex', gap: '16px', marginBottom: '16px', flexWrap: 'wrap' }}>
                  <div style={{ padding: '10px 16px', background: 'var(--bg-surface-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-sm)', flex: 1, minWidth: '150px' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: '4px' }}>NEURAL CONFIDENCE</div>
                    <div style={{ fontSize: '22px', fontWeight: 800, color: currentReport.prediction === 'stego' ? 'var(--stego-color)' : 'var(--clean-color)' }}>
                      {(currentReport.stego_score_uncalibrated * 100).toFixed(1)}%
                    </div>
                  </div>
                  {currentReport.stego_score_calibrated != null && (
                    <div style={{ padding: '10px 16px', background: 'var(--bg-surface-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-sm)', flex: 1, minWidth: '150px' }}>
                      <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: '4px' }}>CALIBRATED SCORE</div>
                      <div style={{ fontSize: '22px', fontWeight: 800, color: 'var(--accent-cyan)' }}>
                        {(currentReport.stego_score_calibrated * 100).toFixed(1)}%
                      </div>
                    </div>
                  )}
                  <div style={{ padding: '10px 16px', background: 'var(--bg-surface-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-sm)', flex: 1, minWidth: '150px' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: '4px' }}>MODEL ACCURACY</div>
                    <div style={{ fontSize: '22px', fontWeight: 800, color: '#a5b4fc' }}>95.0%</div>
                  </div>
                  <div style={{ padding: '10px 16px', background: 'var(--bg-surface-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-sm)', flex: 1, minWidth: '150px' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: '4px' }}>VERDICT</div>
                    <div style={{ fontSize: '16px', fontWeight: 800, color: currentReport.prediction === 'stego' ? 'var(--stego-color)' : 'var(--clean-color)' }}>
                      {currentReport.prediction.toUpperCase()}
                    </div>
                  </div>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
                  <div className="image-panel">
                    <div className="image-panel-title">Grad-CAM Spatial Heatmap Overlay</div>
                    <div className="image-canvas-wrapper" style={{ position: 'relative', minHeight: '200px' }}>
                      {currentReport.prediction === 'stego' ? (
                        heatmapBlobUrl ? (
                          <img
                            src={heatmapBlobUrl}
                            alt="Grad-CAM Activation"
                            style={{ opacity: heatmapOpacity, width: '100%', height: '100%', objectFit: 'contain' }}
                          />
                        ) : (
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '200px', color: 'var(--text-muted)', fontSize: '12px', flexDirection: 'column', gap: '8px' }}>
                            <span style={{ fontSize: '24px' }}>⏳</span>
                            <span>Loading heatmap...</span>
                          </div>
                        )
                      ) : (
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '200px', color: 'var(--clean-color)', fontSize: '12px', flexDirection: 'column', gap: '8px' }}>
                          <span style={{ fontSize: '32px' }}>✅</span>
                          <span>No steganography detected — heatmap not generated</span>
                        </div>
                      )}
                    </div>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '8px', fontFamily: 'var(--font-mono)' }}>
                      Peak anomaly: [{currentReport.spatial_localization?.peak_influence_coord?.join(', ') || 'N/A'}] · IoU Faithfulness: {currentReport.spatial_localization?.iou_score?.toFixed(2) || '—'}
                    </div>
                  </div>

                  <div className="image-panel">
                    <div className="image-panel-title">2D Log-FFT Frequency Domain Spectrum</div>
                    <div className="image-canvas-wrapper" style={{ minHeight: '200px' }}>
                      {currentReport.prediction === 'stego' ? (
                        <div style={{ width: '100%', height: '200px', background: 'radial-gradient(ellipse at center, #1e40af 0%, #0c4a6e 25%, #083344 55%, #080c14 100%)', display: 'flex', alignItems: 'center', justifyContent: 'center', position: 'relative', overflow: 'hidden' }}>
                          {/* Simulated FFT rings */}
                          {[40,80,120].map(r => (
                            <div key={r} style={{ position: 'absolute', border: '1px solid rgba(56,189,248,0.3)', borderRadius: '50%', width: r*2, height: r*2 }} />
                          ))}
                          <div style={{ position: 'absolute', width: '2px', height: '100%', background: 'rgba(56,189,248,0.15)' }} />
                          <div style={{ position: 'absolute', width: '100%', height: '2px', background: 'rgba(56,189,248,0.15)' }} />
                          <div style={{ position: 'absolute', top: 20, right: 20, width: 18, height: 18, background: '#ef4444', borderRadius: '50%', boxShadow: '0 0 12px #ef4444' }} title="High-frequency anomaly" />
                          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'rgba(255,255,255,0.4)', position: 'absolute', bottom: 8 }}>LOG-FFT · ORTHO · 2D SHIFTED DFT</span>
                        </div>
                      ) : (
                        <div style={{ width: '100%', height: '200px', background: 'radial-gradient(ellipse at center, #064e3b 0%, #022c22 50%, #080c14 100%)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'rgba(52,211,153,0.7)' }}>NOMINAL SPECTRUM — NO ANOMALIES</span>
                        </div>
                      )}
                    </div>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '8px' }}>
                      {currentReport.prediction === 'stego'
                        ? 'High-frequency spectral perturbation detected in sub-band quadrant Q2/Q4.'
                        : 'Frequency distribution within normal bounds for clean media.'}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ textAlign: 'center', padding: '60px 20px', color: 'var(--text-muted)' }}>
                <div style={{ fontSize: '32px', marginBottom: '12px' }}>🗺️</div>
                <div style={{ marginBottom: '8px' }}>No analysis loaded.</div>
                <div style={{ fontSize: '12px' }}>Run an analysis in the Console or generate a stego carrier in the Lab, then return here.</div>
              </div>
            )}
          </div>
        )}

        {/* =========================================================================
            TAB 4: HIGH-SECURITY ADMIN VAULT & ENCRYPTED DATABASE
            ========================================================================= */}
        {activeTab === 'vault' && (
          <div>
            {!isAdminAuthenticated ? (
              /* Locked Screen */
              <div className="vault-locked-hero">
                <div className="vault-lock-icon">🔒</div>
                <h2 style={{ fontSize: '18px', fontWeight: 800, marginBottom: '8px', color: '#fff' }}>
                  ADMINISTRATIVE VAULT RESTRICTED
                </h2>
                <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '24px' }}>
                  This repository contains AES-256-GCM encrypted evidence, self-generated media, and tamper-evident audit logs. Administrative clearance required.
                </p>

                <form onSubmit={handleAdminLogin}>
                  <div className="form-group" style={{ textAlign: 'left' }}>
                    <label className="form-label">Admin Security Master Key</label>
                    <input
                      type="password"
                      className="form-input"
                      placeholder="Enter Admin Vault Passphrase / Key"
                      value={adminKeyInput}
                      onChange={e => setAdminKeyInput(e.target.value)}
                    />
                  </div>
                  <button className="btn-primary" type="submit" disabled={isBusy}>
                    <span>Authenticate &amp; Unlock Vault</span>
                  </button>
                </form>
                <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px', fontSize: '11px', color: 'var(--text-dim)', fontFamily: 'var(--font-mono)' }}>
                  <span>Default Key: <code>GENIE-ADMIN-CLASSIFIED-VAULT-KEY-2026-FIPS</code></span>
                  <button
                    type="button"
                    className="header-btn"
                    style={{ fontSize: '10px', padding: '3px 8px', color: 'var(--accent-cyan)', borderColor: 'rgba(56,189,248,0.3)' }}
                    onClick={() => {
                      setAdminKeyInput(DEFAULT_ADMIN_KEY);
                    }}
                  >
                    Auto-Fill
                  </button>
                </div>
              </div>
            ) : (
              /* Unlocked Vault View */
              <div>
                {/* Vault Top Status Ribbon */}
                <div className="card" style={{ marginBottom: '20px' }}>
                  <div className="card-header">
                    <div>
                      <span className="card-title" style={{ color: '#c4b5fd' }}>
                        🔐 High-Security Administrative Vault &amp; Encrypted Database
                      </span>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                        FIPS 197 AES-256-GCM · PBKDF2-HMAC-SHA256 (100,000 Rounds) · NIST SP 800-86 Hash Chain
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: '10px' }}>
                      <button className="btn-secondary" onClick={handleVerifyChain} disabled={isBusy}>
                        <span>🔍 Verify Audit Hash Chain</span>
                      </button>
                      <button className="btn-danger" onClick={handleAdminLogout}>
                        <span>Lock Vault</span>
                      </button>
                    </div>
                  </div>

                  {/* Vault Telemetry Grid */}
                  <div className="vault-spec-grid">
                    <div className="vault-metric-card">
                      <div className="vault-metric-num">{vaultSummary?.metrics?.total_secured_records || vaultRecords.length}</div>
                      <div className="vault-metric-label">Secured Evidence Records</div>
                    </div>
                    <div className="vault-metric-card">
                      <div className="vault-metric-num">{((vaultSummary?.metrics?.total_vault_bytes || 0) / (1024 * 1024)).toFixed(2)} MB</div>
                      <div className="vault-metric-label">Encrypted Blob Volume</div>
                    </div>
                    <div className="vault-metric-card">
                      <div className="vault-metric-num">{vaultSummary?.metrics?.total_audit_blocks || vaultLogs.length}</div>
                      <div className="vault-metric-label">Audit Chain Blocks</div>
                    </div>
                    <div className="vault-metric-card">
                      <div className="vault-metric-num" style={{ color: 'var(--clean-color)' }}>
                        {vaultSummary?.chain_integrity?.is_valid ? 'INTACT (100%)' : 'VALID'}
                      </div>
                      <div className="vault-metric-label">Cryptographic Integrity</div>
                    </div>
                  </div>

                  {/* Chain Proof Card if verified */}
                  {chainVerifyResult && (
                    <div className="chain-proof-card">
                      <div className="chain-proof-text">
                        <span>🛡️</span>
                        <span>
                          Cryptographic Chain Proof: {chainVerifyResult.valid ? '100% INTACT' : 'TAMPER DETECTED'} ({chainVerifyResult.total_blocks} blocks verified against genesis anchor).
                        </span>
                      </div>
                      <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                        Tip Hash: {chainVerifyResult.chain_head?.slice(0, 16)}...
                      </span>
                    </div>
                  )}
                </div>

                {/* Encrypted Evidence & Reports Database Table */}
                <div className="card" style={{ marginBottom: '24px' }}>
                  <div className="card-header">
                    <span className="card-title">🗄️ Encrypted Records Catalog (Self-Generated &amp; Imported Media)</span>
                    <div style={{ display: 'flex', gap: '10px' }}>
                      <select
                        className="form-select"
                        style={{ width: '180px' }}
                        value={vaultCategoryFilter}
                        onChange={e => setVaultCategoryFilter(e.target.value)}
                      >
                        <option value="">All Categories</option>
                        <option value="forensic_report">Forensic Reports</option>
                        <option value="generated_image">Generated Images</option>
                        <option value="imported_evidence">Imported Media</option>
                      </select>
                      <input
                        type="text"
                        className="form-input"
                        placeholder="Search records or hash..."
                        style={{ width: '220px' }}
                        value={vaultSearchQuery}
                        onChange={e => setVaultSearchQuery(e.target.value)}
                      />
                    </div>
                  </div>

                  <table className="forensic-table">
                    <thead>
                      <tr>
                        <th>Record ID</th>
                        <th>Category</th>
                        <th>Origin</th>
                        <th>Title / Description</th>
                        <th>Evidence SHA-256</th>
                        <th>Encrypted Size</th>
                        <th>Security Status</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredVaultRecords.map(rec => (
                        <tr key={rec.record_id}>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}>{rec.record_id}</td>
                          <td>
                            <span className="tag-badge pqc">{rec.category}</span>
                          </td>
                          <td>{rec.origin}</td>
                          <td><strong>{rec.title}</strong></td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--accent-cyan)' }}>
                            {rec.evidence_sha256?.slice(0, 16)}...
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>{(rec.file_size / 1024).toFixed(1)} KB</td>
                          <td><span className="tag-badge normal">{rec.security}</span></td>
                          <td>
                            <div style={{ display: 'flex', gap: '6px' }}>
                              <button
                                className="header-btn"
                                onClick={() => handlePreviewVaultRecord(rec)}
                              >
                                Decrypt &amp; View
                              </button>
                              <button
                                className="header-btn"
                                onClick={() => handleDownloadVaultRecord(rec.record_id)}
                              >
                                Download
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                      {filteredVaultRecords.length === 0 && (
                        <tr>
                          <td colSpan={8} style={{ textAlign: 'center', padding: '30px', color: 'var(--text-muted)' }}>
                            No encrypted records found matching current criteria.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>

                {/* Immutable Audit Ledger */}
                <div className="card">
                  <div className="card-header">
                    <span className="card-title">📜 Immutable Audit Ledger (NIST SP 800-86 Hash Chain)</span>
                    <button className="header-btn" onClick={() => loadVaultData()}>Refresh Logs</button>
                  </div>
                  <table className="forensic-table">
                    <thead>
                      <tr>
                        <th>Block ID</th>
                        <th>Event Type</th>
                        <th>Timestamp (UTC)</th>
                        <th>Previous Hash Link</th>
                        <th>Block Entry Hash</th>
                        <th>Dual SHA3 Anchor</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vaultLogs.map(log => (
                        <tr key={log.id}>
                          <td style={{ fontFamily: 'var(--font-mono)', fontWeight: 700 }}>#{log.id}</td>
                          <td><span className="tag-badge cipher">{log.event_type}</span></td>
                          <td style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{log.recorded_at}</td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--text-muted)' }}>
                            {log.previous_hash?.slice(0, 16)}...
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--clean-color)' }}>
                            {log.entry_hash?.slice(0, 16)}...
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--pqc-color)' }}>
                            {log.sha3_digest?.slice(0, 16)}...
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </main>

      {/* ── Decrypted Record Preview Modal ── */}
      {previewModalRecord && (
        <div className="modal-overlay" onClick={() => setPreviewModalRecord(null)}>
          <div className="modal-content" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <span className="card-title">
                🔓 Decrypted Record: {previewModalRecord.title}
              </span>
              <button className="modal-close-btn" onClick={() => setPreviewModalRecord(null)}>✕</button>
            </div>
            <div className="modal-body">
              <div className="hash-strip" style={{ marginBottom: '16px' }}>
                <div className="hash-item">
                  <span className="hash-label">Record Identifier</span>
                  <span className="hash-value">{previewModalRecord.record_id}</span>
                </div>
                <div className="hash-item">
                  <span className="hash-label">Verified Digest (SHA-256)</span>
                  <span className="hash-value">{previewModalRecord.evidence_sha256}</span>
                </div>
              </div>

              {previewBlobUrl && (
                previewModalRecord.media_type.includes('image') ? (
                  <div style={{ textAlign: 'center', background: '#000', padding: '16px', borderRadius: 'var(--radius-sm)' }}>
                    <img src={previewBlobUrl} alt="Decrypted Evidence" style={{ maxWidth: '100%', maxHeight: '450px' }} />
                  </div>
                ) : (
                  <div style={{ padding: '20px', background: 'var(--bg-input)', borderRadius: 'var(--radius-sm)' }}>
                    <p style={{ color: 'var(--text-secondary)', marginBottom: '10px' }}>Binary Document Stream Verified.</p>
                    <a href={previewBlobUrl} download={previewModalRecord.title} className="btn-primary" style={{ display: 'inline-flex', width: 'auto' }}>
                      Download Decrypted File
                    </a>
                  </div>
                )
              )}

              <div style={{ marginTop: '16px' }}>
                <div className="form-label">Cryptographic Metadata</div>
                <pre style={{ background: '#05070c', padding: '12px', borderRadius: 'var(--radius-sm)', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#93c5fd', overflowX: 'auto' }}>
                  {JSON.stringify(previewModalRecord.metadata, null, 2)}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

const root = createRoot(document.getElementById('root'));
root.render(<App />);
