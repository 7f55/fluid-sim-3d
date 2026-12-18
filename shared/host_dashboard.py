"""
Browser-Based Host GUI Dashboard & Real-Time 3D Orbit Preview (`shared/host_dashboard.py`).

Provides a lightweight, zero-dependency local web interface (`http://127.0.0.1:8080`)
using Python's built-in `ThreadingHTTPServer`:
  - Live HPC Cluster Client Management Table (OS, GPU/CPU, VUPS, Prism Bounds, Latency, Render Frames)
  - Per-Client & Global Backend Selector (`auto`, `cpu`, `vulkan`, `hybrid`) sending `SET_BACKEND`
  - Interactive Pre-Run Voxel Size Picker & Start/Stop Confirmation Controls
  - Real-Time 3D Orbit Preview Canvas (speed-colored water point cloud + 3D box + 2D X-Z slice)
  - Live Outflow Rate (`mL/s`) Sparkline, ETA, and Network Delta Compression Savings
  - Works in both HPC Cluster Host mode and Standalone `--live-preview` mode
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse
import webbrowser

import numpy as np

_MAX_POST_BYTES = 2 * 1024 * 1024


def _is_same_origin_post(headers: Any) -> tuple[bool, str]:
    """Validate Content-Type and Origin/Referer to prevent cross-site CSRF."""
    ctype = str(headers.get("Content-Type", "")).lower()
    if "application/json" not in ctype:
        return False, "Content-Type must be application/json"
    host_hdr = str(headers.get("Host", "")).strip().lower()
    host_name = host_hdr.split(":")[0] if host_hdr else ""
    allowed_hosts = {"127.0.0.1", "localhost", "::1"}
    if host_name:
        allowed_hosts.add(host_name)
    for hdr_name in ("Origin", "Referer"):
        val = headers.get(hdr_name)
        if not val:
            continue
        try:
            parsed = urlparse(str(val))
            origin_host = (parsed.hostname or "").lower()
        except Exception:
            return False, f"Invalid {hdr_name} header"
        if origin_host not in allowed_hosts:
            return False, f"Cross-origin {hdr_name} rejected"
    return True, ""


def _open_browser_quietly(url: str) -> None:
    """Open URL in the default browser without leaking GTK/browser stderr warnings."""
    try:
        if sys.platform.startswith("linux"):
            opener = shutil.which("xdg-open")
            if opener:
                env = os.environ.copy()
                env.pop("GTK_MODULES", None)
                proc = subprocess.Popen(
                    [opener, url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                )
                threading.Thread(target=proc.wait, daemon=True).start()
                return
        webbrowser.open(url)
    except Exception:
        pass


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None so browser JSON.parse never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>3D Fluid HPC Host Dashboard & Live 3D Preview</title>
<style>
  :root {
    --bg: #080d18;
    --panel: #101828;
    --panel-2: #162136;
    --border: #24334d;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #00e5ff;
    --mint: #00ff87;
    --amber: #f59e0b;
    --red: #ff3b5c;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 16px;
    line-height: 1.45;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
  header {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; margin-bottom: 16px;
  }
  .title-block h1 { font-size: 18px; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 10px; }
  .title-block .sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.4px;
    background: rgba(0,229,255,0.14); color: var(--cyan); border: 1px solid rgba(0,229,255,0.35);
  }
  .badge.green { background: rgba(0,255,135,0.14); color: var(--mint); border-color: rgba(0,255,135,0.35); }
  .badge.amber { background: rgba(245,158,11,0.15); color: var(--amber); border-color: rgba(245,158,11,0.4); }
  .badge.red   { background: rgba(255,59,92,0.15); color: var(--red); border-color: rgba(255,59,92,0.4); }

  .btn-group { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  button {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }
  button:hover { border-color: var(--cyan); color: #fff; }
  button.primary { background: linear-gradient(135deg, #00c896, #00a8ff); border-color: transparent; color: #04101a; }
  button.primary:hover { filter: brightness(1.1); }
  button.danger { background: rgba(255,59,92,0.15); border-color: rgba(255,59,92,0.5); color: #ff6b84; }
  button.danger:hover { background: rgba(255,59,92,0.28); color: #fff; }
  button.sm { padding: 4px 9px; font-size: 12px; }
  select, input[type="number"] {
    background: #0a1222; border: 1px solid var(--border); color: var(--text);
    padding: 6px 8px; border-radius: 7px; font-size: 12.5px;
  }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .kpi .val { font-size: 20px; font-weight: 700; color: #fff; margin-top: 4px; }
  .kpi .hint { font-size: 11px; color: var(--cyan); margin-top: 2px; }

  .progress-wrap {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; margin-bottom: 16px;
  }
  .progress-meta { display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 6px; color: var(--muted); }
  .bar-bg { width: 100%; height: 10px; background: #0a1222; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--cyan), var(--mint)); transition: width 0.25s ease; }

  .main-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; margin-bottom: 16px; }
  @media (max-width: 1080px) { .main-grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .card-hdr {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .card-hdr h2 { font-size: 14.5px; font-weight: 700; color: #fff; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 7px 6px; border-bottom: 1px solid var(--border); font-size: 11px; text-transform: uppercase; }
  td { padding: 8px 6px; border-bottom: 1px solid rgba(36,51,77,0.55); vertical-align: middle; }
  tr:last-child td { border-bottom: none; }

  .canvas-box { position: relative; background: #050a14; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  canvas { display: block; width: 100%; }
  .canvas-hint { position: absolute; bottom: 8px; left: 10px; font-size: 11px; color: rgba(226,232,240,0.65); pointer-events: none; }
  .legend-bar {
    display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted); margin-top: 8px;
  }
  .grad-strip {
    flex: 1; height: 8px; border-radius: 999px;
    background: linear-gradient(90deg, #00e5ff, #00ff87, #ffe600, #ff7b00, #ff1744);
  }
  .setup-bar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; background: rgba(0,229,255,0.06);
    border: 1px solid rgba(0,229,255,0.3); border-radius: 10px; padding: 12px 14px; margin-bottom: 16px;
  }
  .toast {
    position: fixed; bottom: 18px; right: 18px; background: #13223b; border: 1px solid var(--cyan);
    color: #fff; padding: 10px 14px; border-radius: 8px; font-size: 13px; display: none; z-index: 99;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
</style>
</head>
<body>

<header>
  <div class="title-block">
    <h1>
      <span>3D Fluid HPC Host Dashboard</span>
      <span id="phaseBadge" class="badge">CONNECTING...</span>
    </h1>
    <div id="hostInfo" class="sub mono">Host: detecting...</div>
  </div>
  <div class="btn-group">
    <button id="btnStart" class="primary" onclick="startSim()" style="display:none;">&#9654; Confirm &amp; Start Simulation</button>
    <button id="btnStop" class="danger" onclick="stopSim()">&#9632; Stop &amp; Save Checkpoint</button>
  </div>
</header>

<div id="setupBar" class="setup-bar" style="display:none;">
  <strong style="color:var(--cyan); font-size:13px;">Pre-Run Setup:</strong>
  <label style="font-size:12.5px;">Preset:
    <select id="presetSelect" onchange="applyPresetDropdown()"></select>
  </label>
  <label style="font-size:12.5px;">Voxel (mm):
    <input id="voxelInput" type="number" step="0.05" min="0.1" max="10" style="width:82px;" />
  </label>
  <button class="sm" onclick="applyVoxel()">Set Voxel</button>
  <span style="color:var(--border);">|</span>
  <label style="font-size:12.5px;">Default Client Backend:
    <select id="globalBackend">
      <option value="auto">auto (Fastest/Vulkan)</option>
      <option value="cpu">cpu (Multi-Core Numba)</option>
      <option value="vulkan">vulkan (GPU Compute)</option>
      <option value="hybrid">hybrid (CPU + GPU)</option>
    </select>
  </label>
  <button class="sm" onclick="applyAllBackends()">Apply to All Clients</button>
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="label">Active Nodes</div><div id="kNodes" class="val mono">1</div><div id="kVups" class="hint mono">0.00 MVUPS total</div></div>
  <div class="kpi"><div class="label">Progress</div><div id="kFrame" class="val mono">0 / 0</div><div id="kEta" class="hint mono">ETA: --</div></div>
  <div class="kpi"><div class="label">Water In Box</div><div id="kInBox" class="val mono">0.00 mL</div><div id="kSubsteps" class="hint mono">Substeps: --</div></div>
  <div class="kpi"><div class="label">Outflow Rate</div><div id="kOutflow" class="val mono">0.00 mL/s</div><div id="kCumOut" class="hint mono">Cum: 0.00 mL</div></div>
  <div class="kpi"><div class="label">Network Delta Saved</div><div id="kDelta" class="val mono">--</div><div id="kRender" class="hint mono">Render: idle</div></div>
</div>

<div class="progress-wrap">
  <div class="progress-meta">
    <span id="progLabel">Waiting...</span>
    <span id="progPct" class="mono">0%</span>
  </div>
  <div class="bar-bg"><div id="progFill" class="bar-fill"></div></div>
</div>

<div class="main-grid">
  <div class="card">
    <div class="card-hdr">
      <h2>Cluster Nodes &amp; Backend Management</h2>
      <span id="gridMeta" class="mono" style="font-size:12px; color:var(--muted);">Grid: --</span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Node</th>
            <th>Hardware &amp; OS</th>
            <th>VUPS</th>
            <th>Prism / Render</th>
            <th>Backend Control</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody id="nodesBody">
          <tr><td colspan="6" style="color:var(--muted); text-align:center; padding:18px;">Waiting for node telemetry...</td></tr>
        </tbody>
      </table>
    </div>
    <div style="margin-top:14px;">
      <div style="font-size:12px; color:var(--muted); margin-bottom:6px; font-weight:600;">Live Outflow Rate Telemetry (mL/s)</div>
      <div class="canvas-box"><canvas id="chartCanvas" height="125"></canvas></div>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h2>Real-Time 3D Water Speed Preview</h2>
      <div class="btn-group">
        <button class="sm" onclick="resetCamera()">Reset View</button>
      </div>
    </div>
    <div class="canvas-box">
      <canvas id="preview3d" height="340"></canvas>
      <div class="canvas-hint">Drag to orbit 3D &bull; Scroll to zoom &bull; <span id="ptCount">0</span> water pts</div>
    </div>
    <div class="legend-bar">
      <span>0 mm/s (Slow)</span>
      <div class="grad-strip"></div>
      <span id="maxSpdLbl">1000 mm/s (Fast)</span>
    </div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let yaw = 0.65, pitch = 0.42, zoom = 1.15;
let dragging = false, lastX = 0, lastY = 0;
let previewData = { domain: [100, 100, 100], points: [], stl_points: [], max_speed: 1000 };
let latestState = null;

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { t.style.display = 'none'; }, 3500);
}

function resetCamera() { yaw = 0.65; pitch = 0.42; zoom = 1.15; draw3D(); }

const c3d = document.getElementById('preview3d');
c3d.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.01;
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.01));
  lastX = e.clientX; lastY = e.clientY;
  draw3D();
});
c3d.addEventListener('wheel', e => {
  e.preventDefault();
  zoom = Math.max(0.5, Math.min(2.8, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  draw3D();
}, { passive: false });

function speedToColor(norm) {
  const stops = [
    [0.00, [0, 229, 255]],
    [0.25, [0, 255, 135]],
    [0.50, [255, 230, 0]],
    [0.75, [255, 123, 0]],
    [1.00, [255, 23, 68]],
  ];
  const t = Math.max(0, Math.min(1, norm));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
    if (t <= t1) {
      const f = (t - t0) / Math.max(1e-6, t1 - t0);
      const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
      return `rgb(${r},${g},${b})`;
    }
  }
  return '#ff1744';
}

function project3D(x, y, z, dom, W, H) {
  const cx = x / dom[0] - 0.5;
  const cy = y / dom[1] - 0.5;
  const cz = z / dom[2] - 0.5;
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  const rx = cx * cosY - cy * sinY;
  const ry = cx * sinY + cy * cosY;
  const rz = cz * cosP - ry * sinP;
  const depth = ry * cosP + cz * sinP + 2.4;
  const scale = Math.min(W, H) * 0.72 * zoom / Math.max(0.4, depth);
  return { sx: W * 0.5 + rx * scale, sy: H * 0.54 - rz * scale, depth };
}

function draw3D() {
  const W = c3d.clientWidth || 480, H = 340;
  if (c3d.width !== W) c3d.width = W;
  const ctx = c3d.getContext('2d');
  ctx.fillStyle = '#050a14';
  ctx.fillRect(0, 0, W, H);

  const dom = previewData.domain || [100, 100, 100];
  // Draw 3D domain wireframe box
  const corners = [
    [0,0,0],[dom[0],0,0],[dom[0],dom[1],0],[0,dom[1],0],
    [0,0,dom[2]],[dom[0],0,dom[2]],[dom[0],dom[1],dom[2]],[0,dom[1],dom[2]]
  ].map(p => project3D(p[0], p[1], p[2], dom, W, H));
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  ctx.strokeStyle = 'rgba(148,163,184,0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [a,b] of edges) {
    ctx.moveTo(corners[a].sx, corners[a].sy);
    ctx.lineTo(corners[b].sx, corners[b].sy);
  }
  ctx.stroke();

  // Draw STL solid sample voxels (muted slate)
  const stlPts = previewData.stl_points || [];
  ctx.fillStyle = 'rgba(148,163,184,0.22)';
  for (let i = 0; i < stlPts.length; i++) {
    const p = stlPts[i];
    const pr = project3D(p[0], p[1], p[2], dom, W, H);
    ctx.fillRect(pr.sx - 1.5, pr.sy - 1.5, 3, 3);
  }

  // Draw speed-colored water particles sorted back-to-front
  const pts = (previewData.points || []).map(p => {
    const pr = project3D(p[0], p[1], p[2], dom, W, H);
    return { sx: pr.sx, sy: pr.sy, depth: pr.depth, s: p[3] };
  });
  pts.sort((a, b) => b.depth - a.depth);
  for (let i = 0; i < pts.length; i++) {
    const pt = pts[i];
    ctx.fillStyle = speedToColor(pt.s);
    const r = Math.max(1.8, Math.min(4.2, 4.8 / Math.max(0.8, pt.depth)));
    ctx.beginPath();
    ctx.arc(pt.sx, pt.sy, r, 0, Math.PI * 2);
    ctx.fill();
  }
  document.getElementById('ptCount').textContent = pts.length;
  document.getElementById('maxSpdLbl').textContent = `${Math.round(previewData.max_speed || 1000)} mm/s (Fast)`;
}

function drawChart(history) {
  const cv = document.getElementById('chartCanvas');
  const W = cv.clientWidth || 460, H = 125;
  if (cv.width !== W) cv.width = W;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = '#050a14';
  ctx.fillRect(0, 0, W, H);
  if (!history || history.length < 2) {
    ctx.fillStyle = '#64748b'; ctx.font = '12px sans-serif';
    ctx.fillText('Waiting for simulation frames...', 14, H / 2);
    return;
  }
  const pad = 22;
  const maxY = Math.max(1.0, ...history.map(h => Math.max(h.inst || 0, h.avg || 0))) * 1.15;
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.beginPath(); ctx.moveTo(pad, H - pad); ctx.lineTo(W - 10, H - pad); ctx.stroke();

  const plotLine = (key, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    history.forEach((pt, idx) => {
      const x = pad + (idx / Math.max(1, history.length - 1)) * (W - pad - 12);
      const y = (H - pad) - ((pt[key] || 0) / maxY) * (H - pad * 1.6);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  plotLine('inst', '#00e5ff');
  plotLine('avg', '#00ff87');
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px monospace';
  ctx.fillText(`Peak: ${maxY.toFixed(2)} mL/s`, pad + 4, 14);
}

async function postJSON(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {})
  });
  return await r.json();
}

async function setNodeBackend(nodeId, selEl) {
  const sel = selEl || document.getElementById('be_' + nodeId);
  if (!sel) return;
  showToast(`Requesting backend '${sel.value}' on ${nodeId}...`);
  const res = await postJSON('/api/client/backend', { node_id: nodeId, backend: sel.value });
  showToast(res.message || (res.ok ? 'Backend updated' : 'Failed to switch backend'));
  pollState();
}

async function applyAllBackends() {
  const val = document.getElementById('globalBackend').value;
  showToast(`Applying '${val}' to all clients...`);
  const res = await postJSON('/api/client/backend', { node_id: '__all__', backend: val });
  showToast(res.message || 'Updated default client backend');
  pollState();
}

async function disconnectNode(nodeId) {
  const res = await postJSON('/api/client/disconnect', { node_id: nodeId });
  showToast(res.message || 'Client disconnected');
  pollState();
}

function applyPresetDropdown() {
  const v = document.getElementById('presetSelect').value;
  if (v) document.getElementById('voxelInput').value = v;
}

async function applyVoxel() {
  const v = parseFloat(document.getElementById('voxelInput').value);
  if (!Number.isFinite(v) || v <= 0) return;
  const res = await postJSON('/api/config/voxel', { voxel_size_mm: v });
  showToast(res.message || `Voxel size set to ${v} mm`);
  pollState();
}

async function startSim() {
  const btn = document.getElementById('btnStart');
  if (btn) btn.disabled = true;
  const v = parseFloat(document.getElementById('voxelInput').value);
  const body = (Number.isFinite(v) && v > 0) ? { voxel_size_mm: v } : {};
  try {
    const res = await postJSON('/api/control/start', body);
    showToast(res.message || (res.ok ? 'Simulation start confirmed!' : 'Failed to start simulation'));
    if (!res.ok && btn) btn.disabled = false;
    pollState();
  } catch (e) {
    showToast('Failed to reach Host server');
    if (btn) btn.disabled = false;
  }
}

async function stopSim() {
  const res = await postJSON('/api/control/stop', {});
  showToast(res.message || 'Stop requested (saving checkpoint)...');
}

function renderState(s) {
  latestState = s;
  const badge = document.getElementById('phaseBadge');
  badge.textContent = (s.phase || 'IDLE').toUpperCase();
  badge.className = 'badge ' + (s.phase === 'complete' ? 'green' : s.phase === 'waiting_confirm' ? 'amber' : s.phase === 'stopped' ? 'red' : '');

  document.getElementById('hostInfo').textContent =
    `Host: ${s.host_ip || '127.0.0.1'}:${s.cluster_port || 54321} (${s.mdns_host || 'fluid-hpc.local'}) | Mode: ${s.mode || 'cluster'}`;

  const waiting = (s.phase === 'waiting_confirm' || s.phase === 'waiting_clients');
  document.getElementById('btnStart').style.display = waiting ? 'inline-block' : 'none';
  document.getElementById('setupBar').style.display = (s.mode === 'cluster' && waiting) ? 'flex' : 'none';

  // Populate presets once
  if (s.voxel_presets && s.voxel_presets.length > 0) {
    const ps = document.getElementById('presetSelect');
    if (ps.options.length === 0) {
      s.voxel_presets.forEach(p => {
        const opt = document.createElement('option');
        opt.value = p.voxel_mm;
        opt.textContent = `${p.label} (${p.voxel_mm} mm | ${p.grid})`;
        ps.appendChild(opt);
      });
      if (!document.getElementById('voxelInput').value && s.voxel_size_mm) {
        document.getElementById('voxelInput').value = s.voxel_size_mm;
      }
    }
  }

  const nodes = s.nodes || [];
  const totalVups = nodes.reduce((acc, n) => acc + (n.vups || 0), 0);
  document.getElementById('kNodes').textContent = nodes.length;
  document.getElementById('kVups').textContent = `${(totalVups / 1e6).toFixed(2)} MVUPS total`;

  const cf = s.current_frame || 0, tf = s.total_frames || 0;
  document.getElementById('kFrame').textContent = `${cf} / ${tf}`;
  document.getElementById('kEta').textContent = s.eta_str || 'ETA: --';
  document.getElementById('kInBox').textContent = `${(s.water_in_box_ml || 0).toFixed(2)} mL`;
  document.getElementById('kSubsteps').textContent = `Substeps: ${s.adaptive_substeps || '--'} | VOF: ${s.vof_scheme || '--'}`;
  document.getElementById('kOutflow').textContent = `${(s.inst_outflow_ml_s || 0).toFixed(2)} mL/s`;
  document.getElementById('kCumOut').textContent = `Cum: ${(s.cum_outflow_ml || 0).toFixed(2)} mL`;
  document.getElementById('kDelta').textContent = s.delta_saved_pct != null ? `${s.delta_saved_pct.toFixed(1)}%` : '--';
  document.getElementById('kRender').textContent = s.render_status || 'Render: idle';
  document.getElementById('gridMeta').textContent = s.grid_shape ? `Grid: ${s.grid_shape.join('×')} (${s.voxel_size_mm || '?'} mm)` : 'Grid: --';

  let pct = tf > 0 ? Math.min(100, (cf / tf) * 100) : 0;
  let plbl = `Simulation: Frame ${cf}/${tf}`;
  if (s.phase === 'rendering' && s.render_total > 0) {
    pct = Math.min(100, ((s.render_done || 0) / s.render_total) * 100);
    plbl = `Distributed Rendering: ${s.render_done || 0}/${s.render_total} frames`;
  } else if (waiting) {
    plbl = `Connected ${nodes.length} node(s) — Configure backends/voxel size and click Start Simulation`;
  } else if (s.phase === 'complete') {
    pct = 100; plbl = 'Run Complete!';
  }
  document.getElementById('progLabel').textContent = plbl;
  document.getElementById('progPct').textContent = `${pct.toFixed(1)}%`;
  document.getElementById('progFill').style.width = `${pct}%`;

  // Render nodes table safely via DOM APIs (preserve dropdown selection if user is interacting with a <select>)
  const tbody = document.getElementById('nodesBody');
  const activeEl = document.activeElement;
  const userInteracting = activeEl && tbody.contains(activeEl) && activeEl.tagName === 'SELECT';
  if (!userInteracting) {
    tbody.replaceChildren();
    if (nodes.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 6;
      td.style.color = 'var(--muted)';
      td.style.textAlign = 'center';
      td.style.padding = '18px';
      td.textContent = 'No nodes connected yet';
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      nodes.forEach(n => {
        const isHost = !!n.is_host;
        const nodeId = String(n.node_id || '');
        const curBe = String(n.active_backend || 'auto').toLowerCase();

        const tr = document.createElement('tr');

        const tdNode = document.createElement('td');
        const stNode = document.createElement('strong');
        stNode.className = 'mono';
        stNode.textContent = nodeId;
        const divIp = document.createElement('div');
        divIp.style.fontSize = '11px';
        divIp.style.color = 'var(--muted)';
        divIp.textContent = String(n.ip || 'local');
        tdNode.append(stNode, divIp);

        const tdHw = document.createElement('td');
        const divAcc = document.createElement('div');
        divAcc.style.fontSize = '12px';
        divAcc.textContent = String(n.accelerator || '--');
        const divOs = document.createElement('div');
        divOs.style.fontSize = '11px';
        divOs.style.color = 'var(--muted)';
        divOs.textContent = `${n.os_name || ''} • ${n.cpu_cores || '?'} cores`;
        tdHw.append(divAcc, divOs);

        const tdVups = document.createElement('td');
        tdVups.className = 'mono';
        tdVups.textContent = `${((n.vups || 0) / 1e6).toFixed(2)}M`;

        const tdPrism = document.createElement('td');
        tdPrism.className = 'mono';
        tdPrism.style.fontSize = '11.5px';
        tdPrism.textContent = String(n.prism || '--');
        const divPerf = document.createElement('div');
        divPerf.style.color = 'var(--mint)';
        const msStr = n.last_ms ? `${Number(n.last_ms).toFixed(1)}ms` : '';
        const pngStr = n.rendered_frames ? `| ${n.rendered_frames} png` : '';
        divPerf.textContent = `${msStr} ${pngStr}`.trim();
        tdPrism.appendChild(divPerf);

        const tdBe = document.createElement('td');
        if (isHost) {
          const sp = document.createElement('span');
          sp.className = 'badge';
          sp.textContent = `${curBe.toUpperCase()} (Host)`;
          tdBe.appendChild(sp);
        } else {
          const wrap = document.createElement('div');
          wrap.style.display = 'flex';
          wrap.style.gap = '5px';
          wrap.style.alignItems = 'center';
          const sel = document.createElement('select');
          sel.id = 'be_' + nodeId;
          sel.dataset.node = nodeId;
          ['auto', 'cpu', 'vulkan', 'hybrid'].forEach(optVal => {
            const opt = document.createElement('option');
            opt.value = optVal;
            opt.textContent = optVal;
            if (curBe === optVal) opt.selected = true;
            sel.appendChild(opt);
          });
          const btnApply = document.createElement('button');
          btnApply.className = 'sm';
          btnApply.textContent = 'Apply';
          btnApply.addEventListener('click', () => setNodeBackend(nodeId, sel));
          wrap.append(sel, btnApply);
          tdBe.appendChild(wrap);
        }

        const tdAct = document.createElement('td');
        if (isHost) {
          const sp = document.createElement('span');
          sp.className = 'badge green';
          sp.textContent = 'HOST';
          tdAct.appendChild(sp);
        } else {
          const btnKick = document.createElement('button');
          btnKick.className = 'sm danger';
          btnKick.textContent = 'Kick';
          btnKick.addEventListener('click', () => disconnectNode(nodeId));
          tdAct.appendChild(btnKick);
        }

        tr.append(tdNode, tdHw, tdVups, tdPrism, tdBe, tdAct);
        tbody.appendChild(tr);
      });
    }
  }
  drawChart(s.telemetry_history || []);
}

let statePollBusy = false;
let previewPollBusy = false;

async function pollState() {
  if (document.hidden || statePollBusy) return;
  statePollBusy = true;
  try {
    const r = await fetch('/api/state');
    if (r.ok) renderState(await r.json());
  } catch (e) {
  } finally {
    statePollBusy = false;
  }
}

async function pollPreview() {
  if (document.hidden || previewPollBusy) return;
  previewPollBusy = true;
  try {
    const r = await fetch('/api/preview');
    if (r.ok) {
      previewData = await r.json();
      draw3D();
    }
  } catch (e) {
  } finally {
    previewPollBusy = false;
  }
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    pollState();
    pollPreview();
  }
});

setInterval(pollState, 1200);
setInterval(pollPreview, 1500);
pollState();
pollPreview();
</script>
</body>
</html>
"""


class HostDashboardServer:
    """
    Lightweight threaded HTTP server hosting the Browser GUI Dashboard and
    Real-Time 3D Orbit Preview for both HPC Cluster Host and Standalone modes.
    """

    def __init__(
        self,
        port: int = 8080,
        host_bind: str = "127.0.0.1",
        host_ip_display: str = "127.0.0.1",
        cluster_port: int = 54321,
        mdns_host: str = "fluid-hpc.local",
        mode: str = "cluster",
        on_set_backend: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        on_disconnect_client: Optional[Callable[[str], Dict[str, Any]]] = None,
        on_set_voxel: Optional[Callable[[float], Dict[str, Any]]] = None,
        on_start: Optional[Callable[[], Dict[str, Any]]] = None,
        on_stop: Optional[Callable[[], Dict[str, Any]]] = None,
        state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ):
        self.port = int(port)
        self.host_bind = host_bind
        self.host_ip_display = host_ip_display
        self.cluster_port = int(cluster_port)
        self.mdns_host = mdns_host
        self.mode = mode

        self._on_set_backend = on_set_backend
        self._on_disconnect_client = on_disconnect_client
        self._on_set_voxel = on_set_voxel
        self._on_start = on_start
        self._on_stop = on_stop
        self._state_provider = state_provider

        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "phase": "initializing",
            "mode": mode,
            "host_ip": host_ip_display,
            "cluster_port": cluster_port,
            "mdns_host": mdns_host,
            "nodes": [],
            "current_frame": 0,
            "total_frames": 0,
            "eta_str": "ETA: --",
            "water_in_box_ml": 0.0,
            "inst_outflow_ml_s": 0.0,
            "cum_outflow_ml": 0.0,
            "delta_saved_pct": None,
            "render_status": "Render: idle",
            "render_done": 0,
            "render_total": 0,
            "grid_shape": None,
            "voxel_size_mm": None,
            "voxel_presets": [],
            "adaptive_substeps": None,
            "vof_scheme": "mules",
            "telemetry_history": [],
        }
        self._preview: Dict[str, Any] = {
            "domain": [100.0, 100.0, 100.0],
            "points": [],
            "stl_points": [],
            "max_speed": 1000.0,
            "frame": 0,
        }
        self._preview_initialized: bool = False
        self._last_preview_poll_ts: float = 0.0
        self.stop_requested = threading.Event()
        self.start_confirmed = threading.Event()

        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.actual_port: int = self.port

    def update_state(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def append_telemetry(self, frame: int, inst_ml_s: float, avg_ml_s: float) -> None:
        with self._lock:
            hist: List[Dict[str, Any]] = self._state.setdefault("telemetry_history", [])
            hist.append({"frame": int(frame), "inst": float(inst_ml_s), "avg": float(avg_ml_s)})
            if len(hist) > 240:
                del hist[:-240]

    def set_stl_preview(
        self,
        stl_solid_mask: np.ndarray,
        domain_mm: tuple[float, float, float],
        max_points: int = 1200,
    ) -> None:
        """Pre-sample STL solid voxel coordinates once for the 3D browser preview."""
        idx = np.argwhere(stl_solid_mask == 1)
        if len(idx) == 0:
            return
        if len(idx) > max_points:
            step = max(1, len(idx) // max_points)
            idx = idx[::step][:max_points]
        nx, ny, nz = stl_solid_mask.shape
        dx = domain_mm[0] / max(1, nx)
        dy = domain_mm[1] / max(1, ny)
        dz = domain_mm[2] / max(1, nz)
        pts = [
            [round((float(i) + 0.5) * dx, 2), round((float(j) + 0.5) * dy, 2), round((float(k) + 0.5) * dz, 2)]
            for i, j, k in idx
        ]
        with self._lock:
            self._preview["domain"] = [float(domain_mm[0]), float(domain_mm[1]), float(domain_mm[2])]
            self._preview["stl_points"] = pts

    def update_preview_fields(
        self,
        alpha: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        domain_mm: tuple[float, float, float],
        frame: int = 0,
        max_points: int = 2500,
    ) -> None:
        """Extract a lightweight downsampled speed-colored 3D water point cloud in RAM."""
        now = time.monotonic()
        with self._lock:
            if self._preview_initialized and (now - self._last_preview_poll_ts) > 15.0:
                self._preview["frame"] = int(frame)
                return
        wat_idx = np.argwhere(alpha > 0.04)
        if len(wat_idx) == 0:
            with self._lock:
                self._preview["points"] = []
                self._preview["frame"] = int(frame)
                self._preview["domain"] = [float(domain_mm[0]), float(domain_mm[1]), float(domain_mm[2])]
                self._preview_initialized = True
            return
        if len(wat_idx) > max_points:
            step = max(1, len(wat_idx) // max_points)
            wat_idx = wat_idx[::step][:max_points]
        ix, iy, iz = wat_idx[:, 0], wat_idx[:, 1], wat_idx[:, 2]
        spd = np.sqrt(u[ix, iy, iz] ** 2 + v[ix, iy, iz] ** 2 + w[ix, iy, iz] ** 2)
        vmax = max(150.0, float(np.percentile(spd, 98.0)))
        nx, ny, nz = alpha.shape
        dx = domain_mm[0] / max(1, nx)
        dy = domain_mm[1] / max(1, ny)
        dz = domain_mm[2] / max(1, nz)
        pts = [
            [
                round((float(i) + 0.5) * dx, 2),
                round((float(j) + 0.5) * dy, 2),
                round((float(k) + 0.5) * dz, 2),
                round(min(1.0, float(s) / vmax), 3),
            ]
            for i, j, k, s in zip(ix, iy, iz, spd)
        ]
        with self._lock:
            self._preview["domain"] = [float(domain_mm[0]), float(domain_mm[1]), float(domain_mm[2])]
            self._preview["points"] = pts
            self._preview["max_speed"] = round(vmax, 1)
            self._preview["frame"] = int(frame)
            self._preview_initialized = True

    def _get_merged_state(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            st["telemetry_history"] = list(self._state.get("telemetry_history", []))
        if self._state_provider is not None:
            try:
                dyn = self._state_provider()
                if isinstance(dyn, dict):
                    st.update(dyn)
            except Exception:
                pass
        return st

    def start(self, open_browser: bool = False) -> str:
        """Start the background HTTP server and return its local URL."""
        dashboard = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep terminal clean

            def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
                raw = json.dumps(_sanitize_json(obj), allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = self.path.split("?")[0]
                if path in ("/", "/index.html"):
                    raw = _DASHBOARD_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif path == "/api/state":
                    self._send_json(dashboard._get_merged_state())
                elif path == "/api/preview":
                    with dashboard._lock:
                        dashboard._last_preview_poll_ts = time.monotonic()
                        prev = dict(dashboard._preview)
                    self._send_json(prev)
                else:
                    self._send_json({"error": "Not found"}, status=404)

            def do_POST(self) -> None:
                path = self.path.split("?")[0]
                ok_csrf, csrf_err = _is_same_origin_post(self.headers)
                if not ok_csrf:
                    self._send_json({"ok": False, "message": csrf_err}, status=403)
                    return
                try:
                    clen = int(self.headers.get("Content-Length", "0") or 0)
                except ValueError:
                    self._send_json({"ok": False, "message": "Invalid Content-Length"}, status=400)
                    return
                if clen < 0 or clen > _MAX_POST_BYTES:
                    self._send_json({"ok": False, "message": "Request body too large"}, status=413)
                    return
                body_raw = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    data = json.loads(body_raw.decode("utf-8")) if body_raw else {}
                except Exception:
                    self._send_json({"ok": False, "message": "Invalid JSON body"}, status=400)
                    return
                if not isinstance(data, dict):
                    self._send_json({"ok": False, "message": "JSON payload must be an object"}, status=400)
                    return

                if path == "/api/client/backend":
                    node_id = str(data.get("node_id", ""))
                    backend = str(data.get("backend", "auto")).strip().lower()
                    if dashboard._on_set_backend is not None:
                        res = dashboard._on_set_backend(node_id, backend)
                    else:
                        res = {"ok": False, "message": "Backend control unavailable in this mode"}
                    self._send_json(res)
                elif path == "/api/client/disconnect":
                    node_id = str(data.get("node_id", ""))
                    if dashboard._on_disconnect_client is not None:
                        res = dashboard._on_disconnect_client(node_id)
                    else:
                        res = {"ok": False, "message": "Disconnect unavailable"}
                    self._send_json(res)
                elif path == "/api/config/voxel":
                    try:
                        vox = float(data.get("voxel_size_mm", 0.0))
                    except (TypeError, ValueError):
                        self._send_json({"ok": False, "message": "Invalid voxel_size_mm"}, status=400)
                        return
                    if not math.isfinite(vox) or not (0.05 <= vox <= 50.0):
                        self._send_json(
                            {"ok": False, "message": "voxel_size_mm must be finite in [0.05, 50.0]"},
                            status=400,
                        )
                        return
                    if dashboard._on_set_voxel is not None:
                        res = dashboard._on_set_voxel(vox)
                    else:
                        res = {"ok": False, "message": "Voxel configuration unavailable"}
                    self._send_json(res)
                elif path == "/api/control/start":
                    vox = data.get("voxel_size_mm")
                    if vox is not None and dashboard._on_set_voxel is not None:
                        try:
                            fv = float(vox)
                            if math.isfinite(fv) and 0.05 <= fv <= 50.0:
                                dashboard._on_set_voxel(fv)
                        except (TypeError, ValueError):
                            pass
                    dashboard.start_confirmed.set()
                    if dashboard._on_start is not None:
                        res = dashboard._on_start()
                    else:
                        res = {"ok": True, "message": "Start confirmed from GUI Dashboard"}
                    self._send_json(res)
                elif path == "/api/control/stop":
                    dashboard.stop_requested.set()
                    if dashboard._on_stop is not None:
                        res = dashboard._on_stop()
                    else:
                        res = {"ok": True, "message": "Graceful stop requested"}
                    self._send_json(res)
                else:
                    self._send_json({"error": "Not found"}, status=404)

        # Bind requested port (or fall back to an ephemeral port if busy)
        class _ReusableHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        try:
            self._httpd = _ReusableHTTPServer((self.host_bind, self.port), _Handler)
        except OSError:
            try:
                self._httpd = _ReusableHTTPServer(("127.0.0.1", self.port), _Handler)
            except OSError:
                self._httpd = _ReusableHTTPServer(("127.0.0.1", 0), _Handler)
        self.actual_port = int(self._httpd.server_address[1])

        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="HostDashboardHTTP", daemon=True
        )
        self._thread.start()
        url = f"http://127.0.0.1:{self.actual_port}"
        if open_browser:
            _open_browser_quietly(url)
        return url

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
