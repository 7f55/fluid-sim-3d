#!/usr/bin/env python3
"""
Standalone Optional GUI Simulation Manager (`sim_manager.py`)
for the 3D Two-Phase Navier-Stokes Fluid Simulation.

Architecture:
  - Pure optional management layer over `standalone/main.py` and `host/main.py`
    (spawns them as subprocesses).
  - ZERO reverse dependencies: `standalone/main.py`, `host/main.py`, `shared/`,
    and `client/` NEVER import this file. Deleting `sim_manager.py` leaves the
    core program 100% functional.
  - Per-Dashboard Isolated TOML Profiles (`data/sim_profiles/<name>/config.toml` and
    `data/sim_profiles/<name>/renderer.toml`):
      * Role templates (`standalone/*.toml`, `host/*.toml`) remain clean.
      * Each simulation dashboard edits its own isolated `.toml` files and launches
        `standalone/main.py` or `host/main.py` with `--config` and `--renderer-config`.
  - Features:
      * Multi-dashboard sidebar (create, switch, duplicate, delete simulation profiles)
      * Output path picker per simulation dashboard
      * Built-in `.toml` text editor with live `tomllib` syntax validation & atomic saves
      * Start / Resume / Extend (+Frames or +Seconds) / Recreate / Calibrate controls
      * Live streaming terminal console & graceful Stop (`SIGINT` -> checkpoint save)

Usage:
    python sim_manager.py
    python sim_manager.py --port 8090 --no-browser
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse
import urllib.request
import webbrowser


IS_FROZEN = bool(getattr(sys, "frozen", False))
PROJECT_ROOT = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PROFILES_DIR = DATA_DIR / "sim_profiles"
STANDALONE_DIR = PROJECT_ROOT / "standalone"
HOST_DIR = PROJECT_ROOT / "host"
STANDALONE_MAIN_PY = STANDALONE_DIR / "main.py"
HOST_MAIN_PY = HOST_DIR / "main.py"

_DEFAULT_CONFIG_TOML_TEMPLATE = """# ==============================================================================
# 3D Two-Phase Navier-Stokes Simulation Configuration (config.toml)
# Fluids: Air & Water at 30.0 °C (303.15 K)
# Units : Length = mm, Volume = mL (1000 mm^3), Flow Rate = mL/s, Velocity = mm/s
# ==============================================================================

[run]
# Execution mode: "simulate", "recreate", "stitch", "both", "calibrate",
#                 "calibrate_and_run", or "calibrate_and_simulate"
mode = "both"
output_dir = "data/sim_output/default_sim"
total_frames = 60
save_every_n_frames = 1
recreation_fps = 15
renderer_config = "renderer.toml"
resume = false

[hardware]
# "standard" (actively maintained backends) or "deprecated" (legacy CUDA/QSV)
mode = "standard"
# "auto" (fastest), "hybrid" (CPU + Vulkan GPU), "vulkan", or "cpu"
backend = "auto"
hybrid_gpu_fraction = 0.50
hybrid_auto_balance = true
deprecated_backend = "auto"
threads = 0
vulkan_full_substep = false
vulkan_tdr_chunking = "auto"
vulkan_tdr_max_iters_per_submit = 4
vulkan_tdr_z_slab_size = 32

[stl]
filepath = "data/models/stepped_deflector.stl"
scale_to_mm = 1.0
voxel_size_mm = 2.0
min_grid_dim = 36
max_grid_dim = 1296
embedded_boundary = true
cut_cell_sub_res = 4
side_margin_ratio = 0.35
min_padding_mm = 18.0
bottom_clearance_mm = 12.0
top_headroom_mm = 28.0

[physics]
temperature_c = 30.0
dt = 0.015
substeps = 2
pressure_iterations = 45
sor_omega = 1.72
vorticity_confinement = 1.70
# Pressure solver: "sor", "mg_sor" (2-level multigrid), or "pcg"
pressure_solver = "sor"
# VOF scheme: "semi_lagrangian" (fastest) or "mules" (flux-corrected sharp VOF)
vof_scheme = "semi_lagrangian"
adaptive_cfl = false
cfl_target = 12.0
min_substeps = 1
max_substeps = 8
gravity_mm_s2 = [0.0, 0.0, -9810.0]

[boundaries]
# true = solid wall, false = open border where fluid exits
left = false    # -X
right = false   # +X
front = false   # -Y
back = false    # +Y
bottom = false  # -Z (floor)
top = false     # +Z

# Wind condition: "no_wind", "laminar", or "turbulent"
wind_mode = "no_wind"
wind_speed_mm_s = 650.0
turbulence_intensity = 0.45
turbulence_freq_hz = 4.0

[sink]
enabled = true
flow_rate_ml_s = 0.8
nozzle_radius_mm = 2.0
rel_x = 0.50
rel_y = 0.50
rel_z = 0.88
turn_off_after_s = 0.0

[measurement]
near_floor_height_mm = 0.0

[storage]
# "compact" (~91% smaller), "quantized", or "full"
profile = "compact"
save_velocity = false
save_smoke = false
quantize_alpha = true
quantize_velocity = true
async_save = true
async_max_pending = 4

[calibration]
profile = "max"
max_wall_time_hours = 3.00
target_sim_time_s = 15.00
safety_factor = 0.85
ram_limit_fraction = 0.90
storage_limit_fraction = 0.30
bench_grid_dim = 40
bench_warmup_substeps = 2
bench_timed_substeps = 8
write_config = true
persist_selected_backend = false
report_json = ""

[cluster]
role = "standalone"
default_host = "fluid-hpc.local"
fallback_bind_ip = "0.0.0.0"
port = 54321
discovery_port = 54320
enable_mdns = true
host_as_client = true
host_safety_factor = 0.65
host_ram_limit_fraction = 0.55
min_clients = 1
join_timeout_s = 15.0
delta_compression = true
delta_quantize_eps = 1e-5
rebalance_threshold = 0.20
rebalance_interval_frames = 3
max_boundary_shift_voxels = 6
heartbeat_interval_s = 2.0
step_timeout_s = 12.0
max_task_retries = 3
dashboard_enabled = true
dashboard_port = 8080
client_backend = "auto"
"""

_DEFAULT_RENDERER_TOML_TEMPLATE = """# ==============================================================================
# 3D Fluid Simulation Renderer Configuration (renderer.toml)
# ==============================================================================

[renderer]
# "speed" (high-visibility speed colormap), "classic", or "both"
active = "speed"
fps = 15
figure_size = [16.0, 6.6]
dpi = 100
output_video_name = "recreation_3d.mp4"
classic_video_name = "recreation_classic_3d.mp4"
speed_video_name = "recreation_speed_3d.mp4"
camera_elev = 23.0
camera_azim = -50.0
alpha_threshold = 0.015
max_scatter_points = 3000
max_stl_triangles = 3500
parallel_render_workers = 0

[speed]
background_color = "#0b101b"
panel_bg_color = "#101726"
empty_air_color = "#101726"
speed_cmap_colors = ["#00e5ff", "#00ff87", "#ffe600", "#ff7b00", "#ff1744"]
auto_scale_speed = true
vmin_mm_s = 0.0
vmax_mm_s = 1400.0
auto_vmax_floor_mm_s = 450.0
water_scatter_alpha = 0.88
point_size_min = 8.0
point_size_max = 25.0
water_edge_highlight = true
water_edge_color = "#e0f7fa"
water_edge_linewidth = 0.25
show_colorbar = true
show_water_contour = true
water_contour_color = "#e0f7fa"
water_contour_linewidth = 0.9
show_near_floor_line = true
near_floor_line_color = "#00e5ff"
stl_face_color = "#6c7a89"
stl_edge_color = "#2e3742"
stl_alpha = 0.32
stl_slice_center_rgba = [0.72, 0.78, 0.84, 0.65]
stl_slice_offcenter_rgba = [0.45, 0.50, 0.58, 0.48]
sink_on_color = "#00e5ff"
sink_off_color = "#ff5252"
inst_outflow_color = "#00e5ff"
avg_outflow_color = "#ffe600"
sink_inflow_color = "#00ff87"
show_speed_telemetry = true
speed_curve_color = "#ff5252"

[classic]
background_color = "#101520"
panel_bg_color = "#141c2b"
water_color_upper = "#0984e3"
water_color_near_floor = "#00cec9"
water_scatter_alpha = 0.65
point_size_min = 6.0
point_size_max = 22.0
xz_cmap_colors = ["#141c2b", "#182b49", "#0984e3", "#00cec9", "#81ecec"]
xz_vmax_min = 0.18
show_near_floor_line = true
near_floor_line_color = "#00cec9"
stl_face_color = "#a4b0be"
stl_edge_color = "#2f3542"
stl_alpha = 0.58
stl_slice_center_rgba = [0.82, 0.86, 0.90, 0.92]
stl_slice_offcenter_rgba = [0.52, 0.58, 0.66, 0.78]
sink_on_color = "#00d2d3"
sink_off_color = "#ff6b6b"
inst_outflow_color = "#00d2d3"
avg_outflow_color = "#feca57"
sink_inflow_color = "#54a0ff"
"""


def _load_default_toml(filename: str, role: str = "standalone") -> str:
    """Load full template TOML from `host/` or `standalone/`, bundle, or built-in fallback."""
    role_dir = HOST_DIR if role == "host" else STANDALONE_DIR
    other_dir = STANDALONE_DIR if role == "host" else HOST_DIR
    for candidate in (
        role_dir / filename,
        other_dir / filename,
        PROJECT_ROOT / filename,
        BUNDLE_DIR / filename,
    ):
        if candidate.exists():
            try:
                return candidate.read_text(encoding="utf-8")
            except Exception:
                pass
    return _DEFAULT_CONFIG_TOML_TEMPLATE if filename == "config.toml" else _DEFAULT_RENDERER_TOML_TEMPLATE


def _resolve_main_command(role: str = "standalone") -> Optional[List[str]]:
    """
    Return the command prefix to launch `host/main.py` or `standalone/main.py`
    (with fallback to deprecated compiled binaries if running frozen).
    """
    target_py = HOST_MAIN_PY if role == "host" else STANDALONE_MAIN_PY
    fallback_py = STANDALONE_MAIN_PY if role == "host" else HOST_MAIN_PY
    if not IS_FROZEN:
        if target_py.exists():
            return [sys.executable, "-u", str(target_py)]
        if fallback_py.exists():
            return [sys.executable, "-u", str(fallback_py)]

    exe_name = "fluid_sim.exe" if os.name == "nt" else "fluid_sim"
    candidates = [
        PROJECT_ROOT / exe_name,
        PROJECT_ROOT.parent / "fluid_sim" / exe_name,
        PROJECT_ROOT / "deprecated" / "executable" / "dist" / "fluid_sim" / exe_name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return [str(cand)]
    if target_py.exists():
        return [sys.executable, "-u", str(target_py)]
    return None


def _discover_stl_models() -> List[str]:
    """Scan `data/models/` (primary) and fallback `models/` folders for .stl files."""
    found: Dict[str, str] = {}
    search_dirs = [
        (DATA_DIR / "models", "data/models"),
        (Path.cwd() / "data" / "models", "data/models"),
        (PROJECT_ROOT / "models", "models"),
        (Path.cwd() / "models", "models"),
    ]
    for mdir, prefix in search_dirs:
        if mdir.exists() and mdir.is_dir():
            for p in sorted(mdir.glob("*.stl")):
                if p.name not in found:
                    found[p.name] = f"{prefix}/{p.name}"
    return sorted(found.values())

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_MAX_POST_BYTES = 4 * 1024 * 1024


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


def _validate_output_dir(out_dir_str: str) -> tuple[bool, str]:
    """Reject output_dir paths escaping PROJECT_ROOT (except system temp dirs)."""
    raw = str(out_dir_str).strip()
    if not raw:
        return True, ""
    if "\x00" in raw or "\n" in raw or "\r" in raw:
        return False, "output_dir contains invalid control characters."
    p = Path(raw)
    try:
        resolved = p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    except Exception:
        return False, f"Invalid output_dir path: {raw}"
    allowed_roots = [PROJECT_ROOT.resolve(), Path(tempfile.gettempdir()).resolve()]
    if any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
        return True, ""
    return False, f"output_dir '{raw}' must stay inside the project workspace or system temp directory."


def sanitize_profile_name(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(raw).strip()).strip("_")
    return cleaned[:48] or f"sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _replace_toml_key_in_section(text: str, section: str, key: str, new_val_str: str) -> str:
    sec_pattern = re.compile(rf"(^\[{re.escape(section)}\][^\n]*\r?\n)(.*?)(?=^\[|\Z)", re.MULTILINE | re.DOTALL)
    m = sec_pattern.search(text)
    if not m:
        return text
    hdr, body = m.group(1), m.group(2)
    key_pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^#\n\r]+?)(\s*(?:#.*)?)$", re.MULTILINE)
    if key_pattern.search(body):
        new_body = key_pattern.sub(lambda km: f"{km.group(1)}{new_val_str}{km.group(3)}", body, count=1)
    else:
        eol = "\r\n" if "\r\n" in hdr else "\n"
        new_body = body.rstrip("\r\n") + f"{eol}{key} = {new_val_str}{eol}"
    return text[: m.start()] + hdr + new_body + text[m.end() :]


def atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".tmp_{target.name}.{os.getpid()}.{threading.get_ident()}"
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _open_browser_quietly(url: str) -> None:
    """Open URL in the default browser without leaking GTK/browser stderr warnings."""
    try:
        if sys.platform.startswith("linux"):
            opener = shutil.which("xdg-open")
            if opener:
                env = os.environ.copy()
                # Prevent noisy 'atk-bridge' and 'appmenu-gtk-module' GTK warnings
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


_DASH_URL_RE = re.compile(r"https?://127\.0\.0\.1:(\d+)")


class ManagedProcess:
    """Tracks a `main.py` / `fluid_sim` subprocess launched for a specific dashboard profile."""

    def __init__(self, profile_name: str, cmd: List[str], work_cwd: Optional[Path] = None):
        self.profile_name = profile_name
        self.cmd = cmd
        self.started_at = time.time()
        self.ended_at: Optional[float] = None
        self.returncode: Optional[int] = None
        self.dashboard_url: Optional[str] = None
        self.logs: deque[str] = deque(maxlen=600)
        self._lock = threading.Lock()
        self._stop_attempts = 0

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        popen_kwargs: Dict[str, Any] = {
            "cwd": str(work_cwd or PROJECT_ROOT),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "bufsize": 1,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        self.proc = subprocess.Popen(cmd, **popen_kwargs)
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                cleaned = line.rstrip("\r\n")
                m = _DASH_URL_RE.search(cleaned)
                if m and ("Dashboard" in cleaned or "Preview" in cleaned):
                    with self._lock:
                        self.dashboard_url = f"http://127.0.0.1:{m.group(1)}"
                with self._lock:
                    self.logs.append(cleaned)
        except Exception:
            pass
        finally:
            self.returncode = self.proc.wait()
            self.ended_at = time.time()
            with self._lock:
                self.dashboard_url = None
                self.logs.append(f"[SimManager] Process exited with code {self.returncode}.")

    @property
    def is_running(self) -> bool:
        return self.proc.poll() is None

    def stop_gracefully(self) -> None:
        if not self.is_running:
            return
        with self._lock:
            self._stop_attempts += 1
            attempts = self._stop_attempts
            dash_url = self.dashboard_url
        # 1. Try graceful HTTP dashboard stop first (saves atomic checkpoint cleanly on Windows & Linux)
        if dash_url and attempts == 1:
            try:
                req = urllib.request.Request(
                    f"{dash_url}/api/control/stop",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=1.5).read()
                try:
                    self.proc.wait(timeout=2.0)
                    return
                except subprocess.TimeoutExpired:
                    pass
            except Exception:
                pass
        # 2. Send OS signal (SIGINT on POSIX, CTRL_BREAK_EVENT on Windows; terminate on 2nd click)
        try:
            if attempts >= 2:
                self.proc.terminate()
            elif os.name == "nt":
                ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
                if ctrl_break is not None:
                    self.proc.send_signal(ctrl_break)
                else:
                    self.proc.terminate()
            else:
                self.proc.send_signal(signal.SIGINT)
        except Exception:
            try:
                self.proc.terminate()
            except Exception:
                pass

    def snapshot(self) -> Dict[str, Any]:
        running = self.is_running
        elapsed = (time.time() if running else (self.ended_at or time.time())) - self.started_at
        with self._lock:
            dash_url = self.dashboard_url if running else None
        return {
            "running": running,
            "pid": self.proc.pid,
            "returncode": self.proc.poll(),
            "elapsed_s": round(elapsed, 1),
            "cmd": " ".join(self.cmd),
            "dashboard_url": dash_url,
        }

    def get_logs(self) -> List[str]:
        with self._lock:
            return list(self.logs)


class SimManagerController:
    """Manages isolated per-dashboard TOML profiles and `standalone/main.py` or `host/main.py` subprocesses."""

    def __init__(self, profiles_dir: Path = DEFAULT_PROFILES_DIR, default_role: str = "standalone"):
        self.profiles_dir = Path(profiles_dir).resolve()
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self.default_role = "host" if str(default_role).strip().lower() == "host" else "standalone"
        self._lock = threading.Lock()
        self._procs: Dict[str, ManagedProcess] = {}
        self._launching: set[str] = set()

        # Ensure at least one default dashboard profile exists on first launch
        if not self.list_profile_names():
            def_name = "default_host" if self.default_role == "host" else "default_sim"
            self.create_profile(def_name, output_dir=f"data/sim_output/{def_name}")

    def list_profile_names(self) -> List[str]:
        if not self.profiles_dir.exists():
            return []
        return sorted(
            p.name
            for p in self.profiles_dir.iterdir()
            if p.is_dir() and (p / "config.toml").exists()
        )

    def _profile_dir(self, name: str) -> Path:
        safe = sanitize_profile_name(name)
        return self.profiles_dir / safe

    def create_profile(
        self,
        name: str,
        output_dir: Optional[str] = None,
        clone_from: Optional[str] = None,
    ) -> Dict[str, Any]:
        safe = sanitize_profile_name(name)
        pdir = self.profiles_dir / safe
        if pdir.exists() and (pdir / "config.toml").exists():
            return {"ok": False, "message": f"Dashboard profile '{safe}' already exists."}

        eff_out = (output_dir or f"data/sim_output/{safe}").strip() or f"data/sim_output/{safe}"
        ok_out, out_err = _validate_output_dir(eff_out)
        if not ok_out:
            return {"ok": False, "message": out_err}
        pdir.mkdir(parents=True, exist_ok=True)
        if clone_from:
            src_cfg = self.profiles_dir / sanitize_profile_name(clone_from) / "config.toml"
            src_rnd = self.profiles_dir / sanitize_profile_name(clone_from) / "renderer.toml"
            cfg_text = src_cfg.read_text(encoding="utf-8") if src_cfg.exists() else _load_default_toml("config.toml", role=self.default_role)
            rnd_text = src_rnd.read_text(encoding="utf-8") if src_rnd.exists() else _load_default_toml("renderer.toml", role=self.default_role)
        else:
            cfg_text = _load_default_toml("config.toml", role=self.default_role)
            rnd_text = _load_default_toml("renderer.toml", role=self.default_role)

        escaped_out = eff_out.replace("\\", "/")
        cfg_text = _replace_toml_key_in_section(cfg_text, "run", "output_dir", json.dumps(escaped_out))
        cfg_text = _replace_toml_key_in_section(cfg_text, "cluster", "role", json.dumps(self.default_role))
        # Point [run] renderer_config to this dashboard's isolated renderer.toml
        rel_rnd = str((pdir / "renderer.toml").relative_to(PROJECT_ROOT)).replace("\\", "/") if pdir.is_relative_to(PROJECT_ROOT) else str(pdir / "renderer.toml").replace("\\", "/")
        cfg_text = _replace_toml_key_in_section(cfg_text, "run", "renderer_config", json.dumps(rel_rnd))

        atomic_write_text(pdir / "config.toml", cfg_text)
        atomic_write_text(pdir / "renderer.toml", rnd_text)
        return {
            "ok": True,
            "name": safe,
            "config_path": str(pdir / "config.toml"),
            "renderer_path": str(pdir / "renderer.toml"),
            "output_dir": eff_out,
            "message": f"Created dashboard '{safe}' with isolated TOML files in '{pdir.name}/'.",
        }

    def delete_profile(self, name: str) -> Dict[str, Any]:
        safe = sanitize_profile_name(name)
        with self._lock:
            mp = self._procs.get(safe)
            if safe in self._launching or (mp is not None and mp.is_running):
                return {"ok": False, "message": f"Stop running simulation '{safe}' before deleting its dashboard."}
            self._procs.pop(safe, None)
        pdir = self.profiles_dir / safe
        if not pdir.exists():
            return {"ok": False, "message": f"Dashboard '{safe}' not found."}
        shutil.rmtree(pdir)
        return {"ok": True, "message": f"Deleted dashboard profile '{safe}' (simulation output files kept intact)."}

    def read_toml(self, profile: str, filename: str) -> Dict[str, Any]:
        if filename not in ("config.toml", "renderer.toml"):
            return {"ok": False, "message": "Only 'config.toml' and 'renderer.toml' can be edited."}
        fpath = self._profile_dir(profile) / filename
        if not fpath.exists():
            return {"ok": False, "message": f"File not found: {fpath}"}
        return {
            "ok": True,
            "profile": sanitize_profile_name(profile),
            "file": filename,
            "path": str(fpath),
            "content": fpath.read_text(encoding="utf-8"),
        }

    def save_toml(self, profile: str, filename: str, content: str) -> Dict[str, Any]:
        if filename not in ("config.toml", "renderer.toml"):
            return {"ok": False, "message": "Only 'config.toml' and 'renderer.toml' can be edited."}
        # Strict TOML syntax validation before writing!
        try:
            tomllib.loads(content)
        except tomllib.TOMLDecodeError as exc:
            return {"ok": False, "status": 400, "message": f"TOML syntax error: {exc}"}
        fpath = self._profile_dir(profile) / filename
        if not fpath.parent.exists():
            return {"ok": False, "status": 404, "message": f"Dashboard profile '{profile}' does not exist."}
        atomic_write_text(fpath, content)
        return {"ok": True, "path": str(fpath), "message": f"Validated & saved {profile}/{filename}."}

    def _inspect_output_dir(self, out_dir_str: str) -> Dict[str, Any]:
        p = Path(out_dir_str)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        frames_dir = p / "frames"
        frames_saved = len(list(frames_dir.glob("frame_*.npz"))) if frames_dir.exists() else 0
        has_ckpt = (p / "checkpoint_latest.npz").exists() or (p / "checkpoint_prev.npz").exists()
        has_video = any(
            (p / fname).exists()
            for fname in (
                "recreation_3d.mp4",
                "recreation_speed_3d.mp4",
                "recreation_classic_3d.mp4",
                "recreation_3d_speed.mp4",
            )
        )
        grid_shape = None
        stl_name = None
        if (p / "metadata.json").exists():
            try:
                meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
                grid_shape = meta.get("grid_shape")
                stl_obj = meta.get("stl_object") or {}
                if stl_obj.get("filepath"):
                    stl_name = Path(stl_obj["filepath"]).name
            except Exception:
                pass
        summary = {}
        if (p / "run_summary.json").exists():
            try:
                summary = json.loads((p / "run_summary.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "resolved_path": str(p),
            "exists": p.exists(),
            "frames_saved": frames_saved,
            "has_checkpoint": has_ckpt,
            "has_video": has_video,
            "grid_shape": grid_shape,
            "stl_name": stl_name,
            "summary": summary,
        }

    def get_overview(self) -> Dict[str, Any]:
        profiles_out: List[Dict[str, Any]] = []
        for name in self.list_profile_names():
            pdir = self.profiles_dir / name
            cfg_path = pdir / "config.toml"
            rnd_path = pdir / "renderer.toml"
            cfg_data: Dict[str, Any] = {}
            try:
                cfg_data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                pass
            run_sec = cfg_data.get("run", {})
            hw_sec = cfg_data.get("hardware", {})
            stl_sec = cfg_data.get("stl", {})
            cluster_sec = cfg_data.get("cluster", {})
            out_dir = str(run_sec.get("output_dir", f"data/sim_output/{name}"))

            with self._lock:
                mp = self._procs.get(name)
                proc_info = mp.snapshot() if mp is not None else {"running": False, "pid": None, "returncode": None, "elapsed_s": 0.0, "cmd": ""}

            profiles_out.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "renderer_path": str(rnd_path),
                    "output_dir": out_dir,
                    "mode": str(run_sec.get("mode", "both")),
                    "total_frames": int(run_sec.get("total_frames", 25)),
                    "backend": str(hw_sec.get("backend", "auto")),
                    "stl_filepath": str(stl_sec.get("filepath", "")),
                    "voxel_size_mm": float(stl_sec.get("voxel_size_mm", 2.0)),
                    "cluster_role": str(cluster_sec.get("role", "standalone")),
                    "process": proc_info,
                    "output_info": self._inspect_output_dir(out_dir),
                }
            )

        stl_models = _discover_stl_models()
        return {
            "project_root": str(PROJECT_ROOT),
            "profiles_dir": str(self.profiles_dir),
            "default_role": self.default_role,
            "stl_models": stl_models,
            "profiles": profiles_out,
        }

    def start_run(self, req: Dict[str, Any]) -> Dict[str, Any]:
        name = sanitize_profile_name(str(req.get("profile", "")))
        pdir = self.profiles_dir / name
        cfg_path = pdir / "config.toml"
        rnd_path = pdir / "renderer.toml"
        if not cfg_path.exists():
            return {"ok": False, "message": f"Dashboard profile '{name}' not found."}

        # Validate numeric & path inputs before reserving launch slot
        output_dir = str(req.get("output_dir", "")).strip()
        if output_dir:
            ok_out, out_err = _validate_output_dir(output_dir)
            if not ok_out:
                return {"ok": False, "message": out_err}

        mode_val = str(req.get("mode", "")).strip()
        backend_val = str(req.get("backend", "")).strip()
        stl_val = str(req.get("stl", "")).strip()
        frames_raw = str(req.get("frames", "") if req.get("frames") is not None else "").strip()
        frames_int: Optional[int] = None
        if frames_raw:
            try:
                frames_int = int(frames_raw)
                if frames_int <= 0:
                    return {"ok": False, "message": "frames must be a positive integer."}
            except ValueError:
                return {"ok": False, "message": f"Invalid frames value: {frames_raw!r}"}

        voxel_float: Optional[float] = None
        if req.get("voxel_mm") is not None and str(req.get("voxel_mm")).strip() != "":
            try:
                voxel_float = float(req["voxel_mm"])
                if not math.isfinite(voxel_float) or not (0.05 <= voxel_float <= 50.0):
                    return {"ok": False, "message": "voxel_mm must be finite in [0.05, 50.0]."}
            except (TypeError, ValueError):
                return {"ok": False, "message": f"Invalid voxel_mm value: {req.get('voxel_mm')!r}"}

        ext_frames_int = 0
        if req.get("extend_frames") not in (None, "", 0, "0"):
            try:
                ext_frames_int = int(req["extend_frames"])
                if ext_frames_int < 0:
                    return {"ok": False, "message": "extend_frames must be >= 0."}
            except (TypeError, ValueError):
                return {"ok": False, "message": f"Invalid extend_frames: {req.get('extend_frames')!r}"}

        ext_secs_float = 0.0
        if req.get("extend_seconds") not in (None, "", 0, "0", 0.0):
            try:
                ext_secs_float = float(req["extend_seconds"])
                if not math.isfinite(ext_secs_float) or ext_secs_float < 0.0:
                    return {"ok": False, "message": "extend_seconds must be a finite number >= 0."}
            except (TypeError, ValueError):
                return {"ok": False, "message": f"Invalid extend_seconds: {req.get('extend_seconds')!r}"}

        # Determine target entry point (`host/main.py` vs `standalone/main.py`)
        role_val = str(req.get("cluster_role", "")).strip().lower()
        effective_role = role_val if role_val in ("standalone", "host") else self.default_role
        main_cmd = _resolve_main_command(role=effective_role)
        if not main_cmd:
            return {
                "ok": False,
                "message": f"Could not locate '{effective_role}/main.py' in '{PROJECT_ROOT}'.",
            }

        with self._lock:
            existing = self._procs.get(name)
            if name in self._launching:
                return {"ok": False, "message": f"Simulation '{name}' is already starting."}
            if existing is not None and existing.is_running:
                return {"ok": False, "message": f"Simulation '{name}' is already running (PID {existing.proc.pid})."}
            self._launching.add(name)

        try:
            # Persist ALL top-bar selections back into this dashboard's isolated config.toml (never root!)
            # so the isolated TOML, calibrate.py, and main.py are 100% consistent with the top controls.
            try:
                txt = cfg_path.read_text(encoding="utf-8")
                if output_dir:
                    txt = _replace_toml_key_in_section(txt, "run", "output_dir", json.dumps(output_dir.replace("\\", "/")))
                if mode_val:
                    txt = _replace_toml_key_in_section(txt, "run", "mode", json.dumps(mode_val))
                if frames_int is not None:
                    txt = _replace_toml_key_in_section(txt, "run", "total_frames", str(frames_int))
                if backend_val:
                    txt = _replace_toml_key_in_section(txt, "hardware", "backend", json.dumps(backend_val))
                if stl_val:
                    txt = _replace_toml_key_in_section(txt, "stl", "filepath", json.dumps(stl_val.replace("\\", "/")))
                if role_val in ("standalone", "host"):
                    txt = _replace_toml_key_in_section(txt, "cluster", "role", json.dumps(role_val))
                # Validate before saving so we never corrupt the profile TOML
                tomllib.loads(txt)
                atomic_write_text(cfg_path, txt)
            except Exception:
                pass

            cmd = [
                *main_cmd,
                "--config",
                str(cfg_path),
                "--renderer-config",
                str(rnd_path),
            ]
            if output_dir:
                cmd.extend(["--output-dir", output_dir])
            if mode_val:
                cmd.extend(["--mode", mode_val])
            if backend_val:
                cmd.extend(["--backend", backend_val])
            if stl_val:
                cmd.extend(["--stl", stl_val])
            if role_val in ("standalone", "host"):
                cmd.extend(["--cluster-role", role_val])
            if frames_int is not None:
                cmd.extend(["--frames", str(frames_int)])
            if voxel_float is not None:
                cmd.extend(["--voxel-mm", str(voxel_float)])
            if req.get("resume"):
                cmd.append("--resume")
            if ext_frames_int > 0:
                cmd.extend(["--extend-frames", str(ext_frames_int)])
            if ext_secs_float > 0.0:
                cmd.extend(["--extend-seconds", str(ext_secs_float)])
            if req.get("live_preview"):
                cmd.append("--live-preview")
            if req.get("auto_confirm"):
                cmd.append("--yes")

            mp = ManagedProcess(name, cmd, work_cwd=PROJECT_ROOT)
            with self._lock:
                self._procs[name] = mp
        finally:
            with self._lock:
                self._launching.discard(name)
        return {
            "ok": True,
            "profile": name,
            "pid": mp.proc.pid,
            "cmd": " ".join(cmd),
            "message": f"Launched simulation for dashboard '{name}' (PID {mp.proc.pid}).",
        }

    def stop_run(self, profile: str) -> Dict[str, Any]:
        safe = sanitize_profile_name(profile)
        with self._lock:
            mp = self._procs.get(safe)
        if mp is None or not mp.is_running:
            return {"ok": False, "message": f"No active simulation running for '{safe}'."}
        mp.stop_gracefully()
        return {"ok": True, "message": f"Sent graceful stop (SIGINT) to '{safe}' (PID {mp.proc.pid})."}

    def get_logs(self, profile: str) -> Dict[str, Any]:
        safe = sanitize_profile_name(profile)
        with self._lock:
            mp = self._procs.get(safe)
        if mp is None:
            return {"ok": True, "running": False, "logs": []}
        return {"ok": True, "running": mp.is_running, "returncode": mp.proc.poll(), "logs": mp.get_logs()}

    def stop_all(self) -> None:
        with self._lock:
            procs = list(self._procs.values())
        for mp in procs:
            mp.stop_gracefully()
        deadline = time.monotonic() + 3.0
        for mp in procs:
            if mp.is_running:
                rem = max(0.05, deadline - time.monotonic())
                try:
                    mp.proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    try:
                        mp.proc.terminate()
                        mp.proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            mp.proc.kill()
                        except Exception:
                            pass


_MANAGER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>3D Fluid Simulation Manager (Multi-Dashboard Studio)</title>
<style>
  :root {
    --bg: #070b14; --panel: #0f172a; --panel2: #162238; --border: #25344f;
    --text: #e2e8f0; --muted: #94a3b8; --cyan: #00e5ff; --mint: #00ff87;
    --amber: #f59e0b; --red: #ff3b5c;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }

  header {
    display: flex; justify-content: space-between; align-items: center; padding: 12px 18px;
    background: var(--panel); border-bottom: 1px solid var(--border);
  }
  header h1 { font-size: 16.5px; font-weight: 700; color: #fff; }
  header .sub { font-size: 12px; color: var(--muted); }

  .layout { flex: 1; display: grid; grid-template-columns: 270px 1fr; overflow: hidden; }
  aside {
    background: #0b1222; border-right: 1px solid var(--border); padding: 14px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto;
  }
  main { padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }

  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 14px 16px; }
  .card h2 { font-size: 14px; color: #fff; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }

  .prof-item {
    padding: 10px 11px; border-radius: 9px; border: 1px solid var(--border); background: var(--panel);
    cursor: pointer; transition: all 0.14s ease;
  }
  .prof-item:hover { border-color: var(--cyan); }
  .prof-item.active { border-color: var(--cyan); background: rgba(0,229,255,0.10); }
  .prof-name { font-weight: 700; font-size: 13.5px; color: #fff; display: flex; justify-content: space-between; align-items: center; }
  .prof-meta { font-size: 11.5px; color: var(--muted); margin-top: 3px; word-break: break-all; }

  .badge { padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700; border: 1px solid var(--border); color: var(--muted); }
  .badge.run { color: var(--mint); border-color: rgba(0,255,135,0.45); background: rgba(0,255,135,0.12); }
  .badge.ckpt { color: var(--cyan); border-color: rgba(0,229,255,0.45); background: rgba(0,229,255,0.12); }

  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 11.5px; color: var(--muted); }
  input, select, textarea {
    background: #080f1e; border: 1px solid var(--border); color: var(--text);
    padding: 7px 9px; border-radius: 7px; font-size: 12.5px;
  }
  textarea { width: 100%; min-height: 290px; resize: vertical; line-height: 1.45; tab-size: 2; }

  button {
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 7px 13px; border-radius: 8px; cursor: pointer; font-size: 12.5px; font-weight: 600;
  }
  button:hover { border-color: var(--cyan); color: #fff; }
  button.primary { background: linear-gradient(135deg, #00c896, #00a8ff); border-color: transparent; color: #04101a; }
  button.amber { background: rgba(245,158,11,0.18); border-color: rgba(245,158,11,0.5); color: #fbbf24; }
  button.danger { background: rgba(255,59,92,0.16); border-color: rgba(255,59,92,0.5); color: #ff6b84; }

  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .tabs { display: flex; gap: 8px; margin-bottom: 10px; }
  .tab { padding: 6px 12px; border-radius: 7px; border: 1px solid var(--border); background: #0a1222; cursor: pointer; font-size: 12.5px; }
  .tab.active { border-color: var(--cyan); color: var(--cyan); background: rgba(0,229,255,0.10); }

  pre.console {
    background: #040811; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    height: 220px; min-height: 120px; resize: vertical; overflow-y: auto; font-size: 11.8px; color: #cbd5e1; white-space: pre-wrap;
  }
  .card.collapsed > .card-body { display: none; }
  .card.collapsed h2 { margin-bottom: 0; }
  .card.enlarged {
    position: fixed; inset: 14px; z-index: 60; margin: 0;
    display: flex; flex-direction: column;
    box-shadow: 0 20px 60px rgba(0,0,0,0.8); border-color: var(--cyan);
  }
  .card.enlarged > .card-body {
    flex: 1; display: flex; flex-direction: column; min-height: 0;
  }
  .card.enlarged textarea,
  .card.enlarged pre.console {
    flex: 1; height: auto; min-height: 0; resize: none;
  }
  button.subtle { padding: 4px 9px; font-size: 11.5px; color: var(--muted); background: #0b1426; }
  button.subtle:hover { color: #fff; border-color: var(--cyan); }
  .toast {
    position: fixed; bottom: 16px; right: 16px; background: #13223b; border: 1px solid var(--cyan);
    color: #fff; padding: 10px 14px; border-radius: 8px; font-size: 12.5px; display: none; z-index: 99;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>3D Fluid Simulation Manager <span class="badge ckpt">Isolated Per-Dashboard TOMLs</span></h1>
    <div id="rootInfo" class="sub mono">Wrapper over main.py (deletable without affecting core program)</div>
  </div>
  <div class="row">
    <a id="dashLink" href="http://127.0.0.1:8080" target="_blank" style="color:var(--muted); font-size:12.5px; text-decoration:none;">Open Live 3D / Host Dashboard (:8080) &#8599;</a>
  </div>
</header>

<div class="layout">
  <aside>
    <div style="font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px;">Simulation Dashboards</div>
    <div class="row" style="flex-direction:column; align-items:stretch;">
      <input id="newProfName" placeholder="New dashboard name (e.g. cup_hires)" />
      <input id="newProfOut" placeholder="Output path (default: sim_output/<name>)" />
      <button class="primary" onclick="createProfile()">+ New Simulation Dashboard</button>
    </div>
    <div id="profList" style="display:flex; flex-direction:column; gap:8px; margin-top:4px;"></div>
  </aside>

  <main>
    <div class="card">
      <h2>
        <span>Active Dashboard: <span id="activeName" class="mono" style="color:var(--cyan);">--</span></span>
        <div class="row">
          <span id="statusBadge" class="badge">IDLE</span>
          <button onclick="duplicateActive()">Duplicate</button>
          <button class="danger" onclick="deleteActive()">Delete Dashboard</button>
        </div>
      </h2>
      <div id="tomlPaths" class="mono" style="font-size:11.5px; color:var(--muted); margin-bottom:10px;"></div>

      <div class="form-grid" style="margin-bottom:12px;">
        <label>Output Directory Path
          <input id="fOutDir" class="mono" placeholder="sim_output/my_run" />
        </label>
        <label>Execution Mode
          <select id="fMode">
            <option value="both">both (simulate + recreate)</option>
            <option value="simulate">simulate only</option>
            <option value="recreate">recreate PNGs + MP4</option>
            <option value="stitch">stitch existing PNGs</option>
            <option value="calibrate">calibrate only</option>
            <option value="calibrate_and_run">calibrate_and_run</option>
            <option value="calibrate_and_simulate">calibrate_and_simulate</option>
          </select>
        </label>
        <label>STL Model
          <select id="fStl"></select>
        </label>
        <label>Hardware Backend
          <select id="fBackend">
            <option value="auto">auto (fastest)</option>
            <option value="cpu">cpu (Numba multi-core)</option>
            <option value="vulkan">vulkan (GPU compute)</option>
            <option value="hybrid">hybrid (CPU + GPU)</option>
          </select>
        </label>
        <label>Cluster Role
          <select id="fRole">
            <option value="standalone">standalone</option>
            <option value="host">host (HPC Server)</option>
          </select>
        </label>
        <label>Frames Override (optional)
          <input id="fFrames" type="number" min="1" placeholder="use config.toml" />
        </label>
      </div>

      <div class="row" style="justify-content:space-between;">
        <div class="row">
          <label style="flex-direction:row; align-items:center; gap:6px; color:var(--text); font-size:12.5px;">
            <input id="fPreview" type="checkbox" checked /> Live 3D Preview (:8080)
          </label>
          <button class="primary" onclick="launchRun(false)">&#9654; Start Simulation</button>
          <button onclick="launchRun(true)">&#8635; Resume Checkpoint</button>
          <button class="danger" onclick="stopRun()">&#9632; Stop &amp; Save Checkpoint</button>
        </div>
        <div class="row" style="background:rgba(245,158,11,0.08); border:1px solid rgba(245,158,11,0.3); padding:6px 10px; border-radius:8px;">
          <span style="font-size:12px; color:#fbbf24; font-weight:600;">Extend Run:</span>
          <input id="extFrames" type="number" min="1" value="25" style="width:72px;" />
          <button class="amber" onclick="extendRun('frames')">+ Frames</button>
          <input id="extSecs" type="number" min="0.1" step="0.5" value="2.0" style="width:72px;" />
          <button class="amber" onclick="extendRun('seconds')">+ Seconds</button>
        </div>
      </div>
    </div>

    <div id="editorCard" class="card">
      <h2>
        <span>Isolated TOML Editor (<span id="editingFileLbl" class="mono" style="color:var(--mint);">config.toml</span>)</span>
        <div class="row">
          <button onclick="loadToml()">Reload</button>
          <button class="primary" onclick="saveToml()">Validate &amp; Save TOML</button>
          <button id="btnEnlargeEditor" class="subtle" onclick="toggleEnlarge('editorCard', 'btnEnlargeEditor')">&#9974; Enlarge</button>
          <button id="btnHideEditor" class="subtle" onclick="toggleHide('editorCard', 'btnHideEditor')">Hide</button>
        </div>
      </h2>
      <div class="card-body">
        <div class="row" style="justify-content:space-between; margin-bottom:10px;">
          <div class="tabs" style="margin-bottom:0;">
            <div id="tabConfig" class="tab active" onclick="switchTomlTab('config.toml')">config.toml</div>
            <div id="tabRenderer" class="tab" onclick="switchTomlTab('renderer.toml')">renderer.toml</div>
          </div>
          <div class="row" style="gap:6px;">
            <input id="tomlSearchInput" class="mono" placeholder="Search in TOML... (Ctrl+F)" style="width:220px; padding:5px 8px; font-size:12px;" oninput="runTomlSearch(false)" onkeydown="handleTomlSearchKey(event)" />
            <span id="tomlSearchCount" class="mono" style="font-size:11.5px; color:var(--muted); min-width:64px; text-align:center;">--</span>
            <button class="subtle" title="Previous match (Shift+Enter)" onclick="stepTomlMatch(-1)">&#8593;</button>
            <button class="subtle" title="Next match (Enter)" onclick="stepTomlMatch(1)">&#8595;</button>
            <button class="subtle" title="Clear search" onclick="clearTomlSearch()">&#10005;</button>
          </div>
        </div>
        <textarea id="tomlEditor" class="mono" spellcheck="false"></textarea>
      </div>
    </div>

    <div id="logsCard" class="card">
      <h2>
        <span>Live `main.py` Console Output</span>
        <div class="row">
          <span id="runInfoLbl" class="mono" style="font-size:11.5px; color:var(--muted); max-width:340px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">--</span>
          <button id="btnJumpBottom" class="subtle" style="display:none; color:var(--cyan); border-color:rgba(0,229,255,0.45);" onclick="jumpToLogBottom()">&#8595; Latest</button>
          <button id="btnEnlargeLogs" class="subtle" onclick="toggleEnlarge('logsCard', 'btnEnlargeLogs')">&#9974; Enlarge</button>
          <button id="btnHideLogs" class="subtle" onclick="toggleHide('logsCard', 'btnHideLogs')">Hide</button>
        </div>
      </h2>
      <div class="card-body">
        <pre id="consoleOut" class="console mono">Ready. Select a dashboard and click Start Simulation.</pre>
      </div>
    </div>
  </main>
</div>

<div id="toast" class="toast"></div>

<script>
let overview = null;
let activeProfile = null;
let activeTomlFile = 'config.toml';
let formSyncedFor = null;
let lastLogText = null;
let lastLogProfile = null;
let tomlSearchMatches = [];
let tomlSearchIndex = -1;

function _scrollTextareaToOffset(ta, pos) {
  const before = ta.value.slice(0, pos);
  const lineIdx = before.split('\n').length - 1;
  const lineHeight = parseFloat(getComputedStyle(ta).lineHeight) || 18;
  const targetTop = Math.max(0, lineIdx * lineHeight - ta.clientHeight * 0.35);
  ta.scrollTop = targetTop;
}

function runTomlSearch(focusEditor=false) {
  const q = (document.getElementById('tomlSearchInput').value || '').trim().toLowerCase();
  const cntEl = document.getElementById('tomlSearchCount');
  const ta = document.getElementById('tomlEditor');
  tomlSearchMatches = [];
  tomlSearchIndex = -1;
  if (!q) {
    cntEl.textContent = '--';
    cntEl.style.color = 'var(--muted)';
    return;
  }
  const text = ta.value.toLowerCase();
  let start = 0;
  while (true) {
    const idx = text.indexOf(q, start);
    if (idx === -1) break;
    tomlSearchMatches.push([idx, idx + q.length]);
    start = idx + Math.max(1, q.length);
  }
  if (tomlSearchMatches.length === 0) {
    cntEl.textContent = '0 matches';
    cntEl.style.color = 'var(--red)';
    return;
  }
  tomlSearchIndex = 0;
  cntEl.style.color = 'var(--cyan)';
  highlightTomlMatch(focusEditor);
}

function highlightTomlMatch(focusEditor=true) {
  const cntEl = document.getElementById('tomlSearchCount');
  if (tomlSearchMatches.length === 0) {
    cntEl.textContent = '0 matches';
    return;
  }
  const ta = document.getElementById('tomlEditor');
  const [s, e] = tomlSearchMatches[tomlSearchIndex];
  cntEl.textContent = `${tomlSearchIndex + 1} / ${tomlSearchMatches.length}`;
  if (focusEditor) ta.focus();
  ta.setSelectionRange(s, e);
  _scrollTextareaToOffset(ta, s);
}

function stepTomlMatch(delta) {
  if (tomlSearchMatches.length === 0) {
    runTomlSearch(true);
    return;
  }
  tomlSearchIndex = (tomlSearchIndex + delta + tomlSearchMatches.length) % tomlSearchMatches.length;
  highlightTomlMatch(true);
}

function clearTomlSearch() {
  document.getElementById('tomlSearchInput').value = '';
  runTomlSearch(false);
}

function handleTomlSearchKey(e) {
  if (e.key === 'Enter') {
    e.preventDefault();
    stepTomlMatch(e.shiftKey ? -1 : 1);
  } else if (e.key === 'Escape') {
    clearTomlSearch();
    document.getElementById('tomlEditor').focus();
  }
}

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') {
    const active = document.activeElement;
    if (active && (active.id === 'tomlEditor' || active.id === 'tomlSearchInput')) {
      e.preventDefault();
      const inp = document.getElementById('tomlSearchInput');
      inp.focus();
      inp.select();
    }
  }
});

function toggleHide(cardId, btnId) {
  const card = document.getElementById(cardId);
  const btn = document.getElementById(btnId);
  const willHide = !card.classList.contains('collapsed');
  if (willHide && card.classList.contains('enlarged')) {
    card.classList.remove('enlarged');
    const enBtn = document.getElementById(cardId === 'editorCard' ? 'btnEnlargeEditor' : 'btnEnlargeLogs');
    if (enBtn) enBtn.innerHTML = '&#9974; Enlarge';
  }
  card.classList.toggle('collapsed', willHide);
  btn.textContent = willHide ? 'Show' : 'Hide';
}

function toggleEnlarge(cardId, btnId) {
  const card = document.getElementById(cardId);
  const btn = document.getElementById(btnId);
  const willEnlarge = !card.classList.contains('enlarged');
  if (willEnlarge) {
    // Un-collapse if hidden and restore any other enlarged card
    card.classList.remove('collapsed');
    const hBtn = document.getElementById(cardId === 'editorCard' ? 'btnHideEditor' : 'btnHideLogs');
    if (hBtn) hBtn.textContent = 'Hide';
    ['editorCard', 'logsCard'].forEach(id => {
      if (id !== cardId) {
        const other = document.getElementById(id);
        if (other && other.classList.contains('enlarged')) {
          other.classList.remove('enlarged');
          const oBtn = document.getElementById(id === 'editorCard' ? 'btnEnlargeEditor' : 'btnEnlargeLogs');
          if (oBtn) oBtn.innerHTML = '&#9974; Enlarge';
        }
      }
    });
  }
  card.classList.toggle('enlarged', willEnlarge);
  btn.innerHTML = willEnlarge ? '&#10005; Restore' : '&#9974; Enlarge';
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    ['editorCard', 'logsCard'].forEach(id => {
      const card = document.getElementById(id);
      if (card && card.classList.contains('enlarged')) {
        toggleEnlarge(id, id === 'editorCard' ? 'btnEnlargeEditor' : 'btnEnlargeLogs');
      }
    });
  }
});

function isConsoleNearBottom(pre) {
  return (pre.scrollHeight - pre.scrollTop - pre.clientHeight) <= 28;
}

function jumpToLogBottom() {
  const pre = document.getElementById('consoleOut');
  pre.scrollTop = pre.scrollHeight;
  document.getElementById('btnJumpBottom').style.display = 'none';
}

document.getElementById('consoleOut').addEventListener('scroll', () => {
  const pre = document.getElementById('consoleOut');
  if (isConsoleNearBottom(pre)) {
    document.getElementById('btnJumpBottom').style.display = 'none';
  }
});

function toast(msg, isErr=false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.borderColor = isErr ? '#ff3b5c' : '#00e5ff';
  el.style.display = 'block';
  clearTimeout(window._t);
  window._t = setTimeout(() => el.style.display = 'none', 4000);
}

async function apiPost(url, body) {
  const r = await fetch(url, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body||{}) });
  return await r.json();
}

async function refreshOverview() {
  const r = await fetch('/api/overview');
  overview = await r.json();
  document.getElementById('rootInfo').textContent = `Profiles Dir: ${overview.profiles_dir} | Spawns standalone/main.py or host/main.py with isolated --config`;

  const stlSel = document.getElementById('fStl');
  if (stlSel.options.length === 0) {
    const defOpt = document.createElement('option');
    defOpt.value = ''; defOpt.textContent = '(use config.toml)';
    stlSel.appendChild(defOpt);
    (overview.stl_models || []).forEach(m => {
      const o = document.createElement('option'); o.value = m; o.textContent = m; stlSel.appendChild(o);
    });
  }

  const profs = overview.profiles || [];
  if (!activeProfile || !profs.find(p => p.name === activeProfile)) {
    activeProfile = profs.length ? profs[0].name : null;
    formSyncedFor = null;
  }

  const listEl = document.getElementById('profList');
  listEl.replaceChildren();
  profs.forEach(p => {
    const isAct = p.name === activeProfile;
    const item = document.createElement('div');
    item.className = 'prof-item' + (isAct ? ' active' : '');
    item.addEventListener('click', () => selectProfile(p.name));

    const row = document.createElement('div');
    row.className = 'prof-name';
    const nameSpan = document.createElement('span');
    nameSpan.className = 'mono';
    nameSpan.textContent = String(p.name || '');
    const badge = document.createElement('span');
    if (p.process && p.process.running) {
      badge.className = 'badge run';
      badge.textContent = 'RUNNING';
    } else if (p.output_info && p.output_info.has_checkpoint) {
      badge.className = 'badge ckpt';
      badge.textContent = `${p.output_info.frames_saved || 0}f CKPT`;
    } else {
      badge.className = 'badge';
      badge.textContent = `${(p.output_info && p.output_info.frames_saved) || 0}f`;
    }
    row.append(nameSpan, badge);

    const metaDir = document.createElement('div');
    metaDir.className = 'prof-meta mono';
    metaDir.textContent = String(p.output_dir || '');

    const metaInfo = document.createElement('div');
    metaInfo.className = 'prof-meta';
    const gridTxt = (p.output_info && p.output_info.grid_shape) ? p.output_info.grid_shape.join('×') : 'not run yet';
    const vidTxt = (p.output_info && p.output_info.has_video) ? ' • MP4 ✓' : '';
    metaInfo.textContent = `${String(p.backend || 'auto').toUpperCase()} • ${gridTxt}${vidTxt}`;

    item.append(row, metaDir, metaInfo);
    listEl.appendChild(item);
  });

  const cur = profs.find(p => p.name === activeProfile);
  if (cur) {
    document.getElementById('activeName').textContent = cur.name;
    document.getElementById('tomlPaths').textContent = `TOML: ${cur.config_path} | Saved Frames: ${cur.output_info.frames_saved} | Checkpoint: ${cur.output_info.has_checkpoint ? 'YES' : 'NO'}`;
    const sb = document.getElementById('statusBadge');
    sb.textContent = cur.process.running ? `RUNNING (PID ${cur.process.pid})` : (cur.output_info.has_checkpoint ? 'CHECKPOINT READY' : 'IDLE');
    sb.className = 'badge ' + (cur.process.running ? 'run' : (cur.output_info.has_checkpoint ? 'ckpt' : ''));
    document.getElementById('runInfoLbl').textContent = cur.process.cmd || 'Idle';

    if (formSyncedFor !== cur.name) {
      formSyncedFor = cur.name;
      document.getElementById('fOutDir').value = cur.output_dir;
      document.getElementById('fMode').value = cur.mode || 'both';
      document.getElementById('fBackend').value = cur.backend || 'auto';
      document.getElementById('fRole').value = (cur.cluster_role === 'host') ? 'host' : 'standalone';
      const stlSel = document.getElementById('fStl');
      const curStl = cur.stl_filepath || '';
      if (curStl && !Array.from(stlSel.options).some(o => o.value === curStl)) {
        const opt = document.createElement('option');
        opt.value = curStl; opt.textContent = curStl;
        stlSel.appendChild(opt);
      }
      stlSel.value = curStl;
      loadToml();
    }

    const dashLink = document.getElementById('dashLink');
    const liveUrl = cur.process.dashboard_url || (profs.find(p => p.process && p.process.dashboard_url)?.process?.dashboard_url) || null;
    const pageHost = window.location.hostname || '127.0.0.1';
    if (liveUrl) {
      const resolvedUrl = liveUrl.replace('://127.0.0.1', `://${pageHost}`);
      dashLink.href = resolvedUrl;
      dashLink.style.color = 'var(--mint)';
      dashLink.textContent = `● LIVE 3D / Host Dashboard (${resolvedUrl.replace(/^https?:\/\/[^/:]+/, '')}) ↗`;
    } else {
      dashLink.href = `http://${pageHost}:8080`;
      dashLink.style.color = 'var(--muted)';
      dashLink.textContent = 'Open Live 3D / Host Dashboard (:8080 — start a sim) ↗';
    }
  }
}

function selectProfile(name) {
  activeProfile = name;
  formSyncedFor = null;
  lastLogText = null;
  lastLogProfile = null;
  refreshOverview();
  pollLogs();
}

function switchTomlTab(fname) {
  activeTomlFile = fname;
  document.getElementById('tabConfig').classList.toggle('active', fname === 'config.toml');
  document.getElementById('tabRenderer').classList.toggle('active', fname === 'renderer.toml');
  document.getElementById('editingFileLbl').textContent = fname;
  loadToml();
}

async function loadToml() {
  if (!activeProfile) return;
  const r = await fetch(`/api/toml?profile=${encodeURIComponent(activeProfile)}&file=${encodeURIComponent(activeTomlFile)}`);
  const d = await r.json();
  if (d.ok) {
    document.getElementById('tomlEditor').value = d.content;
    if (document.getElementById('tomlSearchInput').value.trim()) {
      runTomlSearch(false);
    }
  }
}

async function saveToml() {
  if (!activeProfile) return;
  const content = document.getElementById('tomlEditor').value;
  const res = await apiPost('/api/toml', { profile: activeProfile, file: activeTomlFile, content });
  toast(res.message, !res.ok);
  if (res.ok) {
    formSyncedFor = null;
    refreshOverview();
  }
}

async function createProfile() {
  const name = document.getElementById('newProfName').value.trim();
  if (!name) { toast('Enter a dashboard name first', true); return; }
  const out = document.getElementById('newProfOut').value.trim();
  const res = await apiPost('/api/profiles', { name, output_dir: out || null });
  toast(res.message, !res.ok);
  if (res.ok) {
    document.getElementById('newProfName').value = '';
    document.getElementById('newProfOut').value = '';
    activeProfile = res.name;
    formSyncedFor = null;
    refreshOverview();
  }
}

async function duplicateActive() {
  if (!activeProfile) return;
  const copyName = `${activeProfile}_copy_${Math.floor(Date.now()/1000)%1000}`;
  const res = await apiPost('/api/profiles', { name: copyName, clone_from: activeProfile });
  toast(res.message, !res.ok);
  if (res.ok) { activeProfile = res.name; formSyncedFor = null; refreshOverview(); }
}

async function deleteActive() {
  if (!activeProfile) return;
  if (!confirm(`Delete dashboard profile '${activeProfile}'? (Your sim_output files will NOT be deleted.)`)) return;
  const res = await apiPost('/api/profiles/delete', { name: activeProfile });
  toast(res.message, !res.ok);
  if (res.ok) { activeProfile = null; formSyncedFor = null; refreshOverview(); }
}

async function launchRun(resume) {
  if (!activeProfile) return;
  const payload = {
    profile: activeProfile,
    output_dir: document.getElementById('fOutDir').value.trim(),
    mode: document.getElementById('fMode').value,
    stl: document.getElementById('fStl').value,
    backend: document.getElementById('fBackend').value,
    cluster_role: document.getElementById('fRole').value,
    frames: document.getElementById('fFrames').value,
    live_preview: document.getElementById('fPreview').checked,
    resume: !!resume,
  };
  const res = await apiPost('/api/run/start', payload);
  toast(res.message, !res.ok);
  if (res.ok) loadToml();
  refreshOverview();
}

async function extendRun(kind) {
  if (!activeProfile) return;
  const payload = {
    profile: activeProfile,
    output_dir: document.getElementById('fOutDir').value.trim(),
    mode: document.getElementById('fMode').value === 'recreate' ? 'both' : document.getElementById('fMode').value,
    stl: document.getElementById('fStl').value,
    backend: document.getElementById('fBackend').value,
    cluster_role: document.getElementById('fRole').value,
    live_preview: document.getElementById('fPreview').checked,
    resume: true,
    extend_frames: kind === 'frames' ? parseInt(document.getElementById('extFrames').value || '0', 10) : 0,
    extend_seconds: kind === 'seconds' ? parseFloat(document.getElementById('extSecs').value || '0') : 0,
  };
  const res = await apiPost('/api/run/start', payload);
  toast(res.message, !res.ok);
  if (res.ok) loadToml();
  refreshOverview();
}

async function stopRun() {
  if (!activeProfile) return;
  const res = await apiPost('/api/run/stop', { profile: activeProfile });
  toast(res.message, !res.ok);
}

async function pollLogs() {
  if (!activeProfile) return;
  try {
    const r = await fetch(`/api/logs?profile=${encodeURIComponent(activeProfile)}`);
    const d = await r.json();
    if (!d.ok) return;
    const pre = document.getElementById('consoleOut');
    const switchedProfile = (lastLogProfile !== activeProfile);
    const newText = (d.logs && d.logs.length > 0)
      ? d.logs.join('\n')
      : 'Ready. Select a dashboard and click Start Simulation.';

    if (!switchedProfile && newText === lastLogText) return;

    const wasNearBottom = switchedProfile || isConsoleNearBottom(pre);
    const prevScrollTop = pre.scrollTop;

    lastLogProfile = activeProfile;
    lastLogText = newText;
    pre.textContent = newText;

    if (wasNearBottom) {
      pre.scrollTop = pre.scrollHeight;
      document.getElementById('btnJumpBottom').style.display = 'none';
    } else {
      pre.scrollTop = prevScrollTop;
      document.getElementById('btnJumpBottom').style.display = 'inline-block';
    }
  } catch (e) {}
}

let overviewBusy = false;
let logsBusy = false;

async function pollOverviewIfVisible() {
  if (document.hidden || overviewBusy) return;
  overviewBusy = true;
  try { await refreshOverview(); } catch (e) {} finally { overviewBusy = false; }
}

async function pollLogsIfVisible() {
  if (document.hidden || logsBusy) return;
  logsBusy = true;
  try { await pollLogs(); } catch (e) {} finally { logsBusy = false; }
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    pollOverviewIfVisible();
    pollLogsIfVisible();
  }
});

setInterval(pollOverviewIfVisible, 2000);
setInterval(pollLogsIfVisible, 1200);
refreshOverview();
</script>
</body>
</html>
"""


class SimManagerServer:
    """HTTP Server exposing the standalone GUI Simulation Manager."""

    def __init__(
        self,
        port: int = 8090,
        host: str = "127.0.0.1",
        profiles_dir: Path = DEFAULT_PROFILES_DIR,
        default_role: str = "standalone",
    ):
        self.port = int(port)
        self.host = host
        self.controller = SimManagerController(profiles_dir=profiles_dir, default_role=default_role)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.actual_port = self.port

    def start(self, open_browser: bool = False) -> str:
        ctrl = self.controller

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                if parsed.path in ("/", "/index.html"):
                    raw = _MANAGER_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif parsed.path == "/api/overview":
                    self._send_json(ctrl.get_overview())
                elif parsed.path == "/api/toml":
                    prof = (qs.get("profile") or [""])[0]
                    fname = (qs.get("file") or ["config.toml"])[0]
                    res = ctrl.read_toml(prof, fname)
                    self._send_json(res, status=200 if res.get("ok") else 404)
                elif parsed.path == "/api/logs":
                    prof = (qs.get("profile") or [""])[0]
                    self._send_json(ctrl.get_logs(prof))
                else:
                    self._send_json({"ok": False, "error": "Not found"}, status=404)

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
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
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception:
                    self._send_json({"ok": False, "message": "Invalid JSON body"}, status=400)
                    return
                if not isinstance(data, dict):
                    self._send_json({"ok": False, "message": "JSON payload must be an object"}, status=400)
                    return

                if parsed.path == "/api/profiles":
                    res = ctrl.create_profile(
                        name=str(data.get("name", "")),
                        output_dir=data.get("output_dir"),
                        clone_from=data.get("clone_from"),
                    )
                    self._send_json(res, status=200 if res.get("ok") else 400)
                elif parsed.path == "/api/profiles/delete":
                    res = ctrl.delete_profile(str(data.get("name", "")))
                    self._send_json(res, status=200 if res.get("ok") else 400)
                elif parsed.path == "/api/toml":
                    res = ctrl.save_toml(
                        profile=str(data.get("profile", "")),
                        filename=str(data.get("file", "")),
                        content=str(data.get("content", "")),
                    )
                    self._send_json(res, status=int(res.get("status", 200 if res.get("ok") else 400)))
                elif parsed.path == "/api/run/start":
                    res = ctrl.start_run(data)
                    self._send_json(res, status=200 if res.get("ok") else 400)
                elif parsed.path == "/api/run/stop":
                    res = ctrl.stop_run(str(data.get("profile", "")))
                    self._send_json(res, status=200 if res.get("ok") else 400)
                else:
                    self._send_json({"ok": False, "error": "Not found"}, status=404)

        class _ReusableHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        try:
            self._httpd = _ReusableHTTPServer((self.host, self.port), _Handler)
        except OSError:
            self._httpd = _ReusableHTTPServer((self.host, 0), _Handler)
        self.actual_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="SimManagerHTTP", daemon=True)
        self._thread.start()
        url = f"http://{self.host}:{self.actual_port}"
        if open_browser:
            _open_browser_quietly(url)
        return url

    def stop(self) -> None:
        self.controller.stop_all()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone Optional GUI Simulation Manager wrapping `standalone/main.py` and `host/main.py` "
            "with isolated per-dashboard .toml profiles under `data/sim_profiles/`."
        )
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--host",
        action="store_true",
        help="Start manager defaulting to HPC Cluster Host mode (`host/main.py` & `host/*.toml`).",
    )
    mode_grp.add_argument(
        "--standalone",
        "--st",
        dest="standalone",
        action="store_true",
        help="Start manager defaulting to Standalone mode (`standalone/main.py` & `standalone/*.toml`).",
    )
    parser.add_argument("--port", type=int, default=8090, help="HTTP port for the GUI Manager (default: 8090).")
    parser.add_argument("--bind", "--bind-host", dest="bind", type=str, default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1; use 0.0.0.0 for LAN).")
    parser.add_argument("--profiles-dir", type=str, default=str(DEFAULT_PROFILES_DIR), help="Directory for per-dashboard TOML profiles (default: data/sim_profiles).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the web browser on launch.")
    args = parser.parse_args()

    default_role = "host" if args.host else "standalone"
    srv = SimManagerServer(
        port=args.port,
        host=args.bind,
        profiles_dir=Path(args.profiles_dir),
        default_role=default_role,
    )
    url = srv.start(open_browser=not args.no_browser)
    print(f"[SimManager] GUI Simulation Manager running at {url} [Default Mode: {default_role.upper()}]")
    print(f"[SimManager] Per-dashboard isolated TOML profiles stored in: {srv.controller.profiles_dir}")
    print("[SimManager] Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[SimManager] Shutting down cleanly...")
    finally:
        srv.stop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
