#!/usr/bin/env python3
"""
Standalone Zero-File-I/O HPC Cluster Client (`client/client.py`)
for the 3D Two-Phase Navier-Stokes Fluid Simulation.

Client Architecture (`client/` + `shared/`):
  - `client/client.py`           : Client entry point, LAN auto-discovery, CRC32 integrity, delta sync & reconnects
  - `shared/accelerator.py`      : Shared hardware dispatcher (Vulkan GPU, Hybrid CPU+GPU, CPU Parallel; client uses standard mode only)
  - `shared/vulkan_compute.py`   : Cross-vendor Vulkan SPIR-V compute shaders + Linux/Windows TDR chunking
  - `shared/parallel_kernels.py` : Full 3D Navier-Stokes CPU kernels (automatically `cache=False` via `FLUID_ZERO_DISK_CLIENT=1`)
  - `shared/physics_config.py`   : 30 °C Air/Water properties & validated simulation dataclasses
  - `shared/renderer.py`         : In-RAM `PersistentFrameRenderer` (`io.BytesIO`, zero disk writes)

Strict Zero-Disk Design:
  - NEVER writes any file to disk (no .npz, .png, .csv, .log, .pyc, or Numba cache files).
  - NEVER reads any local config/STL file; receives 100% of config and 3D geometry from the Host.
  - See `ARCHITECTURE.md` for the full shared module dependency map.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path

# Prevent Python, Numba, Vulkan ICDs, & Matplotlib from writing ANY cache/bytecode files to disk
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["FLUID_ZERO_DISK_CLIENT"] = "1"
os.environ["NUMBA_DISABLE_PERFORMANCE_WARNINGS"] = "1"
os.environ.setdefault("MESA_SHADER_CACHE_DISABLE", "true")
os.environ.setdefault("__GL_SHADER_DISK_CACHE", "0")
os.environ.setdefault("AMD_VULKAN_ICD_CACHE_DISABLE", "1")
# Point Matplotlib config/cache to RAM-backed /dev/shm when available on Linux (zero disk writes)
if "MPLCONFIGDIR" not in os.environ and Path("/dev/shm").is_dir():
    os.environ["MPLCONFIGDIR"] = f"/dev/shm/fluid_mpl_zero_disk_{os.getpid()}"

# Point to `../shared/` (and bundle dir when frozen) so shared compute/rendering modules have a single source of truth
_CLIENT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_SHARED_DIR = Path(__file__).resolve().parent.parent / "shared"
for _p in (_CLIENT_DIR, _SHARED_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse
import ctypes
import json
import platform
import socket
import struct
import time
from typing import Any, Dict, List, Optional, Tuple
import zlib

import numpy as np

from accelerator import HardwareAccelerator as ClientAccelerator, create_client_accelerator
from parallel_kernels import (
    advect_field_3d_cpu,
    advect_velocity_3d_cpu,
    advect_vof_mules_3d_cpu,
    apply_body_and_surface_forces_3d_cpu,
    apply_box_boundaries_and_measure_outflow_3d_cpu,
    compute_field_stats_and_sanitize_3d_cpu,
    compute_vorticity_confinement_3d_cpu,
    diffuse_velocity_3d_cpu,
    enforce_sink_jet_and_surface_deflection_3d_cpu,
    inject_permanent_sink_3d_cpu,
    update_mixture_properties_3d_cpu,
)
from physics_config import (
    AIR_30C,
    DEFAULT_CLUSTER_MDNS_HOST,
    DEFAULT_CLUSTER_PORT,
    DEFAULT_DISCOVERY_PORT,
    WATER_30C,
    AcceleratorBackend,
    BoxBoundaryConfig,
    SimulationConfig3D,
    WindMode,
)

BAKED_DEFAULT_MDNS_HOST = DEFAULT_CLUSTER_MDNS_HOST  # "fluid-hpc.local"
BAKED_DEFAULT_PORT = DEFAULT_CLUSTER_PORT            # 54321
BAKED_DISCOVERY_PORT = DEFAULT_DISCOVERY_PORT        # 54320
DISCOVERY_MAGIC = b"FLUID_HPC_DISCOVER_V1"
HEADER_STRUCT = struct.Struct("!I")


# ==============================================================================
# 1. Framed Wire Protocol with CRC32 Integrity Verification
# ==============================================================================

class PacketCorruptionError(RuntimeError):
    """Raised when a packet fails CRC32, length, decompression, or NaN/Inf checks."""


def send_framed_message(sock: socket.socket, header: Dict[str, Any], payload: bytes = b"") -> int:
    hdr_out = dict(header)
    hdr_out["payload_len"] = len(payload)
    hdr_out["payload_crc32"] = zlib.crc32(payload) & 0xFFFFFFFF
    header_bytes = json.dumps(hdr_out, separators=(",", ":")).encode("utf-8")
    total_len = 4 + len(header_bytes) + len(payload)
    packet = (
        HEADER_STRUCT.pack(total_len)
        + HEADER_STRUCT.pack(len(header_bytes))
        + header_bytes
        + payload
    )
    sock.sendall(packet)
    return len(packet)


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Connection closed by Host.")
        buf.extend(chunk)
    return bytes(buf)


def _safe_zlib_decompress(data: bytes, max_bytes: int) -> bytes:
    """Decompress `data` with a strict upper bound to prevent zlib memory-bomb OOMs."""
    if not data:
        return b""
    d = zlib.decompressobj()
    try:
        out = d.decompress(data, max_bytes)
        if d.unconsumed_tail:
            raise PacketCorruptionError(f"Decompressed payload exceeds safety cap ({max_bytes} bytes)")
        tail = d.flush()
        if len(out) + len(tail) > max_bytes:
            raise PacketCorruptionError(f"Decompressed payload exceeds safety cap ({max_bytes} bytes)")
        return out + tail
    except zlib.error as exc:
        raise PacketCorruptionError(f"zlib decompression failed: {exc}") from exc


def recv_framed_message(sock: socket.socket) -> Tuple[Dict[str, Any], bytes, int]:
    raw_total = _recv_exact(sock, 4)
    (total_len,) = HEADER_STRUCT.unpack(raw_total)
    if total_len < 4 or total_len > 512 * 1024 * 1024:
        # Unrecoverable framing boundary loss -> force socket close & clean reconnect
        raise ConnectionError(f"TCP framing desync (invalid packet length: {total_len})")
    body = _recv_exact(sock, total_len)
    (hdr_len,) = HEADER_STRUCT.unpack(body[:4])
    if hdr_len > total_len - 4:
        raise PacketCorruptionError(f"Corrupted header length: {hdr_len}")
    hdr_bytes = body[4 : 4 + hdr_len]
    payload = body[4 + hdr_len :]
    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except Exception as exc:
        raise PacketCorruptionError(f"Corrupted JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise PacketCorruptionError("JSON header must be a dictionary")

    exp_len = header.get("payload_len")
    if exp_len is not None and len(payload) != int(exp_len):
        raise PacketCorruptionError(f"Payload length mismatch: {len(payload)} != {exp_len}")
    exp_crc = header.get("payload_crc32")
    if exp_crc is not None:
        act_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if act_crc != int(exp_crc):
            raise PacketCorruptionError(
                f"CRC32 mismatch: got {act_crc:#010x}, expected {int(exp_crc):#010x}"
            )
    return header, payload, 4 + total_len


def validate_finite_fields(
    fields: Dict[str, np.ndarray], expected_shape: Tuple[int, int, int]
) -> None:
    for name in ("u", "v", "w", "p", "alpha", "smoke"):
        if name not in fields:
            raise PacketCorruptionError(f"Missing field '{name}'")
        arr = fields[name]
        if tuple(arr.shape) != tuple(expected_shape):
            raise PacketCorruptionError(
                f"Shape mismatch for '{name}': {arr.shape} != {expected_shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise PacketCorruptionError(f"Non-finite (NaN/Inf) values in '{name}'")


# ==============================================================================
# 2. In-Memory Delta Compressor (Exact Wire Compatibility with Host)
# ==============================================================================

class DeltaFrameCompressor:
    def __init__(self, eps: float = 1e-5, enabled: bool = True):
        self.eps = float(eps)
        self.enabled = bool(enabled)
        self.baseline: Dict[str, np.ndarray] = {}
        self.baseline_bounds: Optional[Tuple[int, int, int, int, int, int]] = None

    def reset(self) -> None:
        self.baseline.clear()
        self.baseline_bounds = None

    def remap_bounds(self, new_bounds: Tuple[int, int, int, int, int, int]) -> None:
        ni0, ni1, nj0, nj1, nk0, nk1 = new_bounds
        new_shape = (ni1 - ni0, nj1 - nj0, nk1 - nk0)
        if self.baseline_bounds is None or not self.baseline:
            self.baseline_bounds = new_bounds
            return
        if self.baseline_bounds == new_bounds:
            return

        oi0, oi1, oj0, oj1, ok0, ok1 = self.baseline_bounds
        ci0, ci1 = max(ni0, oi0), min(ni1, oi1)
        cj0, cj1 = max(nj0, oj0), min(nj1, oj1)
        ck0, ck1 = max(nk0, ok0), min(nk1, ok1)

        new_base: Dict[str, np.ndarray] = {}
        for name, old_arr in self.baseline.items():
            re_arr = np.zeros(new_shape, dtype=np.float32)
            if ci0 < ci1 and cj0 < cj1 and ck0 < ck1:
                re_arr[
                    ci0 - ni0 : ci1 - ni0,
                    cj0 - nj0 : cj1 - nj0,
                    ck0 - nk0 : ck1 - nk0,
                ] = old_arr[
                    ci0 - oi0 : ci1 - oi0,
                    cj0 - oj0 : cj1 - oj0,
                    ck0 - ok0 : ck1 - ok0,
                ]
            new_base[name] = re_arr
        self.baseline = new_base
        self.baseline_bounds = new_bounds

    def encode(
        self,
        fields: Dict[str, np.ndarray],
        bounds: Tuple[int, int, int, int, int, int],
        force_full: bool = False,
    ) -> Tuple[Dict[str, Any], bytes]:
        if self.baseline_bounds != bounds:
            force_full = True
            self.baseline.clear()
            self.baseline_bounds = bounds

        field_meta: Dict[str, Any] = {}
        chunks: List[bytes] = []
        shape = next(iter(fields.values())).shape
        total_cells = int(np.prod(shape))

        for name, arr in fields.items():
            cur_f32 = np.ascontiguousarray(arr, dtype=np.float32)
            can_delta = (
                self.enabled
                and (not force_full)
                and (name in self.baseline)
                and (self.baseline[name].shape == cur_f32.shape)
            )
            if not can_delta:
                raw_bytes = cur_f32.tobytes()
                field_meta[name] = {"mode": "full", "nbytes": len(raw_bytes), "changed": total_cells}
                chunks.append(raw_bytes)
                self.baseline[name] = cur_f32.copy()
            else:
                prev_f32 = self.baseline[name]
                diff = cur_f32.ravel() - prev_f32.ravel()
                changed_idx = np.flatnonzero(np.abs(diff) > self.eps).astype(np.uint32)
                n_changed = int(len(changed_idx))
                if n_changed == 0:
                    field_meta[name] = {"mode": "zero", "nbytes": 0, "changed": 0}
                elif n_changed < int(0.45 * total_cells):
                    delta_vals = diff[changed_idx].astype(np.float32)
                    combined = changed_idx.tobytes() + delta_vals.tobytes()
                    field_meta[name] = {
                        "mode": "delta",
                        "count": n_changed,
                        "nbytes": len(combined),
                        "changed": n_changed,
                    }
                    chunks.append(combined)
                    prev_f32.ravel()[changed_idx] += delta_vals
                else:
                    raw_bytes = cur_f32.tobytes()
                    field_meta[name] = {"mode": "full", "nbytes": len(raw_bytes), "changed": total_cells}
                    chunks.append(raw_bytes)
                    self.baseline[name] = cur_f32.copy()

        uncompressed = b"".join(chunks)
        compressed = zlib.compress(uncompressed, level=1) if uncompressed else b""
        meta = {
            "bounds": list(bounds),
            "shape": list(shape),
            "fields": field_meta,
            "raw_bytes": len(fields) * total_cells * 4,
            "delta_stream_bytes": len(uncompressed),
            "compressed_bytes": len(compressed),
        }
        return meta, compressed

    def decode(self, meta: Dict[str, Any], compressed_payload: bytes) -> Dict[str, np.ndarray]:
        bounds = tuple(int(x) for x in meta["bounds"])
        shape = tuple(int(x) for x in meta["shape"])
        if len(shape) != 3 or any(d <= 0 or d > 4096 for d in shape):
            raise PacketCorruptionError(f"Invalid decoded shape: {shape}")
        if self.baseline_bounds != bounds:
            self.baseline.clear()
            self.baseline_bounds = bounds  # type: ignore[assignment]

        total_cells = int(shape[0]) * int(shape[1]) * int(shape[2])
        fields_meta = meta.get("fields", {})
        if not isinstance(fields_meta, dict) or len(fields_meta) > 16:
            raise PacketCorruptionError("Invalid fields metadata in delta packet")
        max_uncompressed = max(1024, len(fields_meta) * total_cells * 8 + 4096)
        raw_stream = _safe_zlib_decompress(compressed_payload, max_uncompressed)

        offset = 0
        out: Dict[str, np.ndarray] = {}
        for name, fmeta in fields_meta.items():
            mode = fmeta["mode"]
            nbytes = int(fmeta["nbytes"])
            if nbytes < 0 or offset + nbytes > len(raw_stream):
                raise PacketCorruptionError(f"Truncated stream for field '{name}'")
            segment = raw_stream[offset : offset + nbytes]
            offset += nbytes

            if mode == "full":
                if nbytes != total_cells * 4:
                    raise PacketCorruptionError(f"Full field '{name}' byte size {nbytes} != {total_cells * 4}")
                arr = np.frombuffer(segment, dtype=np.float32).reshape(shape).copy()
                self.baseline[name] = arr
                out[name] = arr.astype(np.float64)
            elif mode == "zero":
                if name not in self.baseline or self.baseline[name].shape != shape:
                    self.baseline[name] = np.zeros(shape, dtype=np.float32)
                out[name] = self.baseline[name].astype(np.float64)
            elif mode == "delta":
                count = int(fmeta["count"])
                if count < 0 or count > total_cells or nbytes != count * 8:
                    raise PacketCorruptionError(f"Invalid delta count {count} / nbytes {nbytes} for '{name}'")
                idx_split = count * 4
                changed_idx = np.frombuffer(segment[:idx_split], dtype=np.uint32)
                delta_vals = np.frombuffer(segment[idx_split:], dtype=np.float32)
                if name not in self.baseline or self.baseline[name].shape != shape:
                    self.baseline[name] = np.zeros(shape, dtype=np.float32)
                base_flat = self.baseline[name].ravel()
                if len(changed_idx) > 0 and int(np.max(changed_idx)) >= base_flat.size:
                    raise PacketCorruptionError(f"Delta index out of bounds for '{name}'")
                base_flat[changed_idx] += delta_vals
                out[name] = self.baseline[name].astype(np.float64)
            else:
                raise PacketCorruptionError(f"Unknown delta mode '{mode}' for '{name}'")
        return out


# ==============================================================================
# 3. Zero-File-I/O Network Auto-Discovery + Interactive Retry / Manual IP
# ==============================================================================

def _detect_available_ram_mb() -> float:
    """Detect available RAM in MB without reading project files."""
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    except Exception:
        pass
    if platform.system().lower() == "windows":
        try:
            class _MEM(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEM()
            st.dwLength = ctypes.sizeof(_MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return float(st.ullAvailPhys) / (1024.0 * 1024.0)
        except Exception:
            pass
    return 4096.0


def auto_detect_host(
    mdns_host: str = BAKED_DEFAULT_MDNS_HOST,
    port: int = BAKED_DEFAULT_PORT,
    discovery_port: int = BAKED_DISCOVERY_PORT,
    timeout_s: float = 2.0,
) -> Optional[Tuple[str, int]]:
    """
    Attempt to auto-detect the HPC Host on the local network via:
      1. UDP LAN broadcast + localhost beacon probe (`port 54320`)
      2. OS mDNS resolution (`fluid-hpc.local`)
    Returns `(ip, port)` if discovered, or `None` if not detected.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            deadline = time.perf_counter() + max(0.2, float(timeout_s))
            for dest in ("127.0.0.1", "<broadcast>", "255.255.255.255"):
                try:
                    s.sendto(DISCOVERY_MAGIC, (dest, discovery_port))
                except OSError:
                    continue
            while True:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                s.settimeout(rem)
                try:
                    data, src_addr = s.recvfrom(2048)
                    info = json.loads(data.decode("utf-8"))
                    if info.get("magic") == "FLUID_HPC_HOST_V1":
                        resolved_ip = str(info.get("host_ip") or src_addr[0])
                        resolved_port = int(info.get("port", port))
                        return resolved_ip, resolved_port
                except socket.timeout:
                    break
                except Exception:
                    continue
    except Exception:
        pass

    try:
        ip = socket.gethostbyname(mdns_host)
        if ip:
            return str(ip), port
    except OSError:
        pass

    return None


def prompt_for_host_address(
    default_port: int = BAKED_DEFAULT_PORT,
    discovery_port: int = BAKED_DISCOVERY_PORT,
) -> Optional[Tuple[str, int]]:
    """
    Interactive prompt shown when Host is not auto-detected:
    lets the user retry auto-detection or type a specific IPv4 address.
    """
    while True:
        print("\n[Client] Host was not auto-detected on the local network.")
        print("  [Enter / r] Retry auto-detection (mDNS 'fluid-hpc.local' & LAN broadcast)")
        print("  [IP]        Enter Host IPv4 address (e.g. 192.168.1.163 or 192.168.1.163:54321)")
        print("  [q]         Quit")
        try:
            choice = input("Host > ").strip()
        except EOFError:
            return None

        low = choice.lower()
        if low in ("q", "quit", "exit"):
            return None
        if low in ("", "r", "retry", "auto"):
            print("[Client] Retrying LAN auto-detection...", flush=True)
            found = auto_detect_host(port=default_port, discovery_port=discovery_port)
            if found is not None:
                print(f"[Client] Auto-detected Host at {found[0]}:{found[1]}!", flush=True)
                return found
            print("[Client] Still no Host detected.", flush=True)
            continue

        host_part = choice
        port_val = default_port
        if ":" in choice:
            host_part, p_str = choice.rsplit(":", 1)
            try:
                port_val = int(p_str)
            except ValueError:
                print(f"[Client] Invalid port '{p_str}'.")
                continue
        return host_part.strip(), port_val


# ==============================================================================
# 4. Standalone Zero-File-I/O Client Engine (Vulkan GPU + CPU Parallel Parity)
# ==============================================================================

class StandaloneDisklessClient:
    """
    Zero-file-I/O HPC Cluster Client with full Vulkan GPU Compute (including
    Windows TDR chunking) and Multi-Core CPU Parallel parity.
    Receives 100% of config & 3D geometry from the Host over TCP, verifies packet
    integrity with CRC32 + NaN/Inf checks, requests reprocessing on corruption,
    and automatically reconnects if the network drops.
    """

    def __init__(
        self,
        host_override: Optional[str] = None,
        port: int = BAKED_DEFAULT_PORT,
        discovery_port: int = BAKED_DISCOVERY_PORT,
        backend: str = "auto",
        num_threads: Optional[int] = None,
        non_interactive: bool = False,
        max_reconnect_attempts: int = 8,
    ):
        self.host_override = host_override
        self.port = int(port)
        self.discovery_port = int(discovery_port)
        self.non_interactive = bool(non_interactive)
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))

        # Initialize client-only hardware accelerator (Vulkan GPU Compute or CPU Parallel)
        self.accelerator: ClientAccelerator = create_client_accelerator(
            backend=backend, num_threads=num_threads
        )

        # Persistent node_id across reconnects so Host recognizes returning worker
        self.node_id = f"standalone-client-{socket.gethostname()}-{os.getpid()}"
        self.is_windows = platform.system().lower() == "windows"
        self.tdr_chunking = self.is_windows and (
            self.accelerator.backend_type in (AcceleratorBackend.VULKAN, AcceleratorBackend.HYBRID)
        )
        self._scratch_shape: Optional[Tuple[int, int, int]] = None
        self._scratch_bufs: Optional[Dict[str, Any]] = None

        # Dynamic state received ONLY from Host over TCP (never from local files)
        self.sim_config: Dict[str, Any] = {}
        self.global_shape: Optional[Tuple[int, int, int]] = None
        self.domain_mm: Optional[Tuple[float, float, float]] = None
        self.solid_full: Optional[np.ndarray] = None
        self.theta_full: Optional[np.ndarray] = None
        self.ax_full: Optional[np.ndarray] = None
        self.ay_full: Optional[np.ndarray] = None
        self.az_full: Optional[np.ndarray] = None
        self.in_comp = DeltaFrameCompressor(eps=1e-5, enabled=True)
        self.out_comp = DeltaFrameCompressor(eps=1e-5, enabled=True)
        self.frame_renderer: Any = None
        self.render_grid_shape: Optional[Tuple[int, int, int]] = None

    def _calibrate_in_memory(self) -> Dict[str, Any]:
        """
        Run a fast in-memory 32^3 two-phase micro-benchmark using the active
        ClientAccelerator (Vulkan GPU Compute or CPU Parallel) with zero disk I/O.
        """
        n = 32
        shape = (n, n, n)
        dx = dy = dz = 2.0
        bench_cfg = SimulationConfig3D(
            domain_x_mm=n * dx,
            domain_y_mm=n * dy,
            domain_z_mm=n * dz,
            nx=n,
            ny=n,
            nz=n,
            embedded_boundary=True,
            pressure_iterations=16,
            sor_omega=1.70,
            vorticity_confinement=1.60,
            backend=self.accelerator.backend_type,
            vulkan_tdr_chunking="auto",
        )

        u = np.zeros(shape, dtype=np.float64)
        v = np.zeros(shape, dtype=np.float64)
        w = np.zeros(shape, dtype=np.float64)
        p = np.zeros(shape, dtype=np.float64)
        div = np.zeros(shape, dtype=np.float64)
        alpha = np.zeros(shape, dtype=np.float64)
        smoke = np.zeros(shape, dtype=np.float64)
        alpha[12:20, 12:20, 16:28] = 0.7
        w[12:20, 12:20, 16:28] = -400.0
        solid = np.zeros(shape, dtype=np.int8)
        theta = np.ones(shape, dtype=np.float64)
        ax = np.ones(shape, dtype=np.float64)
        ay = np.ones(shape, dtype=np.float64)
        az = np.ones(shape, dtype=np.float64)
        rho = np.full(shape, AIR_30C.density_g_mm3, dtype=np.float64)
        nu = np.full(shape, AIR_30C.kinematic_viscosity_mm2_s, dtype=np.float64)
        u_t = np.zeros_like(u)
        v_t = np.zeros_like(v)
        w_t = np.zeros_like(w)
        a_t = np.zeros_like(alpha)
        om = np.zeros_like(p)

        def run_one_substep() -> None:
            update_mixture_properties_3d_cpu(
                alpha, solid, rho, nu,
                WATER_30C.density_g_mm3, AIR_30C.density_g_mm3,
                WATER_30C.kinematic_viscosity_mm2_s, AIR_30C.kinematic_viscosity_mm2_s,
            )
            apply_body_and_surface_forces_3d_cpu(
                u, v, w, alpha, solid, 0.0, 0.0, -9810.0,
                WATER_30C.surface_tension_g_s2, WATER_30C.density_g_mm3, AIR_30C.density_g_mm3,
                dx, dy, dz, 0.005,
            )
            compute_vorticity_confinement_3d_cpu(u, v, w, om, solid, 1.6, dx, dy, dz, 0.005)
            diffuse_velocity_3d_cpu(u, v, w, u_t, v_t, w_t, nu, solid, dx, dy, dz, 0.005)
            u[:], v[:], w[:] = u_t, v_t, w_t
            advect_field_3d_cpu(
                alpha, a_t, u, v, w, solid, dx, dy, dz, 0.005, True,
                False, False, False, False, False, False,
            )
            alpha[:] = a_t
            self.accelerator.solve_pressure_and_project_3d(
                u, v, w, p, div, solid, bench_cfg, False, theta, ax, ay, az
            )

        # Warm-up (compiles Vulkan SPIR-V pipelines and in-RAM Numba JIT with cache=False)
        run_one_substep()

        # Timed 4 substeps
        t0 = time.perf_counter()
        for _ in range(4):
            run_one_substep()
        dt_s = max(1e-4, time.perf_counter() - t0)
        vups = float((n * n * n) * 4) / dt_s

        return {
            "node_id": self.node_id,
            "hostname": socket.gethostname(),
            "os_name": f"{platform.system()} {platform.release()}",
            "backend": self.accelerator.device_summary(),
            "threads": int(self.accelerator.active_cpu_threads),
            "raw_vups": vups,
            "effective_vups": vups,
            "available_ram_mb": _detect_available_ram_mb(),
            "safety_factor": 0.85,
            "is_host_worker": False,
            "tdr_chunking_enabled": self.tdr_chunking,
        }

    def _apply_init_geometry(self, hdr: Dict[str, Any], payload: bytes) -> None:
        grid_shape = tuple(int(x) for x in hdr["grid_shape"])
        domain_mm = tuple(float(x) for x in hdr["domain_mm"])
        self.global_shape = grid_shape  # type: ignore[assignment]
        self.domain_mm = domain_mm      # type: ignore[assignment]
        self.sim_config = dict(hdr.get("sim_config", {}))

        # Apply Host-delivered delta compression settings
        self.in_comp = DeltaFrameCompressor(
            eps=float(self.sim_config.get("delta_quantize_eps", 1e-5)),
            enabled=bool(self.sim_config.get("delta_compression", True)),
        )
        self.out_comp = DeltaFrameCompressor(
            eps=float(self.sim_config.get("delta_quantize_eps", 1e-5)),
            enabled=bool(self.sim_config.get("delta_compression", True)),
        )

        n_cells = int(np.prod(grid_shape))
        if len(grid_shape) != 3 or any(d <= 0 or d > 4096 for d in grid_shape):
            raise PacketCorruptionError(f"Invalid INIT_GEOMETRY grid_shape: {grid_shape}")
        expected_bytes = n_cells + 4 * (n_cells * 2)
        raw = _safe_zlib_decompress(payload, expected_bytes + 64)
        if len(raw) != expected_bytes:
            raise PacketCorruptionError(
                f"INIT_GEOMETRY size mismatch: {len(raw)} != {expected_bytes}"
            )

        # Store static global EB geometry in float32 (halves worker RAM vs float64); prism slice upcasts locally
        self.solid_full = np.frombuffer(raw[:n_cells], dtype=np.int8).reshape(grid_shape).copy()
        f16 = n_cells * 2
        off = n_cells
        self.theta_full = np.frombuffer(raw[off : off + f16], dtype=np.float16).reshape(grid_shape).astype(np.float32)
        off += f16
        self.ax_full = np.frombuffer(raw[off : off + f16], dtype=np.float16).reshape(grid_shape).astype(np.float32)
        off += f16
        self.ay_full = np.frombuffer(raw[off : off + f16], dtype=np.float16).reshape(grid_shape).astype(np.float32)
        off += f16
        self.az_full = np.frombuffer(raw[off : off + f16], dtype=np.float16).reshape(grid_shape).astype(np.float32)
        self._scratch_shape = None
        self._scratch_bufs = None

    def _step_prism(
        self,
        prism: Dict[str, Any],
        halo_fields: Dict[str, np.ndarray],
        sim_time: float,
        dt: float,
        substeps: int,
        sink_active: bool,
    ) -> Dict[str, np.ndarray]:
        """
        Advance the assigned rectangular prism using the full 3D Navier-Stokes pipeline
        (Vulkan GPU Compute with Windows TDR chunking OR CPU Parallel, both Cut-Cell EB
        and Binary Staircase, wind inflow, sink deflection, and NaN/Inf safety guards).
        """
        assert self.global_shape is not None and self.domain_mm is not None
        assert self.solid_full is not None and self.theta_full is not None
        assert self.ax_full is not None and self.ay_full is not None and self.az_full is not None

        gnx, gny, gnz = self.global_shape
        dx = self.domain_mm[0] / float(gnx)
        dy = self.domain_mm[1] / float(gny)
        dz = self.domain_mm[2] / float(gnz)

        hi0, hi1 = int(prism["hi0"]), int(prism["hi1"])
        hj0, hj1 = int(prism["hj0"]), int(prism["hj1"])
        hk0, hk1 = int(prism["hk0"]), int(prism["hk1"])
        snx, sny, snz = hi1 - hi0, hj1 - hj0, hk1 - hk0
        sub_shape = (snx, sny, snz)

        # Reuse persistent prism scratch buffers across frames when halo shape is unchanged
        if self._scratch_bufs is None or self._scratch_shape != sub_shape:
            self._scratch_bufs = {
                "u": np.empty(sub_shape, dtype=np.float64),
                "v": np.empty(sub_shape, dtype=np.float64),
                "w": np.empty(sub_shape, dtype=np.float64),
                "p": np.empty(sub_shape, dtype=np.float64),
                "alpha": np.empty(sub_shape, dtype=np.float64),
                "smoke": np.empty(sub_shape, dtype=np.float64),
                "u_t": np.empty(sub_shape, dtype=np.float64),
                "v_t": np.empty(sub_shape, dtype=np.float64),
                "w_t": np.empty(sub_shape, dtype=np.float64),
                "a_t": np.empty(sub_shape, dtype=np.float64),
                "s_t": np.empty(sub_shape, dtype=np.float64),
                "div": np.empty(sub_shape, dtype=np.float64),
                "om": np.empty(sub_shape, dtype=np.float64),
                "rho": np.full(sub_shape, AIR_30C.density_g_mm3, dtype=np.float64),
                "nu": np.full(sub_shape, AIR_30C.kinematic_viscosity_mm2_s, dtype=np.float64),
                "solid_sub": np.empty(sub_shape, dtype=np.int8),
                "theta_sub": np.empty(sub_shape, dtype=np.float64),
                "ax_sub": np.empty(sub_shape, dtype=np.float64),
                "ay_sub": np.empty(sub_shape, dtype=np.float64),
                "az_sub": np.empty(sub_shape, dtype=np.float64),
                "eb_bounds": None,
                "mules_fx": None,
                "mules_fy": None,
                "mules_fz": None,
            }
            self._scratch_shape = sub_shape

        sc = self._scratch_bufs
        u, v, w = sc["u"], sc["v"], sc["w"]
        p, alpha, smoke = sc["p"], sc["alpha"], sc["smoke"]
        u_t, v_t, w_t = sc["u_t"], sc["v_t"], sc["w_t"]
        a_t, s_t = sc["a_t"], sc["s_t"]
        div, om, rho, nu = sc["div"], sc["om"], sc["rho"], sc["nu"]
        solid_sub = sc["solid_sub"]
        theta_sub, ax_sub, ay_sub, az_sub = sc["theta_sub"], sc["ax_sub"], sc["ay_sub"], sc["az_sub"]

        np.copyto(u, halo_fields["u"])
        np.copyto(v, halo_fields["v"])
        np.copyto(w, halo_fields["w"])
        np.copyto(p, halo_fields["p"])
        np.copyto(alpha, halo_fields["alpha"])
        np.copyto(smoke, halo_fields["smoke"])

        stl_mask_sub = self.solid_full[hi0:hi1, hj0:hj1, hk0:hk1]
        np.copyto(solid_sub, stl_mask_sub)
        cur_bounds = (hi0, hi1, hj0, hj1, hk0, hk1)
        if sc["eb_bounds"] != cur_bounds:
            np.copyto(theta_sub, self.theta_full[hi0:hi1, hj0:hj1, hk0:hk1])
            np.copyto(ax_sub, self.ax_full[hi0:hi1, hj0:hj1, hk0:hk1])
            np.copyto(ay_sub, self.ay_full[hi0:hi1, hj0:hj1, hk0:hk1])
            np.copyto(az_sub, self.az_full[hi0:hi1, hj0:hj1, hk0:hk1])
            sc["eb_bounds"] = cur_bounds

        bc = self.sim_config.get("box_boundaries", {})
        local_bc = BoxBoundaryConfig(
            left=bool(bc.get("left", False)) if hi0 == 0 else False,
            right=bool(bc.get("right", False)) if hi1 == gnx else False,
            front=bool(bc.get("front", False)) if hj0 == 0 else False,
            back=bool(bc.get("back", False)) if hj1 == gny else False,
            bottom=bool(bc.get("bottom", False)) if hk0 == 0 else False,
            top=bool(bc.get("top", False)) if hk1 == gnz else False,
        )

        wind_str = str(self.sim_config.get("wind_mode", "no_wind")).strip().lower()
        wind_id = 0 if wind_str in ("no_wind", "none") else (1 if wind_str == "laminar" else 2)
        wind_speed = float(self.sim_config.get("wind_speed_mm_s", 650.0))
        turb_int = float(self.sim_config.get("turbulence_intensity", 0.45))
        turb_freq = float(self.sim_config.get("turbulence_freq_hz", 4.0))
        near_floor_mm = float(self.sim_config.get("near_floor_height_mm", 22.0))
        near_floor_max_k = 0 if near_floor_mm <= 0.0 else max(2, int(round(near_floor_mm / dz)))

        grav = self.sim_config.get("gravity_mm_s2", [0.0, 0.0, -9810.0])
        gx, gy, gz = float(grav[0]), float(grav[1]), float(grav[2])
        use_eb = bool(self.sim_config.get("embedded_boundary", True))
        p_iters = int(self.sim_config.get("pressure_iterations", 28))
        omega = float(self.sim_config.get("sor_omega", 1.75))
        vort_eps = float(self.sim_config.get("vorticity_confinement", 1.65))
        inflow_l = (hi0 == 0) and (not local_bc.left) and (wind_id != 0)

        tdr_cfg = self.sim_config.get("vulkan_tdr_chunking", "auto")
        if self.is_windows and tdr_cfg == "auto":
            tdr_cfg = True

        vof_scheme = str(self.sim_config.get("vof_scheme", "semi_lagrangian")).strip().lower()
        sub_cfg = SimulationConfig3D(
            domain_x_mm=snx * dx,
            domain_y_mm=sny * dy,
            domain_z_mm=snz * dz,
            nx=snx,
            ny=sny,
            nz=snz,
            embedded_boundary=use_eb,
            pressure_iterations=p_iters,
            pressure_solver=str(self.sim_config.get("pressure_solver", "sor")),
            vof_scheme=vof_scheme,
            sor_omega=omega,
            vorticity_confinement=vort_eps,
            box_boundaries=local_bc,
            backend=self.accelerator.backend_type,
            vulkan_tdr_chunking=tdr_cfg,
            vulkan_tdr_max_iters_per_submit=int(self.sim_config.get("vulkan_tdr_max_iters_per_submit", 4)),
            vulkan_tdr_z_slab_size=int(self.sim_config.get("vulkan_tdr_z_slab_size", 32)),
        )

        sink_cfg = self.sim_config.get("sink", {})
        nr = float(sink_cfg.get("nozzle_radius_mm", 4.0))
        flow_ml_s = float(sink_cfg.get("flow_rate_ml_s", 1.0))
        sx = float(sink_cfg.get("rel_x", 0.5)) * self.domain_mm[0] - (hi0 * dx)
        sy = float(sink_cfg.get("rel_y", 0.5)) * self.domain_mm[1] - (hj0 * dy)
        sz = float(sink_cfg.get("rel_z", 0.88)) * self.domain_mm[2] - (hk0 * dz)
        sink_overlaps = (
            (-nr <= sx <= snx * dx + nr)
            and (-nr <= sy <= sny * dy + nr)
            and (0.0 <= sz <= snz * dz)
        )

        sub_dt = dt / float(max(1, substeps))
        t_cur = sim_time
        for _ in range(max(1, substeps)):
            np.bitwise_or(solid_sub, stl_mask_sub, out=solid_sub)
            update_mixture_properties_3d_cpu(
                alpha, solid_sub, rho, nu,
                WATER_30C.density_g_mm3, AIR_30C.density_g_mm3,
                WATER_30C.kinematic_viscosity_mm2_s, AIR_30C.kinematic_viscosity_mm2_s,
            )
            apply_body_and_surface_forces_3d_cpu(
                u, v, w, alpha, solid_sub, gx, gy, gz,
                WATER_30C.surface_tension_g_s2, WATER_30C.density_g_mm3, AIR_30C.density_g_mm3,
                dx, dy, dz, sub_dt,
            )
            compute_vorticity_confinement_3d_cpu(
                u, v, w, om, solid_sub, vort_eps, dx, dy, dz, sub_dt,
                u_t, v_t, w_t,
            )
            diffuse_velocity_3d_cpu(u, v, w, u_t, v_t, w_t, nu, solid_sub, dx, dy, dz, sub_dt)
            u, u_t = u_t, u
            v, v_t = v_t, v
            w, w_t = w_t, w

            advect_velocity_3d_cpu(
                u, v, w, u_t, v_t, w_t, solid_sub, dx, dy, dz, sub_dt,
                local_bc.left, local_bc.right, local_bc.front,
                local_bc.back, local_bc.bottom, local_bc.top,
            )
            u, u_t = u_t, u
            v, v_t = v_t, v
            w, w_t = w_t, w

            jet_w = 0.0
            if sink_active and sink_overlaps:
                _, jet_w = inject_permanent_sink_3d_cpu(
                    alpha, u, v, w, solid_sub, sx, sy, sz, nr, flow_ml_s, dx, dy, dz, sub_dt
                )

            # Vulkan GPU Compute (with Windows TDR chunking) OR CPU Parallel (both EB & Staircase)
            self.accelerator.solve_pressure_and_project_3d(
                u, v, w, p, div, solid_sub, sub_cfg, inflow_l,
                theta_sub, ax_sub, ay_sub, az_sub,
            )

            if sink_overlaps and jet_w < -1e-6:
                enforce_sink_jet_and_surface_deflection_3d_cpu(
                    u, v, w, alpha, solid_sub, sx, sy, sz, nr, jet_w, dx, dy, dz
                )

            # Apply wind inflow (laminar/turbulent) on left outer boundary + velocity clamping
            if inflow_l:
                apply_box_boundaries_and_measure_outflow_3d_cpu(
                    u, v, w, alpha, smoke, solid_sub,
                    local_bc.left, local_bc.right, local_bc.front,
                    local_bc.back, local_bc.bottom, local_bc.top,
                    wind_id, wind_speed, turb_int, turb_freq, t_cur,
                    near_floor_max_k, dx, dy, dz, sub_dt,
                )
                np.bitwise_or(solid_sub, stl_mask_sub, out=solid_sub)
            else:
                np.clip(u, -4500.0, 4500.0, out=u)
                np.clip(v, -4500.0, 4500.0, out=v)
                np.clip(w, -4500.0, 4500.0, out=w)

            if vof_scheme == "mules":
                if sc["mules_fx"] is None:
                    sc["mules_fx"] = np.empty(sub_shape, dtype=np.float64)
                    sc["mules_fy"] = np.empty(sub_shape, dtype=np.float64)
                    sc["mules_fz"] = np.empty(sub_shape, dtype=np.float64)
                advect_vof_mules_3d_cpu(
                    alpha, a_t, u, v, w, solid_sub, dx, dy, dz, sub_dt,
                    local_bc.left, local_bc.right, local_bc.front,
                    local_bc.back, local_bc.bottom, local_bc.top,
                    0.50, sc["mules_fx"], sc["mules_fy"], sc["mules_fz"],
                )
            else:
                advect_field_3d_cpu(
                    alpha, a_t, u, v, w, solid_sub, dx, dy, dz, sub_dt, True,
                    local_bc.left, local_bc.right, local_bc.front,
                    local_bc.back, local_bc.bottom, local_bc.top,
                )
            alpha, a_t = a_t, alpha

            if wind_id != 0:
                advect_field_3d_cpu(
                    smoke, s_t, u, v, w, solid_sub, dx, dy, dz, sub_dt, False,
                    local_bc.left, local_bc.right, local_bc.front,
                    local_bc.back, local_bc.bottom, local_bc.top,
                )
                np.multiply(s_t, 0.992, out=smoke)
            t_cur += sub_dt

        # Single-pass NaN/Inf safety guard (includes smoke!)
        compute_field_stats_and_sanitize_3d_cpu(alpha, u, v, w, p, smoke, solid_sub, None)

        sc["u"], sc["u_t"] = u, u_t
        sc["v"], sc["v_t"] = v, v_t
        sc["w"], sc["w_t"] = w, w_t
        sc["alpha"], sc["a_t"] = alpha, a_t

        ci0, ci1 = int(prism["i0"]) - hi0, int(prism["i1"]) - hi0
        cj0, cj1 = int(prism["j0"]) - hj0, int(prism["j1"]) - hj0
        ck0, ck1 = int(prism["k0"]) - hk0, int(prism["k1"]) - hk0
        return {
            "u": u[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "v": v[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "w": w[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "p": p[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "alpha": alpha[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "smoke": smoke[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
        }

    def _resolve_initial_target(self) -> Optional[Tuple[str, int]]:
        if self.host_override:
            host_str = self.host_override.strip()
            port_val = self.port
            if ":" in host_str and not host_str.endswith(".local"):
                host_str, p_str = host_str.rsplit(":", 1)
                port_val = int(p_str)
            return host_str, port_val

        print(
            f"[Client] Auto-detecting Host on local network (mDNS '{BAKED_DEFAULT_MDNS_HOST}' & LAN UDP {self.discovery_port})...",
            flush=True,
        )
        found = auto_detect_host(port=self.port, discovery_port=self.discovery_port)
        if found is not None:
            print(f"[Client] Auto-detected Host at {found[0]}:{found[1]}", flush=True)
            return found

        if self.non_interactive:
            return None
        return prompt_for_host_address(default_port=self.port, discovery_port=self.discovery_port)

    def run(self) -> None:
        try:
            print(
                f"[Client] Standalone Zero-File-I/O Worker '{self.node_id}' starting "
                f"({self.accelerator.device_summary()})...",
                flush=True,
            )
            cal_profile = self._calibrate_in_memory()
            print(
                f"[Client] Calibration ready: VUPS={cal_profile['effective_vups']:,.0f} | "
                f"RAM={cal_profile['available_ram_mb']:.0f} MB | TDR_Chunking={self.tdr_chunking} | Zero Disk I/O=ON",
                flush=True,
            )

            target = self._resolve_initial_target()
            if target is None:
                print("[Client] No Host selected. Exiting.", flush=True)
                return

            reconnected = False
            reconnect_tries = 0

            while True:
                host_ip, host_port = target
                try:
                    print(
                        f"[Client] {'Reconnecting' if reconnected else 'Connecting'} to Host {host_ip}:{host_port}...",
                        flush=True,
                    )
                    with socket.create_connection((host_ip, host_port), timeout=10.0) as sock:
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        try:
                            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                        except OSError:
                            pass
                        sock.settimeout(None)
                        reconnect_tries = 0

                        send_framed_message(
                            sock,
                            {
                                "type": "CLIENT_HELLO",
                                "reconnected": reconnected,
                                "profile": cal_profile,
                            },
                        )
                        print("[Client] Connected! Waiting for Host confirmation & geometry/config...", flush=True)

                        while True:
                            try:
                                hdr, payload, _ = recv_framed_message(sock)
                            except PacketCorruptionError as cor_exc:
                                print(f"[Client] Corrupted packet received ({cor_exc}); requesting resend...", flush=True)
                                self.in_comp.reset()
                                send_framed_message(
                                    sock,
                                    {"type": "NACK_CORRUPT", "node_id": self.node_id, "reason": str(cor_exc)},
                                )
                                continue

                            msg_type = hdr.get("type", "")

                            if msg_type == "INIT_GEOMETRY":
                                try:
                                    self._apply_init_geometry(hdr, payload)
                                    send_framed_message(
                                        sock, {"type": "GEOMETRY_ACK", "node_id": self.node_id}
                                    )
                                    print(
                                        f"[Client] Received config & geometry {self.global_shape} in RAM. Ready!",
                                        flush=True,
                                    )
                                except PacketCorruptionError as g_exc:
                                    print(f"[Client] Corrupted INIT_GEOMETRY ({g_exc}); requesting resend...", flush=True)
                                    send_framed_message(
                                        sock,
                                        {"type": "NACK_CORRUPT", "node_id": self.node_id, "reason": str(g_exc)},
                                    )

                            elif msg_type == "STEP_PRISM":
                                t0 = time.perf_counter()
                                prism = hdr["prism"]
                                halo_bounds = (
                                    int(prism["hi0"]), int(prism["hi1"]),
                                    int(prism["hj0"]), int(prism["hj1"]),
                                    int(prism["hk0"]), int(prism["hk1"]),
                                )
                                core_bounds = (
                                    int(prism["i0"]), int(prism["i1"]),
                                    int(prism["j0"]), int(prism["j1"]),
                                    int(prism["k0"]), int(prism["k1"]),
                                )
                                halo_shape = (
                                    halo_bounds[1] - halo_bounds[0],
                                    halo_bounds[3] - halo_bounds[2],
                                    halo_bounds[5] - halo_bounds[4],
                                )
                                core_shape = (
                                    core_bounds[1] - core_bounds[0],
                                    core_bounds[3] - core_bounds[2],
                                    core_bounds[5] - core_bounds[4],
                                )
                                force_full = bool(hdr.get("force_full", False))
                                if force_full:
                                    self.in_comp.reset()
                                    self.out_comp.reset()
                                else:
                                    self.in_comp.remap_bounds(halo_bounds)
                                    self.out_comp.remap_bounds(core_bounds)

                                try:
                                    halo_fields = self.in_comp.decode(hdr["delta_meta"], payload)
                                    validate_finite_fields(halo_fields, expected_shape=halo_shape)
                                    core_out = self._step_prism(
                                        prism=prism,
                                        halo_fields=halo_fields,
                                        sim_time=float(hdr.get("sim_time", 0.0)),
                                        dt=float(hdr["dt"]),
                                        substeps=int(hdr["substeps"]),
                                        sink_active=bool(hdr["sink_active"]),
                                    )
                                    validate_finite_fields(core_out, expected_shape=core_shape)
                                    out_meta, out_bytes = self.out_comp.encode(
                                        core_out, bounds=core_bounds, force_full=force_full
                                    )
                                except (PacketCorruptionError, ValueError, RuntimeError) as step_exc:
                                    print(
                                        f"[Client] Corrupted/failed STEP_PRISM frame {hdr.get('frame_index')} ({step_exc}); "
                                        f"requesting full reprocessing...",
                                        flush=True,
                                    )
                                    self.in_comp.reset()
                                    self.out_comp.reset()
                                    send_framed_message(
                                        sock,
                                        {
                                            "type": "NACK_CORRUPT",
                                            "node_id": self.node_id,
                                            "frame_index": int(hdr.get("frame_index", 0)),
                                            "reason": str(step_exc),
                                        },
                                    )
                                    continue

                                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                                send_framed_message(
                                    sock,
                                    {
                                        "type": "STEP_RESULT",
                                        "node_id": self.node_id,
                                        "frame_index": int(hdr["frame_index"]),
                                        "compute_ms": elapsed_ms,
                                        "delta_meta": out_meta,
                                    },
                                    out_bytes,
                                )

                            elif msg_type == "INIT_RENDER_CONTEXT":
                                try:
                                    from renderer import PersistentFrameRenderer, RendererConfig

                                    if self.frame_renderer is not None:
                                        self.frame_renderer.close()
                                        self.frame_renderer = None

                                    r_shape = tuple(int(x) for x in hdr["grid_shape"])
                                    if len(r_shape) != 3 or any(d <= 0 or d > 4096 for d in r_shape):
                                        raise PacketCorruptionError(f"Invalid render grid_shape: {r_shape}")
                                    n_cells = int(np.prod(r_shape))
                                    n_tris = int(hdr["num_triangles"])
                                    if n_tris < 0 or n_tris > 10_000_000:
                                        raise PacketCorruptionError(f"Invalid num_triangles: {n_tris}")
                                    expected_r_bytes = n_cells + n_tris * 9 * 4
                                    raw_r = _safe_zlib_decompress(payload, expected_r_bytes + 64)
                                    if len(raw_r) != expected_r_bytes:
                                        raise PacketCorruptionError(
                                            f"INIT_RENDER_CONTEXT size mismatch: {len(raw_r)} != {expected_r_bytes}"
                                        )
                                    stl_mask = np.frombuffer(raw_r[:n_cells], dtype=np.int8).reshape(r_shape).copy()
                                    tris = np.frombuffer(
                                        raw_r[n_cells : n_cells + n_tris * 9 * 4], dtype=np.float32
                                    ).reshape((n_tris, 3, 3)).copy()

                                    rcfg = RendererConfig.from_dict(hdr["renderer_config"])
                                    self.render_grid_shape = r_shape  # type: ignore[assignment]
                                    self.frame_renderer = PersistentFrameRenderer(
                                        metadata=hdr["metadata"],
                                        stl_solid_mask=stl_mask,
                                        centered_triangles_mm=tris,
                                        times_s=[float(x) for x in hdr["times_s"]],
                                        inst_rates=[float(x) for x in hdr["inst_rates"]],
                                        avg_rates=[float(x) for x in hdr["avg_rates"]],
                                        sink_rates=[float(x) for x in hdr["sink_rates"]],
                                        mean_speeds_mm_s=[float(x) for x in hdr["mean_speeds_mm_s"]],
                                        cfg=rcfg,
                                        mode=str(hdr.get("render_mode", "speed")),
                                    )
                                    send_framed_message(
                                        sock, {"type": "RENDER_CONTEXT_ACK", "node_id": self.node_id}
                                    )
                                    print(
                                        f"[Client] Initialized in-RAM HPC Renderer (mode={hdr.get('render_mode', 'speed')}, "
                                        f"grid={r_shape}). Ready for frames!",
                                        flush=True,
                                    )
                                except Exception as r_exc:
                                    print(
                                        f"[Client] Corrupted INIT_RENDER_CONTEXT ({r_exc}); requesting resend...",
                                        flush=True,
                                    )
                                    send_framed_message(
                                        sock,
                                        {"type": "NACK_CORRUPT", "node_id": self.node_id, "reason": str(r_exc)},
                                    )

                            elif msg_type == "RENDER_FRAME":
                                t_r0 = time.perf_counter()
                                try:
                                    if self.frame_renderer is None or self.render_grid_shape is None:
                                        raise PacketCorruptionError("Renderer context not initialized")
                                    n_cells = int(np.prod(self.render_grid_shape))
                                    has_spd = bool(hdr.get("has_speed", False))
                                    expected_f_bytes = (2 * n_cells) if has_spd else n_cells
                                    raw_f = _safe_zlib_decompress(payload, expected_f_bytes + 64)
                                    if len(raw_f) < expected_f_bytes:
                                        raise PacketCorruptionError(
                                            f"RENDER_FRAME size mismatch: {len(raw_f)} < {expected_f_bytes}"
                                        )
                                    alpha_u8 = np.frombuffer(raw_f[:n_cells], dtype=np.uint8).reshape(self.render_grid_shape)
                                    alpha_f32 = alpha_u8.astype(np.float32) * (1.0 / 255.0)
                                    speed_f32 = None
                                    if has_spd:
                                        spd_u8 = np.frombuffer(raw_f[n_cells : 2 * n_cells], dtype=np.uint8).reshape(self.render_grid_shape)
                                        spd_scale = float(hdr.get("speed_scale", 1000.0))
                                        speed_f32 = spd_u8.astype(np.float32) * (spd_scale / 255.0)

                                    png_bytes = self.frame_renderer.render_frame_to_png_bytes(
                                        idx=int(hdr["idx"]),
                                        f_num=int(hdr["frame_index"]),
                                        alpha=alpha_f32,
                                        speed_3d=speed_f32,
                                        sink_active=bool(hdr["sink_active"]),
                                        cum_ml=float(hdr["cum_ml"]),
                                        in_box_ml=float(hdr["in_box_ml"]),
                                        inj_ml=float(hdr["inj_ml"]),
                                        mean_spd=float(hdr.get("mean_spd", 0.0)),
                                        max_spd=float(hdr.get("max_spd", 0.0)),
                                        norm_vmax=float(hdr.get("norm_vmax", 1200.0)),
                                    )
                                    render_ms = (time.perf_counter() - t_r0) * 1000.0
                                    send_framed_message(
                                        sock,
                                        {
                                            "type": "RENDER_RESULT",
                                            "node_id": self.node_id,
                                            "idx": int(hdr["idx"]),
                                            "render_ms": render_ms,
                                        },
                                        png_bytes,
                                    )
                                except Exception as rf_exc:
                                    print(
                                        f"[Client] Render frame {hdr.get('idx')} error ({rf_exc}); requesting resend...",
                                        flush=True,
                                    )
                                    send_framed_message(
                                        sock,
                                        {
                                            "type": "NACK_CORRUPT",
                                            "node_id": self.node_id,
                                            "idx": int(hdr.get("idx", -1)),
                                            "reason": str(rf_exc),
                                        },
                                    )

                            elif msg_type == "SET_BACKEND":
                                requested = str(hdr.get("backend", "auto")).strip().lower()
                                if requested not in ("auto", "cpu", "vulkan", "hybrid"):
                                    requested = "auto"
                                try:
                                    print(
                                        f"[Client] Host requested compute backend '{requested}'; switching in RAM...",
                                        flush=True,
                                    )
                                    old_acc = self.accelerator
                                    cur_threads = getattr(self, "num_threads", None) or old_acc.active_cpu_threads
                                    new_acc = create_client_accelerator(
                                        backend=requested, num_threads=cur_threads
                                    )
                                    self.accelerator = new_acc
                                    old_acc.shutdown()
                                    self.backend_name = requested
                                    self.tdr_chunking = self.is_windows and (
                                        self.accelerator.backend_type in (AcceleratorBackend.VULKAN, AcceleratorBackend.HYBRID)
                                    )
                                    fallback_used = (
                                        requested in ("vulkan", "hybrid")
                                        and not getattr(self.accelerator, "vulkan_available", False)
                                    )
                                    actual_backend = self.accelerator.backend_type.value
                                    if fallback_used:
                                        actual_backend = "cpu"
                                    new_profile = self._calibrate_in_memory()
                                    cal_profile = new_profile
                                    send_framed_message(
                                        sock,
                                        {
                                            "type": "SET_BACKEND_ACK",
                                            "node_id": self.node_id,
                                            "ok": True,
                                            "requested_backend": requested,
                                            "active_backend": actual_backend,
                                            "fallback_used": fallback_used,
                                            "accelerator": self.accelerator.device_summary(),
                                            "vups": float(new_profile["effective_vups"]),
                                            "tdr_chunking_enabled": bool(new_profile["tdr_chunking_enabled"]),
                                        },
                                    )
                                    print(
                                        f"[Client] Switched backend -> '{actual_backend}' "
                                        f"(fallback={fallback_used} | VUPS={new_profile['effective_vups']:,.0f})",
                                        flush=True,
                                    )
                                except Exception as be_exc:
                                    send_framed_message(
                                        sock,
                                        {
                                            "type": "SET_BACKEND_ACK",
                                            "node_id": self.node_id,
                                            "ok": False,
                                            "requested_backend": requested,
                                            "active_backend": self.accelerator.backend_type.value,
                                            "error": str(be_exc),
                                        },
                                    )

                            elif msg_type == "PING":
                                send_framed_message(sock, {"type": "PONG", "node_id": self.node_id})

                            elif msg_type == "SHUTDOWN":
                                if self.frame_renderer is not None:
                                    self.frame_renderer.close()
                                    self.frame_renderer = None
                                print("[Client] Host finished/stopped simulation. Exiting cleanly.", flush=True)
                                return

                except (ConnectionError, OSError, TimeoutError) as net_exc:
                    reconnected = True
                    reconnect_tries += 1
                    self.in_comp.reset()
                    self.out_comp.reset()
                    print(
                        f"[Client] Connection lost ({net_exc}). Reconnect attempt "
                        f"{reconnect_tries}/{self.max_reconnect_attempts}...",
                        flush=True,
                    )
                    if reconnect_tries >= self.max_reconnect_attempts:
                        if self.non_interactive:
                            print("[Client] Max reconnect attempts reached. Exiting.", flush=True)
                            return
                        new_target = prompt_for_host_address(
                            default_port=self.port, discovery_port=self.discovery_port
                        )
                        if new_target is None:
                            return
                        target = new_target
                        reconnect_tries = 0
                    else:
                        backoff_s = min(5.0, 0.5 * (1.5 ** (reconnect_tries - 1)))
                        time.sleep(backoff_s)
                        if not self.host_override:
                            redisc = auto_detect_host(
                                port=self.port, discovery_port=self.discovery_port, timeout_s=0.6
                            )
                            if redisc is not None:
                                target = redisc
        finally:
            self.accelerator.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Zero-File-I/O HPC Cluster Client with Vulkan GPU Compute & CPU Parallel."
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Optional explicit Host IPv4 address (skips initial auto-detect).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=BAKED_DEFAULT_PORT,
        help=f"Host TCP port (default: {BAKED_DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--discovery-port",
        type=int,
        default=BAKED_DISCOVERY_PORT,
        help=f"UDP LAN discovery port (default: {BAKED_DISCOVERY_PORT}).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "hybrid", "vulkan", "cpu"],
        default="auto",
        help="Client compute backend: 'auto' (Vulkan GPU -> CPU), 'hybrid' (Simultaneous CPU+GPU), 'vulkan', or 'cpu'.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads to use.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive IP prompts on connection failure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = StandaloneDisklessClient(
        host_override=args.host,
        port=args.port,
        discovery_port=args.discovery_port,
        backend=args.backend,
        num_threads=args.threads,
        non_interactive=args.non_interactive,
    )
    client.run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Client] Stopped by user.", file=sys.stderr)
        sys.exit(130)
