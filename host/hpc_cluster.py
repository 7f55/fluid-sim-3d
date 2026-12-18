"""
Local Network HPC Cluster Engine (`src/hpc_cluster.py`) for Distributed 3D Two-Phase
Navier-Stokes Simulation across Linux, macOS, and Windows over Private IPv4 & mDNS.

Key Features:
  1. Baked-In Default Address & mDNS / LAN Discovery (`fluid-hpc.local:54321`):
     - Automatic private IPv4 detection (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`),
       mDNS responder (`224.0.0.251:5353` / `avahi-publish` / `dns-sd`), and UDP LAN
       discovery beacon (`port 54320`).
  2. Host-as-Client Dual Role with Stricter Safety Factor:
     - The Host can compute its own rectangular prism alongside remote clients while
       applying a stricter safety factor (`host_safety_factor = 0.65`, `host_ram_limit = 0.55`)
       to reserve CPU and RAM headroom for cluster orchestration and disk recording.
  3. Windows Client Vulkan Compute TDR Chunking:
     - Automatically enables iteration & Z-slab chunking on Windows clients running
       Vulkan GPU Compute to prevent WDDM 2-second Timeout Detection & Recovery resets.
  4. Delta Compression After Frame 1 (`DeltaFrameCompressor`):
     - Sends full subdomain arrays on the 1st step, and thereafter transmits only sparse
       zlib-compressed deltas (`|current - previous| > eps`), preserving cached overlap
       regions even when prism boundaries shift during load rebalancing.
  5. Calibration-Weighted Rectangular Prism Decomposition & Locality-Preserving Rebalancing:
     - Partitions the 3D domain `(nx, ny, nz)` into contiguous rectangular prisms weighted
       by each node's calibrated VUPS throughput, shifting adjacent prism boundaries smoothly
       when a node underperforms or overperforms by >= `rebalance_threshold` while keeping
       each worker anchored in the same spatial area.
  6. Diskless Client & Crash/Disconnect Redundancy:
     - Clients operate 100% in RAM (zero files written to disk) and stream results directly
       back to the Host. The Host maintains start-of-step checkpoints and automatically
       recovers and redistributes any crashed or timed-out client's prism without stopping.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import zlib

# Ensure `shared/` directory is on sys.path whether invoked via host/main.py or directly
_SHARED_DIR = Path(__file__).resolve().parent.parent / "shared"
if _SHARED_DIR.exists() and str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

import numpy as np

from accelerator import HardwareAccelerator, create_accelerator
from fluid_solver import StepFlowTelemetry, TwoPhaseNavierStokesSolver3D
from logger_setup import SimulationLogger
from parallel_kernels import (
    advect_field_3d_cpu,
    advect_velocity_3d_cpu,
    advect_vof_mules_3d_cpu,
    apply_body_and_surface_forces_3d_cpu,
    apply_box_boundaries_and_measure_outflow_3d_cpu,
    compute_field_stats_and_sanitize_3d_cpu,
    compute_vorticity_confinement_3d_cpu,
    conserve_and_sharpen_vof_3d_cpu,
    diffuse_velocity_3d_cpu,
    enforce_sink_jet_and_surface_deflection_3d_cpu,
    inject_permanent_sink_3d_cpu,
    update_mixture_properties_3d_cpu,
)
from physics_config import (
    AIR_30C,
    DEFAULT_CLUSTER_BIND_IP,
    DEFAULT_CLUSTER_MDNS_HOST,
    DEFAULT_CLUSTER_PORT,
    DEFAULT_DISCOVERY_PORT,
    WATER_30C,
    AcceleratorBackend,
    BoxBoundaryConfig,
    ClusterConfig,
    SimulationConfig3D,
    SinkConfig,
    WindMode,
)
from state_recorder import SimulationRecreator, SimulationStateRecorder
from stl_receiver import resolve_stl_path


# ==============================================================================
# 1. Baked-In Default Network Constants, Private IPv4 & mDNS / LAN Discovery
# ==============================================================================

BAKED_DEFAULT_MDNS_HOST = DEFAULT_CLUSTER_MDNS_HOST  # "fluid-hpc.local"
BAKED_DEFAULT_BIND_IP = DEFAULT_CLUSTER_BIND_IP      # "0.0.0.0"
BAKED_DEFAULT_PORT = DEFAULT_CLUSTER_PORT            # 54321
BAKED_DISCOVERY_PORT = DEFAULT_DISCOVERY_PORT        # 54320
MDNS_MULTICAST_GROUP = "224.0.0.251"
MDNS_UDP_PORT = 5353
DISCOVERY_MAGIC = b"FLUID_HPC_DISCOVER_V1"


def detect_local_private_ipv4() -> str:
    """
    Detect the primary local network Private IPv4 address (e.g. 192.168.x.x,
    10.x.x.x, or 172.16-31.x.x) on Linux, macOS, or Windows without sending traffic.
    Falls back to 127.0.0.1 if no LAN interface is active.
    """
    for probe_target in (("192.168.1.1", 80), ("10.0.0.1", 80), ("8.8.8.8", 80)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(0.2)
                s.connect(probe_target)
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return str(ip)
        except OSError:
            continue

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = str(info[4][0])
            if not ip.startswith("127."):
                return ip
    except OSError:
        pass

    return "127.0.0.1"


class NetworkDiscoveryManager:
    """
    Provides mDNS (`fluid-hpc.local`) advertisement/resolution and a lightweight UDP
    LAN broadcast discovery beacon so clients on the same local network can find the
    Host automatically via `fluid-hpc.local` or private IPv4.
    """

    def __init__(
        self,
        host_ip: str,
        port: int = BAKED_DEFAULT_PORT,
        discovery_port: int = BAKED_DISCOVERY_PORT,
        mdns_hostname: str = BAKED_DEFAULT_MDNS_HOST,
        enable_mdns: bool = True,
    ):
        self.host_ip = host_ip
        self.port = int(port)
        self.discovery_port = int(discovery_port)
        self.mdns_hostname = mdns_hostname
        self.enable_mdns = enable_mdns
        self._stop_event = threading.Event()
        self._beacon_thread: Optional[threading.Thread] = None
        self._mdns_proc: Optional[subprocess.Popen] = None

    def start_host_responder(self) -> None:
        """Start background UDP discovery responder and optional OS mDNS publisher."""
        self._stop_event.clear()
        self._beacon_thread = threading.Thread(
            target=self._udp_responder_loop, name="FluidHPCDiscoveryResponder", daemon=True
        )
        self._beacon_thread.start()

        if self.enable_mdns:
            self._start_os_mdns_publisher()

    def _start_os_mdns_publisher(self) -> None:
        """
        Publish `fluid-hpc.local` via `avahi-publish` (Linux) or `dns-sd` (macOS)
        when available on the host OS.
        """
        sys_name = platform.system().lower()
        try:
            if sys_name == "linux" and shutil.which("avahi-publish") and self.host_ip != "127.0.0.1":
                self._mdns_proc = subprocess.Popen(
                    ["avahi-publish", "-a", "-R", self.mdns_hostname, self.host_ip],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif sys_name == "darwin" and shutil.which("dns-sd"):
                self._mdns_proc = subprocess.Popen(
                    [
                        "dns-sd",
                        "-P",
                        "fluid-hpc",
                        "_fluidhpc._tcp",
                        "local",
                        str(self.port),
                        self.mdns_hostname,
                        self.host_ip,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:
            self._mdns_proc = None

    def _udp_responder_loop(self) -> None:
        """Listen for UDP discovery probes on `discovery_port` and reply with Host IP & Port."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("", self.discovery_port))
            sock.settimeout(0.5)
        except OSError:
            return

        reply_payload = json.dumps(
            {
                "magic": "FLUID_HPC_HOST_V1",
                "host_ip": self.host_ip,
                "mdns_host": self.mdns_hostname,
                "port": self.port,
            }
        ).encode("utf-8")

        with sock:
            while not self._stop_event.is_set():
                try:
                    data, addr = sock.recvfrom(1024)
                    if data.strip().startswith(DISCOVERY_MAGIC):
                        sock.sendto(reply_payload, addr)
                except socket.timeout:
                    continue
                except OSError:
                    break

    def stop(self) -> None:
        self._stop_event.set()
        if self._mdns_proc is not None:
            try:
                self._mdns_proc.terminate()
                try:
                    self._mdns_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._mdns_proc.kill()
                    self._mdns_proc.wait(timeout=1.0)
            except Exception:
                pass
            self._mdns_proc = None

    @staticmethod
    def resolve_cluster_host(
        target_host: str = BAKED_DEFAULT_MDNS_HOST,
        port: int = BAKED_DEFAULT_PORT,
        discovery_port: int = BAKED_DISCOVERY_PORT,
        timeout_s: float = 2.5,
    ) -> Tuple[str, int]:
        """
        Resolve the cluster Host address in order:
          1. Direct IPv4 literal if provided (e.g. '192.168.1.42' or '127.0.0.1')
          2. UDP LAN Broadcast / Localhost Discovery Beacon on `discovery_port`
          3. Standard OS mDNS / DNS resolution (e.g. `fluid-hpc.local`)
          4. Localhost (`127.0.0.1`) fallback
        """
        cleaned = str(target_host).strip()
        if ":" in cleaned and not cleaned.endswith(".local"):
            host_part, port_part = cleaned.rsplit(":", 1)
            try:
                port = int(port_part)
                cleaned = host_part.strip()
            except ValueError:
                pass

        # 1. If an explicit IPv4 address was given, use it immediately
        if cleaned and cleaned not in ("auto", BAKED_DEFAULT_MDNS_HOST):
            try:
                socket.inet_aton(cleaned)
                return cleaned, port
            except OSError:
                pass

        # 2. Try fast UDP LAN broadcast + localhost beacon probe (loop until timeout to ignore stray packets)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                probe_budget = min(0.6, max(0.2, timeout_s * 0.4))
                deadline = time.perf_counter() + probe_budget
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

        # 3. Try OS mDNS / hostname resolution (`fluid-hpc.local`)
        if cleaned and cleaned != "auto":
            try:
                ip = socket.gethostbyname(cleaned)
                if ip:
                    return str(ip), port
            except OSError:
                pass

        return "127.0.0.1", port


# ==============================================================================
# 2. Framed TCP Wire Protocol & Delta Compression Engine
# ==============================================================================

HEADER_STRUCT = struct.Struct("!I")  # 4-byte big-endian message length prefix


class PacketCorruptionError(RuntimeError):
    """Raised when a framed packet fails CRC32 integrity, length, or numerical checks."""


def validate_finite_fields(
    fields: Dict[str, np.ndarray], expected_shape: Optional[Tuple[int, int, int]] = None
) -> None:
    """Verify all 3D field arrays match `expected_shape` and contain zero NaN/Inf values."""
    required = ("u", "v", "w", "p", "alpha", "smoke")
    for name in required:
        if name not in fields:
            raise PacketCorruptionError(f"Missing required field '{name}' in packet.")
        arr = fields[name]
        if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
            raise PacketCorruptionError(
                f"Shape mismatch for '{name}': got {arr.shape}, expected {expected_shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise PacketCorruptionError(f"Non-finite (NaN/Inf) values detected in field '{name}'.")


def send_framed_message(sock: socket.socket, header: Dict[str, Any], payload: bytes = b"") -> int:
    """
    Send a length-prefixed message consisting of a JSON header (with CRC32 integrity
    checksum and payload length) + binary payload. Returns total bytes transmitted on wire.
    """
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
            raise ConnectionError("Socket closed by peer during message read.")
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
            raise PacketCorruptionError(
                f"Decompressed payload exceeds safety cap ({max_bytes} bytes)"
            )
        tail = d.flush()
        if len(out) + len(tail) > max_bytes:
            raise PacketCorruptionError(
                f"Decompressed payload exceeds safety cap ({max_bytes} bytes)"
            )
        return out + tail
    except zlib.error as exc:
        raise PacketCorruptionError(f"zlib decompression failed: {exc}") from exc


def recv_framed_message(sock: socket.socket) -> Tuple[Dict[str, Any], bytes, int]:
    """
    Receive a length-prefixed message, verify its JSON structure, payload length,
    and CRC32 checksum, and return `(header_dict, binary_payload, wire_bytes)`.
    """
    raw_total = _recv_exact(sock, 4)
    (total_len,) = HEADER_STRUCT.unpack(raw_total)
    if total_len < 4 or total_len > 512 * 1024 * 1024:
        raise ConnectionError(f"TCP stream framing desync (invalid packet length: {total_len})")
    body = _recv_exact(sock, total_len)
    (hdr_len,) = HEADER_STRUCT.unpack(body[:4])
    if hdr_len > total_len - 4:
        raise PacketCorruptionError(f"Corrupted header length: {hdr_len} > {total_len - 4}")
    hdr_bytes = body[4 : 4 + hdr_len]
    payload = body[4 + hdr_len :]
    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except Exception as exc:
        raise PacketCorruptionError(f"Corrupted JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise PacketCorruptionError("JSON header must be a dictionary")

    expected_len = header.get("payload_len")
    if expected_len is not None and len(payload) != int(expected_len):
        raise PacketCorruptionError(
            f"Payload length mismatch: got {len(payload)}, expected {expected_len}"
        )
    expected_crc = header.get("payload_crc32")
    if expected_crc is not None:
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != int(expected_crc):
            raise PacketCorruptionError(
                f"Payload CRC32 mismatch: got {actual_crc:#010x}, expected {int(expected_crc):#010x}"
            )
    return header, payload, 4 + total_len


class DeltaFrameCompressor:
    """
    Stateful Delta Compressor for 3D subdomain fields (`u, v, w, p, alpha, smoke`).
      - On the 1st frame/compute step (or when `force_full=True`), sends full contiguous
        `float32` arrays compressed with fast `zlib(level=1)`.
      - On subsequent steps, sends ONLY the changed voxels (`|curr - prev| > eps`) as
        sparse `(flat_indices_uint32, delta_values_float32)` compressed with `zlib(level=1)`.
      - Supports spatial overlap remapping when a rectangular prism's bounds shift slightly
        during dynamic load rebalancing so the overlapping interior continues using deltas!
    """

    def __init__(self, eps: float = 1e-5, enabled: bool = True):
        self.eps = float(eps)
        self.enabled = bool(enabled)
        self.baseline: Dict[str, np.ndarray] = {}
        self.baseline_bounds: Optional[Tuple[int, int, int, int, int, int]] = None

    def reset(self) -> None:
        self.baseline.clear()
        self.baseline_bounds = None

    def remap_bounds(
        self,
        new_bounds: Tuple[int, int, int, int, int, int],
        full_reference: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """
        Update cached baseline arrays to `new_bounds = (i0, i1, j0, j1, k0, k1)` while
        preserving any overlapping spatial region from the previous bounds.
        """
        ni0, ni1, nj0, nj1, nk0, nk1 = new_bounds
        new_shape = (ni1 - ni0, nj1 - nj0, nk1 - nk0)

        if self.baseline_bounds is None or not self.baseline:
            self.baseline_bounds = new_bounds
            if full_reference is not None:
                for k, arr in full_reference.items():
                    self.baseline[k] = np.ascontiguousarray(
                        arr[ni0:ni1, nj0:nj1, nk0:nk1], dtype=np.float32
                    )
            return

        if self.baseline_bounds == new_bounds:
            return

        oi0, oi1, oj0, oj1, ok0, ok1 = self.baseline_bounds
        # Intersection in global coordinates
        ci0, ci1 = max(ni0, oi0), min(ni1, oi1)
        cj0, cj1 = max(nj0, oj0), min(nj1, oj1)
        ck0, ck1 = max(nk0, ok0), min(nk1, ok1)

        new_base: Dict[str, np.ndarray] = {}
        for name, old_arr in self.baseline.items():
            if full_reference is not None and name in full_reference:
                re_arr = np.ascontiguousarray(
                    full_reference[name][ni0:ni1, nj0:nj1, nk0:nk1], dtype=np.float32
                )
            else:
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
        """
        Encode a dictionary of 3D subdomain arrays into `(meta_dict, compressed_bytes)`.
        Updates `self.baseline` to match the quantized/encoded state.
        """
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
                field_meta[name] = {
                    "mode": "full",
                    "nbytes": len(raw_bytes),
                    "changed": total_cells,
                }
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
                    idx_bytes = changed_idx.tobytes()
                    val_bytes = delta_vals.tobytes()
                    combined = idx_bytes + val_bytes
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
                    field_meta[name] = {
                        "mode": "full",
                        "nbytes": len(raw_bytes),
                        "changed": total_cells,
                    }
                    chunks.append(raw_bytes)
                    self.baseline[name] = cur_f32.copy()

        uncompressed = b"".join(chunks)
        compressed = zlib.compress(uncompressed, level=1) if uncompressed else b""
        full_equivalent_bytes = len(fields) * total_cells * 4
        meta = {
            "bounds": list(bounds),
            "shape": list(shape),
            "fields": field_meta,
            "raw_bytes": full_equivalent_bytes,
            "delta_stream_bytes": len(uncompressed),
            "compressed_bytes": len(compressed),
        }
        return meta, compressed

    def decode(
        self,
        meta: Dict[str, Any],
        compressed_payload: bytes,
        expected_shape: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Decode a `(meta, compressed_payload)` packet produced by `encode()` and update
        `self.baseline` in lockstep with the sender, validating all lengths, shapes, and indices.
        """
        bounds = tuple(int(x) for x in meta["bounds"])
        shape = tuple(int(x) for x in meta["shape"])
        if len(shape) != 3 or any(d <= 0 or d > 4096 for d in shape):
            raise PacketCorruptionError(f"Invalid decoded shape: {shape}")
        if expected_shape is not None and shape != tuple(expected_shape):
            raise PacketCorruptionError(f"Decoded shape {shape} != expected {expected_shape}")
        if self.baseline_bounds != bounds:
            self.baseline.clear()
            self.baseline_bounds = bounds  # type: ignore[assignment]

        total_cells = int(shape[0]) * int(shape[1]) * int(shape[2])
        fields_meta = meta.get("fields", {})
        if not isinstance(fields_meta, dict) or len(fields_meta) > 16:
            raise PacketCorruptionError("Invalid fields metadata in delta packet")
        # Each field in delta/full mode uses at most 8 bytes/cell (4B index + 4B val)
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
# 3. Calibration-Weighted Rectangular Prism Domain Decomposition & Rebalancing
# ==============================================================================

@dataclass
class NodeCalibrationProfile:
    """Hardware & VUPS calibration profile reported by each cluster worker node."""
    node_id: str
    hostname: str
    os_name: str
    backend: str
    threads: int
    raw_vups: float
    effective_vups: float
    available_ram_mb: float
    safety_factor: float
    is_host_worker: bool = False
    tdr_chunking_enabled: bool = False


@dataclass
class SubdomainPrism:
    """
    A 3D Rectangular Prism `[i0:i1, j0:j1, k0:k1]` assigned to a single cluster worker,
    plus its halo-padded region `[hi0:hi1, hj0:hj1, hk0:hk1]` for stencil continuity.
    """
    node_id: str
    i0: int
    i1: int
    j0: int
    j1: int
    k0: int
    k1: int
    hi0: int
    hi1: int
    hj0: int
    hj1: int
    hk0: int
    hk1: int
    weight: float = 1.0

    @property
    def core_bounds(self) -> Tuple[int, int, int, int, int, int]:
        return (self.i0, self.i1, self.j0, self.j1, self.k0, self.k1)

    @property
    def halo_bounds(self) -> Tuple[int, int, int, int, int, int]:
        return (self.hi0, self.hi1, self.hj0, self.hj1, self.hk0, self.hk1)

    @property
    def core_shape(self) -> Tuple[int, int, int]:
        return (self.i1 - self.i0, self.j1 - self.j0, self.k1 - self.k0)

    @property
    def halo_shape(self) -> Tuple[int, int, int]:
        return (self.hi1 - self.hi0, self.hj1 - self.hj0, self.hk1 - self.hk0)

    @property
    def core_cells(self) -> int:
        return int((self.i1 - self.i0) * (self.j1 - self.j0) * (self.k1 - self.k0))


class RectangularPrismDecomposer:
    """
    Partitions the 3D domain `(nx, ny, nz)` into contiguous Rectangular Prisms weighted
    by each node's calibrated throughput (`effective_vups` scaled by safety factor).
    """

    @staticmethod
    def decompose(
        grid_shape: Tuple[int, int, int],
        nodes: List[NodeCalibrationProfile],
        weights_override: Optional[Dict[str, float]] = None,
        halo: int = 2,
    ) -> Dict[str, SubdomainPrism]:
        nx, ny, nz = grid_shape
        if not nodes:
            raise ValueError("Cannot decompose domain with zero cluster nodes.")

        # Compute normalized weights proportional to calibrated effective VUPS (guard NaN/Inf)
        raw_weights: List[float] = []
        for n in nodes:
            if weights_override and n.node_id in weights_override:
                val = float(weights_override[n.node_id])
                w = max(0.05, val) if math.isfinite(val) else 0.05
            else:
                val = float(n.effective_vups)
                w = min(1e12, max(1e3, val)) if math.isfinite(val) else 1e5
            raw_weights.append(w)

        w_sum = sum(raw_weights)
        norm_weights = [w / w_sum for w in raw_weights]

        m = len(nodes)
        prisms: Dict[str, SubdomainPrism] = {}

        # Choose primary split axis (longest horizontal axis X or Y) for contiguous rectangular slabs
        split_along_x = nx >= ny
        primary_len = nx if split_along_x else ny
        max_feasible_min = max(1, primary_len // max(1, m))
        min_slice_width = min(max_feasible_min, max(4, primary_len // max(1, m * 4)))

        # Compute integer slice boundaries [0, s1, s2, ..., primary_len]
        cuts = [0]
        acc = 0.0
        for idx in range(m - 1):
            acc += norm_weights[idx]
            ideal_cut = int(round(acc * primary_len))
            min_allowed = cuts[-1] + min_slice_width
            max_allowed = max(min_allowed, primary_len - (m - 1 - idx) * min_slice_width)
            cut = int(np.clip(ideal_cut, min_allowed, max_allowed))
            cuts.append(cut)
        cuts.append(primary_len)

        for idx, node in enumerate(nodes):
            c0, c1 = cuts[idx], cuts[idx + 1]
            if split_along_x:
                i0, i1 = c0, c1
                j0, j1 = 0, ny
            else:
                i0, i1 = 0, nx
                j0, j1 = c0, c1
            k0, k1 = 0, nz

            hi0 = max(0, i0 - halo)
            hi1 = min(nx, i1 + halo)
            hj0 = max(0, j0 - halo)
            hj1 = min(ny, j1 + halo)
            hk0 = max(0, k0 - halo)
            hk1 = min(nz, k1 + halo)

            prisms[node.node_id] = SubdomainPrism(
                node_id=node.node_id,
                i0=i0,
                i1=i1,
                j0=j0,
                j1=j1,
                k0=k0,
                k1=k1,
                hi0=hi0,
                hi1=hi1,
                hj0=hj0,
                hj1=hj1,
                hk0=hk0,
                hk1=hk1,
                weight=norm_weights[idx],
            )

        return prisms


class LocalityPreservingRebalancer:
    """
    Monitors actual per-node step execution times vs estimates and smoothly shifts
    adjacent rectangular-prism boundaries when a node underperforms or overperforms
    by >= `rebalance_threshold`, keeping each worker's prism in the same spatial area.
    """

    def __init__(
        self,
        threshold: float = 0.20,
        max_shift_voxels: int = 6,
        ema_alpha: float = 0.35,
    ):
        self.threshold = float(threshold)
        self.max_shift_voxels = max(1, int(max_shift_voxels))
        self.ema_alpha = float(ema_alpha)
        self.smoothed_ms: Dict[str, float] = {}

    def record_step_durations(self, durations_ms: Dict[str, float]) -> None:
        for nid, ms in durations_ms.items():
            val = max(0.1, float(ms))
            if nid not in self.smoothed_ms:
                self.smoothed_ms[nid] = val
            else:
                self.smoothed_ms[nid] = (
                    (1.0 - self.ema_alpha) * self.smoothed_ms[nid] + self.ema_alpha * val
                )

    def maybe_rebalance(
        self,
        grid_shape: Tuple[int, int, int],
        nodes: List[NodeCalibrationProfile],
        current_prisms: Dict[str, SubdomainPrism],
        halo: int = 2,
    ) -> Tuple[bool, Dict[str, SubdomainPrism], str]:
        """
        Check if any node's smoothed step time deviates from the mean by >= `self.threshold`.
        If so, shift the shared rectangular prism boundary planes by at most `max_shift_voxels`
        so >85-95% of each prism stays in the exact same spatial coordinates.
        """
        if len(nodes) < 2:
            return False, current_prisms, "Single node active"

        times = [self.smoothed_ms.get(n.node_id, 0.0) for n in nodes]
        if any(t <= 0.0 for t in times):
            return False, current_prisms, "Warming up telemetry"

        mean_t = sum(times) / len(times)
        deviations = [(t - mean_t) / max(mean_t, 1e-3) for t in times]
        max_dev = max(abs(d) for d in deviations)

        if max_dev < self.threshold:
            return False, current_prisms, f"Balanced (max dev {max_dev * 100:.1f}% < {self.threshold * 100:.0f}%)"

        # Adjust weights inversely with smoothed execution time, damped to preserve spatial locality
        new_weights: Dict[str, float] = {}
        for node, t_node in zip(nodes, times):
            cur_w = current_prisms[node.node_id].weight
            speed_factor = float(np.clip((mean_t / max(t_node, 0.1)) ** 0.55, 0.78, 1.28))
            new_weights[node.node_id] = cur_w * speed_factor

        candidate_prisms = RectangularPrismDecomposer.decompose(
            grid_shape=grid_shape,
            nodes=nodes,
            weights_override=new_weights,
            halo=halo,
        )

        # Clamp boundary plane shifts to `max_shift_voxels` so data stays in the same area
        nx, ny, nz = grid_shape
        split_along_x = nx >= ny
        clamped_prisms: Dict[str, SubdomainPrism] = {}

        prev_end = 0
        for idx, node in enumerate(nodes):
            nid = node.node_id
            old_p = current_prisms[nid]
            cand_p = candidate_prisms[nid]

            if split_along_x:
                i0 = prev_end
                if idx == len(nodes) - 1:
                    i1 = nx
                else:
                    delta_cut = int(
                        np.clip(
                            cand_p.i1 - old_p.i1,
                            -self.max_shift_voxels,
                            self.max_shift_voxels,
                        )
                    )
                    i1 = int(np.clip(old_p.i1 + delta_cut, i0 + 4, nx - (len(nodes) - 1 - idx) * 4))
                prev_end = i1
                j0, j1 = 0, ny
            else:
                j0 = prev_end
                if idx == len(nodes) - 1:
                    j1 = ny
                else:
                    delta_cut = int(
                        np.clip(
                            cand_p.j1 - old_p.j1,
                            -self.max_shift_voxels,
                            self.max_shift_voxels,
                        )
                    )
                    j1 = int(np.clip(old_p.j1 + delta_cut, j0 + 4, ny - (len(nodes) - 1 - idx) * 4))
                prev_end = j1
                i0, i1 = 0, nx

            k0, k1 = 0, nz
            actual_weight = (
                float(i1 - i0) / float(max(1, nx))
                if split_along_x
                else float(j1 - j0) / float(max(1, ny))
            )
            clamped_prisms[nid] = SubdomainPrism(
                node_id=nid,
                i0=i0,
                i1=i1,
                j0=j0,
                j1=j1,
                k0=k0,
                k1=k1,
                hi0=max(0, i0 - halo),
                hi1=min(nx, i1 + halo),
                hj0=max(0, j0 - halo),
                hj1=min(ny, j1 + halo),
                hk0=max(0, k0 - halo),
                hk1=min(nz, k1 + halo),
                weight=actual_weight,
            )

        changed = any(
            clamped_prisms[n.node_id].core_bounds != current_prisms[n.node_id].core_bounds
            for n in nodes
        )
        summary = ", ".join(
            f"{n.node_id}:[{clamped_prisms[n.node_id].i0}:{clamped_prisms[n.node_id].i1},"
            f"{clamped_prisms[n.node_id].j0}:{clamped_prisms[n.node_id].j1}] ({self.smoothed_ms[n.node_id]:.1f}ms)"
            for n in nodes
        )
        return changed, clamped_prisms, f"Rebalanced (max dev {max_dev * 100:.1f}%) -> {summary}"


# ==============================================================================
# 4. In-Memory Rectangular Prism Subdomain Solver Routine
# ==============================================================================

class PrismSubdomainWorker:
    """
    Executes the 3D Two-Phase Navier-Stokes substep kernels on a halo-padded
    Rectangular Prism `[hi0:hi1, hj0:hj1, hk0:hk1]` Completely in RAM.
    Used by both Diskless Remote Clients (`HPCClusterClient`) and the Host's
    local worker (`host_as_client = true`).
    """

    def __init__(
        self,
        node_id: str,
        base_config: SimulationConfig3D,
        accelerator: HardwareAccelerator,
        global_shape: Tuple[int, int, int],
        domain_mm: Tuple[float, float, float],
    ):
        self.node_id = node_id
        self.base_config = base_config
        self.accelerator = accelerator
        self.global_nx, self.global_ny, self.global_nz = global_shape
        self.domain_x_mm, self.domain_y_mm, self.domain_z_mm = domain_mm
        self.dx = self.domain_x_mm / float(self.global_nx)
        self.dy = self.domain_y_mm / float(self.global_ny)
        self.dz = self.domain_z_mm / float(self.global_nz)

        # Full-domain static geometry arrays (received once during setup)
        self.solid_full = np.zeros(global_shape, dtype=np.int8)
        self.theta_full = np.ones(global_shape, dtype=np.float64)
        self.ax_full = np.ones(global_shape, dtype=np.float64)
        self.ay_full = np.ones(global_shape, dtype=np.float64)
        self.az_full = np.ones(global_shape, dtype=np.float64)

        # Compressor for Host -> Worker halo/state updates, and Worker -> Host core results
        self.in_compressor = DeltaFrameCompressor(
            eps=base_config.cluster.delta_quantize_eps,
            enabled=base_config.cluster.delta_compression,
        )
        self.out_compressor = DeltaFrameCompressor(
            eps=base_config.cluster.delta_quantize_eps,
            enabled=base_config.cluster.delta_compression,
        )

        # Cached working arrays for the current halo-padded prism
        self.current_halo_bounds: Optional[Tuple[int, int, int, int, int, int]] = None
        self.fields: Dict[str, np.ndarray] = {}

    def set_static_geometry(
        self,
        solid: np.ndarray,
        theta: np.ndarray,
        area_x: np.ndarray,
        area_y: np.ndarray,
        area_z: np.ndarray,
    ) -> None:
        self.solid_full = solid.astype(np.int8)
        self.theta_full = theta.astype(np.float64)
        self.ax_full = area_x.astype(np.float64)
        self.ay_full = area_y.astype(np.float64)
        self.az_full = area_z.astype(np.float64)

    def step_prism(
        self,
        prism: SubdomainPrism,
        halo_fields: Dict[str, np.ndarray],
        sim_time: float,
        dt: float,
        substeps: int,
        sink_active: bool,
    ) -> Dict[str, np.ndarray]:
        """
        Advance the assigned rectangular prism over `substeps` (each of duration `dt / substeps`)
        and return the updated core prism arrays (`u, v, w, p, alpha, smoke`).
        """
        hi0, hi1, hj0, hj1, hk0, hk1 = prism.halo_bounds
        sub_shape = prism.halo_shape
        snx, sny, snz = sub_shape

        # Reuse persistent prism scratch buffers across frames when shape is unchanged
        scratch = getattr(self, "_scratch_bufs", None)
        if scratch is None or getattr(self, "_scratch_shape", None) != sub_shape:
            scratch = {
                "u": np.empty(sub_shape, dtype=np.float64),
                "v": np.empty(sub_shape, dtype=np.float64),
                "w": np.empty(sub_shape, dtype=np.float64),
                "p": np.empty(sub_shape, dtype=np.float64),
                "alpha": np.empty(sub_shape, dtype=np.float64),
                "smoke": np.empty(sub_shape, dtype=np.float64),
                "u_tmp": np.empty(sub_shape, dtype=np.float64),
                "v_tmp": np.empty(sub_shape, dtype=np.float64),
                "w_tmp": np.empty(sub_shape, dtype=np.float64),
                "alpha_tmp": np.empty(sub_shape, dtype=np.float64),
                "smoke_tmp": np.empty(sub_shape, dtype=np.float64),
                "div": np.empty(sub_shape, dtype=np.float64),
                "omega_mag": np.empty(sub_shape, dtype=np.float64),
                "rho": np.full(sub_shape, AIR_30C.density_g_mm3, dtype=np.float64),
                "nu": np.full(sub_shape, AIR_30C.kinematic_viscosity_mm2_s, dtype=np.float64),
                "solid_sub": np.empty(sub_shape, dtype=np.int8),
                "mules_fx": None,
                "mules_fy": None,
                "mules_fz": None,
            }
            self._scratch_bufs = scratch
            self._scratch_shape = sub_shape

        u, v, w = scratch["u"], scratch["v"], scratch["w"]
        p, alpha, smoke = scratch["p"], scratch["alpha"], scratch["smoke"]
        u_tmp, v_tmp, w_tmp = scratch["u_tmp"], scratch["v_tmp"], scratch["w_tmp"]
        alpha_tmp, smoke_tmp = scratch["alpha_tmp"], scratch["smoke_tmp"]
        div, omega_mag, rho, nu = scratch["div"], scratch["omega_mag"], scratch["rho"], scratch["nu"]
        solid_sub = scratch["solid_sub"]

        np.copyto(u, halo_fields["u"])
        np.copyto(v, halo_fields["v"])
        np.copyto(w, halo_fields["w"])
        np.copyto(p, halo_fields["p"])
        np.copyto(alpha, halo_fields["alpha"])
        np.copyto(smoke, halo_fields["smoke"])
        stl_mask_sub = self.solid_full[hi0:hi1, hj0:hj1, hk0:hk1]
        np.copyto(solid_sub, stl_mask_sub)
        theta_sub = self.theta_full[hi0:hi1, hj0:hj1, hk0:hk1]
        ax_sub = self.ax_full[hi0:hi1, hj0:hj1, hk0:hk1]
        ay_sub = self.ay_full[hi0:hi1, hj0:hj1, hk0:hk1]
        az_sub = self.az_full[hi0:hi1, hj0:hj1, hk0:hk1]

        # Build local subdomain config for pressure projection on the prism
        bc_global = self.base_config.box_boundaries
        local_bc = BoxBoundaryConfig(
            left=bc_global.left if hi0 == 0 else False,
            right=bc_global.right if hi1 == self.global_nx else False,
            front=bc_global.front if hj0 == 0 else False,
            back=bc_global.back if hj1 == self.global_ny else False,
            bottom=bc_global.bottom if hk0 == 0 else False,
            top=bc_global.top if hk1 == self.global_nz else False,
        )

        vof_scheme = str(getattr(self.base_config, "vof_scheme", "semi_lagrangian")).strip().lower()
        sub_cfg = SimulationConfig3D(
            domain_x_mm=snx * self.dx,
            domain_y_mm=sny * self.dy,
            domain_z_mm=snz * self.dz,
            nx=snx,
            ny=sny,
            nz=snz,
            embedded_boundary=self.base_config.embedded_boundary,
            pressure_iterations=self.base_config.pressure_iterations,
            pressure_solver=str(getattr(self.base_config, "pressure_solver", "sor")),
            vof_scheme=vof_scheme,
            sor_omega=self.base_config.sor_omega,
            vorticity_confinement=self.base_config.vorticity_confinement,
            box_boundaries=local_bc,
            backend=self.accelerator.backend_type,
            vulkan_tdr_chunking=self.base_config.vulkan_tdr_chunking,
            vulkan_tdr_max_iters_per_submit=self.base_config.vulkan_tdr_max_iters_per_submit,
            vulkan_tdr_z_slab_size=self.base_config.vulkan_tdr_z_slab_size,
        )

        # Global sink position translated into local prism coordinates
        sink_x_local = (self.base_config.sink.rel_x * self.domain_x_mm) - (hi0 * self.dx)
        sink_y_local = (self.base_config.sink.rel_y * self.domain_y_mm) - (hj0 * self.dy)
        sink_z_local = (self.base_config.sink.rel_z * self.domain_z_mm) - (hk0 * self.dz)
        nozzle_r = self.base_config.sink.nozzle_radius_mm
        sink_overlaps = (
            (-nozzle_r <= sink_x_local <= snx * self.dx + nozzle_r)
            and (-nozzle_r <= sink_y_local <= sny * self.dy + nozzle_r)
            and (0.0 <= sink_z_local <= snz * self.dz)
        )

        sub_dt = dt / float(max(1, substeps))
        wind_id = (
            0 if self.base_config.wind_mode == WindMode.NO_WIND
            else (1 if self.base_config.wind_mode == WindMode.LAMINAR else 2)
        )
        inflow_left = (hi0 == 0) and (not local_bc.left) and (wind_id != 0)
        near_floor_max_k = (
            0 if self.base_config.near_floor_height_mm <= 0.0
            else max(2, int(round(self.base_config.near_floor_height_mm / self.dz)))
        )

        t_cur = sim_time
        for _ in range(max(1, substeps)):
            np.bitwise_or(solid_sub, stl_mask_sub, out=solid_sub)
            update_mixture_properties_3d_cpu(
                alpha,
                solid_sub,
                rho,
                nu,
                WATER_30C.density_g_mm3,
                AIR_30C.density_g_mm3,
                WATER_30C.kinematic_viscosity_mm2_s,
                AIR_30C.kinematic_viscosity_mm2_s,
            )

            apply_body_and_surface_forces_3d_cpu(
                u,
                v,
                w,
                alpha,
                solid_sub,
                self.base_config.gravity_x_mm_s2,
                self.base_config.gravity_y_mm_s2,
                self.base_config.gravity_z_mm_s2,
                WATER_30C.surface_tension_g_s2,
                WATER_30C.density_g_mm3,
                AIR_30C.density_g_mm3,
                self.dx,
                self.dy,
                self.dz,
                sub_dt,
            )

            compute_vorticity_confinement_3d_cpu(
                u,
                v,
                w,
                omega_mag,
                solid_sub,
                self.base_config.vorticity_confinement,
                self.dx,
                self.dy,
                self.dz,
                sub_dt,
                u_tmp,
                v_tmp,
                w_tmp,
            )

            diffuse_velocity_3d_cpu(
                u, v, w, u_tmp, v_tmp, w_tmp, nu, solid_sub, self.dx, self.dy, self.dz, sub_dt
            )
            u, u_tmp = u_tmp, u
            v, v_tmp = v_tmp, v
            w, w_tmp = w_tmp, w

            advect_velocity_3d_cpu(
                u,
                v,
                w,
                u_tmp,
                v_tmp,
                w_tmp,
                solid_sub,
                self.dx,
                self.dy,
                self.dz,
                sub_dt,
                local_bc.left,
                local_bc.right,
                local_bc.front,
                local_bc.back,
                local_bc.bottom,
                local_bc.top,
            )
            u, u_tmp = u_tmp, u
            v, v_tmp = v_tmp, v
            w, w_tmp = w_tmp, w

            jet_w = 0.0
            if sink_active and sink_overlaps:
                _, jet_w = inject_permanent_sink_3d_cpu(
                    alpha,
                    u,
                    v,
                    w,
                    solid_sub,
                    sink_x_local,
                    sink_y_local,
                    sink_z_local,
                    nozzle_r,
                    self.base_config.sink.flow_rate_ml_s,
                    self.dx,
                    self.dy,
                    self.dz,
                    sub_dt,
                )

            self.accelerator.solve_pressure_and_project_3d(
                u,
                v,
                w,
                p,
                div,
                solid_sub,
                sub_cfg,
                inflow_left,
                theta_sub,
                ax_sub,
                ay_sub,
                az_sub,
            )

            if sink_overlaps and jet_w < -1e-6:
                enforce_sink_jet_and_surface_deflection_3d_cpu(
                    u,
                    v,
                    w,
                    alpha,
                    solid_sub,
                    sink_x_local,
                    sink_y_local,
                    sink_z_local,
                    nozzle_r,
                    jet_w,
                    self.dx,
                    self.dy,
                    self.dz,
                )

            if inflow_left:
                apply_box_boundaries_and_measure_outflow_3d_cpu(
                    u, v, w, alpha, smoke, solid_sub,
                    local_bc.left, local_bc.right, local_bc.front,
                    local_bc.back, local_bc.bottom, local_bc.top,
                    wind_id, self.base_config.wind_speed_mm_s,
                    self.base_config.turbulence_intensity, self.base_config.turbulence_freq_hz,
                    t_cur, near_floor_max_k, self.dx, self.dy, self.dz, sub_dt,
                )
                np.bitwise_or(solid_sub, stl_mask_sub, out=solid_sub)
            else:
                np.clip(u, -4500.0, 4500.0, out=u)
                np.clip(v, -4500.0, 4500.0, out=v)
                np.clip(w, -4500.0, 4500.0, out=w)

            if vof_scheme == "mules":
                if scratch["mules_fx"] is None:
                    scratch["mules_fx"] = np.empty(sub_shape, dtype=np.float64)
                    scratch["mules_fy"] = np.empty(sub_shape, dtype=np.float64)
                    scratch["mules_fz"] = np.empty(sub_shape, dtype=np.float64)
                advect_vof_mules_3d_cpu(
                    alpha, alpha_tmp, u, v, w, solid_sub,
                    self.dx, self.dy, self.dz, sub_dt,
                    local_bc.left, local_bc.right, local_bc.front,
                    local_bc.back, local_bc.bottom, local_bc.top,
                    0.50, scratch["mules_fx"], scratch["mules_fy"], scratch["mules_fz"],
                )
            else:
                advect_field_3d_cpu(
                    alpha,
                    alpha_tmp,
                    u,
                    v,
                    w,
                    solid_sub,
                    self.dx,
                    self.dy,
                    self.dz,
                    sub_dt,
                    True,
                    local_bc.left,
                    local_bc.right,
                    local_bc.front,
                    local_bc.back,
                    local_bc.bottom,
                    local_bc.top,
                )
            alpha, alpha_tmp = alpha_tmp, alpha

            if wind_id != 0:
                advect_field_3d_cpu(
                    smoke,
                    smoke_tmp,
                    u,
                    v,
                    w,
                    solid_sub,
                    self.dx,
                    self.dy,
                    self.dz,
                    sub_dt,
                    False,
                    local_bc.left,
                    local_bc.right,
                    local_bc.front,
                    local_bc.back,
                    local_bc.bottom,
                    local_bc.top,
                )
                np.multiply(smoke_tmp, 0.992, out=smoke)
            t_cur += sub_dt

        compute_field_stats_and_sanitize_3d_cpu(alpha, u, v, w, p, smoke, solid_sub, None)

        # Save swapped buffer references back to scratch cache
        scratch["u"], scratch["u_tmp"] = u, u_tmp
        scratch["v"], scratch["v_tmp"] = v, v_tmp
        scratch["w"], scratch["w_tmp"] = w, w_tmp
        scratch["alpha"], scratch["alpha_tmp"] = alpha, alpha_tmp

        # Extract owned core prism slice relative to halo origin
        ci0, ci1 = prism.i0 - hi0, prism.i1 - hi0
        cj0, cj1 = prism.j0 - hj0, prism.j1 - hj0
        ck0, ck1 = prism.k0 - hk0, prism.k1 - hk0

        return {
            "u": u[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "v": v[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "w": w[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "p": p[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "alpha": alpha[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
            "smoke": smoke[ci0:ci1, cj0:cj1, ck0:ck1].copy(),
        }


# ==============================================================================
# 5. Legacy In-Program Client Moved -> `deprecated/legacy_cluster_client.py`
#    All active cluster client connections are handled by `client/client.py`.
# ==============================================================================


# ==============================================================================
# 6. Fault-Tolerant HPC Cluster Host / Server (`HPCClusterHost`)
# ==============================================================================

@dataclass
class ConnectedClientSession:
    """State for an active remote client connected to the Host."""
    profile: NodeCalibrationProfile
    sock: socket.socket
    addr: Tuple[str, int]
    host_to_client_compressor: DeltaFrameCompressor
    client_to_host_compressor: DeltaFrameCompressor
    alive: bool = True
    synced_frames: int = 0
    active_backend: str = "auto"
    last_step_ms: float = 0.0
    rendered_frames: int = 0
    sock_lock: threading.Lock = field(default_factory=threading.Lock)


class HPCClusterHost:
    """
    Orchestrates the Distributed 3D Two-Phase Navier-Stokes Simulation across:
      - Remote Diskless Clients connected over Private IPv4 / mDNS (`fluid-hpc.local:54321`)
      - An optional Local Host Worker (`host_as_client = true`) with a stricter safety
        factor (`host_safety_factor = 0.65`) so the Host stays responsive.

    Includes:
      - Rectangular Prism Domain Decomposition proportional to calibrated VUPS
      - Delta Compression after the 1st frame
      - Locality-Preserving Dynamic Rebalancing when any node under/over-performs
      - Start-of-step Checkpointing & Automatic Crash/Timeout Failover
      - Real-time Estimated Finish Time (ETA) logging
    """

    def __init__(
        self,
        config: SimulationConfig3D,
        stl_path: Optional[str | Path] = None,
        stl_scale_to_mm: float = 1.0,
        sink_off_after_s: Optional[float] = None,
        num_threads: Optional[int] = None,
        renderer_config_path: str | Path = "renderer.toml",
        renderer_type: Optional[str] = None,
        auto_confirm: bool = False,
        config_path: str | Path = "config.toml",
        resume: bool = False,
        extend_frames: int = 0,
        extend_seconds: float = 0.0,
    ):
        self.config = config
        self.stl_path = resolve_stl_path(stl_path)
        self.stl_scale_to_mm = stl_scale_to_mm
        self.sink_off_after_s = (
            sink_off_after_s if (sink_off_after_s and sink_off_after_s > 0.0) else None
        )
        self.num_threads = num_threads
        self.renderer_config_path = Path(renderer_config_path)
        self.renderer_type = renderer_type
        self.auto_confirm = bool(auto_confirm)
        self.config_path = Path(config_path)
        self.resume = bool(resume)
        self.extend_frames = max(0, int(extend_frames))
        self.extend_seconds = max(0.0, float(extend_seconds))

        self.logger = SimulationLogger(config.output_dir, log_filename="simulation.log")

        # Reserve CPU threads for host orchestration when host_as_client is active
        total_cores = os.cpu_count() or 4
        if config.cluster.host_as_client:
            worker_threads = max(
                1, int(round((num_threads or total_cores) * config.cluster.host_safety_factor))
            )
        else:
            worker_threads = num_threads or total_cores

        self.accelerator = create_accelerator(
            config.backend,
            num_threads=worker_threads,
            hardware_mode=config.hardware_mode,
            deprecated_backend=config.deprecated_backend,
            hybrid_gpu_fraction=getattr(config, "hybrid_gpu_fraction", 0.50),
            hybrid_auto_balance=getattr(config, "hybrid_auto_balance", True),
        )

        self.solver: Optional[TwoPhaseNavierStokesSolver3D] = None
        self.recorder = SimulationStateRecorder(
            output_dir=self.config.output_dir,
            logger=self.logger,
            storage_cfg=self.config.storage,
        )

        self.local_ip = detect_local_private_ipv4()
        self.discovery = NetworkDiscoveryManager(
            host_ip=self.local_ip,
            port=self.config.cluster.port,
            discovery_port=self.config.cluster.discovery_port,
            mdns_hostname=self.config.cluster.default_host,
            enable_mdns=self.config.cluster.enable_mdns,
        )

        self.clients: Dict[str, ConnectedClientSession] = {}
        self._pending_clients: Dict[str, ConnectedClientSession] = {}
        self._clients_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stop_accept_event = threading.Event()
        self._bg_accept_thread: Optional[threading.Thread] = None
        self._geometry_ready = False
        self._cached_geom_header: Optional[Dict[str, Any]] = None
        self._cached_geom_payload: Optional[bytes] = None

        self.host_profile: Optional[NodeCalibrationProfile] = None
        self.host_worker: Optional[PrismSubdomainWorker] = None
        self.rebalancer = LocalityPreservingRebalancer(
            threshold=self.config.cluster.rebalance_threshold,
            max_shift_voxels=self.config.cluster.max_boundary_shift_voxels,
        )
        self.total_wire_bytes_sent = 0
        self.total_wire_bytes_recv = 0
        self.total_raw_bytes_equivalent = 0
        self.reprocessed_packets = 0
        self.reconnected_clients_count = 0

        # Host GUI Dashboard & Remote Per-Client Backend Control
        self.dashboard: Any = None
        self._sim_running_phase = False
        self._render_running_phase = False
        self._pending_backend_switches: Dict[str, str] = {}
        self._current_prisms: Dict[str, SubdomainPrism] = {}
        self._host_last_step_ms: float = 0.0
        self._host_rendered_frames: int = 0
        self._dashboard_voxel_override: Optional[float] = None
        if getattr(self.config.cluster, "dashboard_enabled", True):
            try:
                from host_dashboard import HostDashboardServer

                self.dashboard = HostDashboardServer(
                    port=int(getattr(self.config.cluster, "dashboard_port", 8080)),
                    host_bind="127.0.0.1",
                    host_ip_display=self.local_ip,
                    cluster_port=self.config.cluster.port,
                    mdns_host=self.config.cluster.default_host,
                    mode="cluster",
                    on_set_backend=self.request_client_backend,
                    on_disconnect_client=self._dashboard_disconnect_client,
                    on_set_voxel=self._dashboard_set_voxel,
                    on_start=self._dashboard_confirm_start,
                    on_stop=self._dashboard_request_stop,
                    state_provider=self._dashboard_state_provider,
                )
                dash_url = self.dashboard.start(open_browser=False)
                self.logger.info(
                    f"[HPC Dashboard] Host GUI Dashboard running at {dash_url} (localhost)"
                )
            except Exception as d_exc:
                self.logger.warning(f"[HPC Dashboard] Could not start browser dashboard: {d_exc}")
                self.dashboard = None

    @staticmethod
    def _format_prism_label(p: Optional[SubdomainPrism], grid_nx: int = 0, grid_ny: int = 0) -> str:
        if p is None:
            return "--"
        if grid_ny > grid_nx and (p.j1 - p.j0) < grid_ny:
            return f"Y[{p.j0}:{p.j1}]"
        return f"X[{p.i0}:{p.i1}]"

    @staticmethod
    def _sanitize_client_profile(raw: Dict[str, Any]) -> NodeCalibrationProfile:
        if not isinstance(raw, dict):
            raise ValueError("CLIENT_HELLO profile must be a dict")
        def _safe_float(key: str, default: float, lo: float, hi: float) -> float:
            val = float(raw.get(key, default))
            if not math.isfinite(val):
                return default
            return min(hi, max(lo, val))

        node_id = str(raw.get("node_id", "client"))[:128].strip() or "client"
        hostname = str(raw.get("hostname", "unknown"))[:128]
        os_name = str(raw.get("os_name", "unknown"))[:128]
        backend = str(raw.get("backend", "CPU"))[:256]
        threads = max(1, min(512, int(raw.get("threads", 1))))
        raw_vups = _safe_float("raw_vups", 1e5, 1e3, 1e12)
        eff_vups = _safe_float("effective_vups", raw_vups, 1e3, 1e12)
        avail_ram = _safe_float("available_ram_mb", 4096.0, 64.0, 1e7)
        safety_f = _safe_float("safety_factor", 0.85, 0.1, 1.0)
        return NodeCalibrationProfile(
            node_id=node_id,
            hostname=hostname,
            os_name=os_name,
            backend=backend,
            threads=threads,
            raw_vups=raw_vups,
            effective_vups=eff_vups,
            available_ram_mb=avail_ram,
            safety_factor=safety_f,
            is_host_worker=False,
            tdr_chunking_enabled=bool(raw.get("tdr_chunking_enabled", False)),
        )

    def _dashboard_state_provider(self) -> Dict[str, Any]:
        gnx = self.solver.nx if self.solver is not None else 0
        gny = self.solver.ny if self.solver is not None else 0
        nodes_info: List[Dict[str, Any]] = []
        if self.host_profile is not None:
            hp = self._current_prisms.get(self.host_profile.node_id)
            nodes_info.append(
                {
                    "node_id": self.host_profile.node_id,
                    "ip": self.local_ip,
                    "os_name": self.host_profile.os_name,
                    "cpu_cores": self.host_profile.threads,
                    "accelerator": self.host_profile.backend,
                    "active_backend": self.accelerator.backend_type.value,
                    "vups": self.host_profile.effective_vups,
                    "prism": self._format_prism_label(hp, gnx, gny),
                    "last_ms": self._host_last_step_ms,
                    "rendered_frames": self._host_rendered_frames,
                    "is_host": True,
                }
            )
        with self._clients_lock:
            for nid, sess in self.clients.items():
                if not sess.alive:
                    continue
                cp = self._current_prisms.get(nid)
                nodes_info.append(
                    {
                        "node_id": nid,
                        "ip": f"{sess.addr[0]}:{sess.addr[1]}",
                        "os_name": sess.profile.os_name,
                        "cpu_cores": sess.profile.threads,
                        "accelerator": sess.profile.backend,
                        "active_backend": sess.active_backend,
                        "vups": sess.profile.effective_vups,
                        "prism": self._format_prism_label(cp, gnx, gny),
                        "last_ms": sess.last_step_ms,
                        "rendered_frames": sess.rendered_frames,
                        "is_host": False,
                    }
                )
        with self._stats_lock:
            wire_b = self.total_wire_bytes_sent + self.total_wire_bytes_recv
            raw_b = self.total_raw_bytes_equivalent
        saved_pct = (1.0 - (wire_b / raw_b)) * 100.0 if raw_b > 0 else None
        return {
            "nodes": nodes_info,
            "delta_saved_pct": saved_pct,
            "voxel_size_mm": round(float(self.config.voxel_size_mm), 4),
            "vof_scheme": str(getattr(self.config, "vof_scheme", "semi_lagrangian")),
        }

    def _dashboard_set_voxel(self, voxel_mm: float) -> Dict[str, Any]:
        if voxel_mm < 0.05 or voxel_mm > 50.0:
            return {"ok": False, "message": "Voxel size must be between 0.05 and 50.0 mm"}
        self._dashboard_voxel_override = float(voxel_mm)
        self.config.voxel_size_mm = float(voxel_mm)
        return {"ok": True, "message": f"Voxel size updated to {voxel_mm:.4f} mm"}

    def _dashboard_confirm_start(self) -> Dict[str, Any]:
        return {"ok": True, "message": "Simulation start confirmed!"}

    def _dashboard_request_stop(self) -> Dict[str, Any]:
        self.logger.warning("[HPC Dashboard] Graceful stop requested by Host operator...")
        return {"ok": True, "message": "Graceful stop requested (saving checkpoint)..."}

    def _dashboard_disconnect_client(self, node_id: str) -> Dict[str, Any]:
        with self._clients_lock:
            sess = self.clients.get(node_id)
        if sess is None or not sess.alive:
            return {"ok": False, "message": f"Client '{node_id}' not found"}
        try:
            with sess.sock_lock:
                send_framed_message(sess.sock, {"type": "SHUTDOWN"})
        except Exception:
            pass
        self._mark_client_dead(node_id)
        self.logger.info(f"[HPC Dashboard] Disconnected client '{node_id}'.")
        return {"ok": True, "message": f"Disconnected client '{node_id}'"}

    def _apply_backend_to_session(self, nid: str, sess: ConnectedClientSession, backend: str) -> Dict[str, Any]:
        """Send SET_BACKEND directly over an idle client socket and update its profile."""
        req = str(backend).strip().lower()
        if req not in ("auto", "cpu", "vulkan", "hybrid"):
            return {"ok": False, "message": f"Invalid backend '{backend}'"}
        try:
            with sess.sock_lock:
                old_to = sess.sock.gettimeout()
                sess.sock.settimeout(max(30.0, self.config.cluster.step_timeout_s))
                try:
                    send_framed_message(sess.sock, {"type": "SET_BACKEND", "backend": req})
                    resp_hdr, _, _ = recv_framed_message(sess.sock)
                finally:
                    sess.sock.settimeout(old_to)
            if resp_hdr.get("type") == "SET_BACKEND_ACK" and resp_hdr.get("ok"):
                sess.active_backend = str(resp_hdr.get("active_backend", req))
                sess.profile.backend = str(resp_hdr.get("accelerator", sess.profile.backend))
                sess.profile.effective_vups = float(resp_hdr.get("vups", sess.profile.effective_vups))
                sess.profile.tdr_chunking_enabled = bool(
                    resp_hdr.get("tdr_chunking_enabled", sess.profile.tdr_chunking_enabled)
                )
                fb = bool(resp_hdr.get("fallback_used", False))
                msg = (
                    f"Client '{nid}' switched to '{sess.active_backend}' "
                    f"(VUPS={sess.profile.effective_vups / 1e6:.2f}M"
                    + (", GPU unavailable -> CPU fallback)" if fb else ")")
                )
                self.logger.info(f"[HPC Backend Control] {msg}")
                return {
                    "ok": True,
                    "node_id": nid,
                    "active_backend": sess.active_backend,
                    "fallback_used": fb,
                    "vups": sess.profile.effective_vups,
                    "message": msg,
                }
            return {"ok": False, "message": f"Client '{nid}' failed to switch backend: {resp_hdr.get('error', 'unknown')}"}
        except Exception as exc:
            return {"ok": False, "message": f"Failed to send SET_BACKEND to '{nid}': {exc}"}

    def request_client_backend(self, node_id: str, backend: str) -> Dict[str, Any]:
        """
        Host API (used by CLI & Browser GUI Dashboard) to specify the compute backend
        (`auto`, `cpu`, `vulkan`, `hybrid`) for a single client or `__all__` clients.
        If simulation is actively stepping, queues the switch cleanly for the next frame boundary.
        """
        req = str(backend).strip().lower()
        if req not in ("auto", "cpu", "vulkan", "hybrid"):
            return {"ok": False, "message": f"Unsupported backend '{backend}'"}

        if node_id == "__all__":
            self.config.cluster.client_backend = req
            with self._clients_lock:
                targets = [nid for nid, s in self.clients.items() if s.alive]
            if not targets:
                return {"ok": True, "message": f"Default backend for future clients set to '{req}'"}
            results = [self.request_client_backend(nid, req) for nid in targets]
            ok_cnt = sum(1 for r in results if r.get("ok"))
            return {"ok": ok_cnt > 0, "message": f"Applied '{req}' to {ok_cnt}/{len(targets)} client(s)", "results": results}

        with self._clients_lock:
            sess = self.clients.get(node_id)
        if sess is None or not sess.alive:
            return {"ok": False, "message": f"Client '{node_id}' is not connected"}

        if self._sim_running_phase or self._render_running_phase:
            with self._clients_lock:
                self._pending_backend_switches[node_id] = req
            return {"ok": True, "queued": True, "message": f"Queued backend switch '{req}' for '{node_id}' at next frame boundary"}

        return self._apply_backend_to_session(node_id, sess, req)

    def _calibrate_host_worker(self) -> NodeCalibrationProfile:
        """
        Calibrate the Host's own compute capability and scale its effective VUPS
        by `host_safety_factor` (e.g. 0.65 vs 0.85 on clients) so the Host takes a
        conservatively sized rectangular prism and never starves server coordination.
        """
        from calibrate import MicroBenchmarker, SystemResourceDetector

        hw = SystemResourceDetector.inspect(
            accelerator=self.accelerator,
            output_dir=self.config.output_dir,
            ram_safety_fraction=self.config.cluster.host_ram_limit_fraction,
            storage_safety_fraction=0.50,
        )
        bench = MicroBenchmarker.run(
            accelerator=self.accelerator,
            base_config=self.config,
            stl_path=None,
            bench_dim=32,
            warmup_substeps=1,
            timed_substeps=4,
        )
        raw_eff_vups = bench.effective_vups(self.config.pressure_iterations)
        # Apply stricter safety factor relative to standard 0.85 client factor
        safety_ratio = float(self.config.cluster.host_safety_factor) / 0.85
        scaled_vups = raw_eff_vups * safety_ratio

        return NodeCalibrationProfile(
            node_id="host-local",
            hostname=socket.gethostname(),
            os_name=f"{hw.os_name} {hw.os_release}",
            backend=self.accelerator.device_summary(),
            threads=self.accelerator.active_cpu_threads,
            raw_vups=bench.vups_raw,
            effective_vups=scaled_vups,
            available_ram_mb=hw.ram_budget_gb * 1024.0,
            safety_factor=self.config.cluster.host_safety_factor,
            is_host_worker=True,
            tdr_chunking_enabled=False,
        )

    def _accept_clients(self, server_sock: socket.socket) -> None:
        """Wait for up to `min_clients` (or `join_timeout_s`) to connect and report calibration."""
        min_c = max(0, int(self.config.cluster.min_clients))
        timeout_s = max(0.5, float(self.config.cluster.join_timeout_s))
        deadline = time.perf_counter() + timeout_s

        self.logger.info(
            f"[HPC Host] Listening on {self.local_ip}:{self.config.cluster.port} "
            f"(mDNS: '{self.config.cluster.default_host}:{self.config.cluster.port}') | "
            f"Waiting up to {timeout_s:.1f}s for >= {min_c} client(s)..."
        )

        while time.perf_counter() < deadline:
            if self.dashboard is not None:
                if self.dashboard.stop_requested.is_set() or self.dashboard.start_confirmed.is_set():
                    break
            with self._clients_lock:
                cur_n = len(self.clients)
            if min_c > 0 and cur_n >= min_c:
                # Give 0.3s grace window for any simultaneous extra client connections
                server_sock.settimeout(0.3)
            else:
                server_sock.settimeout(max(0.2, min(0.5, deadline - time.perf_counter())))

            try:
                conn, addr = server_sock.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(min(5.0, max(2.0, self.config.cluster.step_timeout_s)))
                hdr, _, _ = recv_framed_message(conn)
                if hdr.get("type") == "CLIENT_HELLO":
                    prof = self._sanitize_client_profile(hdr.get("profile", {}))
                    conn.settimeout(self.config.cluster.step_timeout_s)
                    session = ConnectedClientSession(
                        profile=prof,
                        sock=conn,
                        addr=addr,
                        host_to_client_compressor=DeltaFrameCompressor(
                            eps=self.config.cluster.delta_quantize_eps,
                            enabled=self.config.cluster.delta_compression,
                        ),
                        client_to_host_compressor=DeltaFrameCompressor(
                            eps=self.config.cluster.delta_quantize_eps,
                            enabled=self.config.cluster.delta_compression,
                        ),
                    )
                    with self._clients_lock:
                        if prof.node_id in self.clients:
                            prof.node_id = f"{prof.node_id}-{len(self.clients) + 1}"
                        self.clients[prof.node_id] = session
                        cur_n = len(self.clients)
                    self.logger.info(
                        f"[HPC Host] Client Joined: '{prof.node_id}' from {addr[0]}:{addr[1]} "
                        f"({prof.os_name} | {prof.backend} | VUPS={prof.effective_vups:,.0f} | "
                        f"TDR_Chunks={prof.tdr_chunking_enabled})"
                    )
                    # Auto-apply Host-specified client backend if configured (!= "auto")
                    desired_be = str(getattr(self.config.cluster, "client_backend", "auto")).strip().lower()
                    if desired_be in ("cpu", "vulkan", "hybrid"):
                        self._apply_backend_to_session(prof.node_id, session, desired_be)
                else:
                    conn.close()
            except socket.timeout:
                with self._clients_lock:
                    cur_n = len(self.clients)
                if min_c > 0 and cur_n >= min_c:
                    break
                continue
            except Exception as exc:
                self.logger.warning(f"[HPC Host] Rejected invalid client handshake: {exc}")

    def _build_sim_config_dict(self) -> Dict[str, Any]:
        """Serialize the complete simulation configuration so diskless clients need zero files."""
        bc = self.config.box_boundaries
        return {
            "embedded_boundary": bool(self.config.embedded_boundary),
            "pressure_iterations": int(self.config.pressure_iterations),
            "pressure_solver": str(getattr(self.config, "pressure_solver", "sor")),
            "vof_scheme": str(getattr(self.config, "vof_scheme", "semi_lagrangian")),
            "sor_omega": float(self.config.sor_omega),
            "vorticity_confinement": float(self.config.vorticity_confinement),
            "gravity_mm_s2": [
                float(self.config.gravity_x_mm_s2),
                float(self.config.gravity_y_mm_s2),
                float(self.config.gravity_z_mm_s2),
            ],
            "box_boundaries": {
                "left": bool(bc.left),
                "right": bool(bc.right),
                "front": bool(bc.front),
                "back": bool(bc.back),
                "bottom": bool(bc.bottom),
                "top": bool(bc.top),
            },
            "wind_mode": self.config.wind_mode.value,
            "wind_speed_mm_s": float(self.config.wind_speed_mm_s),
            "turbulence_intensity": float(self.config.turbulence_intensity),
            "turbulence_freq_hz": float(self.config.turbulence_freq_hz),
            "near_floor_height_mm": float(self.config.near_floor_height_mm),
            "sink": {
                "enabled": bool(self.config.sink.enabled),
                "flow_rate_ml_s": float(self.config.sink.flow_rate_ml_s),
                "nozzle_radius_mm": float(self.config.sink.nozzle_radius_mm),
                "rel_x": float(self.config.sink.rel_x),
                "rel_y": float(self.config.sink.rel_y),
                "rel_z": float(self.config.sink.rel_z),
            },
            "delta_compression": bool(self.config.cluster.delta_compression),
            "delta_quantize_eps": float(self.config.cluster.delta_quantize_eps),
            "vulkan_tdr_chunking": self.config.vulkan_tdr_chunking,
            "vulkan_tdr_max_iters_per_submit": int(self.config.vulkan_tdr_max_iters_per_submit),
            "vulkan_tdr_z_slab_size": int(self.config.vulkan_tdr_z_slab_size),
        }

    def _prepare_cached_geometry_packet(self) -> None:
        """Build and cache the compressed static geometry + full config packet once."""
        assert self.solver is not None
        grid_shape = (self.solver.nx, self.solver.ny, self.solver.nz)
        domain_mm = (
            self.config.domain_x_mm,
            self.config.domain_y_mm,
            self.config.domain_z_mm,
        )
        solid_b = np.ascontiguousarray(self.solver.solid, dtype=np.int8).tobytes()
        theta_b = np.ascontiguousarray(self.solver.theta, dtype=np.float16).tobytes()
        ax_b = np.ascontiguousarray(self.solver.area_x, dtype=np.float16).tobytes()
        ay_b = np.ascontiguousarray(self.solver.area_y, dtype=np.float16).tobytes()
        az_b = np.ascontiguousarray(self.solver.area_z, dtype=np.float16).tobytes()
        self._cached_geom_payload = zlib.compress(solid_b + theta_b + ax_b + ay_b + az_b, level=1)
        self._cached_geom_header = {
            "type": "INIT_GEOMETRY",
            "grid_shape": list(grid_shape),
            "domain_mm": list(domain_mm),
            "embedded_boundary": self.config.embedded_boundary,
            "pressure_iterations": self.config.pressure_iterations,
            "sor_omega": self.config.sor_omega,
            "vorticity_confinement": self.config.vorticity_confinement,
            "sim_config": self._build_sim_config_dict(),
        }
        self._geometry_ready = True

    def _send_geometry_to_client(self, nid: str, sess: ConnectedClientSession) -> bool:
        """Send INIT_GEOMETRY + full sim_config to a client with corruption NACK retries."""
        assert self._cached_geom_header is not None and self._cached_geom_payload is not None
        max_retries = max(1, int(self.config.cluster.max_task_retries))
        for attempt in range(1, max_retries + 1):
            try:
                with sess.sock_lock:
                    w_sent = send_framed_message(
                        sess.sock, self._cached_geom_header, self._cached_geom_payload
                    )
                    hdr, _, w_recv = recv_framed_message(sess.sock)
                with self._stats_lock:
                    self.total_wire_bytes_sent += w_sent
                    self.total_wire_bytes_recv += w_recv
                msg_t = hdr.get("type", "")
                if msg_t == "GEOMETRY_ACK":
                    return True
                if msg_t == "NACK_CORRUPT":
                    with self._stats_lock:
                        self.reprocessed_packets += 1
                    self.logger.warning(
                        f"[HPC Integrity] Client '{nid}' reported corrupted INIT_GEOMETRY "
                        f"({hdr.get('reason', 'checksum')}); resending (attempt {attempt}/{max_retries})..."
                    )
                    continue
                return False
            except PacketCorruptionError as exc:
                with self._stats_lock:
                    self.reprocessed_packets += 1
                self.logger.warning(
                    f"[HPC Integrity] Corrupted GEOMETRY_ACK from '{nid}' ({exc}); retrying..."
                )
            except Exception as exc:
                self.logger.warning(f"[HPC Host] Client '{nid}' failed geometry sync: {exc}")
                return False
        return False

    def _broadcast_static_geometry(self) -> None:
        """Send compressed static 3D STL geometry & full config to all connected clients."""
        self._prepare_cached_geometry_packet()
        dead_ids: List[str] = []
        with self._clients_lock:
            items = list(self.clients.items())
        for nid, sess in items:
            if not self._send_geometry_to_client(nid, sess):
                dead_ids.append(nid)
        for nid in dead_ids:
            self._mark_client_dead(nid)

    def _background_accept_loop(self, server_sock: socket.socket) -> None:
        """
        Continuously accept reconnecting or newly joining clients while the simulation
        is running, sync their geometry/config in the background, and queue them for
        seamless integration at the next frame boundary.
        """
        while not self._stop_accept_event.is_set():
            try:
                server_sock.settimeout(0.5)
                conn, addr = server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(min(5.0, max(2.0, self.config.cluster.step_timeout_s)))
                hdr, _, _ = recv_framed_message(conn)
                if hdr.get("type") != "CLIENT_HELLO":
                    conn.close()
                    continue
                prof = self._sanitize_client_profile(hdr.get("profile", {}))
                conn.settimeout(self.config.cluster.step_timeout_s)
                is_reconnect = bool(hdr.get("reconnected", False))
                sess = ConnectedClientSession(
                    profile=prof,
                    sock=conn,
                    addr=addr,
                    host_to_client_compressor=DeltaFrameCompressor(
                        eps=self.config.cluster.delta_quantize_eps,
                        enabled=self.config.cluster.delta_compression,
                    ),
                    client_to_host_compressor=DeltaFrameCompressor(
                        eps=self.config.cluster.delta_quantize_eps,
                        enabled=self.config.cluster.delta_compression,
                    ),
                )
                desired_be = str(getattr(self.config.cluster, "client_backend", "auto")).strip().lower()
                if desired_be in ("cpu", "vulkan", "hybrid"):
                    self._apply_backend_to_session(prof.node_id, sess, desired_be)
                if self._geometry_ready:
                    if not self._send_geometry_to_client(prof.node_id, sess):
                        conn.close()
                        continue
                old_to_close: Optional[ConnectedClientSession] = None
                with self._clients_lock:
                    old = self.clients.get(prof.node_id)
                    if old is not None and old.sock is not conn:
                        old.alive = False
                        old_to_close = old
                    self._pending_clients[prof.node_id] = sess
                if old_to_close is not None:
                    try:
                        with old_to_close.sock_lock:
                            old_to_close.sock.close()
                    except Exception:
                        pass
                if is_reconnect:
                    self.reconnected_clients_count += 1
                    self.logger.info(
                        f"[HPC Reconnect] Client '{prof.node_id}' reconnected from {addr[0]}:{addr[1]}! "
                        f"Will re-join rectangular prism work on next frame."
                    )
                else:
                    self.logger.info(
                        f"[HPC Host] New Client Joined mid-run: '{prof.node_id}' from {addr[0]}:{addr[1]} "
                        f"(VUPS={prof.effective_vups:,.0f}). Will join on next frame."
                    )
            except Exception as exc:
                self.logger.warning(f"[HPC Host] Background accept handshake failed: {exc}")
                try:
                    conn.close()
                except Exception:
                    pass

    def _integrate_pending_clients(
        self, grid_shape: Tuple[int, int, int], prisms: Dict[str, SubdomainPrism]
    ) -> Tuple[bool, Dict[str, SubdomainPrism]]:
        """Merge any reconnected or newly joined clients into `self.clients` and re-decompose."""
        with self._clients_lock:
            if not self._pending_clients:
                return False, prisms
            for nid, sess in self._pending_clients.items():
                sess.synced_frames = 0
                self.clients[nid] = sess
            self._pending_clients.clear()

        active_nodes = self._active_nodes()
        new_prisms = RectangularPrismDecomposer.decompose(
            grid_shape=grid_shape, nodes=active_nodes, halo=2
        )
        summary = ", ".join(
            f"{n.node_id}:X[{new_prisms[n.node_id].i0}:{new_prisms[n.node_id].i1}]"
            for n in active_nodes
        )
        self.logger.info(f"[HPC Reconnect/Join] Updated cluster prisms ({len(active_nodes)} nodes): {summary}")
        return True, new_prisms

    def _interactive_voxel_and_confirm(self) -> bool:
        """
        Compute calibration presets (`low`, `balanced`, `max`) using combined cluster VUPS,
        let the Host operator pick a preset or enter a specific custom `voxel_size_mm`,
        and require explicit Host confirmation before starting the simulation.
        Returns True if confirmed, False if aborted by the Host.
        """
        if self.auto_confirm:
            return True

        from calibrate import (
            MicroBenchmarkResult,
            STLGeometryAnalyzer,
            SystemResourceDetector,
            TimeBudgetVoxelOptimizer,
            _format_duration,
        )

        cal_max_hours = 1.5
        cal_storage_frac = 0.45
        cal_safety = 0.85
        try:
            import tomllib
            _host_cfg_path = Path(__file__).resolve().parent / "config.toml"
            if _host_cfg_path.exists():
                _raw_cfg = tomllib.loads(_host_cfg_path.read_text(encoding="utf-8"))
                _cal_sec = _raw_cfg.get("calibration", {})
                cal_max_hours = float(_cal_sec.get("max_wall_time_hours", cal_max_hours))
                cal_storage_frac = float(_cal_sec.get("storage_limit_fraction", cal_storage_frac))
                cal_safety = float(_cal_sec.get("safety_factor", cal_safety))
        except Exception:
            pass

        active_nodes = self._active_nodes()
        combined_vups = sum(max(1e4, n.effective_vups) for n in active_nodes)
        hw_rep = SystemResourceDetector.inspect(
            accelerator=self.accelerator,
            output_dir=self.config.output_dir,
            ram_safety_fraction=self.config.cluster.host_ram_limit_fraction,
            storage_safety_fraction=cal_storage_frac,
        )
        geom_rep = STLGeometryAnalyzer.analyze(
            stl_path=self.stl_path,
            config=self.config,
            stl_scale_to_mm=self.stl_scale_to_mm,
        )
        synth_bench = MicroBenchmarkResult(
            grid_shape=(32, 32, 32),
            total_cells=32768,
            warmup_substeps=1,
            timed_substeps=4,
            bench_pressure_iterations=self.config.pressure_iterations,
            compute_elapsed_s=max(1e-3, (32768 * 4) / combined_vups),
            total_benchmark_wall_s=1.0,
            vups_raw=combined_vups,
            mvups_raw=combined_vups / 1e6,
            sor_fraction=0.55,
            npz_bytes_per_cell=0.50,
            io_write_mb_per_s=120.0,
            storage_profile=self.config.storage.normalized_profile,
        )

        target_sim_s = max(0.2, self.config.total_frames * self.config.dt)
        optimizer = TimeBudgetVoxelOptimizer(
            hardware=hw_rep,
            benchmark=synth_bench,
            geometry=geom_rep,
            base_config=self.config,
            max_wall_time_hours=cal_max_hours,
            target_sim_time_s=target_sim_s,
            safety_factor=cal_safety,
        )
        presets = optimizer.optimize_profiles()
        current_plan = optimizer.evaluate_candidate(
            self.config.voxel_size_mm, profile_label="Current config.toml"
        )

        # Publish calibration presets to the browser Host GUI Dashboard
        if self.dashboard is not None:
            dash_presets = []
            for key, pl in (("low", presets["low"]), ("balanced", presets["balanced"]), ("max", presets["max"]), ("current", current_plan)):
                gx, gy, gz = pl.grid_shape
                dash_presets.append(
                    {
                        "key": key,
                        "label": pl.profile_label,
                        "voxel_mm": round(float(pl.voxel_size_mm), 4),
                        "grid": f"{gx}x{gy}x{gz}",
                        "frames": int(pl.total_frames),
                    }
                )
            self.dashboard.update_state(
                phase="waiting_confirm",
                voxel_presets=dash_presets,
                voxel_size_mm=round(float(self.config.voxel_size_mm), 4),
            )

        def _wait_input_or_dashboard(prompt: str, default_if_no_dash: str = "current") -> Tuple[str, str]:
            """
            Cross-platform (Windows / Linux / macOS) wait for either terminal input
            or Browser GUI Dashboard 'Confirm & Start' / 'Stop' button click.
            """
            import queue as _queue
            import sys as _sys

            if self.dashboard is not None:
                if self.dashboard.stop_requested.is_set():
                    return ("dashboard_stop", "")
                if self.dashboard.start_confirmed.is_set():
                    return ("dashboard_start", "")

            has_tty = False
            try:
                has_tty = bool(_sys.stdin and (not _sys.stdin.closed) and _sys.stdin.isatty())
            except Exception:
                has_tty = False

            if self.dashboard is None:
                if not has_tty:
                    return ("stdin", default_if_no_dash)
                try:
                    return ("stdin", input(prompt).strip().lower())
                except EOFError:
                    return ("stdin", default_if_no_dash)

            print(prompt, end="", flush=True)
            line_q: _queue.Queue[Optional[str]] = _queue.Queue(maxsize=1)
            if has_tty:
                def _stdin_reader() -> None:
                    try:
                        ln = _sys.stdin.readline()
                        line_q.put(ln)
                    except Exception:
                        line_q.put(None)

                t_in = threading.Thread(target=_stdin_reader, name="HPCStdinWaiter", daemon=True)
                t_in.start()

            while True:
                if self.dashboard.start_confirmed.is_set():
                    return ("dashboard_start", "")
                if self.dashboard.stop_requested.is_set():
                    return ("dashboard_stop", "")
                if has_tty:
                    try:
                        ln = line_q.get(timeout=0.15)
                        if ln is None or ln == "":
                            # EOF on stdin -> keep waiting for browser GUI click
                            has_tty = False
                            continue
                        return ("stdin", ln.strip().lower())
                    except _queue.Empty:
                        continue
                else:
                    time.sleep(0.15)

        def _finalize_dashboard_start(plan_fallback: Any) -> bool:
            print("\n [HPC Dashboard] Start confirmed from browser GUI!")
            chosen = plan_fallback
            if self._dashboard_voxel_override is not None:
                chosen = optimizer.evaluate_candidate(
                    self._dashboard_voxel_override,
                    profile_label=f"Dashboard ({self._dashboard_voxel_override:.4f} mm)",
                )
            self.config.voxel_size_mm = chosen.voxel_size_mm
            self.config.max_grid_dim = max(
                self.config.max_grid_dim, max(chosen.grid_shape) + 64
            )
            if chosen is not current_plan:
                self.config.dt = chosen.dt
                self.config.substeps = chosen.substeps
                self.config.total_frames = chosen.total_frames
                self.config.pressure_iterations = chosen.pressure_iterations
                self.config.sor_omega = chosen.sor_omega
                self.config.vorticity_confinement = chosen.vorticity_confinement
            return True

        # If operator already clicked 'Confirm & Start' during client discovery, proceed immediately
        if self.dashboard is not None and self.dashboard.start_confirmed.is_set():
            return _finalize_dashboard_start(current_plan)

        selected_plan = current_plan

        while True:
            print("\n" + "=" * 92)
            print(" [HPC HOST PRE-RUN SETUP] VOXEL SIZE SELECTION & CALIBRATION PRESETS")
            print("=" * 92)
            print(
                f" Active Cluster Nodes ({len(active_nodes)}): "
                + ", ".join(f"{n.node_id} ({n.effective_vups / 1e6:.2f} MVUPS)" for n in active_nodes)
            )
            print(f" Combined Cluster Throughput : {combined_vups / 1e6:.2f} MVUPS")
            print("-" * 92)
            print(
                f"  {'Option':<10} | {'Preset / Label':<26} | {'Voxel (mm)':>10} | "
                f"{'Grid (nx,ny,nz)':>15} | {'Frames':>6} | {'Pred. Time':>10} | {'Score':>8}"
            )
            print("  " + "-" * 88)
            for key, plan in (
                ("low", presets["low"]),
                ("balanced", presets["balanced"]),
                ("max", presets["max"]),
                ("current", current_plan),
            ):
                gx, gy, gz = plan.grid_shape
                print(
                    f"  {key:<10} | {plan.profile_label:<26} | {plan.voxel_size_mm:>10.4f} | "
                    f"{f'{gx}x{gy}x{gz}':>15} | {plan.total_frames:>6d} | "
                    f"{_format_duration(plan.predicted_total_wall_time_s):>10} | "
                    f"{plan.accuracy.overall_accuracy_score:5.1f}/100"
                )
            print("-" * 92)
            dash_hint = (
                f" (or configure & click 'Confirm & Start' in Dashboard http://127.0.0.1:{self.dashboard.actual_port})"
                if self.dashboard is not None
                else ""
            )
            print(
                f" Enter a preset ('low', 'balanced', 'max', 'current'), "
                f"a specific voxel size in mm (e.g. '0.8'), or 'q' to cancel{dash_hint}:"
            )

            ev_type, choice = _wait_input_or_dashboard(" Voxel Selection [current] > ", "current")
            if ev_type == "dashboard_start":
                return _finalize_dashboard_start(selected_plan)
            if ev_type == "dashboard_stop":
                return False

            if choice in ("q", "quit", "exit", "abort"):
                return False
            elif choice in ("", "current"):
                selected_plan = current_plan
            elif choice in presets:
                selected_plan = presets[choice]
            else:
                try:
                    custom_h = float(choice)
                    if custom_h < 0.05 or custom_h > 50.0:
                        print("  [!] Please enter a voxel size between 0.05 mm and 50.0 mm.")
                        continue
                    selected_plan = optimizer.evaluate_candidate(
                        custom_h, profile_label=f"Custom ({custom_h:.4f} mm)"
                    )
                except ValueError:
                    print("  [!] Invalid input. Enter 'low', 'balanced', 'max', 'current', or a number.")
                    continue

            gx, gy, gz = selected_plan.grid_shape
            print("\n" + "-" * 92)
            print(" FINAL CLUSTER RUN CONFIRMATION")
            print("-" * 92)
            print(f"  Selected Mode      : {selected_plan.profile_label}")
            print(f"  Voxel Size         : {selected_plan.voxel_size_mm:.4f} mm")
            print(f"  3D Grid Resolution : {gx} x {gy} x {gz} ({selected_plan.total_cells:,} voxels)")
            print(
                f"  Time Stepping      : dt = {selected_plan.dt:.5f} s | substeps = {selected_plan.substeps} | "
                f"total_frames = {selected_plan.total_frames}"
            )
            print(
                f"  Estimated Runtime  : {_format_duration(selected_plan.predicted_total_wall_time_s)} | "
                f"RAM ~ {selected_plan.ram_required_mb:.0f} MB | Disk ~ {selected_plan.storage_total_mb:.1f} MB"
            )
            print(f"  Cluster Nodes      : {len(self._active_nodes())} active")
            print("-" * 92)

            ev2, confirm = _wait_input_or_dashboard(
                " Confirm and start simulation? [y/N/r(e-pick)/q(uit)] > ", "y"
            )
            if ev2 == "dashboard_start":
                return _finalize_dashboard_start(selected_plan)
            if ev2 == "dashboard_stop":
                return False

            if confirm in ("y", "yes"):
                self.config.voxel_size_mm = selected_plan.voxel_size_mm
                self.config.max_grid_dim = max(self.config.max_grid_dim, max(selected_plan.grid_shape) + 64)
                if selected_plan is not current_plan:
                    self.config.dt = selected_plan.dt
                    self.config.substeps = selected_plan.substeps
                    self.config.total_frames = selected_plan.total_frames
                    self.config.pressure_iterations = selected_plan.pressure_iterations
                    self.config.sor_omega = selected_plan.sor_omega
                    self.config.vorticity_confinement = selected_plan.vorticity_confinement
                return True
            elif confirm in ("q", "quit", "exit"):
                return False
            else:
                print("  Returning to voxel size selection...")

    def _mark_client_dead(self, nid: str) -> None:
        with self._clients_lock:
            sess = self.clients.pop(nid, None)
        if sess is not None:
            sess.alive = False
            try:
                sess.sock.close()
            except Exception:
                pass
            self.logger.warning(
                f"[HPC Redundancy] Marked client '{nid}' offline; redistributing workload across surviving nodes."
            )

    def _active_nodes(self) -> List[NodeCalibrationProfile]:
        nodes: List[NodeCalibrationProfile] = []
        if self.host_profile is not None:
            nodes.append(self.host_profile)
        with self._clients_lock:
            for sess in self.clients.values():
                if sess.alive:
                    nodes.append(sess.profile)
        return nodes

    def _extract_global_slice(
        self, bounds: Tuple[int, int, int, int, int, int]
    ) -> Dict[str, np.ndarray]:
        assert self.solver is not None
        i0, i1, j0, j1, k0, k1 = bounds
        return {
            "u": self.solver.u[i0:i1, j0:j1, k0:k1],
            "v": self.solver.v[i0:i1, j0:j1, k0:k1],
            "w": self.solver.w[i0:i1, j0:j1, k0:k1],
            "p": self.solver.p[i0:i1, j0:j1, k0:k1],
            "alpha": self.solver.alpha[i0:i1, j0:j1, k0:k1],
            "smoke": self.solver.smoke[i0:i1, j0:j1, k0:k1],
        }

    def run_cluster_simulation(self, recreate_after: bool = True, fps: int = 15) -> None:
        """
        Execute the distributed 3D Navier-Stokes simulation across the cluster,
        allowing pre-run voxel selection & Host confirmation, mid-run reconnection,
        corruption reprocessing, and saving `.npz` state files on the Host only.
        """
        if self.config.cluster.host_as_client or self.config.cluster.min_clients == 0:
            self.host_profile = self._calibrate_host_worker()
            self.logger.info(
                f"[HPC Host] Host-as-Client Worker Ready: VUPS={self.host_profile.effective_vups:,.0f} "
                f"(Safety Factor={self.config.cluster.host_safety_factor:.2f}, "
                f"RAM Cap={self.config.cluster.host_ram_limit_fraction * 100:.0f}%)"
            )

        self.discovery.start_host_responder()
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind((self.config.cluster.fallback_bind_ip, self.config.cluster.port))
        server_sock.listen(16)

        try:
            if self.dashboard is not None:
                self.dashboard.update_state(phase="waiting_clients", total_frames=self.config.total_frames)
            self._accept_clients(server_sock)
            if not self.clients and self.host_profile is None:
                self.host_profile = self._calibrate_host_worker()

            if self.dashboard is not None:
                self.dashboard.update_state(phase="waiting_confirm")

            # Pre-run interactive voxel size selection (custom or calibration preset) + Host confirmation
            if not self._interactive_voxel_and_confirm():
                self.logger.info("[HPC Host] Run cancelled by Host operator before start.")
                return

            if self._dashboard_voxel_override is not None:
                self.config.voxel_size_mm = self._dashboard_voxel_override

            # Initialize full 3D solver with the confirmed voxel_size_mm and parameters
            self.solver = TwoPhaseNavierStokesSolver3D(
                config=self.config,
                stl_path=self.stl_path,
                stl_scale_to_mm=self.stl_scale_to_mm,
                accelerator=self.accelerator,
            )
            start_frame = 1
            if self.resume or self.extend_frames > 0 or self.extend_seconds > 0.0:
                restored_idx = self.recorder.load_checkpoint_into_solver(self.solver)
                if restored_idx > 0:
                    start_frame = restored_idx + 1
                    extra_f = self.extend_frames
                    if self.extend_seconds > 0.0:
                        extra_f = max(extra_f, int(math.ceil(self.extend_seconds / max(self.config.dt, 1e-6))))
                    if extra_f > 0:
                        self.config.total_frames = restored_idx + extra_f
                        self.logger.info(
                            f"[Extend Simulation] Extending cluster run from Frame {restored_idx} "
                            f"by +{extra_f} frame(s) -> new target total_frames = {self.config.total_frames}"
                        )
                elif self.recorder.checkpoint_path.exists() or (self.recorder.output_dir / "checkpoint_prev.npz").exists():
                    raise RuntimeError(
                        f"Cannot resume from existing checkpoint in '{self.recorder.output_dir}' "
                        f"(grid mismatch or corrupt checkpoint for current grid "
                        f"{(self.solver.nx, self.solver.ny, self.solver.nz)}). "
                        f"Aborting without deleting existing frames!"
                    )
                elif self.extend_frames > 0 or self.extend_seconds > 0.0:
                    raise FileNotFoundError(
                        f"Cannot extend cluster simulation: no checkpoint_latest.npz found in '{self.recorder.output_dir}'."
                    )
                else:
                    self.recorder.save_initial_setup(self.solver)
            else:
                self.recorder.save_initial_setup(self.solver)

            grid_shape = (self.solver.nx, self.solver.ny, self.solver.nz)
            domain_mm = (
                self.config.domain_x_mm,
                self.config.domain_y_mm,
                self.config.domain_z_mm,
            )

            if self.host_profile is not None:
                self.host_worker = PrismSubdomainWorker(
                    node_id=self.host_profile.node_id,
                    base_config=self.config,
                    accelerator=self.accelerator,
                    global_shape=grid_shape,
                    domain_mm=domain_mm,
                )
                self.host_worker.set_static_geometry(
                    self.solver.solid,
                    self.solver.theta,
                    self.solver.area_x,
                    self.solver.area_y,
                    self.solver.area_z,
                )

            self._broadcast_static_geometry()

            # Start background acceptor so disconnected clients can reconnect mid-run
            self._stop_accept_event.clear()
            self._bg_accept_thread = threading.Thread(
                target=self._background_accept_loop,
                args=(server_sock,),
                name="FluidHPCHostReconnectAcceptor",
                daemon=True,
            )
            self._bg_accept_thread.start()

            active_nodes = self._active_nodes()
            prisms = RectangularPrismDecomposer.decompose(
                grid_shape=grid_shape, nodes=active_nodes, halo=2
            )
            self._current_prisms = dict(prisms)
            self._sim_running_phase = True
            if self.dashboard is not None:
                self.dashboard.set_stl_preview(self.solver.stl_bc.stl_solid_mask, domain_mm)
                self.dashboard.update_state(
                    phase="simulating",
                    grid_shape=list(grid_shape),
                    total_frames=self.config.total_frames,
                    voxel_size_mm=round(float(self.config.voxel_size_mm), 4),
                )
            for n in active_nodes:
                p = prisms[n.node_id]
                self.logger.info(
                    f"[HPC Decomposition] Node '{n.node_id}' -> Rectangular Prism "
                    f"X[{p.i0}:{p.i1}] Y[{p.j0}:{p.j1}] Z[{p.k0}:{p.k1}] "
                    f"({p.core_cells:,} cells, weight={p.weight * 100:.1f}%)"
                )

            total_frames = self.config.total_frames
            t_sim_start = time.perf_counter()
            ema_frame_s: Optional[float] = None

            for frame in range(start_frame, total_frames + 1):
                t_frame_0 = time.perf_counter()

                # Seamlessly integrate any reconnected or newly joined clients before this frame
                _, prisms = self._integrate_pending_clients(grid_shape, prisms)

                if (
                    self.sink_off_after_s is not None
                    and self.solver.sim_time >= self.sink_off_after_s
                    and self.solver.sink.config.enabled
                ):
                    self.solver.sink.turn_off()
                    self.logger.info(
                        f"[t={self.solver.sim_time:.3f}s] Permanent Water Sink turned OFF as scheduled."
                    )

                sink_flowing = self.solver.sink.config.is_Flowing(self.solver.sim_time)
                if sink_flowing:
                    self.solver.sink.cumulative_injected_ml += (
                        self.solver.sink.config.flow_rate_ml_s * self.config.dt
                    )

                step_durations_ms: Dict[str, float] = {}
                core_updates: Dict[str, Tuple[SubdomainPrism, Dict[str, np.ndarray]]] = {}
                failed_prisms: List[SubdomainPrism] = []
                lock = threading.Lock()
                max_retries = max(1, int(self.config.cluster.max_task_retries))

                def run_remote_client(nid: str, sess: ConnectedClientSession, prism: SubdomainPrism) -> None:
                    last_err: Optional[Exception] = None
                    for attempt in range(1, max_retries + 1):
                        try:
                            t_c0 = time.perf_counter()
                            bounds_changed = (
                                sess.host_to_client_compressor.baseline_bounds != prism.halo_bounds
                                or sess.client_to_host_compressor.baseline_bounds != prism.core_bounds
                            )
                            # Force full frame sync on first frame, retry, OR any prism rebalance boundary shift
                            # so Host & Client delta baselines never desynchronize across newly shifted voxels!
                            force_full = (sess.synced_frames == 0) or (attempt > 1) or bounds_changed
                            if force_full:
                                sess.host_to_client_compressor.reset()
                                sess.client_to_host_compressor.reset()

                            halo_slice = self._extract_global_slice(prism.halo_bounds)
                            d_meta, d_bytes = sess.host_to_client_compressor.encode(
                                halo_slice, bounds=prism.halo_bounds, force_full=force_full
                            )
                            with sess.sock_lock:
                                w_sent = send_framed_message(
                                    sess.sock,
                                    {
                                        "type": "STEP_PRISM",
                                        "frame_index": frame,
                                        "attempt": attempt,
                                        "sim_time": self.solver.sim_time,
                                        "dt": self.config.dt,
                                        "substeps": self.config.substeps,
                                        "sink_active": sink_flowing,
                                        "force_full": force_full,
                                        "prism": asdict(prism),
                                        "delta_meta": d_meta,
                                    },
                                    d_bytes,
                                )
                                resp_hdr, resp_bytes, w_recv = recv_framed_message(sess.sock)
                            resp_type = resp_hdr.get("type", "")

                            if resp_type == "NACK_CORRUPT":
                                with self._stats_lock:
                                    self.reprocessed_packets += 1
                                with lock:
                                    self.logger.warning(
                                        f"[HPC Integrity] Client '{nid}' requested reprocessing for frame {frame} "
                                        f"({resp_hdr.get('reason', 'corrupt')}); retry {attempt}/{max_retries} with full sync..."
                                    )
                                continue

                            if resp_type != "STEP_RESULT":
                                raise PacketCorruptionError(f"Unexpected response type: {resp_type}")

                            try:
                                decoded_core = sess.client_to_host_compressor.decode(
                                    resp_hdr["delta_meta"], resp_bytes, expected_shape=prism.core_shape
                                )
                                validate_finite_fields(decoded_core, expected_shape=prism.core_shape)
                            except Exception as dec_exc:
                                raise PacketCorruptionError(f"Result decode/validation failed: {dec_exc}") from dec_exc

                            wall_ms = (time.perf_counter() - t_c0) * 1000.0
                            sess.synced_frames += 1

                            with self._stats_lock:
                                self.total_wire_bytes_sent += w_sent
                                self.total_wire_bytes_recv += w_recv
                                self.total_raw_bytes_equivalent += (
                                    int(d_meta["raw_bytes"]) + int(resp_hdr["delta_meta"]["raw_bytes"])
                                )
                            with lock:
                                step_durations_ms[nid] = wall_ms
                                core_updates[nid] = (prism, decoded_core)
                            return
                        except PacketCorruptionError as cor_exc:
                            last_err = cor_exc
                            with self._stats_lock:
                                self.reprocessed_packets += 1
                            with lock:
                                self.logger.warning(
                                    f"[HPC Integrity] Corrupted result from '{nid}' on frame {frame} "
                                    f"({cor_exc}); reprocessing (attempt {attempt}/{max_retries})..."
                                )
                            continue
                        except Exception as exc:
                            last_err = exc
                            break

                    with lock:
                        self.logger.warning(
                            f"[HPC Redundancy] Client '{nid}' failed on frame {frame} ({last_err}); "
                            f"recovering prism from pre-step solver state!"
                        )
                        failed_prisms.append(prism)
                    self._mark_client_dead(nid)

                client_threads: List[threading.Thread] = []
                with self._clients_lock:
                    active_client_items = [
                        (nid, sess) for nid, sess in self.clients.items() if nid in prisms and sess.alive
                    ]
                for nid, sess in active_client_items:
                    t = threading.Thread(
                        target=run_remote_client, args=(nid, sess, prisms[nid]), daemon=True
                    )
                    t.start()
                    client_threads.append(t)

                # Concurrently compute the Host's own rectangular prism if host_as_client is active
                host_nid = self.host_profile.node_id if self.host_profile is not None else "host-local"
                if self.host_worker is not None and host_nid in prisms:
                    hp = prisms[host_nid]
                    t_h0 = time.perf_counter()
                    halo_slice = self._extract_global_slice(hp.halo_bounds)
                    host_core = self.host_worker.step_prism(
                        prism=hp,
                        halo_fields=halo_slice,
                        sim_time=self.solver.sim_time,
                        dt=self.config.dt,
                        substeps=self.config.substeps,
                        sink_active=sink_flowing,
                    )
                    step_durations_ms[host_nid] = (time.perf_counter() - t_h0) * 1000.0
                    core_updates[host_nid] = (hp, host_core)

                for t in client_threads:
                    t.join()

                # Crash redundancy recovery: `self.solver.*` is still untouched pre-step state (no redundant ckpt copy needed!)
                if failed_prisms:
                    if self.host_worker is None:
                        self.host_worker = PrismSubdomainWorker(
                            node_id="host-local",
                            base_config=self.config,
                            accelerator=self.accelerator,
                            global_shape=grid_shape,
                            domain_mm=domain_mm,
                        )
                        self.host_worker.set_static_geometry(
                            self.solver.solid,
                            self.solver.theta,
                            self.solver.area_x,
                            self.solver.area_y,
                            self.solver.area_z,
                        )
                    for fp in failed_prisms:
                        ckpt_halo = self._extract_global_slice(fp.halo_bounds)
                        recovered_core = self.host_worker.step_prism(
                            prism=fp,
                            halo_fields=ckpt_halo,
                            sim_time=self.solver.sim_time,
                            dt=self.config.dt,
                            substeps=self.config.substeps,
                            sink_active=sink_flowing,
                        )
                        core_updates[f"recovered-{fp.node_id}"] = (fp, recovered_core)

                    # Re-decompose domain across surviving nodes (promote host-local fallback if zero clients remain)
                    surviving = self._active_nodes()
                    if not surviving:
                        if self.host_profile is None:
                            self.host_profile = NodeCalibrationProfile(
                                node_id="host-local",
                                hostname=socket.gethostname(),
                                os_name=f"{platform.system()} {platform.release()}",
                                backend=self.accelerator.device_summary(),
                                threads=self.accelerator.active_cpu_threads,
                                raw_vups=1e6,
                                effective_vups=1e6,
                                available_ram_mb=4096.0,
                                safety_factor=self.config.cluster.host_safety_factor,
                                is_host_worker=True,
                                tdr_chunking_enabled=False,
                            )
                            self.logger.warning(
                                "[HPC Redundancy] All remote clients offline; promoting Host local worker to finish run."
                            )
                        surviving = self._active_nodes()
                    if surviving:
                        prisms = RectangularPrismDecomposer.decompose(
                            grid_shape=grid_shape, nodes=surviving, halo=2
                        )

                # Merge all core rectangular prisms into the authoritative global solver arrays
                for _, (prism, core_dict) in core_updates.items():
                    i0, i1, j0, j1, k0, k1 = prism.core_bounds
                    self.solver.u[i0:i1, j0:j1, k0:k1] = core_dict["u"]
                    self.solver.v[i0:i1, j0:j1, k0:k1] = core_dict["v"]
                    self.solver.w[i0:i1, j0:j1, k0:k1] = core_dict["w"]
                    self.solver.p[i0:i1, j0:j1, k0:k1] = core_dict["p"]
                    self.solver.alpha[i0:i1, j0:j1, k0:k1] = core_dict["alpha"]
                    self.solver.smoke[i0:i1, j0:j1, k0:k1] = core_dict["smoke"]

                # Global boundary outflow metering & exact VOF mass conservation across prism seams
                prev_cum_ml = self.solver.outflow_meter.cumulative_total_ml
                prev_floor_ml = self.solver.outflow_meter.cumulative_floor_ml
                prev_wall_ml = self.solver.outflow_meter.cumulative_near_wall_ml

                self.solver.box_bc.apply(self.solver, self.config.dt)
                self.solver.stl_bc.apply(self.solver, self.config.dt)

                expected_in_box_ml = max(
                    0.0,
                    self.solver.sink.cumulative_injected_ml
                    - self.solver.outflow_meter.cumulative_total_ml
                    - self.solver.outflow_meter.cumulative_upper_open_ml,
                )
                target_alpha_sum = expected_in_box_ml / self.config.cell_volume_ml
                eb_theta = self.solver.theta if self.config.embedded_boundary else None
                conserve_and_sharpen_vof_3d_cpu(
                    self.solver.alpha, self.solver.solid, target_alpha_sum, eb_theta
                )

                self.solver.sim_time += self.config.dt
                self.solver.frame_index += 1

                frame_dt = self.config.dt
                inst_rate = (self.solver.outflow_meter.cumulative_total_ml - prev_cum_ml) / frame_dt
                floor_rate = (self.solver.outflow_meter.cumulative_floor_ml - prev_floor_ml) / frame_dt
                wall_rate = (self.solver.outflow_meter.cumulative_near_wall_ml - prev_wall_ml) / frame_dt
                avg_rate = self.solver.outflow_meter.average_total_rate_ml_s
                max_vel, water_alpha_sum = compute_field_stats_and_sanitize_3d_cpu(
                    self.solver.alpha, self.solver.u, self.solver.v, self.solver.w,
                    self.solver.p, self.solver.smoke, self.solver.solid, eb_theta,
                )
                water_in_box_ml = (water_alpha_sum * self.config.cell_volume_mm3) / 1000.0

                telemetry = StepFlowTelemetry(
                    frame_index=self.solver.frame_index,
                    sim_time_s=self.solver.sim_time,
                    sink_active=sink_flowing,
                    sink_target_rate_ml_s=(
                        self.solver.sink.config.flow_rate_ml_s if sink_flowing else 0.0
                    ),
                    sink_injected_total_ml=self.solver.sink.cumulative_injected_ml,
                    water_in_box_ml=water_in_box_ml,
                    instantaneous_outflow_ml_s=inst_rate,
                    average_outflow_ml_s=avg_rate,
                    floor_outflow_rate_ml_s=floor_rate,
                    near_floor_wall_outflow_rate_ml_s=wall_rate,
                    cumulative_outflow_ml=self.solver.outflow_meter.cumulative_total_ml,
                    max_velocity_mm_s=max_vel,
                )

                if frame % self.config.save_every_n_frames == 0 or frame == total_frames:
                    self.recorder.save_frame_state(self.solver, telemetry)

                # Check dynamic locality-preserving load rebalancing
                self.rebalancer.record_step_durations(step_durations_ms)
                if (
                    frame % max(1, self.config.cluster.rebalance_interval_frames) == 0
                    and len(self._active_nodes()) >= 2
                ):
                    rebalanced, new_prisms, reb_msg = self.rebalancer.maybe_rebalance(
                        grid_shape=grid_shape,
                        nodes=self._active_nodes(),
                        current_prisms=prisms,
                        halo=2,
                    )
                    if rebalanced:
                        prisms = new_prisms
                        self.logger.info(f"[HPC Rebalance] {reb_msg}")

                # Compute Estimated Finish Time (ETA)
                frame_wall_s = time.perf_counter() - t_frame_0
                ema_frame_s = (
                    frame_wall_s
                    if ema_frame_s is None
                    else (0.25 * frame_wall_s + 0.75 * ema_frame_s)
                )
                rem_frames = total_frames - frame
                eta_rem_s = ema_frame_s * rem_frames
                finish_dt = datetime.now() + timedelta(seconds=eta_rem_s)
                eta_str = f"ETA: {eta_rem_s:5.1f}s (Finish @ {finish_dt.strftime('%H:%M:%S')})"

                self.logger.info(
                    f"Frame {telemetry.frame_index:03d}/{total_frames:03d} | "
                    f"t={telemetry.sim_time_s:6.3f}s | "
                    f"Nodes={len(self._active_nodes())} | "
                    f"InBox={telemetry.water_in_box_ml:6.2f} mL | "
                    f"Outflow: Inst={telemetry.instantaneous_outflow_ml_s:5.2f} mL/s, "
                    f"Cum={telemetry.cumulative_outflow_ml:5.2f} mL | {eta_str}"
                )

                # Update per-node step latency & live Host GUI Dashboard + 3D preview
                self._current_prisms = dict(prisms)
                self._host_last_step_ms = float(step_durations_ms.get("host-local", 0.0))
                with self._clients_lock:
                    for nid, sess in self.clients.items():
                        if nid in step_durations_ms:
                            sess.last_step_ms = float(step_durations_ms[nid])

                # Apply any pending per-client backend switches queued from the GUI Dashboard
                pending_sw: Dict[str, str] = {}
                with self._clients_lock:
                    if self._pending_backend_switches:
                        pending_sw = dict(self._pending_backend_switches)
                        self._pending_backend_switches.clear()
                if pending_sw:
                    switched_any = False
                    for nid, req_be in pending_sw.items():
                        with self._clients_lock:
                            sess = self.clients.get(nid)
                        if sess is not None and sess.alive:
                            res_sw = self._apply_backend_to_session(nid, sess, req_be)
                            if res_sw.get("ok"):
                                switched_any = True
                    if switched_any and len(self._active_nodes()) >= 2:
                        prisms = RectangularPrismDecomposer.decompose(
                            grid_shape=grid_shape, nodes=self._active_nodes(), halo=2
                        )
                        self._current_prisms = dict(prisms)

                if self.dashboard is not None:
                    self.dashboard.update_state(
                        current_frame=telemetry.frame_index,
                        total_frames=total_frames,
                        eta_str=eta_str,
                        water_in_box_ml=telemetry.water_in_box_ml,
                        inst_outflow_ml_s=telemetry.instantaneous_outflow_ml_s,
                        cum_outflow_ml=telemetry.cumulative_outflow_ml,
                        adaptive_substeps=self.config.substeps,
                    )
                    self.dashboard.append_telemetry(
                        telemetry.frame_index,
                        telemetry.instantaneous_outflow_ml_s,
                        telemetry.average_outflow_ml_s,
                    )
                    self.dashboard.update_preview_fields(
                        self.solver.alpha,
                        self.solver.u,
                        self.solver.v,
                        self.solver.w,
                        domain_mm,
                        frame=telemetry.frame_index,
                    )
                    if self.dashboard.stop_requested.is_set():
                        self.logger.warning(
                            f"[HPC Dashboard] Stopping gracefully after frame {frame}/{total_frames}; saving checkpoint..."
                        )
                        self.recorder.save_checkpoint(self.solver)
                        break

                if frame % 10 == 0 or frame == total_frames:
                    self.recorder.save_checkpoint(self.solver)

            self._sim_running_phase = False

            self.recorder.flush_telemetry_csv()
            elapsed_total = time.perf_counter() - t_sim_start
            wire_mb = (self.total_wire_bytes_sent + self.total_wire_bytes_recv) / (1024.0 * 1024.0)
            raw_mb = self.total_raw_bytes_equivalent / (1024.0 * 1024.0)
            saved_pct = (1.0 - (wire_mb / raw_mb)) * 100.0 if raw_mb > 1e-6 else 0.0
            self.logger.info("=" * 88)
            self.logger.info(
                f"HPC CLUSTER SIMULATION COMPLETE in {elapsed_total:.2f}s | "
                f"Network Delta Traffic = {wire_mb:.2f} MB (vs {raw_mb:.2f} MB raw, {saved_pct:.1f}% saved) | "
                f"Reprocessed Packets = {self.reprocessed_packets} | Reconnects = {self.reconnected_clients_count}"
            )
            self.logger.info("=" * 88)

            render_metrics: Dict[str, Any] = {}
            if recreate_after:
                # Keep clients connected and distribute PNG rendering across the entire HPC cluster!
                render_metrics = self.run_cluster_recreation(fps=fps)

            self.recorder.save_run_summary(
                {
                    "mode": "hpc_cluster",
                    "grid_shape": list(grid_shape),
                    "total_frames": total_frames,
                    "sim_wall_time_s": round(elapsed_total, 3),
                    "active_nodes": [n.node_id for n in self._active_nodes()],
                    "network_delta_mb": round(wire_mb, 3),
                    "network_raw_equivalent_mb": round(raw_mb, 3),
                    "network_savings_pct": round(saved_pct, 2),
                    "reprocessed_packets": self.reprocessed_packets,
                    "reconnected_clients": self.reconnected_clients_count,
                    "final_injected_ml": round(self.solver.sink.cumulative_injected_ml, 4),
                    "final_in_box_ml": round(self.solver.water_volume_in_box_ml(), 4),
                    "final_outflow_ml": round(self.solver.outflow_meter.cumulative_total_ml, 4),
                    "distributed_rendering": render_metrics,
                }
            )

        finally:
            self._sim_running_phase = False
            self._stop_accept_event.set()
            if self.dashboard is not None:
                self.dashboard.update_state(phase="complete")
                self.dashboard.stop()
            if self.solver is not None:
                self.recorder.save_checkpoint(self.solver)
            self.recorder.flush_telemetry_csv()
            with self._clients_lock:
                all_sessions = list(self.clients.values()) + list(self._pending_clients.values())
                self.clients.clear()
                self._pending_clients.clear()
            for sess in all_sessions:
                try:
                    with sess.sock_lock:
                        send_framed_message(sess.sock, {"type": "SHUTDOWN"})
                        sess.sock.close()
                except Exception:
                    pass
            try:
                server_sock.close()
            except Exception:
                pass
            self.discovery.stop()

    def run_cluster_recreation(
        self,
        fps: Optional[int] = None,
        renderer_config_path: Optional[str | Path] = None,
        renderer_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Distributed HPC Frame Rendering:
        Delegates individual frames `0 .. N-1` across ALL connected Diskless Clients
        and the Host's local renderer using a dynamic work-stealing queue, verifying
        CRC32 + PNG signatures on every returned frame, writing PNGs atomically on
        the Host, and stitching the final MP4 video via FFmpeg.
        """
        from renderer import (
            PNG_SIGNATURE,
            PersistentFrameRenderer,
            extract_or_estimate_water_speed_3d,
            load_renderer_config,
            precompute_render_speed_series,
            write_bytes_atomic,
        )
        from state_recorder import decode_frame_alpha

        cfg_path = Path(renderer_config_path) if renderer_config_path else self.renderer_config_path
        r_ovr = renderer_type if renderer_type is not None else self.renderer_type
        rcfg = load_renderer_config(config_path=cfg_path, active_override=r_ovr, fps_override=fps)
        eff_fps = rcfg.fps
        active_mode = rcfg.normalized_active

        recreator = SimulationRecreator(
            folder_path=self.config.output_dir,
            logger=self.logger,
            renderer_config_path=cfg_path,
            renderer_type=r_ovr,
        )
        frame_files = recreator.list_frame_files()
        if not frame_files:
            self.logger.warning("[HPC Render] No saved frame_*.npz files found to render.")
            return {"status": "no_frames"}

        num_frames = len(frame_files)
        times_s: List[float] = []
        inst_rates: List[float] = []
        avg_rates: List[float] = []
        sink_rates: List[float] = []
        for fp in frame_files:
            with np.load(fp) as data:
                times_s.append(float(data["sim_time_s"]))
                inst_rates.append(float(data["instantaneous_outflow_ml_s"]))
                avg_rates.append(float(data["average_outflow_ml_s"]))
                sink_rates.append(float(data["sink_target_rate_ml_s"]))

        mean_speeds, max_speeds, norm_vmax_list = precompute_render_speed_series(
            frame_files=frame_files,
            metadata=recreator.metadata,
            stl_solid_mask=recreator.stl_solid_mask,
            times_s=times_s,
            decode_alpha_fn=decode_frame_alpha,
            cfg=rcfg,
        )

        render_passes: List[Tuple[str, str, str]] = []
        if active_mode == "both":
            render_passes.append(("classic", "render_classic_", rcfg.classic_video_name))
            render_passes.append(("speed", "render_", rcfg.speed_video_name))
        elif active_mode == "classic":
            render_passes.append(("classic", "render_", rcfg.output_video_name))
        else:
            render_passes.append(("speed", "render_", rcfg.output_video_name))

        t_render_all_0 = time.perf_counter()
        node_frame_counts: Dict[str, int] = {}
        total_rendered_pngs = 0

        stl_mask = recreator.stl_solid_mask.astype(np.int8)
        tris = recreator.centered_triangles_mm.astype(np.float32)
        comp_static_render = zlib.compress(stl_mask.tobytes() + tris.tobytes(), level=1)

        for r_mode, prefix, vid_name in render_passes:
            recreator._clean_stale_pngs(prefix, num_frames)
            t_pass_0 = time.perf_counter()

            # 1. Initialize render context on all connected remote clients
            init_hdr = {
                "type": "INIT_RENDER_CONTEXT",
                "render_mode": r_mode,
                "grid_shape": list(recreator.metadata["grid_shape"]),
                "num_triangles": int(len(tris)),
                "metadata": recreator.metadata,
                "renderer_config": rcfg.to_dict(),
                "times_s": times_s,
                "inst_rates": inst_rates,
                "avg_rates": avg_rates,
                "sink_rates": sink_rates,
                "mean_speeds_mm_s": mean_speeds,
            }

            # Snapshot active clients under lock, then perform network I/O & dead marking OUTSIDE _clients_lock
            # (prevents instant re-entrant deadlock with _mark_client_dead!)
            with self._clients_lock:
                for pnid, psess in self._pending_clients.items():
                    self.clients[pnid] = psess
                self._pending_clients.clear()
                candidate_clients = [
                    (nid, sess) for nid, sess in self.clients.items() if sess.alive
                ]

            ready_clients: List[Tuple[str, ConnectedClientSession]] = []
            dead_render_ids: List[str] = []
            for nid, sess in candidate_clients:
                ok = False
                for _ in range(max(1, self.config.cluster.max_task_retries)):
                    try:
                        with sess.sock_lock:
                            send_framed_message(sess.sock, init_hdr, comp_static_render)
                            ack_hdr, _, _ = recv_framed_message(sess.sock)
                        if ack_hdr.get("type") == "RENDER_CONTEXT_ACK":
                            ok = True
                            break
                    except Exception:
                        break
                if ok:
                    ready_clients.append((nid, sess))
                else:
                    dead_render_ids.append(nid)
            for nid in dead_render_ids:
                self._mark_client_dead(nid)

            self._render_running_phase = True
            self.logger.info(
                f"[HPC Render] Starting distributed '{r_mode.upper()}' rendering of {num_frames} frames "
                f"across {len(ready_clients) + 1} node(s) (Host + {len(ready_clients)} client(s))..."
            )
            if self.dashboard is not None:
                self.dashboard.update_state(
                    phase="rendering",
                    render_done=0,
                    render_total=num_frames,
                    render_status=f"Rendering ({r_mode}): 0/{num_frames}",
                )

            # 2. Dynamic Work-Stealing Frame Queue (frames 0 .. num_frames-1)
            frame_queue: deque[int] = deque(range(num_frames))
            q_lock = threading.Lock()
            completed = [0]

            def load_frame_for_render(
                idx: int, need_compressed: bool = True
            ) -> Tuple[int, np.ndarray, np.ndarray, bool, float, float, float, bytes, bool, float]:
                fp = frame_files[idx]
                dt_f = max(1e-4, times_s[idx] - times_s[idx - 1]) if idx > 0 else 0.015
                with np.load(fp) as data:
                    f_num = int(data["frame_index"])
                    alpha = decode_frame_alpha(data)
                    sink_act = bool(data["sink_active"])
                    cum_ml = float(data["cumulative_outflow_ml"])
                    in_box_ml = float(data["water_in_box_ml"])
                    inj_ml = float(data["sink_injected_total_ml"])
                    prev_alpha = None
                    files_set = set(data.files)
                    if r_mode == "speed" and idx > 0 and "speed" not in files_set and not {"u", "v", "w"}.issubset(files_set):
                        with np.load(frame_files[idx - 1]) as pdata:
                            prev_alpha = decode_frame_alpha(pdata)
                    spd_3d = extract_or_estimate_water_speed_3d(
                        data=data, alpha=alpha, metadata=recreator.metadata,
                        stl_solid_mask=recreator.stl_solid_mask, prev_alpha=prev_alpha, dt_frame=dt_f,
                    )
                has_spd = r_mode == "speed"
                spd_scale = 1.0
                comp_payload = b""
                if need_compressed:
                    a_u8 = np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
                    if has_spd:
                        spd_scale = float(max(np.max(spd_3d), 1.0))
                        s_u8 = np.clip(np.rint((spd_3d / spd_scale) * 255.0), 0.0, 255.0).astype(np.uint8)
                        comp_payload = zlib.compress(a_u8.tobytes() + s_u8.tobytes(), level=1)
                    else:
                        comp_payload = zlib.compress(a_u8.tobytes(), level=1)
                return f_num, alpha, spd_3d, sink_act, cum_ml, in_box_ml, inj_ml, comp_payload, has_spd, spd_scale

            def record_rendered_frame(node_id: str, idx: int, png_bytes: bytes, wall_s: float) -> None:
                out_png = recreator.renders_dir / f"{prefix}{idx:05d}.png"
                write_bytes_atomic(out_png, png_bytes)
                with q_lock:
                    completed[0] += 1
                    node_frame_counts[node_id] = node_frame_counts.get(node_id, 0) + 1
                    if node_id == "host-local":
                        self._host_rendered_frames = node_frame_counts[node_id]
                    else:
                        with self._clients_lock:
                            sess_r = self.clients.get(node_id)
                            if sess_r is not None:
                                sess_r.rendered_frames = node_frame_counts[node_id]
                    done_n = completed[0]
                    elapsed = time.perf_counter() - t_pass_0
                    rate = done_n / max(elapsed, 1e-4)
                    rem_s = (num_frames - done_n) / max(rate, 1e-4)
                    if self.dashboard is not None:
                        fin_dt_d = datetime.now() + timedelta(seconds=rem_s)
                        self.dashboard.update_state(
                            render_done=done_n,
                            render_total=num_frames,
                            render_status=f"Render ({r_mode}): {done_n}/{num_frames} ({rate:.1f} fps)",
                            eta_str=f"ETA: {rem_s:5.1f}s (Finish @ {fin_dt_d.strftime('%H:%M:%S')})",
                        )
                    if done_n == 1 or done_n % max(1, num_frames // 5) == 0 or done_n == num_frames:
                        fin_dt = datetime.now() + timedelta(seconds=rem_s)
                        self.logger.info(
                            f"[HPC Render:{r_mode}] {done_n:03d}/{num_frames:03d} frames "
                            f"({rate:.2f} fps cluster) | ETA: {rem_s:5.1f}s (Finish @ {fin_dt.strftime('%H:%M:%S')})"
                        )

            def remote_render_worker(nid: str, sess: ConnectedClientSession) -> None:
                max_r = max(1, int(self.config.cluster.max_task_retries))
                while True:
                    with q_lock:
                        if not frame_queue:
                            return
                        idx = frame_queue.popleft()

                    # Load and compress frame ONCE outside the retry loop
                    try:
                        f_num, _, _, sink_act, cum_ml, in_box_ml, inj_ml, comp_payload, has_spd, spd_scale = load_frame_for_render(
                            idx, need_compressed=True
                        )
                    except Exception as load_exc:
                        self.logger.warning(f"[HPC Render] Failed loading frame {idx}: {load_exc}")
                        continue

                    rendered_ok = False
                    for attempt in range(1, max_r + 1):
                        try:
                            t0 = time.perf_counter()
                            with sess.sock_lock:
                                send_framed_message(
                                    sess.sock,
                                    {
                                        "type": "RENDER_FRAME",
                                        "idx": idx,
                                        "frame_index": f_num,
                                        "sink_active": sink_act,
                                        "cum_ml": cum_ml,
                                        "in_box_ml": in_box_ml,
                                        "inj_ml": inj_ml,
                                        "mean_spd": mean_speeds[idx],
                                        "max_spd": max_speeds[idx],
                                        "norm_vmax": norm_vmax_list[idx],
                                        "has_speed": has_spd,
                                        "speed_scale": spd_scale,
                                    },
                                    comp_payload,
                                )
                                resp_hdr, png_bytes, _ = recv_framed_message(sess.sock)
                            if resp_hdr.get("type") == "NACK_CORRUPT":
                                with self._stats_lock:
                                    self.reprocessed_packets += 1
                                continue
                            if resp_hdr.get("type") != "RENDER_RESULT" or not png_bytes.startswith(PNG_SIGNATURE):
                                with self._stats_lock:
                                    self.reprocessed_packets += 1
                                continue
                            record_rendered_frame(nid, idx, png_bytes, time.perf_counter() - t0)
                            rendered_ok = True
                            break
                        except PacketCorruptionError:
                            with self._stats_lock:
                                self.reprocessed_packets += 1
                            continue
                        except Exception as exc:
                            self.logger.warning(
                                f"[HPC Render Redundancy] Client '{nid}' lost during frame {idx} ({exc}); re-queueing frame!"
                            )
                            self._mark_client_dead(nid)
                            with q_lock:
                                frame_queue.appendleft(idx)
                            return

                    if not rendered_ok:
                        self._mark_client_dead(nid)
                        with q_lock:
                            frame_queue.appendleft(idx)
                        return

            # Start remote client render dispatchers
            r_threads: List[threading.Thread] = []
            for nid, sess in ready_clients:
                t = threading.Thread(target=remote_render_worker, args=(nid, sess), daemon=True)
                t.start()
                r_threads.append(t)

            # Host local render worker runs concurrently on main thread (Matplotlib Agg safe)
            host_renderer = PersistentFrameRenderer(
                metadata=recreator.metadata,
                stl_solid_mask=recreator.stl_solid_mask,
                centered_triangles_mm=recreator.centered_triangles_mm,
                times_s=times_s,
                inst_rates=inst_rates,
                avg_rates=avg_rates,
                sink_rates=sink_rates,
                mean_speeds_mm_s=mean_speeds,
                cfg=rcfg,
                mode=r_mode,
            )
            try:
                while True:
                    with q_lock:
                        if not frame_queue:
                            break
                        idx = frame_queue.popleft()
                    t0 = time.perf_counter()
                    f_num, alpha, spd_3d, sink_act, cum_ml, in_box_ml, inj_ml, _, _, _ = load_frame_for_render(
                        idx, need_compressed=False
                    )
                    png_bytes = host_renderer.render_frame_to_png_bytes(
                        idx=idx,
                        f_num=f_num,
                        alpha=alpha,
                        speed_3d=spd_3d,
                        sink_active=sink_act,
                        cum_ml=cum_ml,
                        in_box_ml=in_box_ml,
                        inj_ml=inj_ml,
                        mean_spd=mean_speeds[idx],
                        max_spd=max_speeds[idx],
                        norm_vmax=norm_vmax_list[idx],
                    )
                    record_rendered_frame("host-local", idx, png_bytes, time.perf_counter() - t0)

                for t in r_threads:
                    t.join()

                # Final sweep: if any remote client died mid-frame after host loop exited, render leftovers locally
                while True:
                    with q_lock:
                        if not frame_queue:
                            break
                        idx = frame_queue.popleft()
                    t0 = time.perf_counter()
                    f_num, alpha, spd_3d, sink_act, cum_ml, in_box_ml, inj_ml, _, _, _ = load_frame_for_render(
                        idx, need_compressed=False
                    )
                    png_bytes = host_renderer.render_frame_to_png_bytes(
                        idx=idx, f_num=f_num, alpha=alpha, speed_3d=spd_3d,
                        sink_active=sink_act, cum_ml=cum_ml, in_box_ml=in_box_ml, inj_ml=inj_ml,
                        mean_spd=mean_speeds[idx], max_spd=max_speeds[idx], norm_vmax=norm_vmax_list[idx],
                    )
                    record_rendered_frame("host-local", idx, png_bytes, time.perf_counter() - t0)
            finally:
                host_renderer.close()
                self._render_running_phase = False

            total_rendered_pngs += num_frames
            stitched = recreator.stitch_renders_to_video(
                num_frames=num_frames,
                accelerator=self.accelerator,
                fps=eff_fps,
                filename_prefix=prefix,
                video_filename=vid_name,
            )
            if active_mode == "both" and r_mode == "speed" and rcfg.output_video_name != vid_name:
                if stitched is not None:
                    try:
                        shutil.copy2(stitched, recreator.folder / rcfg.output_video_name)
                    except Exception:
                        recreator.stitch_renders_to_video(
                            num_frames=num_frames,
                            accelerator=self.accelerator,
                            fps=eff_fps,
                            filename_prefix=prefix,
                            video_filename=rcfg.output_video_name,
                        )

        dt_render_all = time.perf_counter() - t_render_all_0
        self.logger.info(
            f"[HPC Render Complete] Rendered {total_rendered_pngs} frames in {dt_render_all:.2f}s "
            f"({total_rendered_pngs / max(dt_render_all, 1e-4):.2f} fps) | Per-Node Frames: {node_frame_counts}"
        )
        return {
            "total_frames_rendered": total_rendered_pngs,
            "wall_time_s": round(dt_render_all, 3),
            "effective_fps": round(total_rendered_pngs / max(dt_render_all, 1e-4), 2),
            "node_frame_counts": node_frame_counts,
        }

    def run_standalone_cluster_recreation(self, fps: Optional[int] = None) -> Dict[str, Any]:
        """Accept clients on the LAN and run distributed HPC rendering on existing saved frames."""
        self.discovery.start_host_responder()
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind((self.config.cluster.fallback_bind_ip, self.config.cluster.port))
        server_sock.listen(16)
        try:
            self._accept_clients(server_sock)
            return self.run_cluster_recreation(fps=fps)
        finally:
            with self._clients_lock:
                all_s = list(self.clients.values()) + list(self._pending_clients.values())
                self.clients.clear()
                self._pending_clients.clear()
            for sess in all_s:
                try:
                    send_framed_message(sess.sock, {"type": "SHUTDOWN"})
                    sess.sock.close()
                except Exception:
                    pass
            try:
                server_sock.close()
            except Exception:
                pass
            self.discovery.stop()

    def shutdown(self) -> None:
        if self.dashboard is not None:
            self.dashboard.stop()
        self.recorder.shutdown()
        self.discovery.stop()
        self.accelerator.shutdown()
        self.logger.close()
