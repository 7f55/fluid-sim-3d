"""
DEPRECATED Legacy In-Program HPC Cluster Client (`deprecated/legacy_cluster_client.py`).

NOTICE:
  All active HPC Cluster Client interactions are now handled exclusively by the
  standalone zero-file-I/O client package in `client/client.py`:
      python client/client.py

  This file preserves the legacy `HPCClusterClient` class that previously lived
  inside `src/hpc_cluster.py` for archival / reference purposes, alongside a full
  zipped snapshot at `deprecated/legacy_cluster_client_backup.zip`.
"""
from __future__ import annotations

from dataclasses import asdict
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Optional
import zlib

import numpy as np

# Ensure `src/` is importable if this deprecated module is explicitly imported
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from accelerator import create_accelerator
from hpc_cluster import (
    BAKED_DEFAULT_MDNS_HOST,
    BAKED_DEFAULT_PORT,
    NetworkDiscoveryManager,
    NodeCalibrationProfile,
    PrismSubdomainWorker,
    SubdomainPrism,
    recv_framed_message,
    send_framed_message,
)
from physics_config import AcceleratorBackend, SimulationConfig3D


class HPCClusterClient:
    """
    [DEPRECATED] Legacy Diskless HPC Cluster Worker Node moved from `src/hpc_cluster.py`.
    Use `client/client.py` instead for all production cluster client connections.
    """

    def __init__(
        self,
        config: SimulationConfig3D,
        host_addr: Optional[str] = None,
        port: Optional[int] = None,
        num_threads: Optional[int] = None,
    ):
        self.config = config
        self.target_host = host_addr or config.cluster.default_host or BAKED_DEFAULT_MDNS_HOST
        self.target_port = int(port or config.cluster.port or BAKED_DEFAULT_PORT)
        self.num_threads = num_threads

        if platform.system().lower() == "windows" and config.vulkan_tdr_chunking == "auto":
            self.config.vulkan_tdr_chunking = True

        self.accelerator = create_accelerator(
            config.backend,
            num_threads=num_threads,
            hardware_mode=config.hardware_mode,
            deprecated_backend=config.deprecated_backend,
        )
        self.node_id = f"client-{socket.gethostname()}-{os.getpid()}"
        self.worker: Optional[PrismSubdomainWorker] = None

    def _calibrate_in_memory(self) -> NodeCalibrationProfile:
        from calibrate import MicroBenchmarker, SystemResourceDetector

        hw = SystemResourceDetector.inspect(
            accelerator=self.accelerator,
            output_dir=".",
            ram_safety_fraction=0.85,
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
        eff_vups = bench.effective_vups(self.config.pressure_iterations)
        tdr_on = (
            self.accelerator.backend_type == AcceleratorBackend.VULKAN
            and (
                platform.system().lower() == "windows"
                or bool(self.config.vulkan_tdr_chunking is True)
            )
        )
        return NodeCalibrationProfile(
            node_id=self.node_id,
            hostname=socket.gethostname(),
            os_name=f"{hw.os_name} {hw.os_release}",
            backend=self.accelerator.device_summary(),
            threads=self.accelerator.active_cpu_threads,
            raw_vups=bench.vups_raw,
            effective_vups=eff_vups,
            available_ram_mb=hw.available_ram_gb * 1024.0,
            safety_factor=0.85,
            is_host_worker=False,
            tdr_chunking_enabled=tdr_on,
        )

    def run(self) -> None:
        try:
            print(
                f"[DEPRECATED HPC Client] Calibrating hardware in RAM ({self.accelerator.device_summary()})...",
                flush=True,
            )
            cal_profile = self._calibrate_in_memory()
            resolved_ip, resolved_port = NetworkDiscoveryManager.resolve_cluster_host(
                target_host=self.target_host,
                port=self.target_port,
                discovery_port=self.config.cluster.discovery_port,
            )
            with socket.create_connection((resolved_ip, resolved_port), timeout=15.0) as sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(None)
                send_framed_message(
                    sock,
                    {"type": "CLIENT_HELLO", "profile": asdict(cal_profile)},
                )
                while True:
                    hdr, payload, _ = recv_framed_message(sock)
                    msg_type = hdr.get("type", "")
                    if msg_type == "INIT_GEOMETRY":
                        grid_shape = tuple(int(x) for x in hdr["grid_shape"])
                        domain_mm = tuple(float(x) for x in hdr["domain_mm"])
                        self.config.embedded_boundary = bool(hdr.get("embedded_boundary", True))
                        self.config.pressure_iterations = int(hdr.get("pressure_iterations", 28))
                        self.config.sor_omega = float(hdr.get("sor_omega", 1.75))
                        self.config.vorticity_confinement = float(hdr.get("vorticity_confinement", 1.65))

                        raw_geom = zlib.decompress(payload)
                        n_cells = int(np.prod(grid_shape))
                        solid = np.frombuffer(raw_geom[:n_cells], dtype=np.int8).reshape(grid_shape).copy()
                        f16_bytes = n_cells * 2
                        off = n_cells
                        theta = np.frombuffer(raw_geom[off : off + f16_bytes], dtype=np.float16).reshape(grid_shape).astype(np.float64)
                        off += f16_bytes
                        ax = np.frombuffer(raw_geom[off : off + f16_bytes], dtype=np.float16).reshape(grid_shape).astype(np.float64)
                        off += f16_bytes
                        ay = np.frombuffer(raw_geom[off : off + f16_bytes], dtype=np.float16).reshape(grid_shape).astype(np.float64)
                        off += f16_bytes
                        az = np.frombuffer(raw_geom[off : off + f16_bytes], dtype=np.float16).reshape(grid_shape).astype(np.float64)

                        self.worker = PrismSubdomainWorker(
                            node_id=self.node_id,
                            base_config=self.config,
                            accelerator=self.accelerator,
                            global_shape=grid_shape,  # type: ignore[arg-type]
                            domain_mm=domain_mm,      # type: ignore[arg-type]
                        )
                        self.worker.set_static_geometry(solid, theta, ax, ay, az)
                        send_framed_message(sock, {"type": "GEOMETRY_ACK", "node_id": self.node_id})

                    elif msg_type == "STEP_PRISM":
                        assert self.worker is not None
                        t0 = time.perf_counter()
                        prism = SubdomainPrism(**hdr["prism"])
                        force_full = bool(hdr.get("force_full", False))
                        self.worker.in_compressor.remap_bounds(prism.halo_bounds)
                        self.worker.out_compressor.remap_bounds(prism.core_bounds)
                        halo_fields = self.worker.in_compressor.decode(hdr["delta_meta"], payload)
                        core_out = self.worker.step_prism(
                            prism=prism,
                            halo_fields=halo_fields,
                            sim_time=float(hdr["sim_time"]),
                            dt=float(hdr["dt"]),
                            substeps=int(hdr["substeps"]),
                            sink_active=bool(hdr["sink_active"]),
                        )
                        out_meta, out_bytes = self.worker.out_compressor.encode(
                            core_out, bounds=prism.core_bounds, force_full=force_full
                        )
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
                    elif msg_type == "PING":
                        send_framed_message(sock, {"type": "PONG", "node_id": self.node_id})
                    elif msg_type == "SHUTDOWN":
                        break
        finally:
            self.accelerator.shutdown()
