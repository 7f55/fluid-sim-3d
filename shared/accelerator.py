"""
Hardware Acceleration Manager supporting:
  1. Cross-Vendor Vulkan GPU Compute (`AcceleratorBackend.VULKAN`) via SPIR-V shaders
  2. Multi-Core CPU Parallel Processing (`AcceleratorBackend.CPU`) via Numba prange
  3. Deprecated Legacy Backends (`mode = "deprecated"` in `config.toml`):
     - NVIDIA CUDA GPU (`deprecated/cuda_backend.py`)
     - Intel Quick Sync Video (`deprecated/qsv_backend.py`)

Only one backend is active at a time. Standard `auto` mode prefers Vulkan GPU Compute
and falls back to Multi-Core CPU Parallel without loading deprecated backends.
"""
from __future__ import annotations

import copy
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict
import numpy as np
from numba import config as numba_config, get_num_threads, set_num_threads

from physics_config import AcceleratorBackend, BoxBoundaryConfig, SimulationConfig3D
from vulkan_compute import VulkanComputeContext
from parallel_kernels import (
    compute_divergence_3d_cpu,
    compute_divergence_eb_3d_cpu,
    project_velocity_3d_cpu,
    project_velocity_eb_3d_cpu,
    solve_pressure_multigrid_3d_cpu,
    solve_pressure_multigrid_eb_3d_cpu,
    solve_pressure_pcg_3d_cpu,
    solve_pressure_pcg_eb_3d_cpu,
    solve_pressure_red_black_3d_cpu,
    solve_pressure_red_black_eb_3d_cpu,
)

# Ensure project root is on sys.path so `deprecated/` package can be imported when requested
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))


class HardwareAccelerator(ABC):
    """Abstract base class for 3D Navier-Stokes compute & media acceleration."""

    def __init__(self, backend_type: AcceleratorBackend, num_threads: int | None = None):
        self.backend_type = backend_type
        cpu_cores = os.cpu_count() or 4
        max_numba_threads = max(1, int(getattr(numba_config, "NUMBA_NUM_THREADS", cpu_cores)))
        requested = cpu_cores if num_threads is None else int(num_threads)
        self.num_threads = max(1, min(requested, max_numba_threads))
        try:
            set_num_threads(self.num_threads)
        except Exception:
            self.num_threads = max(1, int(get_num_threads()))
        self.executor = None

    @property
    def active_cpu_threads(self) -> int:
        return int(get_num_threads())

    @abstractmethod
    def device_summary(self) -> str:
        """Return human-readable description of the active accelerator."""
        pass

    @abstractmethod
    def preferred_video_encoder(self) -> list[str]:
        """Return FFmpeg video encoder arguments for recreation video encoding."""
        pass

    def solve_pressure_and_project_3d(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        div: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        inflow_left: bool,
        theta: np.ndarray | None = None,
        area_x: np.ndarray | None = None,
        area_y: np.ndarray | None = None,
        area_z: np.ndarray | None = None,
    ) -> None:
        """
        Default CPU-parallel implementation of 3D divergence, Red-Black SOR pressure Poisson,
        and velocity projection (supports both Cut-Cell Embedded Boundary and Binary Staircase).
        """
        bc = config.box_boundaries
        psolver = str(getattr(config, "pressure_solver", "sor")).strip().lower()
        use_eb = (
            getattr(config, "embedded_boundary", True)
            and theta is not None
            and area_x is not None
            and area_y is not None
            and area_z is not None
        )
        if use_eb:
            compute_divergence_eb_3d_cpu(
                u, v, w, div, theta, area_x, area_y, area_z, config.dx, config.dy, config.dz
            )
            if psolver == "mg_sor":
                solve_pressure_multigrid_eb_3d_cpu(
                    p, div, theta, area_x, area_y, area_z,
                    config.dx, config.dy, config.dz, config.sor_omega, config.pressure_iterations,
                    bc.left, bc.right, bc.front, bc.back, bc.bottom, bc.top, inflow_left,
                )
            elif psolver == "pcg":
                solve_pressure_pcg_eb_3d_cpu(
                    p, div, theta, area_x, area_y, area_z,
                    config.dx, config.dy, config.dz, config.pressure_iterations,
                    bc.left, bc.right, bc.front, bc.back, bc.bottom, bc.top, inflow_left,
                )
            else:
                solve_pressure_red_black_eb_3d_cpu(
                    p, div, theta, area_x, area_y, area_z,
                    config.dx, config.dy, config.dz, config.sor_omega, config.pressure_iterations,
                    bc.left, bc.right, bc.front, bc.back, bc.bottom, bc.top, inflow_left,
                )
            project_velocity_eb_3d_cpu(
                u, v, w, p, theta, area_x, area_y, area_z, config.dx, config.dy, config.dz
            )
        else:
            compute_divergence_3d_cpu(u, v, w, div, solid, config.dx, config.dy, config.dz)
            if psolver == "mg_sor":
                solve_pressure_multigrid_3d_cpu(
                    p, div, solid, config.dx, config.dy, config.dz,
                    config.sor_omega, config.pressure_iterations,
                    bc.left, bc.right, bc.front, bc.back, bc.bottom, bc.top, inflow_left,
                )
            elif psolver == "pcg":
                solve_pressure_pcg_3d_cpu(
                    p, div, solid, config.dx, config.dy, config.dz,
                    config.pressure_iterations,
                    bc.left, bc.right, bc.front, bc.back, bc.bottom, bc.top, inflow_left,
                )
            else:
                solve_pressure_red_black_3d_cpu(
                    p, div, solid, config.dx, config.dy, config.dz,
                    config.sor_omega, config.pressure_iterations,
                    bc.left, bc.right, bc.front, bc.back, bc.bottom, bc.top, inflow_left,
                )
            project_velocity_3d_cpu(u, v, w, p, solid, config.dx, config.dy, config.dz)

    def shutdown(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False)
            self.executor = None


class CPUParallelAccelerator(HardwareAccelerator):
    """Multi-core CPU Parallel backend using Numba prange and ThreadPoolExecutor."""

    def __init__(self, num_threads: int | None = None):
        super().__init__(AcceleratorBackend.CPU, num_threads=num_threads)

    def device_summary(self) -> str:
        return f"CPU Parallel Processing (Numba SIMD + OpenMP, {self.active_cpu_threads} threads)"

    def preferred_video_encoder(self) -> list[str]:
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20"]


class VulkanComputeAccelerator(HardwareAccelerator):
    """
    Cross-vendor Vulkan GPU Compute backend (`backend = "vulkan"`) using Vulkan SPIR-V
    compute shaders (`wgpu` / `libvulkan`) for the 3D Navier-Stokes divergence, Red-Black
    SOR pressure Poisson, and velocity projection steps across NVIDIA, AMD, and Intel GPUs.
    Automatically falls back to CPU parallel kernels if no Vulkan GPU adapter is available.
    """

    def __init__(self, num_threads: int | None = None):
        super().__init__(AcceleratorBackend.VULKAN, num_threads=num_threads)
        self.vk_ctx = VulkanComputeContext(allow_cpu_adapter=False)
        self.vulkan_available = bool(self.vk_ctx.available and self.vk_ctx.is_hardware_gpu)
        self.gpu_name = (
            self.vk_ctx.device_name
            if self.vulkan_available
            else "None (Fallback to CPU Parallel)"
        )
        self.adapter_type = self.vk_ctx.adapter_type
        self.max_buffer_mb = self.vk_ctx.max_buffer_mb
        self._logger = logging.getLogger("FluidSim3D")
        self._vk_consecutive_failures = 0
        self._vk_total_fallbacks = 0
        self._vk_max_failures = 3
        self._vk_circuit_open = False

    def device_summary(self) -> str:
        if self.vulkan_available and not self._vk_circuit_open:
            drv = f", {self.vk_ctx.driver_desc}" if self.vk_ctx.driver_desc else ""
            return (
                f"Vulkan GPU Compute Active ({self.gpu_name} [{self.adapter_type}, "
                f"{self.vk_ctx.backend_type}{drv}]) + {self.active_cpu_threads} CPU threads"
            )
        if self.vulkan_available and self._vk_circuit_open:
            return (
                f"Vulkan GPU Compute [CIRCUIT BREAKER -> CPU Parallel Failover on "
                f"{self.active_cpu_threads} threads | fallbacks={self._vk_total_fallbacks}]"
            )
        return (
            f"Vulkan GPU Compute Requested (No hardware Vulkan GPU detected -> "
            f"Running CPU Parallel Fallback on {self.active_cpu_threads} threads)"
        )

    def preferred_video_encoder(self) -> list[str]:
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20"]

    def run_vulkan_momentum_pre_step(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        alpha: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        dt: float,
    ) -> bool:
        if not self.vulkan_available or self._vk_circuit_open or not getattr(config, "vulkan_full_substep", False):
            return False
        return self.vk_ctx.run_momentum_pre_step_3d(u, v, w, alpha, solid, config, dt)

    def solve_pressure_and_project_3d(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        div: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        inflow_left: bool,
        theta: np.ndarray | None = None,
        area_x: np.ndarray | None = None,
        area_y: np.ndarray | None = None,
        area_z: np.ndarray | None = None,
    ) -> None:
        psolver = str(getattr(config, "pressure_solver", "sor")).strip().lower()
        if not self.vulkan_available or self._vk_circuit_open or psolver in ("mg_sor", "pcg"):
            super().solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )
            return

        # Snapshot pre-step velocities/pressure only on small fallback or catch in-place faults safely
        try:
            self.vk_ctx.solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )
            if not (
                np.all(np.isfinite(u))
                and np.all(np.isfinite(v))
                and np.all(np.isfinite(w))
                and np.all(np.isfinite(p))
            ):
                raise RuntimeError("Vulkan GPU returned non-finite (NaN/Inf) pressure/velocity fields")
            self._vk_consecutive_failures = 0
        except Exception as exc:
            self._vk_consecutive_failures += 1
            self._vk_total_fallbacks += 1
            np.nan_to_num(u, copy=False, nan=0.0, posinf=4500.0, neginf=-4500.0)
            np.nan_to_num(v, copy=False, nan=0.0, posinf=4500.0, neginf=-4500.0)
            np.nan_to_num(w, copy=False, nan=0.0, posinf=4500.0, neginf=-4500.0)
            np.nan_to_num(p, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            if self._vk_consecutive_failures >= self._vk_max_failures:
                self._vk_circuit_open = True
                self._logger.warning(
                    f"[Vulkan Redundancy] Circuit breaker tripped after {self._vk_consecutive_failures} "
                    f"fault(s) ({exc}); switching permanently to CPU Parallel failover."
                )
            else:
                self._logger.warning(
                    f"[Vulkan Redundancy] GPU fault ({exc}); failing over substep to CPU Parallel "
                    f"({self._vk_consecutive_failures}/{self._vk_max_failures})."
                )
            super().solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )

    def shutdown(self) -> None:
        self.vk_ctx.shutdown()
        super().shutdown()


class HybridCPUGPUAccelerator(HardwareAccelerator):
    """
    Production-Grade Simultaneous Multi-Core CPU + Vulkan GPU Compute Backend (`backend = "hybrid"`).

    Splits the 3D domain along the X-axis into two overlapping rectangular slabs (`halo = 1`):
      - GPU Slab (Vulkan SPIR-V Compute): `X[0 : split_x + 1]`
      - CPU Slab (Numba Multi-Core `prange`): `X[split_x - 1 : nx]`

    Both slabs execute CONCURRENTLY in parallel threads (Vulkan queue + Numba nogil `prange`),
    followed by a fast seam-coupling polish across `[split_x - 3 : split_x + 3]` to guarantee
    pressure & velocity continuity across the CPU/GPU boundary.

    Production Redundancies & Fault Tolerance:
      1. Automatic closed-loop EMA dynamic load balancing with hysteresis deadband (`>= 15%`
         imbalance and `>= 2` voxel shift) so Vulkan buffers aren't churned unnecessarily.
      2. Per-step GPU exception & NaN/Inf detection with automatic full-domain CPU failover
         (zero lost substeps or frames).
      3. Circuit breaker: after `max_gpu_failures` consecutive GPU faults, switches cleanly to
         `CPU_FAILOVER` mode with optional cooldown probe (`recovery_probe_interval` substeps).
      4. CPU worker exception redundancy: falls back to full-domain GPU if CPU worker fails.
      5. Small-grid guard (`nx < 16` or total cells `< 8192`) to avoid split overhead on tiny grids.
    """

    def __init__(
        self,
        num_threads: int | None = None,
        initial_gpu_fraction: float = 0.50,
        auto_balance: bool = True,
        max_gpu_failures: int = 3,
        recovery_probe_interval: int = 50,
    ):
        super().__init__(AcceleratorBackend.HYBRID, num_threads=num_threads)
        self._logger = logging.getLogger("FluidSim3D")
        self._lock = threading.Lock()
        self.vk_ctx = VulkanComputeContext(allow_cpu_adapter=False)
        self.vulkan_available = bool(self.vk_ctx.available and self.vk_ctx.is_hardware_gpu)
        self.gpu_name = (
            self.vk_ctx.device_name
            if self.vulkan_available
            else "None (CPU-Only Redundant Fallback)"
        )
        self.adapter_type = self.vk_ctx.adapter_type
        self.max_buffer_mb = self.vk_ctx.max_buffer_mb

        # Dynamic load-balancing state
        self.gpu_fraction = min(0.85, max(0.15, float(initial_gpu_fraction)))
        self.auto_balance = bool(auto_balance)
        self._gpu_ema_ms: float | None = None
        self._cpu_ema_ms: float | None = None
        self._steps_completed: int = 0
        self._last_split_x: int = 0
        self._rebalance_count: int = 0
        self._skip_next_ema_samples: int = 1  # Skip first warm-up step (shader compile / buffer alloc)

        # Persistent isolated slab buffers keyed by (split_x, nx, ny, nz, use_eb)
        # Prevents overlapping zero-copy views & eliminates per-substep slab allocation / PCIe EB churn
        self._slab_cache_key: tuple[int, int, int, int, bool] | None = None
        self._slab_bufs: Dict[str, Any] = {}
        self._slab_eb_src_ids: tuple[int, int, int, int] | None = None

        # Production circuit-breaker & redundancy telemetry
        self.max_gpu_failures = max(1, int(max_gpu_failures))
        self.recovery_probe_interval = max(10, int(recovery_probe_interval))
        self._gpu_consecutive_failures: int = 0
        self._total_gpu_fallbacks: int = 0
        self._total_cpu_fallbacks: int = 0
        self._circuit_open: bool = not self.vulkan_available
        self._steps_since_circuit_open: int = 0
        self._dual_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hybrid-worker")

    def device_summary(self) -> str:
        if self.vulkan_available and not self._circuit_open:
            drv = f", {self.vk_ctx.driver_desc}" if self.vk_ctx.driver_desc else ""
            bal = "Auto-Balanced" if self.auto_balance else "Fixed Split"
            return (
                f"Hybrid CPU+GPU Parallel Active ({self.gpu_name} [{self.adapter_type}{drv}] "
                f"+ {self.active_cpu_threads} CPU threads | {bal}, GPU={self.gpu_fraction * 100:.0f}%)"
            )
        if self.vulkan_available and self._circuit_open:
            return (
                f"Hybrid CPU+GPU [CIRCUIT BREAKER -> CPU_FAILOVER on {self.active_cpu_threads} threads "
                f"| GPU fallbacks={self._total_gpu_fallbacks}]"
            )
        return (
            f"Hybrid CPU+GPU Requested (No hardware Vulkan GPU detected -> "
            f"CPU-Only Redundant Fallback on {self.active_cpu_threads} threads)"
        )

    def preferred_video_encoder(self) -> list[str]:
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20"]

    def get_hybrid_stats(self) -> Dict[str, Any]:
        """Return structured production telemetry for run_summary.json & diagnostics."""
        with self._lock:
            return {
                "vulkan_available": self.vulkan_available,
                "gpu_name": self.gpu_name,
                "cpu_threads": self.active_cpu_threads,
                "circuit_state": "OPEN_CPU_FAILOVER" if self._circuit_open else "CLOSED_HYBRID",
                "gpu_fraction": round(self.gpu_fraction, 4),
                "last_split_x": self._last_split_x,
                "steps_completed": self._steps_completed,
                "rebalance_count": self._rebalance_count,
                "gpu_ema_ms": round(self._gpu_ema_ms, 3) if self._gpu_ema_ms is not None else None,
                "cpu_ema_ms": round(self._cpu_ema_ms, 3) if self._cpu_ema_ms is not None else None,
                "total_gpu_fallbacks": self._total_gpu_fallbacks,
                "total_cpu_fallbacks": self._total_cpu_fallbacks,
            }

    def _make_sub_config(
        self,
        base: SimulationConfig3D,
        sub_nx: int,
        is_gpu_left: bool,
    ) -> SimulationConfig3D:
        """Build a lightweight sub-domain config with Neumann interior seam boundary."""
        sub = copy.copy(base)
        sub.nx = int(sub_nx)
        sub.domain_x_mm = base.dx * float(sub_nx)
        bc = base.box_boundaries
        if is_gpu_left:
            sub.box_boundaries = BoxBoundaryConfig(
                left=bc.left,
                right=True,   # Interior seam uses Neumann continuity
                front=bc.front,
                back=bc.back,
                bottom=bc.bottom,
                top=bc.top,
            )
        else:
            sub.box_boundaries = BoxBoundaryConfig(
                left=True,    # Interior seam uses Neumann continuity
                right=bc.right,
                front=bc.front,
                back=bc.back,
                bottom=bc.bottom,
                top=bc.top,
            )
        return sub

    def _record_gpu_failure(self, reason: str) -> None:
        with self._lock:
            self._gpu_consecutive_failures += 1
            self._total_gpu_fallbacks += 1
            if self._gpu_consecutive_failures >= self.max_gpu_failures:
                if not self._circuit_open:
                    self._circuit_open = True
                    self._steps_since_circuit_open = 0
                    self._logger.warning(
                        f"[Hybrid Circuit Breaker] Tripped after {self._gpu_consecutive_failures} "
                        f"consecutive GPU fault(s) ({reason}). Switching to redundant CPU-Only failover."
                    )
            else:
                self._logger.warning(
                    f"[Hybrid Redundancy] GPU slab fault ({reason}); "
                    f"falling back to full-domain CPU for this substep "
                    f"({self._gpu_consecutive_failures}/{self.max_gpu_failures})."
                )

    def _update_load_balance(self, gpu_ms: float, cpu_ms: float, nx: int) -> None:
        with self._lock:
            self._steps_completed += 1
            if self._skip_next_ema_samples > 0:
                self._skip_next_ema_samples -= 1
                return

            self._gpu_ema_ms = gpu_ms if self._gpu_ema_ms is None else (0.25 * gpu_ms + 0.75 * self._gpu_ema_ms)
            self._cpu_ema_ms = cpu_ms if self._cpu_ema_ms is None else (0.25 * cpu_ms + 0.75 * self._cpu_ema_ms)

            if not self.auto_balance or (self._steps_completed % 4 != 0):
                return

            g_t = max(0.05, self._gpu_ema_ms)
            c_t = max(0.05, self._cpu_ema_ms)
            imbalance = abs(g_t - c_t) / max(g_t, c_t)
            if imbalance < 0.15:
                return  # Hysteresis deadband prevents Vulkan buffer thrashing

            # Compute throughput ratio (cells/ms) for each device
            g_rate = self.gpu_fraction / g_t
            c_rate = (1.0 - self.gpu_fraction) / c_t
            target_frac = g_rate / max(1e-9, g_rate + c_rate)
            # Damped step (50% toward target) clamped to [0.15, 0.85]
            new_frac = min(0.85, max(0.15, 0.5 * self.gpu_fraction + 0.5 * target_frac))
            old_split = max(4, min(nx - 4, int(round(nx * self.gpu_fraction))))
            new_split = max(4, min(nx - 4, int(round(nx * new_frac))))
            if abs(new_split - old_split) >= 2:
                self.gpu_fraction = new_frac
                self._rebalance_count += 1
                # Skip the next step from EMA since buffer reallocation occurs on split change
                self._skip_next_ema_samples = 1

    def _polish_seam(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        div: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        split_x: int,
        inflow_left: bool,
        theta: np.ndarray | None,
        area_x: np.ndarray | None,
        area_y: np.ndarray | None,
        area_z: np.ndarray | None,
    ) -> None:
        """
        Fast seam-coupling pressure-correction pass on an isolated 6-voxel strip
        `[split_x - 3 : split_x + 3]` on CPU (<0.2 ms) to remove residual divergence
        at the CPU/GPU seam without double-projecting the existing pressure gradient.
        """
        nx = u.shape[0]
        x0 = max(0, split_x - 3)
        x1 = min(nx, split_x + 3)
        if x1 - x0 < 4:
            return

        seam_cfg = copy.copy(config)
        seam_cfg.nx = x1 - x0
        seam_cfg.domain_x_mm = config.dx * float(seam_cfg.nx)
        seam_cfg.pressure_iterations = min(6, max(2, config.pressure_iterations // 6))
        seam_cfg.pressure_solver = "sor"
        bc = config.box_boundaries
        seam_cfg.box_boundaries = BoxBoundaryConfig(
            left=True if x0 > 0 else bc.left,
            right=True if x1 < nx else bc.right,
            front=bc.front,
            back=bc.back,
            bottom=bc.bottom,
            top=bc.top,
        )

        # Explicit isolated copies (NOT zero-copy views) so outer ghost planes are never mutated
        u_s = u[x0:x1].copy()
        v_s = v[x0:x1].copy()
        w_s = w[x0:x1].copy()
        # Solve for a zero-initialized incremental pressure correction `dp` so grad(p) is NOT subtracted twice!
        dp_s = np.zeros_like(u_s)
        d_s = np.zeros_like(u_s)
        s_s = solid[x0:x1].copy()
        th_s = theta[x0:x1] if theta is not None else None
        ax_s = area_x[x0:x1] if area_x is not None else None
        ay_s = area_y[x0:x1] if area_y is not None else None
        az_s = area_z[x0:x1] if area_z is not None else None

        super().solve_pressure_and_project_3d(
            u_s, v_s, w_s, dp_s, d_s, s_s, seam_cfg,
            inflow_left=(inflow_left and x0 == 0),
            theta=th_s, area_x=ax_s, area_y=ay_s, area_z=az_s,
        )

        # Write back only the interior of the seam strip (excluding outer ghost planes)
        w0 = 1 if x0 > 0 else 0
        w1 = (x1 - x0) - 1 if x1 < nx else (x1 - x0)
        u[x0 + w0 : x0 + w1] = u_s[w0:w1]
        v[x0 + w0 : x0 + w1] = v_s[w0:w1]
        w[x0 + w0 : x0 + w1] = w_s[w0:w1]
        p[x0 + w0 : x0 + w1] += dp_s[w0:w1]
        div[x0 + w0 : x0 + w1] = d_s[w0:w1]

    def _get_isolated_slab_buffers(
        self,
        split_x: int,
        nx: int,
        ny: int,
        nz: int,
        theta: np.ndarray | None,
        area_x: np.ndarray | None,
        area_y: np.ndarray | None,
        area_z: np.ndarray | None,
    ) -> Dict[str, Any]:
        use_eb = (
            theta is not None
            and area_x is not None
            and area_y is not None
            and area_z is not None
        )
        key = (split_x, nx, ny, nz, use_eb)
        g_shape = (split_x + 1, ny, nz)
        c_shape = (nx - (split_x - 1), ny, nz)

        if self._slab_cache_key != key:
            self._slab_bufs = {
                "u_g": np.empty(g_shape, dtype=np.float64),
                "v_g": np.empty(g_shape, dtype=np.float64),
                "w_g": np.empty(g_shape, dtype=np.float64),
                "p_g": np.empty(g_shape, dtype=np.float64),
                "d_g": np.empty(g_shape, dtype=np.float64),
                "s_g": np.empty(g_shape, dtype=np.int8),
                "u_c": np.empty(c_shape, dtype=np.float64),
                "v_c": np.empty(c_shape, dtype=np.float64),
                "w_c": np.empty(c_shape, dtype=np.float64),
                "p_c": np.empty(c_shape, dtype=np.float64),
                "d_c": np.empty(c_shape, dtype=np.float64),
                "s_c": np.empty(c_shape, dtype=np.int8),
                "th_g": np.empty(g_shape, dtype=np.float64) if use_eb else None,
                "ax_g": np.empty(g_shape, dtype=np.float64) if use_eb else None,
                "ay_g": np.empty(g_shape, dtype=np.float64) if use_eb else None,
                "az_g": np.empty(g_shape, dtype=np.float64) if use_eb else None,
                "th_c": np.empty(c_shape, dtype=np.float64) if use_eb else None,
                "ax_c": np.empty(c_shape, dtype=np.float64) if use_eb else None,
                "ay_c": np.empty(c_shape, dtype=np.float64) if use_eb else None,
                "az_c": np.empty(c_shape, dtype=np.float64) if use_eb else None,
            }
            self._slab_cache_key = key
            self._slab_eb_src_ids = None

        if use_eb and theta is not None and area_x is not None and area_y is not None and area_z is not None:
            eb_ids = (id(theta), id(area_x), id(area_y), id(area_z))
            if self._slab_eb_src_ids != eb_ids:
                np.copyto(self._slab_bufs["th_g"], theta[: split_x + 1])
                np.copyto(self._slab_bufs["ax_g"], area_x[: split_x + 1])
                np.copyto(self._slab_bufs["ay_g"], area_y[: split_x + 1])
                np.copyto(self._slab_bufs["az_g"], area_z[: split_x + 1])
                np.copyto(self._slab_bufs["th_c"], theta[split_x - 1 :])
                np.copyto(self._slab_bufs["ax_c"], area_x[split_x - 1 :])
                np.copyto(self._slab_bufs["ay_c"], area_y[split_x - 1 :])
                np.copyto(self._slab_bufs["az_c"], area_z[split_x - 1 :])
                self._slab_eb_src_ids = eb_ids

        return self._slab_bufs

    def solve_pressure_and_project_3d(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        div: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        inflow_left: bool,
        theta: np.ndarray | None = None,
        area_x: np.ndarray | None = None,
        area_y: np.ndarray | None = None,
        area_z: np.ndarray | None = None,
    ) -> None:
        nx, ny, nz = u.shape
        psolver = str(getattr(config, "pressure_solver", "sor")).strip().lower()

        # Delegate non-SOR pressure solvers (Multigrid / PCG) to CPU so both slabs never run mismatched solvers
        if not self.vulkan_available or psolver in ("mg_sor", "pcg"):
            super().solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )
            return

        # Redundancy 1: Circuit breaker check with periodic cooldown recovery probe (synchronized)
        with self._lock:
            circuit_open = self._circuit_open
            if circuit_open:
                self._steps_since_circuit_open += 1
                if self._steps_since_circuit_open < self.recovery_probe_interval:
                    use_cpu_only = True
                else:
                    self._steps_since_circuit_open = 0
                    use_cpu_only = False
            else:
                use_cpu_only = False
            cur_gpu_frac = self.gpu_fraction

        if use_cpu_only:
            super().solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )
            return

        # Redundancy 2: Small-grid guard (avoid split overhead on tiny test domains)
        if nx < 16 or (nx * ny * nz) < 8192:
            try:
                self.vk_ctx.solve_pressure_and_project_3d(
                    u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
                )
                if not (
                    np.all(np.isfinite(u))
                    and np.all(np.isfinite(v))
                    and np.all(np.isfinite(w))
                    and np.all(np.isfinite(p))
                ):
                    raise RuntimeError("Non-finite (NaN/Inf) values returned by Vulkan GPU small-grid probe")
                with self._lock:
                    self._gpu_consecutive_failures = 0
                    if self._circuit_open:
                        self._circuit_open = False
                        self._logger.info("[Hybrid Circuit Breaker] Small-grid GPU probe succeeded; restored Hybrid mode.")
                return
            except Exception as exc:
                self._record_gpu_failure(str(exc))
                super().solve_pressure_and_project_3d(
                    u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
                )
                return

        split_x = max(4, min(nx - 4, int(round(nx * cur_gpu_frac))))
        with self._lock:
            self._last_split_x = split_x

        # Copy into persistent ISOLATED overlapping X-slabs (halo = 1 voxel on each side of split_x)
        # GPU slab: [0 : split_x + 1]  |  CPU slab: [split_x - 1 : nx]
        # Because these are true independent buffers (never views), GPU & CPU have ZERO data race
        # and original u, v, w, p, div remain 100% untouched on failover.
        bufs = self._get_isolated_slab_buffers(split_x, nx, ny, nz, theta, area_x, area_y, area_z)
        u_g, v_g, w_g, p_g, d_g, s_g = bufs["u_g"], bufs["v_g"], bufs["w_g"], bufs["p_g"], bufs["d_g"], bufs["s_g"]
        u_c, v_c, w_c, p_c, d_c, s_c = bufs["u_c"], bufs["v_c"], bufs["w_c"], bufs["p_c"], bufs["d_c"], bufs["s_c"]
        th_g, ax_g, ay_g, az_g = bufs["th_g"], bufs["ax_g"], bufs["ay_g"], bufs["az_g"]
        th_c, ax_c, ay_c, az_c = bufs["th_c"], bufs["ax_c"], bufs["ay_c"], bufs["az_c"]

        np.copyto(u_g, u[: split_x + 1])
        np.copyto(v_g, v[: split_x + 1])
        np.copyto(w_g, w[: split_x + 1])
        np.copyto(p_g, p[: split_x + 1])
        np.copyto(d_g, div[: split_x + 1])
        np.copyto(s_g, solid[: split_x + 1])
        cfg_g = self._make_sub_config(config, split_x + 1, is_gpu_left=True)

        np.copyto(u_c, u[split_x - 1 :])
        np.copyto(v_c, v[split_x - 1 :])
        np.copyto(w_c, w[split_x - 1 :])
        np.copyto(p_c, p[split_x - 1 :])
        np.copyto(d_c, div[split_x - 1 :])
        np.copyto(s_c, solid[split_x - 1 :])
        cfg_c = self._make_sub_config(config, nx - (split_x - 1), is_gpu_left=False)

        def _run_gpu() -> float:
            t0 = time.perf_counter()
            self.vk_ctx.solve_pressure_and_project_3d(
                u_g, v_g, w_g, p_g, d_g, s_g, cfg_g, inflow_left, th_g, ax_g, ay_g, az_g
            )
            return (time.perf_counter() - t0) * 1000.0

        def _run_cpu() -> float:
            t0 = time.perf_counter()
            super(HybridCPUGPUAccelerator, self).solve_pressure_and_project_3d(
                u_c, v_c, w_c, p_c, d_c, s_c, cfg_c, False, th_c, ax_c, ay_c, az_c
            )
            return (time.perf_counter() - t0) * 1000.0

        # Dispatch Vulkan GPU and Multi-Core CPU CONCURRENTLY on isolated buffers
        fut_gpu = self._dual_pool.submit(_run_gpu)
        fut_cpu = self._dual_pool.submit(_run_cpu)

        gpu_err: Exception | None = None
        cpu_err: Exception | None = None
        gpu_ms = 0.0
        cpu_ms = 0.0

        try:
            gpu_ms = fut_gpu.result()
        except Exception as exc:
            gpu_err = exc

        try:
            cpu_ms = fut_cpu.result()
        except Exception as exc:
            cpu_err = exc

        # Redundancy 3: Validate finite outputs from GPU slab (catch driver glitches/TDR NaNs)
        if gpu_err is None:
            if not (
                np.all(np.isfinite(u_g))
                and np.all(np.isfinite(v_g))
                and np.all(np.isfinite(w_g))
                and np.all(np.isfinite(p_g))
            ):
                gpu_err = RuntimeError("Non-finite (NaN/Inf) values returned by Vulkan GPU slab")

        if gpu_err is not None:
            # Failover cleanly: original u, v, w, p, div are 100% untouched! Run full domain on CPU.
            self._record_gpu_failure(str(gpu_err))
            super().solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )
            return

        if cpu_err is not None:
            # Redundancy 4: Unexpected CPU slab fault -> attempt full domain on healthy GPU, fallback to CPU
            with self._lock:
                self._total_cpu_fallbacks += 1
            self._logger.warning(
                f"[Hybrid Redundancy] CPU slab fault ({cpu_err}); completing full domain on Vulkan GPU."
            )
            try:
                self.vk_ctx.solve_pressure_and_project_3d(
                    u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
                )
                return
            except Exception as gpu_fb_err:
                self._record_gpu_failure(str(gpu_fb_err))
                super().solve_pressure_and_project_3d(
                    u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
                )
                return

        # Both GPU and CPU succeeded! Reset consecutive failure counter & close circuit if probing
        with self._lock:
            if self._gpu_consecutive_failures > 0 or self._circuit_open:
                self._gpu_consecutive_failures = 0
                if self._circuit_open:
                    self._circuit_open = False
                    self._logger.info("[Hybrid Circuit Breaker] GPU probe succeeded; restored Hybrid CPU+GPU mode.")

        # Stitch non-overlapping owned regions back into main arrays
        u[:split_x] = u_g[:split_x]
        v[:split_x] = v_g[:split_x]
        w[:split_x] = w_g[:split_x]
        p[:split_x] = p_g[:split_x]
        div[:split_x] = d_g[:split_x]

        u[split_x:] = u_c[1:]
        v[split_x:] = v_c[1:]
        w[split_x:] = w_c[1:]
        p[split_x:] = p_c[1:]
        div[split_x:] = d_c[1:]

        # Seam-coupling incremental pressure correction across [split_x - 3 : split_x + 3]
        self._polish_seam(
            u, v, w, p, div, solid, config, split_x, inflow_left, theta, area_x, area_y, area_z
        )

        # Closed-loop dynamic load balancing between CPU and GPU
        self._update_load_balance(gpu_ms=gpu_ms, cpu_ms=cpu_ms, nx=nx)

    def shutdown(self) -> None:
        # Always join dual-pool worker threads BEFORE destroying the Vulkan device
        # so no worker can call wgpuDevicePoll on a destroyed/lost device!
        self._dual_pool.shutdown(wait=True)
        self._slab_bufs.clear()
        self._slab_cache_key = None
        self._slab_eb_src_ids = None
        self.vk_ctx.shutdown()
        super().shutdown()


def _check_ffmpeg_encoder(encoder_name: str) -> bool:
    """Return True if FFmpeg is installed and lists `encoder_name`."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=4,
        )
        return encoder_name in res.stdout
    except Exception:
        return False


def create_accelerator(
    backend: AcceleratorBackend,
    num_threads: int | None = None,
    hardware_mode: str = "standard",
    deprecated_backend: str = "auto",
    hybrid_gpu_fraction: float = 0.50,
    hybrid_auto_balance: bool = True,
) -> HardwareAccelerator:
    """
    Factory that instantiates the requested hardware accelerator.
      - Standard mode (`hardware_mode = "standard"`, default):
        Supports `HYBRID` (Simultaneous CPU + Vulkan GPU), `VULKAN`, `CPU`, and `AUTO`
        (which checks Vulkan GPU Compute then CPU Parallel).
        Attempting to use `CUDA` or `QSV` without `mode = "deprecated"` in `config.toml`
        raises a ValueError directing the user to enable deprecated mode.
      - Deprecated mode (`hardware_mode = "deprecated"` or `backend = AcceleratorBackend.DEPRECATED`):
        Loads `CUDAAccelerator` or `IntelQuickSyncAccelerator` from the `deprecated/` folder.
    """
    mode_norm = str(hardware_mode).strip().lower()
    is_deprecated_mode = (mode_norm == "deprecated") or (backend == AcceleratorBackend.DEPRECATED)

    if backend in (AcceleratorBackend.CUDA, AcceleratorBackend.QSV) and not is_deprecated_mode:
        raise ValueError(
            f"Hardware backend '{backend.value}' has been moved to the 'deprecated/' folder "
            f"because it is not commonly used. To use '{backend.value}', set "
            f"`mode = \"deprecated\"` under `[hardware]` in `config.toml` "
            f"(or pass `--hardware-mode deprecated` / `--deprecated`)."
        )

    if is_deprecated_mode:
        from deprecated import create_deprecated_accelerator

        if backend in (AcceleratorBackend.CUDA, AcceleratorBackend.QSV):
            target = backend.value
        elif backend == AcceleratorBackend.HYBRID:
            return HybridCPUGPUAccelerator(
                num_threads=num_threads,
                initial_gpu_fraction=hybrid_gpu_fraction,
                auto_balance=hybrid_auto_balance,
            )
        elif backend == AcceleratorBackend.VULKAN:
            return VulkanComputeAccelerator(num_threads=num_threads)
        elif backend == AcceleratorBackend.CPU:
            return CPUParallelAccelerator(num_threads=num_threads)
        else:
            target = str(deprecated_backend).strip().lower() or "auto"
        return create_deprecated_accelerator(target=target, num_threads=num_threads)

    # Standard actively supported backends
    if backend == AcceleratorBackend.HYBRID:
        return HybridCPUGPUAccelerator(
            num_threads=num_threads,
            initial_gpu_fraction=hybrid_gpu_fraction,
            auto_balance=hybrid_auto_balance,
        )
    elif backend == AcceleratorBackend.VULKAN:
        return VulkanComputeAccelerator(num_threads=num_threads)
    elif backend == AcceleratorBackend.CPU:
        return CPUParallelAccelerator(num_threads=num_threads)
    else:
        # AUTO detection in standard mode: Vulkan GPU Compute -> Multi-Core CPU Parallel
        vk_acc = VulkanComputeAccelerator(num_threads=num_threads)
        if vk_acc.vulkan_available:
            return vk_acc
        vk_acc.shutdown()

        return CPUParallelAccelerator(num_threads=num_threads)


def create_client_accelerator(
    backend: str | AcceleratorBackend = "auto",
    num_threads: int | None = None,
    hybrid_gpu_fraction: float = 0.50,
    hybrid_auto_balance: bool = True,
) -> HardwareAccelerator:
    """Client-safe accelerator factory (strictly standard mode, never loads deprecated/)."""
    if isinstance(backend, AcceleratorBackend):
        be = backend
    else:
        bmap = {
            "auto": AcceleratorBackend.AUTO,
            "hybrid": AcceleratorBackend.HYBRID,
            "vulkan": AcceleratorBackend.VULKAN,
            "cpu": AcceleratorBackend.CPU,
        }
        be = bmap.get(str(backend).strip().lower(), AcceleratorBackend.AUTO)
    return create_accelerator(
        backend=be,
        num_threads=num_threads,
        hardware_mode="standard",
        hybrid_gpu_fraction=hybrid_gpu_fraction,
        hybrid_auto_balance=hybrid_auto_balance,
    )
