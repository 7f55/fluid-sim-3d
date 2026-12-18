"""
Automated CFD Calibration, Resource Inspector, Micro-Benchmarker, and Time-Budget Voxel
Optimizer for the 3D Two-Phase Navier-Stokes Simulation (Air & Water at 30 °C).

Capabilities:
  1. Cross-Platform System Resource Detection (Windows & Linux):
     - Total & Available RAM (via `psutil` with `/proc/meminfo` & Win32 `ctypes` fallbacks)
       enforcing a <= 70% available RAM ceiling for 3D solver fields + temporary arrays.
     - Free Disk Space on the drive hosting `output_dir`, estimating `.npz` state frame and
       rendered `.png` consumption to enforce a <= 50% free storage ceiling.
     - Active Compute Accelerator detection (CPU Parallel, NVIDIA CUDA GPU + VRAM limits,
       or Intel Quick Sync QSV + SIMD threads).
  2. Non-Destructive Micro-Benchmarking Subroutine (< 5 seconds):
     - Runs a warm-up + timed trial on a miniature 3D two-phase grid (e.g. 40^3) using the
       active hardware accelerator.
     - Measures effective throughput in Voxel-Updates-Per-Second (VUPS) and isolates the
       Red-Black SOR pressure Poisson cost fraction to scale VUPS across arbitrary SOR
       iteration counts and voxel sizes `h`.
  3. O(h^-4) Time-Budget & Voxel Size Optimizer:
     - Computes adapted 3D domain extents (Lx, Ly, Lz) from the loaded STL model and
       padding rules.
     - Solves for the smallest voxel size `h = voxel_size_mm` satisfying:
         * Compute Time <= max_wall_time_hours * SafetyFactor (default 0.85)
           accounting for N_cells ~ O(h^-3) and CFL time step dt ~ O(h) => O(h^-4) effort.
         * RAM Footprint <= Available RAM * 0.70 (and GPU VRAM <= Free VRAM * 0.75 if CUDA).
         * Disk Storage  <= Free Disk Space * 0.50.
  4. Analytical CFD Accuracy & Quality Metrics Estimation:
     - Spatial Resolution Index: cells across nozzle radius (>= 4 voxels check) and
       narrowest inter-block STL channel/gap (>= 3 voxels check).
     - Numerical Discretization Error: truncation error metric O(h^p + dt^q) relative to
       a coarse baseline resolution.
     - Reynolds & Boundary Layer Resolution: grid Reynolds numbers Re_dx = U_max * h / nu
       for Water and Air at 30 °C, boundary layer thickness, and numerical diffusion ratio.
     - Expected Mass Conservation Drift: projected global VOF + divergence mass drift (< 1%).
  5. Formatted Terminal Summary, Tradeoff Table (Low / Balanced / Max Accuracy), and
     Comment-Preserving `config.toml` Auto-Updater.
"""
from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import multiprocessing
import sys
import threading
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure `shared/` package directory is on sys.path (source & PyInstaller frozen exe)
_SHARED_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
if _SHARED_DIR.exists() and str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from accelerator import HardwareAccelerator, create_accelerator
from fluid_solver import TwoPhaseNavierStokesSolver3D
from physics_config import (
    AIR_30C,
    WATER_30C,
    AcceleratorBackend,
    BoxBoundaryConfig,
    SimulationConfig3D,
    SinkConfig,
    StorageConfig,
    WindMode,
)
from state_recorder import encode_frame_payload
from stl_receiver import DEFAULT_SAMPLE_STL_PATH, SampleSTLGenerator, STLObjectReceiver, resolve_stl_path


# ==============================================================================
# 1. Cross-Platform System Resource Detection (Windows & Linux)
# ==============================================================================

@dataclass
class SystemHardwareReport:
    """Summary of detected OS, CPU, GPU/VRAM, RAM, and Disk resources."""
    os_name: str
    os_release: str
    architecture: str
    python_version: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    active_threads: int
    compute_backend: str
    accelerator_summary: str
    gpu_name: str
    gpu_vram_total_mb: float
    gpu_vram_free_mb: float
    total_ram_gb: float
    available_ram_gb: float
    ram_budget_gb: float
    ram_safety_fraction: float
    output_mount_path: str
    total_disk_gb: float
    free_disk_gb: float
    disk_budget_gb: float
    storage_safety_fraction: float
    gpu_max_buffer_mb: float = 0.0
    gpu_is_integrated: bool = False


class SystemResourceDetector:
    """
    Cross-platform (Windows, Linux, macOS) system hardware and resource inspector.
    Uses `psutil` when available and provides OS-native fallbacks (`/proc/meminfo`,
    Win32 `GlobalMemoryStatusEx`, `shutil.disk_usage`, `nvidia-smi`, and Numba CUDA).
    """

    @staticmethod
    def _detect_cpu_model() -> str:
        sys_name = platform.system().lower()
        if sys_name == "linux":
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if "model name" in line.lower():
                            return line.split(":", 1)[1].strip()
            except Exception:
                pass
        elif sys_name == "windows":
            try:
                import winreg
                key = winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                )
                model, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                winreg.CloseKey(key)
                if model:
                    return str(model).strip()
            except Exception:
                pass
        proc = platform.processor()
        return proc.strip() if proc and proc.strip() else f"{platform.machine()} Processor"

    @staticmethod
    def _detect_ram_bytes() -> Tuple[int, int]:
        """Return (total_ram_bytes, available_ram_bytes) across Linux and Windows."""
        if HAS_PSUTIL:
            try:
                vm = psutil.virtual_memory()
                return int(vm.total), int(vm.available)
            except Exception:
                pass

        sys_name = platform.system().lower()
        if sys_name == "linux" and Path("/proc/meminfo").exists():
            try:
                info: Dict[str, int] = {}
                with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        parts = line.split(":")
                        if len(parts) == 2:
                            key = parts[0].strip()
                            val_kb = int(parts[1].strip().split()[0])
                            info[key] = val_kb * 1024
                total = info.get("MemTotal", 8 * 1024**3)
                avail = info.get(
                    "MemAvailable",
                    info.get("MemFree", 0) + info.get("Buffers", 0) + info.get("Cached", 0),
                )
                return int(total), int(avail if avail > 0 else int(0.5 * total))
            except Exception:
                pass
        elif sys_name == "windows":
            try:
                class MEMORYSTATUSEX(ctypes.Structure):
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

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
                return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
            except Exception:
                pass

        return 8 * 1024**3, 4 * 1024**3

    @staticmethod
    def _detect_disk_bytes(output_dir: str | Path) -> Tuple[str, int, int]:
        """Return (resolved_existing_dir, total_disk_bytes, free_disk_bytes)."""
        target = Path(output_dir).resolve()
        probe = target
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if not probe.exists():
            probe = Path.cwd().resolve()

        if HAS_PSUTIL:
            try:
                du = psutil.disk_usage(str(probe))
                return str(probe), int(du.total), int(du.free)
            except Exception:
                pass

        du_std = shutil.disk_usage(str(probe))
        return str(probe), int(du_std.total), int(du_std.free)

    @staticmethod
    def _detect_gpu_and_vram(accelerator: HardwareAccelerator) -> Tuple[str, float, float]:
        """
        Return (gpu_name, total_vram_mb, free_vram_mb).
        Queries Numba CUDA runtime first, then `nvidia-smi`, then Intel QSV / DRI status.
        """
        gpu_name = "None (CPU Parallel Execution)"
        total_mb = 0.0
        free_mb = 0.0

        # 1. Check deprecated Numba CUDA context only if CUDA backend is active
        if accelerator.backend_type == AcceleratorBackend.CUDA:
            try:
                from deprecated.cuda_backend import HAS_NUMBA_CUDA, cuda
                if HAS_NUMBA_CUDA and cuda.is_available():
                    dev = cuda.get_current_device()
                    gpu_name = (
                        dev.name.decode("utf-8") if isinstance(dev.name, bytes) else str(dev.name)
                    )
                    ctx = cuda.current_context()
                    free_b, total_b = ctx.get_memory_info()
                    total_mb = float(total_b) / (1024.0 * 1024.0)
                    free_mb = float(free_b) / (1024.0 * 1024.0)
                    return gpu_name, total_mb, free_mb
            except Exception:
                pass

        # 2. Check Vulkan GPU Compute / Hybrid CPU+GPU first so non-NVIDIA GPUs are not misreported
        if accelerator.backend_type in (
            AcceleratorBackend.VULKAN,
            AcceleratorBackend.HYBRID,
        ) and getattr(accelerator, "vulkan_available", False):
            vk_name = getattr(accelerator, "gpu_name", "Vulkan GPU")
            vk_type = getattr(accelerator, "adapter_type", "GPU")
            mode_label = (
                "Hybrid CPU+GPU Vulkan Compute"
                if accelerator.backend_type == AcceleratorBackend.HYBRID
                else "Vulkan Compute"
            )
            gpu_name = f"{vk_name} ({vk_type} via {mode_label})"
            if "nvidia" in str(vk_name).lower():
                nvidia_smi = shutil.which("nvidia-smi")
                if nvidia_smi:
                    try:
                        res = subprocess.run(
                            [
                                nvidia_smi,
                                "--query-gpu=memory.total,memory.free",
                                "--format=csv,noheader,nounits",
                            ],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            timeout=3,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                            if len(parts) >= 2:
                                total_mb = float(parts[0])
                                free_mb = float(parts[1])
                    except Exception:
                        pass
            return gpu_name, total_mb, free_mb

        # 3. Check nvidia-smi CLI only when CUDA backend is selected (avoid attributing NVIDIA VRAM to CPU runs)
        if accelerator.backend_type == AcceleratorBackend.CUDA:
            nvidia_smi = shutil.which("nvidia-smi")
            if nvidia_smi:
                try:
                    res = subprocess.run(
                        [
                            nvidia_smi,
                            "--query-gpu=name,memory.total,memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=3,
                    )
                    if res.returncode == 0 and res.stdout.strip():
                        first_line = res.stdout.strip().splitlines()[0]
                        parts = [p.strip() for p in first_line.split(",")]
                        if len(parts) >= 3:
                            gpu_name = parts[0]
                            total_mb = float(parts[1])
                            free_mb = float(parts[2])
                            return gpu_name, total_mb, free_mb
                except Exception:
                    pass
        elif accelerator.backend_type == AcceleratorBackend.QSV:
            gpu_name = "Intel Quick Sync / Integrated GPU (Shared System RAM)"
        elif Path("/dev/dri/renderD128").exists():
            gpu_name = "Integrated DRI GPU /dev/dri/renderD128 (CPU Parallel Active)"

        return gpu_name, total_mb, free_mb

    @classmethod
    def inspect(
        cls,
        accelerator: HardwareAccelerator,
        output_dir: str | Path = "data/sim_output/default_sim",
        ram_safety_fraction: float = 0.70,
        storage_safety_fraction: float = 0.50,
    ) -> SystemHardwareReport:
        ram_safety_fraction = float(np.clip(float(ram_safety_fraction), 0.10, 0.95))
        storage_safety_fraction = float(np.clip(float(storage_safety_fraction), 0.10, 0.95))
        logical_cores = (
            psutil.cpu_count(logical=True) if HAS_PSUTIL else os.cpu_count()
        ) or 4
        physical_cores = (
            psutil.cpu_count(logical=False) if HAS_PSUTIL else None
        ) or max(1, logical_cores // 2)

        total_ram_b, avail_ram_b = cls._detect_ram_bytes()
        mount_str, total_disk_b, free_disk_b = cls._detect_disk_bytes(output_dir)
        gpu_name, vram_tot_mb, vram_free_mb = cls._detect_gpu_and_vram(accelerator)

        gpu_max_buffer_mb = 0.0
        gpu_is_integrated = False
        vk_ctx = getattr(accelerator, "vk_ctx", None)
        if vk_ctx is not None and getattr(accelerator, "vulkan_available", False):
            max_bind = int(getattr(vk_ctx, "max_storage_binding_bytes", 0) or 0)
            if max_bind > 0:
                gpu_max_buffer_mb = float(max_bind) / (1024.0 * 1024.0)
            gpu_is_integrated = "integrated" in str(getattr(vk_ctx, "adapter_type", "")).lower()

        total_ram_gb = total_ram_b / (1024.0**3)
        avail_ram_gb = avail_ram_b / (1024.0**3)
        ram_budget_gb = avail_ram_gb * ram_safety_fraction

        total_disk_gb = total_disk_b / (1024.0**3)
        free_disk_gb = free_disk_b / (1024.0**3)
        disk_budget_gb = free_disk_gb * storage_safety_fraction

        return SystemHardwareReport(
            os_name=platform.system(),
            os_release=platform.release(),
            architecture=platform.machine(),
            python_version=platform.python_version(),
            cpu_model=cls._detect_cpu_model(),
            physical_cores=int(physical_cores),
            logical_cores=int(logical_cores),
            active_threads=int(accelerator.active_cpu_threads),
            compute_backend=accelerator.backend_type.value.upper(),
            accelerator_summary=accelerator.device_summary(),
            gpu_name=gpu_name,
            gpu_vram_total_mb=vram_tot_mb,
            gpu_vram_free_mb=vram_free_mb,
            total_ram_gb=total_ram_gb,
            available_ram_gb=avail_ram_gb,
            ram_budget_gb=ram_budget_gb,
            ram_safety_fraction=ram_safety_fraction,
            output_mount_path=mount_str,
            total_disk_gb=total_disk_gb,
            free_disk_gb=free_disk_gb,
            disk_budget_gb=disk_budget_gb,
            storage_safety_fraction=storage_safety_fraction,
            gpu_max_buffer_mb=gpu_max_buffer_mb,
            gpu_is_integrated=gpu_is_integrated,
        )


# ==============================================================================
# 2. Non-Destructive Micro-Benchmarking Subroutine (< 10-15 seconds total)
# ==============================================================================

@dataclass
class MicroBenchmarkResult:
    """Throughput and scaling telemetry measured from the miniature 3D trial run."""
    grid_shape: Tuple[int, int, int]
    total_cells: int
    warmup_substeps: int
    timed_substeps: int
    bench_pressure_iterations: int
    compute_elapsed_s: float
    total_benchmark_wall_s: float
    vups_raw: float
    mvups_raw: float
    sor_fraction: float
    npz_bytes_per_cell: float
    io_write_mb_per_s: float
    storage_profile: str = "compact"

    def effective_vups(self, pressure_iterations: int, target_cells: Optional[int] = None) -> float:
        """
        Scale measured VUPS with the number of Red-Black SOR pressure iterations `K`
        and account for L3-cache-to-DRAM memory bandwidth transition on large 3D grids.
        Time per voxel update decomposes into:
          t_update(K) = t_bench * ((1 - f_sor) + f_sor * (K / K_bench))
        """
        k_ratio = float(max(1, pressure_iterations)) / float(max(1, self.bench_pressure_iterations))
        scale_factor = (1.0 - self.sor_fraction) + self.sor_fraction * k_ratio
        vups = self.vups_raw / max(scale_factor, 1e-6)

        if target_cells is not None and target_cells > self.total_cells:
            # Roofline L3-cache to main-memory bandwidth factor (~0.78 asymptotic for DRAM-bound 3D stencils)
            size_ratio = math.log10(max(1.0, float(target_cells) / float(self.total_cells)))
            dram_factor = max(0.76, 1.0 - 0.12 * size_ratio)
            vups *= dram_factor

        return vups


class MicroBenchmarker:
    """
    Executes a lightweight, non-destructive in-memory micro-benchmark on a miniature
    3D grid (e.g., 40^3 or 32^3) using the active hardware accelerator.
    """

    @staticmethod
    def run(
        accelerator: HardwareAccelerator,
        base_config: SimulationConfig3D,
        stl_path: Optional[str | Path] = None,
        stl_scale_to_mm: float = 1.0,
        bench_dim: int = 40,
        warmup_substeps: int = 2,
        timed_substeps: int = 8,
    ) -> MicroBenchmarkResult:
        t_total_start = time.perf_counter()

        # Construct isolated miniature config so no files or user configs are modified
        bench_cfg = SimulationConfig3D(
            domain_x_mm=84.0,
            domain_y_mm=76.0,
            domain_z_mm=61.0,
            voxel_size_mm=84.0 / float(bench_dim),
            min_grid_dim=bench_dim,
            max_grid_dim=bench_dim,
            embedded_boundary=getattr(base_config, "embedded_boundary", True),
            cut_cell_sub_res=getattr(base_config, "cut_cell_sub_res", 4),
            nx=bench_dim,
            ny=bench_dim,
            nz=bench_dim,
            dt=0.010,
            substeps=2,
            pressure_iterations=base_config.pressure_iterations,
            pressure_solver=getattr(base_config, "pressure_solver", "sor"),
            vof_scheme=getattr(base_config, "vof_scheme", "semi_lagrangian"),
            adaptive_cfl=getattr(base_config, "adaptive_cfl", False),
            cfl_target=getattr(base_config, "cfl_target", 12.0),
            min_substeps=getattr(base_config, "min_substeps", 1),
            max_substeps=getattr(base_config, "max_substeps", 12),
            sor_omega=base_config.sor_omega,
            vorticity_confinement=base_config.vorticity_confinement,
            wind_mode=base_config.wind_mode,
            wind_speed_mm_s=base_config.wind_speed_mm_s,
            box_boundaries=base_config.box_boundaries,
            sink=SinkConfig(
                enabled=True,
                flow_rate_ml_s=max(8.0, base_config.sink.flow_rate_ml_s),
                nozzle_radius_mm=base_config.sink.nozzle_radius_mm,
            ),
            backend=accelerator.backend_type,
            vulkan_full_substep=bool(getattr(base_config, "vulkan_full_substep", False)),
            vulkan_tdr_chunking=getattr(base_config, "vulkan_tdr_chunking", "auto"),
            vulkan_tdr_max_iters_per_submit=int(getattr(base_config, "vulkan_tdr_max_iters_per_submit", 4)),
            vulkan_tdr_z_slab_size=int(getattr(base_config, "vulkan_tdr_z_slab_size", 32)),
        )

        resolved_stl = resolve_stl_path(stl_path) if stl_path is not None else None
        # If the user's STL is very large (> 50 KB), use the lightweight sample STL for the 40^3 VUPS benchmark
        # so the <15s micro-benchmark does not spend extra time voxelizing a high-poly CAD mesh twice.
        use_stl_scale = stl_scale_to_mm
        if resolved_stl is not None and resolved_stl.exists():
            if resolved_stl.stat().st_size > 50_000 and DEFAULT_SAMPLE_STL_PATH.exists():
                use_stl: Optional[Path] = DEFAULT_SAMPLE_STL_PATH
                use_stl_scale = 1.0  # Built-in sample STL is already in mm
            else:
                use_stl = resolved_stl
        else:
            use_stl = None
        solver = TwoPhaseNavierStokesSolver3D(
            config=bench_cfg,
            stl_path=use_stl,
            stl_scale_to_mm=use_stl_scale,
            accelerator=accelerator,
        )

        # Seed a realistic two-phase air/water distribution in the interior so all CSF surface
        # tension, advection, mass conservation, and pressure projection branches execute
        nx, ny, nz = solver.nx, solver.ny, solver.nz
        cx, cy = nx // 2, ny // 2
        r_seed = max(2, min(nx, ny) // 6)
        for i in range(max(2, cx - r_seed), min(nx - 2, cx + r_seed)):
            for j in range(max(2, cy - r_seed), min(ny - 2, cy + r_seed)):
                for k in range(nz // 2, max(nz // 2 + 1, nz - 3)):
                    if solver.solid[i, j, k] == 0:
                        solver.alpha[i, j, k] = 0.65
                        solver.w[i, j, k] = -450.0

        sub_dt = bench_cfg.dt / float(bench_cfg.substeps)

        # 1. Warm-up pass (compiles Numba CPU / CUDA JIT kernels if not already cached)
        for _ in range(max(1, warmup_substeps)):
            solver.step_substep(sub_dt)

        # 2. Timed full-substep pass to measure VUPS
        t_compute_0 = time.perf_counter()
        for _ in range(timed_substeps):
            solver.step_substep(sub_dt)
        compute_elapsed_s = max(1e-6, time.perf_counter() - t_compute_0)

        # 3. Isolate SOR Pressure Poisson + Projection fraction on the same grid
        inflow_left = (not bench_cfg.box_boundaries.left) and (bench_cfg.wind_mode != WindMode.NO_WIND)
        sor_trials = max(2, timed_substeps // 2)
        t_sor_0 = time.perf_counter()
        for _ in range(sor_trials):
            accelerator.solve_pressure_and_project_3d(
                solver.u,
                solver.v,
                solver.w,
                solver.p,
                solver.div,
                solver.solid,
                bench_cfg,
                inflow_left,
                solver.theta,
                solver.area_x,
                solver.area_y,
                solver.area_z,
            )
        sor_elapsed_per_step = (time.perf_counter() - t_sor_0) / float(sor_trials)
        full_step_time = compute_elapsed_s / float(timed_substeps)
        sor_fraction = float(np.clip(sor_elapsed_per_step / max(full_step_time, 1e-9), 0.20, 0.85))

        # 4. In-memory compressed .npz serialization micro-test using active storage profile
        cells = int(nx * ny * nz)
        storage_cfg = getattr(base_config, "storage", StorageConfig())
        buf = io.BytesIO()
        t_io_0 = time.perf_counter()
        payload = encode_frame_payload(
            alpha=solver.alpha,
            u=solver.u,
            v=solver.v,
            w=solver.w,
            smoke=solver.smoke,
            storage_cfg=storage_cfg,
        )
        np.savez_compressed(buf, **payload)
        io_elapsed_s = max(1e-6, time.perf_counter() - t_io_0)
        compressed_bytes = len(buf.getvalue())
        measured_bpc = float(compressed_bytes) / float(cells)
        raw_bpc = storage_cfg.raw_bytes_per_cell()
        if storage_cfg.normalized_profile == "compact" and not storage_cfg.should_save_velocity:
            effective_bpc = float(np.clip(max(measured_bpc, 0.45), 0.25, 1.25))
        elif storage_cfg.normalized_profile == "quantized" or storage_cfg.should_quantize_velocity:
            effective_bpc = float(np.clip(max(measured_bpc, 2.20), 1.40, 4.50))
        else:
            effective_bpc = float(np.clip(max(measured_bpc, 5.40), 4.50, 9.50))
        uncompressed_mb = (cells * raw_bpc) / (1024.0 * 1024.0)
        io_write_mb_s = float(np.clip(uncompressed_mb / io_elapsed_s, 15.0, 500.0))

        vups_raw = float(cells * timed_substeps) / compute_elapsed_s
        total_bench_wall_s = time.perf_counter() - t_total_start

        return MicroBenchmarkResult(
            grid_shape=(nx, ny, nz),
            total_cells=cells,
            warmup_substeps=warmup_substeps,
            timed_substeps=timed_substeps,
            bench_pressure_iterations=bench_cfg.pressure_iterations,
            compute_elapsed_s=compute_elapsed_s,
            total_benchmark_wall_s=total_bench_wall_s,
            vups_raw=vups_raw,
            mvups_raw=vups_raw / 1e6,
            sor_fraction=sor_fraction,
            npz_bytes_per_cell=effective_bpc,
            io_write_mb_per_s=io_write_mb_s,
            storage_profile=storage_cfg.normalized_profile,
        )


# ==============================================================================
# 3. STL Geometry & Inter-Block Gap / Feature Analyzer
# ==============================================================================

@dataclass
class GeometricFeatureAnalysis:
    """Geometric extents and critical feature sizes extracted from the STL model."""
    stl_filepath: str
    num_triangles: int
    num_components: int
    object_size_mm: Tuple[float, float, float]
    domain_extents_mm: Tuple[float, float, float]
    padding_mm: Tuple[float, float, float, float]  # (pad_x, pad_y, pad_z_bottom, pad_z_top)
    nozzle_radius_mm: float
    nozzle_diameter_mm: float
    min_channel_gap_mm: float
    lateral_x_gap_mm: float
    lateral_y_gap_mm: float
    vertical_z_gap_mm: float
    min_component_thickness_mm: float
    drop_height_mm: float
    characteristic_velocity_mm_s: float


class STLGeometryAnalyzer:
    """
    Analyzes the loaded 3D .stl mesh to compute:
      - Exact padded 3D domain extents (Lx, Ly, Lz) in mm
      - Connected triangle mesh components (separate solid blocks)
      - Minimum inter-block channel/gap widths along X, Y, Z in mm
      - Characteristic peak fluid velocity U_max [mm/s]
    """

    @staticmethod
    def _extract_connected_component_bboxes(triangles: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Group triangles into connected solid components via shared rounded vertices
        and return a list of (bbox_min, bbox_max) for each component.
        """
        n_tri = len(triangles)
        if n_tri == 0:
            return []

        quant = np.round(triangles * 1000.0).astype(np.int64)
        parent = list(range(n_tri))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        vert_to_tri: Dict[Tuple[int, int, int], int] = {}
        for t_idx in range(n_tri):
            for v_idx in range(3):
                v_key = (
                    int(quant[t_idx, v_idx, 0]),
                    int(quant[t_idx, v_idx, 1]),
                    int(quant[t_idx, v_idx, 2]),
                )
                if v_key in vert_to_tri:
                    union(t_idx, vert_to_tri[v_key])
                else:
                    vert_to_tri[v_key] = t_idx

        groups: Dict[int, List[int]] = {}
        for t_idx in range(n_tri):
            root = find(t_idx)
            groups.setdefault(root, []).append(t_idx)

        bboxes: List[Tuple[np.ndarray, np.ndarray]] = []
        for tri_indices in groups.values():
            comp_pts = triangles[tri_indices].reshape(-1, 3)
            bboxes.append((comp_pts.min(axis=0), comp_pts.max(axis=0)))
        return bboxes

    @classmethod
    def analyze(
        cls,
        stl_path: str | Path,
        config: SimulationConfig3D,
        stl_scale_to_mm: float = 1.0,
    ) -> GeometricFeatureAnalysis:
        path = resolve_stl_path(stl_path)

        receiver = STLObjectReceiver(scale_to_mm=stl_scale_to_mm)
        triangles = receiver.load_triangles_mm(path)
        all_pts = triangles.reshape(-1, 3)

        orig_min = all_pts.min(axis=0)
        orig_max = all_pts.max(axis=0)
        obj_size = np.maximum(orig_max - orig_min, 1.0)

        # Compute domain padding using the exact rules in STLObjectReceiver.receive_and_adapt_grid
        pad_x = max(config.stl_min_padding_mm, config.stl_side_margin_ratio * float(obj_size[0]))
        pad_y = max(config.stl_min_padding_mm, config.stl_side_margin_ratio * float(obj_size[1]))
        pad_z_bottom = max(config.stl_bottom_clearance_mm, 0.20 * float(obj_size[2]))
        pad_z_top = max(config.stl_top_headroom_mm, 0.55 * float(obj_size[2]))

        domain_x = float(obj_size[0] + 2.0 * pad_x)
        domain_y = float(obj_size[1] + 2.0 * pad_y)
        domain_z = float(obj_size[2] + pad_z_bottom + pad_z_top)

        # Connected component gap analysis
        bboxes = cls._extract_connected_component_bboxes(triangles)
        num_components = max(1, len(bboxes))

        # Cap pairwise comparison to the 64 largest components by bounding volume so non-watertight
        # CAD exports with thousands of disconnected facets never incur an O(N^2) slowdown.
        if len(bboxes) > 64:
            bboxes = sorted(
                bboxes,
                key=lambda b: float(np.prod(np.maximum(b[1] - b[0], 1e-3))),
                reverse=True,
            )[:64]

        x_gaps: List[float] = []
        y_gaps: List[float] = []
        z_gaps: List[float] = []
        thicknesses: List[float] = []

        for bmin, bmax in bboxes:
            spans = bmax - bmin
            thicknesses.extend([float(s) for s in spans if s > 0.5])

        for i in range(len(bboxes)):
            min_a, max_a = bboxes[i]
            for j in range(i + 1, len(bboxes)):
                min_b, max_b = bboxes[j]
                gx = max(0.0, max(float(min_a[0] - max_b[0]), float(min_b[0] - max_a[0])))
                gy = max(0.0, max(float(min_a[1] - max_b[1]), float(min_b[1] - max_a[1])))
                gz = max(0.0, max(float(min_a[2] - max_b[2]), float(min_b[2] - max_a[2])))

                overlap_y = min(max_a[1], max_b[1]) - max(min_a[1], min_b[1]) > -2.0
                overlap_z = min(max_a[2], max_b[2]) - max(min_a[2], min_b[2]) > -2.0
                overlap_x = min(max_a[0], max_b[0]) - max(min_a[0], min_b[0]) > -2.0

                if gx > 0.25 and overlap_y and overlap_z:
                    x_gaps.append(gx)
                if gy > 0.25 and overlap_x and overlap_z:
                    y_gaps.append(gy)
                if gz > 0.25 and overlap_x and overlap_y:
                    z_gaps.append(gz)

        min_thickness = min(thicknesses) if thicknesses else float(np.min(obj_size))
        lat_x_gap = min(x_gaps) if x_gaps else min_thickness
        lat_y_gap = min(y_gaps) if y_gaps else min_thickness
        vert_z_gap = min(z_gaps) if z_gaps else min_thickness
        min_channel_gap = min(lat_x_gap, lat_y_gap, vert_z_gap, pad_z_bottom)

        # Compute physical characteristic maximum velocity U_max [mm/s]
        nozzle_r = max(1.0, float(config.sink.nozzle_radius_mm))
        nozzle_area = math.pi * nozzle_r * nozzle_r
        flow_mm3_s = float(config.sink.flow_rate_ml_s) * 1000.0 if config.sink.enabled else 0.0
        u_jet = min(3200.0, max(420.0, flow_mm3_s / nozzle_area)) if config.sink.enabled else 0.0

        sink_z_mm = float(obj_size[2] + pad_z_bottom + 0.65 * pad_z_top)
        drop_height_mm = max(15.0, sink_z_mm)
        g_mag = math.sqrt(
            config.gravity_x_mm_s2**2 + config.gravity_y_mm_s2**2 + config.gravity_z_mm_s2**2
        )
        u_grav = 0.87 * math.sqrt(u_jet * u_jet + 2.0 * g_mag * drop_height_mm)
        u_wind = (
            config.wind_speed_mm_s * (1.0 + 0.35 * config.turbulence_intensity)
            if config.wind_mode != WindMode.NO_WIND
            else 0.0
        )
        u_max = max(u_jet, u_grav, u_wind, 450.0)

        return GeometricFeatureAnalysis(
            stl_filepath=str(path.resolve()),
            num_triangles=int(len(triangles)),
            num_components=num_components,
            object_size_mm=(float(obj_size[0]), float(obj_size[1]), float(obj_size[2])),
            domain_extents_mm=(domain_x, domain_y, domain_z),
            padding_mm=(pad_x, pad_y, pad_z_bottom, pad_z_top),
            nozzle_radius_mm=nozzle_r,
            nozzle_diameter_mm=2.0 * nozzle_r,
            min_channel_gap_mm=min_channel_gap,
            lateral_x_gap_mm=lat_x_gap,
            lateral_y_gap_mm=lat_y_gap,
            vertical_z_gap_mm=vert_z_gap,
            min_component_thickness_mm=min_thickness,
            drop_height_mm=drop_height_mm,
            characteristic_velocity_mm_s=u_max,
        )


# ==============================================================================
# 4. Accuracy & Quality Metrics + Candidate Resolution Evaluator
# ==============================================================================

@dataclass
class AccuracyQualityMetrics:
    """Analytical CFD accuracy and resolution quality metrics for a candidate grid."""
    voxels_per_nozzle_radius: float
    voxels_per_nozzle_diameter: float
    voxels_per_narrow_channel: float
    nozzle_radius_criterion_met: bool
    narrow_channel_criterion_met: bool
    spatial_resolution_index: float         # [0 - 100]
    truncation_order_space_p: float
    truncation_order_time_q: float
    relative_discretization_error: float    # Relative to coarse 2.0 mm baseline (1.00 = baseline)
    estimated_l2_error_pct: float           # Estimated L2 truncation error [%]
    cfl_number: float
    grid_reynolds_water: float              # Re_dx (water) = U_max * h / nu_water
    grid_reynolds_air: float                # Re_dx (air)   = U_max * h / nu_air
    boundary_layer_thickness_mm: float
    numerical_diffusion_ratio: float        # nu_numerical / nu_water
    expected_mass_drift_pct: float          # Projected global VOF mass drift [%] (< 1.0% target)
    mass_conservation_criterion_met: bool
    overall_accuracy_score: float           # Composite [0 - 100] score
    quality_grade: str


@dataclass
class CandidateResolutionPlan:
    """Complete evaluation of a candidate `voxel_size_mm` (h) against all constraints."""
    profile_label: str
    voxel_size_mm: float
    grid_shape: Tuple[int, int, int]
    effective_pitch_mm: Tuple[float, float, float]
    total_cells: int
    dt: float
    substeps: int
    substep_dt: float
    total_frames: int
    saved_frames: int
    save_every_n_frames: int
    pressure_iterations: int
    sor_omega: float
    vorticity_confinement: float
    ram_required_mb: float
    ram_utilization_pct_of_avail: float
    vram_required_mb: float
    storage_per_frame_mb: float
    storage_total_mb: float
    storage_utilization_pct_of_free: float
    compute_time_per_sim_sec_s: float
    compute_wall_time_s: float
    io_and_recreation_wall_time_s: float
    predicted_total_wall_time_s: float
    predicted_total_wall_time_hours: float
    budget_utilization_pct: float
    fits_compute_budget: bool
    fits_ram_budget: bool
    fits_storage_budget: bool
    is_feasible: bool
    limiting_factor: str
    accuracy: AccuracyQualityMetrics


class TimeBudgetVoxelOptimizer:
    """
    Evaluates candidate voxel sizes `h = voxel_size_mm` and solves for the optimal
    resolution and numerical solver parameters that maximize simulation accuracy
    subject to:
      1. Compute Time <= max_wall_time_hours * safety_factor
      2. Field Memory <= Available RAM * ram_safety_fraction (default 0.70)
      3. Disk Storage <= Free Disk Space * storage_safety_fraction (default 0.50)
    """

    # Baseline reference resolution (2.0 mm coarse grid) for truncation error normalization
    BASELINE_VOXEL_MM = 2.0
    BASELINE_SUBSTEP_DT_S = 0.030

    # Calibration reference point matching the verified default solver configuration
    # (at h = 0.5 mm: dt = 0.015 s, substeps = 2 => substep_dt = 0.0075 s)
    REF_VOXEL_MM = 0.50
    REF_SUBSTEP_DT_S = 0.0075

    def __init__(
        self,
        hardware: SystemHardwareReport,
        benchmark: MicroBenchmarkResult,
        geometry: GeometricFeatureAnalysis,
        base_config: SimulationConfig3D,
        max_wall_time_hours: float = 3.0,
        target_sim_time_s: float = 5.0,
        safety_factor: float = 0.85,
    ):
        self.hardware = hardware
        self.benchmark = benchmark
        self.geometry = geometry
        self.base_config = base_config
        self.max_wall_time_hours = max(0.01, float(max_wall_time_hours))
        self.target_sim_time_s = max(0.05, float(target_sim_time_s))
        self.safety_factor = float(np.clip(safety_factor, 0.50, 0.98))

        self.max_compute_budget_s = self.max_wall_time_hours * 3600.0 * self.safety_factor
        self.max_total_wall_s = self.max_wall_time_hours * 3600.0
        self.max_ram_mb = self.hardware.ram_budget_gb * 1024.0
        self.max_storage_mb = self.hardware.disk_budget_gb * 1024.0

    @staticmethod
    def estimate_memory_mb(
        total_cells: int,
        is_cuda: bool = False,
        embedded_boundary: bool = True,
        is_vulkan: bool = False,
        vulkan_full_substep: bool = False,
    ) -> Tuple[float, float]:
        """
        Compute host RAM and GPU VRAM required for `total_cells`:
          - 15 float64 3D arrays (`u, v, w, u_temp, v_temp, w_temp, p, div, omega_mag,
            alpha, alpha_temp, smoke, smoke_temp, rho, nu`) = 120 bytes/cell
          - 4 float64 Cut-Cell / Embedded Boundary aperture arrays (`theta, area_x, area_y, area_z`)
            = 32 bytes/cell when `embedded_boundary=True`
          - 3 int8 solid masks (`solid`, `stl_solid_mask`, `stl_mask`) = 3 bytes/cell
          - Temporary step/telemetry/recording buffers = 37 bytes/cell
          -> Total = 192 bytes/cell (EB) or 160 bytes/cell (staircase) + 128 MB base overhead.
        """
        bytes_per_cell = 192.0 if embedded_boundary else 160.0
        raw_field_bytes = total_cells * bytes_per_cell
        base_overhead_mb = 128.0
        ram_mb = (raw_field_bytes / (1024.0 * 1024.0)) * 1.15 + base_overhead_mb

        vram_mb = 0.0
        if is_cuda:
            # 5 float64 device arrays + 4 float64 EB aperture arrays (if EB) or 1 int8 solid mask
            vram_bpc = 72.0 if embedded_boundary else 41.0
            vram_mb = (total_cells * vram_bpc) / (1024.0 * 1024.0) * 1.15 + 96.0
        elif is_vulkan:
            # 10 float32 buffers for EB pressure (40 B/cell), +16 B/cell when full-substep momentum buffers active
            if vulkan_full_substep:
                vram_bpc = 56.0
            else:
                vram_bpc = 40.0 if embedded_boundary else 24.0
            vram_mb = (total_cells * vram_bpc) / (1024.0 * 1024.0) * 1.15 + 64.0
        return ram_mb, vram_mb

    def evaluate_candidate(
        self,
        voxel_size_mm: float,
        profile_label: str = "Candidate",
    ) -> CandidateResolutionPlan:
        lx, ly, lz = self.geometry.domain_extents_mm
        min_dim = max(16, self.base_config.min_grid_dim)
        max_dim = max(256, self.base_config.max_grid_dim)

        # Match STLObjectReceiver isotropic pitch adaptation
        target_pitch = max(0.05, float(voxel_size_mm))
        if max(lx, ly, lz) / target_pitch > float(max_dim):
            target_pitch = max(lx, ly, lz) / float(max_dim)
        if min(lx, ly, lz) / target_pitch < float(min_dim):
            target_pitch = min(lx, ly, lz) / float(min_dim)
        nx = int(np.clip(round(lx / target_pitch), min_dim, max_dim))
        ny = int(np.clip(round(ly / target_pitch), min_dim, max_dim))
        nz = int(np.clip(round(lz / target_pitch), min_dim, max_dim))

        dx = lx / float(nx)
        dy = ly / float(ny)
        dz = lz / float(nz)
        h_eff = (dx + dy + dz) / 3.0
        total_cells = int(nx * ny * nz)

        # ------------------------------------------------------------------
        # CFL Time-Step & Solver Parameter Scaling (dt ~ O(h))
        # ------------------------------------------------------------------
        u_max = self.geometry.characteristic_velocity_mm_s
        substeps = max(2, int(self.base_config.substeps))

        # Target semi-Lagrangian substep dt scales linearly with voxel size h (dt ~ O(h)):
        # At h_ref = 0.50 mm, substep_dt = 0.0075 s => frame dt = 0.0150 s (matching config.toml).
        cfl_substep_dt = self.REF_SUBSTEP_DT_S * (h_eff / self.REF_VOXEL_MM)
        substep_dt = float(np.clip(cfl_substep_dt, 0.0004, 0.045))
        dt = round(substeps * substep_dt, 5)
        dt = max(0.0008, dt)
        substep_dt = dt / float(substeps)

        total_frames = max(1, int(math.ceil(self.target_sim_time_s / dt)))
        save_every_n = max(1, int(self.base_config.save_every_n_frames))
        saved_frames = max(1, int(math.ceil(total_frames / float(save_every_n))))
        total_substeps = total_frames * substeps

        # Red-Black SOR optimal relaxation factor omega and iteration scaling
        rho_jacobi = (
            math.cos(math.pi / nx) + math.cos(math.pi / ny) + math.cos(math.pi / nz)
        ) / 3.0
        omega_theoretical = 2.0 / (1.0 + math.sqrt(max(1e-6, 1.0 - rho_jacobi * rho_jacobi)))
        # Damped slightly from pure Dirichlet theoretical value to handle internal STL Neumann boundaries
        sor_omega = round(float(np.clip(0.91 * omega_theoretical, 1.58, 1.82)), 3)

        # Scale SOR pressure iterations gently with resolution to keep divergence residual low
        base_iters = max(25, int(self.base_config.pressure_iterations))
        pressure_iterations = int(
            np.clip(round(base_iters * ((self.REF_VOXEL_MM / h_eff) ** 0.25)), 25, 85)
        )

        # Tune vorticity confinement to counter numerical diffusion at coarser h while avoiding noise at fine h
        vorticity_confinement = round(
            float(np.clip(1.8 * ((h_eff / self.REF_VOXEL_MM) ** 0.20), 1.2, 2.6)), 2
        )

        # ------------------------------------------------------------------
        # Compute Time, RAM, and Disk Storage Estimation
        # ------------------------------------------------------------------
        eff_vups = self.benchmark.effective_vups(pressure_iterations, target_cells=total_cells)
        total_voxel_updates = float(total_cells) * float(total_substeps)
        compute_wall_time_s = total_voxel_updates / max(eff_vups, 1.0)
        compute_time_per_sim_sec_s = compute_wall_time_s / max(self.target_sim_time_s, 1e-6)

        # Memory footprint
        is_cuda = (
            self.hardware.compute_backend == "CUDA" and self.hardware.gpu_vram_total_mb > 0.0
        )
        is_vulkan = self.hardware.compute_backend in ("VULKAN", "HYBRID")
        eb_enabled = bool(getattr(self.base_config, "embedded_boundary", True))
        vk_full = bool(getattr(self.base_config, "vulkan_full_substep", False))
        ram_mb, vram_mb = self.estimate_memory_mb(
            total_cells,
            is_cuda=is_cuda,
            embedded_boundary=eb_enabled,
            is_vulkan=is_vulkan,
            vulkan_full_substep=vk_full,
        )
        # Integrated GPUs share host system RAM with CPU arrays
        effective_ram_mb = ram_mb + (vram_mb if (is_vulkan and self.hardware.gpu_is_integrated) else 0.0)
        avail_ram_mb = self.hardware.available_ram_gb * 1024.0
        ram_util_pct = (effective_ram_mb / max(avail_ram_mb, 1.0)) * 100.0

        # Storage footprint (.npz frame + rendered .png + static geometry & mp4 overhead)
        npz_frame_mb = (total_cells * self.benchmark.npz_bytes_per_cell) / (1024.0 * 1024.0)
        png_render_mb = 0.30  # ~300 KB per 1520x640 3-panel Matplotlib PNG
        storage_per_frame_mb = npz_frame_mb + png_render_mb
        static_and_video_mb = 6.0 + 0.04 * saved_frames + (total_cells * 1.5) / (1024.0 * 1024.0)
        storage_total_mb = saved_frames * storage_per_frame_mb + static_and_video_mb
        free_disk_mb = self.hardware.free_disk_gb * 1024.0
        storage_util_pct = (storage_total_mb / max(free_disk_mb, 1.0)) * 100.0

        # Estimate I/O save time + offline PNG recreation time
        io_save_time_s = (saved_frames * npz_frame_mb) / max(self.benchmark.io_write_mb_per_s, 10.0)
        recreation_render_time_s = saved_frames * (0.14 + 0.025 * (total_cells / 1e6))
        io_and_recreation_s = io_save_time_s + recreation_render_time_s
        predicted_total_wall_s = compute_wall_time_s + io_and_recreation_s

        # Check constraints
        fits_compute = (
            compute_wall_time_s <= self.max_compute_budget_s
            and predicted_total_wall_s <= self.max_total_wall_s
        )
        fits_vram = True
        if (is_cuda or (is_vulkan and not self.hardware.gpu_is_integrated)) and self.hardware.gpu_vram_free_mb > 0.0:
            fits_vram = vram_mb <= self.hardware.gpu_vram_free_mb * 0.75
        fits_vk_buf = True
        single_buf_mb = (total_cells * 4.0) / (1024.0 * 1024.0)
        if is_vulkan and self.hardware.gpu_max_buffer_mb > 0.0:
            fits_vk_buf = single_buf_mb <= self.hardware.gpu_max_buffer_mb * 0.90
        fits_ram = (effective_ram_mb <= self.max_ram_mb) and fits_vram and fits_vk_buf
        fits_storage = storage_total_mb <= self.max_storage_mb
        is_feasible = fits_compute and fits_ram and fits_storage

        budget_util_pct = (compute_wall_time_s / max(self.max_compute_budget_s, 1e-6)) * 100.0

        # Determine active limiting factor
        ram_cap_pct = int(round(self.hardware.ram_safety_fraction * 100.0))
        disk_cap_pct = int(round(self.hardware.storage_safety_fraction * 100.0))
        ratios = {
            "Compute Time Budget": max(
                compute_wall_time_s / max(self.max_compute_budget_s, 1e-6),
                predicted_total_wall_s / max(self.max_total_wall_s, 1e-6),
            ),
            f"Available RAM ({ram_cap_pct}% Cap)": effective_ram_mb / max(self.max_ram_mb, 1e-6),
            f"Free Disk Space ({disk_cap_pct}% Cap)": storage_total_mb / max(self.max_storage_mb, 1e-6),
        }
        if (is_cuda or (is_vulkan and not self.hardware.gpu_is_integrated)) and self.hardware.gpu_vram_free_mb > 0.0:
            ratios["GPU VRAM (75% Cap)"] = vram_mb / (self.hardware.gpu_vram_free_mb * 0.75)
        if is_vulkan and self.hardware.gpu_max_buffer_mb > 0.0:
            ratios["Vulkan Max Buffer Limit"] = single_buf_mb / (self.hardware.gpu_max_buffer_mb * 0.90)
        limiting_factor = max(ratios.items(), key=lambda kv: kv[1])[0]

        # ------------------------------------------------------------------
        # 4. Analytical CFD Accuracy & Quality Metrics Estimation
        # ------------------------------------------------------------------
        vox_nozzle_r = self.geometry.nozzle_radius_mm / h_eff
        vox_nozzle_d = self.geometry.nozzle_diameter_mm / h_eff
        vox_channel = self.geometry.min_channel_gap_mm / h_eff

        nozzle_ok = vox_nozzle_r >= 4.0
        channel_ok = vox_channel >= 3.0

        # Spatial Resolution Index (0 - 100):
        # Combines nozzle resolution (target >= 4 cells/radius, ideal >= 16) and
        # narrowest STL channel resolution (target >= 3 cells/gap, ideal >= 12)
        sri_nozzle = 100.0 * (1.0 - math.exp(-vox_nozzle_r / 7.5))
        sri_channel = 100.0 * (1.0 - math.exp(-vox_channel / 5.5))
        sri_penalty = 0.0
        if not nozzle_ok:
            sri_penalty += 18.0 * (1.0 - vox_nozzle_r / 4.0)
        if not channel_ok:
            sri_penalty += 22.0 * (1.0 - vox_channel / 3.0)
        spatial_resolution_index = float(
            np.clip(0.45 * sri_nozzle + 0.55 * sri_channel - sri_penalty, 5.0, 99.8)
        )

        # Truncation Error Metric: O(h^p + dt^q) relative to 2.0 mm coarse baseline
        # With Cut-Cell / Embedded Boundary (fractional volume θ & face areas Ax, Ay, Az),
        # staircase O(h^1) boundary errors are eliminated, raising spatial order to p = 1.85.
        p_order = 1.85 if eb_enabled else 1.65
        q_order = 1.00
        rel_err_space = (h_eff / self.BASELINE_VOXEL_MM) ** p_order
        if eb_enabled:
            # Cut-cell boundary representation yields ~30% lower effective wall truncation error at same h
            rel_err_space *= 0.72
        rel_err_time = (substep_dt / self.BASELINE_SUBSTEP_DT_S) ** q_order
        rel_disc_error = 0.70 * rel_err_space + 0.30 * rel_err_time
        estimated_l2_error_pct = float(np.clip(18.5 * rel_disc_error, 0.20, 45.0))

        # Grid Reynolds Number & Boundary Layer Resolution at 30 °C
        nu_water = WATER_30C.kinematic_viscosity_mm2_s  # 0.8007 mm^2/s
        nu_air = AIR_30C.kinematic_viscosity_mm2_s      # 16.05 mm^2/s
        re_dx_water = (u_max * h_eff) / nu_water
        re_dx_air = (u_max * h_eff) / nu_air
        cfl_num = (u_max * substep_dt) / h_eff

        # Laminar stagnation/impingement boundary layer thickness on top STL block
        l_char = max(10.0, min(self.geometry.object_size_mm[0], self.geometry.object_size_mm[1]))
        bl_thickness_mm = 4.91 * math.sqrt((nu_water * l_char) / max(u_max, 1.0))
        # First-order semi-Lagrangian numerical viscosity estimate: nu_num ~ 0.18 * U_max * h
        nu_num = 0.18 * u_max * h_eff
        num_diff_ratio = nu_num / nu_water

        # Expected Global Mass Conservation Drift [%]
        # Red-Black SOR asymptotic spectral radius is rho_sor = omega_theoretical - 1
        rho_sor = max(0.50, min(0.96, omega_theoretical - 1.0))
        sor_spectral_decay = rho_sor ** (0.35 * pressure_iterations)
        sor_drift_pct = 0.45 * sor_spectral_decay * ((h_eff / self.REF_VOXEL_MM) ** 0.85)
        interface_cutoff_drift_pct = 0.10 * ((h_eff / self.REF_VOXEL_MM) ** 1.15)
        expected_mass_drift_pct = float(
            np.clip(sor_drift_pct + interface_cutoff_drift_pct, 0.03, 4.50)
        )
        mass_ok = expected_mass_drift_pct < 1.0

        # Composite Accuracy Score (0 - 100)
        disc_score = 100.0 * (1.0 - min(0.95, rel_disc_error * 0.75))
        re_bl_score = 100.0 / (1.0 + 0.08 * (h_eff / max(bl_thickness_mm, 0.25)))
        mass_score = float(np.clip(100.0 - 25.0 * expected_mass_drift_pct, 0.0, 100.0))

        overall_score = float(
            np.clip(
                0.38 * spatial_resolution_index
                + 0.32 * disc_score
                + 0.15 * re_bl_score
                + 0.15 * mass_score,
                5.0,
                99.5,
            )
        )

        if overall_score >= 90.0:
            grade = "A+ (Research / High-Fidelity)"
        elif overall_score >= 80.0:
            grade = "A  (Production Accuracy)"
        elif overall_score >= 68.0:
            grade = "B  (Balanced Engineering)"
        elif overall_score >= 52.0:
            grade = "C  (Coarse Exploratory)"
        else:
            grade = "D  (Under-Resolved Preview)"

        acc_metrics = AccuracyQualityMetrics(
            voxels_per_nozzle_radius=vox_nozzle_r,
            voxels_per_nozzle_diameter=vox_nozzle_d,
            voxels_per_narrow_channel=vox_channel,
            nozzle_radius_criterion_met=nozzle_ok,
            narrow_channel_criterion_met=channel_ok,
            spatial_resolution_index=spatial_resolution_index,
            truncation_order_space_p=p_order,
            truncation_order_time_q=q_order,
            relative_discretization_error=rel_disc_error,
            estimated_l2_error_pct=estimated_l2_error_pct,
            cfl_number=cfl_num,
            grid_reynolds_water=re_dx_water,
            grid_reynolds_air=re_dx_air,
            boundary_layer_thickness_mm=bl_thickness_mm,
            numerical_diffusion_ratio=num_diff_ratio,
            expected_mass_drift_pct=expected_mass_drift_pct,
            mass_conservation_criterion_met=mass_ok,
            overall_accuracy_score=overall_score,
            quality_grade=grade,
        )

        return CandidateResolutionPlan(
            profile_label=profile_label,
            voxel_size_mm=round(h_eff, 4),
            grid_shape=(nx, ny, nz),
            effective_pitch_mm=(round(dx, 4), round(dy, 4), round(dz, 4)),
            total_cells=total_cells,
            dt=dt,
            substeps=substeps,
            substep_dt=substep_dt,
            total_frames=total_frames,
            saved_frames=saved_frames,
            save_every_n_frames=save_every_n,
            pressure_iterations=pressure_iterations,
            sor_omega=sor_omega,
            vorticity_confinement=vorticity_confinement,
            ram_required_mb=ram_mb,
            ram_utilization_pct_of_avail=ram_util_pct,
            vram_required_mb=vram_mb,
            storage_per_frame_mb=storage_per_frame_mb,
            storage_total_mb=storage_total_mb,
            storage_utilization_pct_of_free=storage_util_pct,
            compute_time_per_sim_sec_s=compute_time_per_sim_sec_s,
            compute_wall_time_s=compute_wall_time_s,
            io_and_recreation_wall_time_s=io_and_recreation_s,
            predicted_total_wall_time_s=predicted_total_wall_s,
            predicted_total_wall_time_hours=predicted_total_wall_s / 3600.0,
            budget_utilization_pct=budget_util_pct,
            fits_compute_budget=fits_compute,
            fits_ram_budget=fits_ram,
            fits_storage_budget=fits_storage,
            is_feasible=is_feasible,
            limiting_factor=limiting_factor,
            accuracy=acc_metrics,
        )

    def _solve_for_caps(
        self,
        max_compute_s: float,
        max_storage_mb: float,
        max_ram_mb: float,
        label: str,
    ) -> CandidateResolutionPlan:
        """
        Find the smallest voxel size `h` (highest resolution) that satisfies:
          - Compute Time <= max_compute_s
          - Storage      <= max_storage_mb
          - RAM          <= max_ram_mb
        Uses a dense logarithmic bracket search followed by 28-step bisection refinement.
        """
        lx, ly, lz = self.geometry.domain_extents_mm
        max_extent = max(lx, ly, lz)
        h_min = max(0.08, max_extent / float(max(256, self.base_config.max_grid_dim)))
        h_max = max(3.50, max_extent / float(max(16, self.base_config.min_grid_dim)))

        def is_valid(h_val: float) -> bool:
            plan = self.evaluate_candidate(h_val, profile_label=label)
            return (
                plan.fits_ram_budget
                and plan.fits_storage_budget
                and plan.fits_compute_budget
                and plan.compute_wall_time_s <= max_compute_s
                and plan.storage_total_mb <= max_storage_mb
                and plan.ram_required_mb <= max_ram_mb
            )

        samples = np.geomspace(h_min, h_max, 120)
        feasible_h = h_max
        found_any = False
        for h_cand in samples:
            if is_valid(float(h_cand)):
                feasible_h = float(h_cand)
                found_any = True
                break

        if not found_any:
            return self.evaluate_candidate(h_max, profile_label=label)

        low_fail = max(h_min, feasible_h * 0.70)
        high_ok = feasible_h
        for _ in range(28):
            mid = 0.5 * (low_fail + high_ok)
            if is_valid(mid):
                high_ok = mid
            else:
                low_fail = mid

        best_h = round(high_ok, 3)
        if not is_valid(best_h):
            best_h = round(high_ok + 0.002, 3)

        return self.evaluate_candidate(best_h, profile_label=label)

    def optimize_profiles(self) -> Dict[str, CandidateResolutionPlan]:
        """
        Generate the 3-tier optimization tradeoff table with strict resolution hierarchy:
          - 'low':      Fast Preview (~10% of optimal compute/storage cost)
          - 'balanced': Balanced Sweet-Spot (~35% of optimal compute/storage cost)
          - 'max':      Maximum Accuracy within Time/RAM/Storage Limit (100% of safe budget)
        """
        max_plan = self._solve_for_caps(
            max_compute_s=self.max_compute_budget_s,
            max_storage_mb=self.max_storage_mb,
            max_ram_mb=self.max_ram_mb,
            label="Maximum Accuracy (Optimal)",
        )

        lx, ly, lz = self.geometry.domain_extents_mm
        h_cap = max(3.50, max(lx, ly, lz) / float(max(16, self.base_config.min_grid_dim)))

        # Balanced profile uses ~35% of the active ceiling (both compute and storage)
        bal_plan = self._solve_for_caps(
            max_compute_s=min(0.35 * self.max_compute_budget_s, 0.38 * max_plan.compute_wall_time_s),
            max_storage_mb=min(self.max_storage_mb, 0.42 * max_plan.storage_total_mb),
            max_ram_mb=self.max_ram_mb,
            label="Balanced",
        )
        if bal_plan.voxel_size_mm <= max_plan.voxel_size_mm + 0.04:
            bal_h = min(h_cap, round(max_plan.voxel_size_mm * 1.32, 3))
            bal_plan = self.evaluate_candidate(bal_h, profile_label="Balanced")

        # Low / Fast Preview profile uses ~8% of the active ceiling
        low_plan = self._solve_for_caps(
            max_compute_s=min(0.08 * self.max_compute_budget_s, 0.12 * max_plan.compute_wall_time_s),
            max_storage_mb=min(self.max_storage_mb, 0.15 * max_plan.storage_total_mb),
            max_ram_mb=self.max_ram_mb,
            label="Low (Fast Preview)",
        )
        if low_plan.voxel_size_mm <= bal_plan.voxel_size_mm + 0.05:
            low_h = min(h_cap, round(max(bal_plan.voxel_size_mm * 1.40, max_plan.voxel_size_mm * 1.85), 3))
            low_plan = self.evaluate_candidate(low_h, profile_label="Low (Fast Preview)")

        return {
            "low": low_plan,
            "balanced": bal_plan,
            "max": max_plan,
        }


# ==============================================================================
# 5. Formatted Terminal Report & Comment-Preserving `config.toml` Updater
# ==============================================================================

def _format_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    elif seconds < 3600.0:
        mins = int(seconds // 60)
        secs = seconds - mins * 60
        return f"{mins}m {secs:04.1f}s"
    else:
        hrs = int(seconds // 3600)
        rem = seconds - hrs * 3600
        mins = int(rem // 60)
        secs = rem - mins * 60
        return f"{hrs}h {mins:02d}m {secs:02.0f}s"


def print_calibration_report(
    hardware: SystemHardwareReport,
    benchmark: MicroBenchmarkResult,
    geometry: GeometricFeatureAnalysis,
    profiles: Dict[str, CandidateResolutionPlan],
    selected_key: str,
    max_wall_time_hours: float,
    target_sim_time_s: float,
    safety_factor: float,
) -> None:
    sel = profiles[selected_key]
    acc = sel.accuracy
    lx, ly, lz = geometry.domain_extents_mm
    ox, oy, oz = geometry.object_size_mm

    sep = "=" * 98
    subsep = "-" * 98

    print(sep)
    print(" 3D TWO-PHASE NAVIER-STOKES AUTOMATED CFD CALIBRATION & PERFORMANCE OPTIMIZER")
    print(sep)

    # 1. System Hardware Summary
    print(" [1] SYSTEM HARDWARE & RESOURCE INSPECTION (Cross-Platform)")
    print(subsep)
    print(f"  Operating System      : {hardware.os_name} {hardware.os_release} ({hardware.architecture}) | Python {hardware.python_version}")
    print(f"  CPU Model & Cores     : {hardware.cpu_model} ({hardware.physical_cores} physical / {hardware.logical_cores} logical cores)")
    print(f"  Active Accelerator    : {hardware.accelerator_summary}")
    if hardware.gpu_vram_total_mb > 0:
        print(
            f"  GPU & VRAM Limits     : {hardware.gpu_name} | "
            f"Free VRAM: {hardware.gpu_vram_free_mb:.0f} MB / Total: {hardware.gpu_vram_total_mb:.0f} MB"
        )
    else:
        print(f"  GPU / Graphics Device : {hardware.gpu_name}")
    print(
        f"  System Memory (RAM)   : {hardware.available_ram_gb:.2f} GB Available / {hardware.total_ram_gb:.2f} GB Total "
        f"-> Safe Solver Ceiling ({hardware.ram_safety_fraction * 100:.0f}%): {hardware.ram_budget_gb:.2f} GB ({hardware.ram_budget_gb * 1024:.0f} MB)"
    )
    print(
        f"  Storage (Output Disk) : {hardware.free_disk_gb:.2f} GB Free / {hardware.total_disk_gb:.2f} GB Total on '{hardware.output_mount_path}' "
        f"-> Safe Storage Ceiling ({hardware.storage_safety_fraction * 100:.0f}%): {hardware.disk_budget_gb:.2f} GB ({hardware.disk_budget_gb * 1024:.0f} MB)"
    )
    print()

    # 2. Micro-Benchmark Summary
    print(" [2] MICRO-BENCHMARK THROUGHPUT SUBROUTINE")
    print(subsep)
    bx, by, bz = benchmark.grid_shape
    print(
        f"  Miniature Test Grid   : {bx} x {by} x {bz} ({benchmark.total_cells:,} cells) | "
        f"Warm-up: {benchmark.warmup_substeps} substeps | Timed: {benchmark.timed_substeps} substeps @ {benchmark.bench_pressure_iterations} SOR iters"
    )
    print(
        f"  Benchmark Execution   : Compute = {benchmark.compute_elapsed_s:.3f}s | "
        f"Total Subroutine Wall Time = {benchmark.total_benchmark_wall_s:.2f}s (< 15s limit)"
    )
    print(
        f"  Measured Throughput   : {benchmark.vups_raw:,.0f} VUPS ({benchmark.mvups_raw:.2f} MVUPS) | "
        f"SOR Pressure Fraction = {benchmark.sor_fraction * 100:.1f}% | "
        f"Compressed .npz ({benchmark.storage_profile}) = {benchmark.npz_bytes_per_cell:.2f} B/cell"
    )
    print()

    # 3. Geometry & Scenario Summary
    print(" [3] STL GEOMETRY, DOMAIN EXTENTS & SCENARIO BUDGET")
    print(subsep)
    print(
        f"  STL Model Analyzed    : '{Path(geometry.stl_filepath).name}' "
        f"({geometry.num_triangles} triangles, {geometry.num_components} solid block component(s))"
    )
    print(
        f"  STL Bounding Box (mm) : {ox:.1f} x {oy:.1f} x {oz:.1f} mm -> "
        f"Padded 3D Domain (Lx, Ly, Lz) = {lx:.1f} x {ly:.1f} x {lz:.1f} mm"
    )
    print(
        f"  Key Geometric Scales  : Nozzle Radius = {geometry.nozzle_radius_mm:.1f} mm (Dia = {geometry.nozzle_diameter_mm:.1f} mm) | "
        f"Min Inter-Block Gap = {geometry.min_channel_gap_mm:.1f} mm "
        f"(dX={geometry.lateral_x_gap_mm:.1f}, dY={geometry.lateral_y_gap_mm:.1f}, dZ={geometry.vertical_z_gap_mm:.1f} mm)"
    )
    print(
        f"  Scenario & Budget     : Target Sim Duration = {target_sim_time_s:.2f}s | "
        f"Max Wall Budget = {max_wall_time_hours:.2f}h ({_format_duration(max_wall_time_hours * 3600)}) | "
        f"Safe Compute Budget ({safety_factor * 100:.0f}%) = {_format_duration(max_wall_time_hours * 3600 * safety_factor)}"
    )
    print(
        f"  Peak Flow Velocity    : U_max = {geometry.characteristic_velocity_mm_s:.1f} mm/s "
        f"(Drop Height = {geometry.drop_height_mm:.1f} mm, Water @ 30°C nu = {WATER_30C.kinematic_viscosity_mm2_s:.4f} mm^2/s)"
    )
    print()

    # 4. Optimization Tradeoff Table
    print(" [4] OPTIMIZATION TRADEOFF TABLE (Low / Balanced / Maximum Accuracy within Limits)")
    print(subsep)
    header = (
        f"  {'Profile Tier':<28} | {'Voxel (mm)':>10} | {'Grid (nx,ny,nz)':>15} | "
        f"{'Cells':>10} | {'dt (s)':>8} | {'Frames':>6} | {'RAM':>8} | {'Disk':>8} | {'Pred. Time':>11} | {'Acc. Score':>10}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key in ("low", "balanced", "max"):
        p = profiles[key]
        marker = "->" if key == selected_key else "  "
        gx, gy, gz = p.grid_shape
        grid_str = f"{gx}x{gy}x{gz}"
        ram_str = f"{p.ram_required_mb / 1024.0:.2f}GB" if p.ram_required_mb >= 1000 else f"{p.ram_required_mb:.0f}MB"
        disk_str = f"{p.storage_total_mb / 1024.0:.2f}GB" if p.storage_total_mb >= 1000 else f"{p.storage_total_mb:.0f}MB"
        time_str = _format_duration(p.predicted_total_wall_time_s)
        score_str = f"{p.accuracy.overall_accuracy_score:5.1f}/100"
        print(
            f"{marker}{p.profile_label:<28} | {p.voxel_size_mm:>10.3f} | {grid_str:>15} | "
            f"{p.total_cells:>10,} | {p.dt:>8.5f} | {p.total_frames:>6d} | "
            f"{ram_str:>8} | {disk_str:>8} | {time_str:>11} | {score_str:>10}"
        )
    print()

    # 5. Selected Optimal Parameters & Analytical CFD Quality Estimation
    print(f" [5] SELECTED OPTIMAL CONFIGURATION ({sel.profile_label.upper()}) & ACCURACY METRICS")
    print(subsep)
    sx, sy, sz = sel.grid_shape
    px, py, pz = sel.effective_pitch_mm
    print(f"  Optimal Voxel Size (h)       : {sel.voxel_size_mm:.4f} mm (Effective pitch: {px:.3f} x {py:.3f} x {pz:.3f} mm)")
    print(f"  Optimal 3D Grid Resolution   : {sx} x {sy} x {sz} ({sel.total_cells:,} total voxels)")
    print(
        f"  CFL Time Stepping Parameters : dt = {sel.dt:.5f} s | substeps = {sel.substeps} "
        f"(substep_dt = {sel.substep_dt:.5f} s, CFL = {acc.cfl_number:.2f}) | total_frames = {sel.total_frames}"
    )
    print(
        f"  Solver Convergence Params    : pressure_iterations = {sel.pressure_iterations} | "
        f"sor_omega = {sel.sor_omega:.3f} | vorticity_confinement = {sel.vorticity_confinement:.2f}"
    )
    print(
        f"  Predicted Wall-Clock Runtime : Compute = {_format_duration(sel.compute_wall_time_s)} "
        f"({sel.compute_time_per_sim_sec_s:.1f}s per sim-sec) + I/O & Recreation = {_format_duration(sel.io_and_recreation_wall_time_s)} "
        f"-> Total = {_format_duration(sel.predicted_total_wall_time_s)} ({sel.predicted_total_wall_time_hours:.2f}h)"
    )
    ram_lim_pct = int(round(hardware.ram_safety_fraction * 100.0))
    disk_lim_pct = int(round(hardware.storage_safety_fraction * 100.0))
    print(
        f"  Resource Utilization         : RAM = {sel.ram_required_mb:.1f} MB ({sel.ram_utilization_pct_of_avail:.1f}% of avail, limit <={ram_lim_pct}%) | "
        f"Storage = {sel.storage_total_mb / 1024.0:.2f} GB ({sel.storage_utilization_pct_of_free:.1f}% of free, limit <={disk_lim_pct}%)"
    )
    print(f"  Active Limiting Constraint   : {sel.limiting_factor}")
    print(subsep)
    nozzle_status = "PASS (>= 4 voxels)" if acc.nozzle_radius_criterion_met else "WARN (< 4 voxels)"
    channel_status = "PASS (>= 3 voxels)" if acc.narrow_channel_criterion_met else "WARN (< 3 voxels)"
    mass_status = "PASS (< 1.0% drift)" if acc.mass_conservation_criterion_met else "WARN (>= 1.0% drift)"

    print(
        f"  * Spatial Resolution Index   : {acc.spatial_resolution_index:.1f} / 100.0\n"
        f"      - Nozzle Radius Cells    : {acc.voxels_per_nozzle_radius:.1f} voxels across R={geometry.nozzle_radius_mm:.1f} mm "
        f"({acc.voxels_per_nozzle_diameter:.1f} across Dia) [{nozzle_status}]\n"
        f"      - Narrow Channel Cells   : {acc.voxels_per_narrow_channel:.1f} voxels across {geometry.min_channel_gap_mm:.1f} mm STL gap [{channel_status}]"
    )
    print(
        f"  * Discretization Error Est.  : Relative Error = {acc.relative_discretization_error:.3f}x of 2.0 mm baseline "
        f"({(1.0 - min(1.0, acc.relative_discretization_error)) * 100:.1f}% reduction)\n"
        f"      - Truncation Scaling     : O(h^{acc.truncation_order_space_p:.2f} + dt^{acc.truncation_order_time_q:.2f}) | "
        f"Estimated L2 Truncation Error = ~{acc.estimated_l2_error_pct:.2f}%"
    )
    print(
        f"  * Reynolds & Boundary Layer  : Re_dx (Water) = {acc.grid_reynolds_water:.1f} | Re_dx (Air) = {acc.grid_reynolds_air:.1f}\n"
        f"      - Boundary Layer Scale   : delta_BL = {acc.boundary_layer_thickness_mm:.2f} mm | "
        f"Numerical Diffusion Ratio (nu_num/nu_water) = {acc.numerical_diffusion_ratio:.1f} "
        f"(Semi-Lagrangian + Vorticity Confinement Stable)"
    )
    print(
        f"  * Mass Conservation Drift    : Projected Drift = {acc.expected_mass_drift_pct:.2f}% [{mass_status}]"
    )
    print(
        f"  * EXPECTED ACCURACY SCORE    : {acc.overall_accuracy_score:.1f} / 100.0  -->  Grade: {acc.quality_grade}"
    )
    print(sep)


def update_config_toml_in_place(
    config_path: str | Path,
    plan: CandidateResolutionPlan,
    max_wall_time_hours: float,
    target_sim_time_s: float,
    selected_backend: Optional[str] = None,
    persist_selected_backend: bool = False,
) -> Path:
    """
    Update `config.toml` with the calibrated optimal parameters while preserving
    all existing comments, sections, and user settings.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    content = path.read_text(encoding="utf-8")
    existing_max_dim = 0
    try:
        parsed_existing = tomllib.loads(content)
        existing_max_dim = int(parsed_existing.get("stl", {}).get("max_grid_dim", 0) or 0)
    except Exception:
        existing_max_dim = 0
    max_grid_needed = max(existing_max_dim, max(plan.grid_shape) + 64)

    def replace_key_in_section(text: str, section: str, key: str, new_val_str: str) -> str:
        sec_pattern = re.compile(
            rf"(^\s*\[{re.escape(section)}\]\s*(?:#[^\n\r]*)?\r?\n?)(.*?)(?=^\s*\[[A-Za-z0-9_.-]+\]\s*(?:#[^\n\r]*)?$|\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = sec_pattern.search(text)
        if not match:
            return text
        sec_header, sec_body = match.group(1), match.group(2)
        key_pattern = re.compile(
            rf'^(\s*{re.escape(key)}\s*=\s*)("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[^#\n\r]+?)(\s*(?:#[^\n\r]*)?)$',
            re.MULTILINE,
        )
        if key_pattern.search(sec_body):
            new_body = key_pattern.sub(lambda km: f"{km.group(1)}{new_val_str}{km.group(3)}", sec_body, count=1)
        else:
            eol = "\r\n" if "\r\n" in text else "\n"
            new_body = sec_body.rstrip("\r\n") + f"{eol}{key} = {new_val_str}{eol}"
        return text[: match.start()] + sec_header + new_body + text[match.end() :]

    content = replace_key_in_section(content, "run", "total_frames", str(plan.total_frames))
    content = replace_key_in_section(
        content, "run", "save_every_n_frames", str(plan.save_every_n_frames)
    )

    vox_str = f"{plan.voxel_size_mm:.4f}".rstrip("0")
    if vox_str.endswith("."):
        vox_str += "0"
    content = replace_key_in_section(content, "stl", "voxel_size_mm", vox_str)
    if max_grid_needed > existing_max_dim:
        content = replace_key_in_section(content, "stl", "max_grid_dim", str(max_grid_needed))

    dt_str = f"{plan.dt:.5f}".rstrip("0")
    if dt_str.endswith("."):
        dt_str += "0"
    content = replace_key_in_section(content, "physics", "dt", dt_str)
    content = replace_key_in_section(content, "physics", "substeps", str(plan.substeps))
    content = replace_key_in_section(
        content, "physics", "pressure_iterations", str(plan.pressure_iterations)
    )
    content = replace_key_in_section(content, "physics", "sor_omega", f"{plan.sor_omega:.3f}")
    content = replace_key_in_section(
        content, "physics", "vorticity_confinement", f"{plan.vorticity_confinement:.2f}"
    )

    if "[calibration]" in content:
        content = replace_key_in_section(
            content, "calibration", "max_wall_time_hours", f"{max_wall_time_hours:.2f}"
        )
        content = replace_key_in_section(
            content, "calibration", "target_sim_time_s", f"{target_sim_time_s:.2f}"
        )

    if persist_selected_backend and selected_backend and "[hardware]" in content:
        content = replace_key_in_section(
            content, "hardware", "backend", json.dumps(str(selected_backend))
        )

    tmp_cfg = path.parent / f".tmp_{path.name}.{os.getpid()}.{threading.get_ident()}"
    try:
        tmp_cfg.write_text(content, encoding="utf-8")
        os.replace(tmp_cfg, path)
    except Exception:
        try:
            if tmp_cfg.exists():
                tmp_cfg.unlink()
        except OSError:
            pass
        raise
    return path


# ==============================================================================
# 6. High-Level Calibration Entry Point & CLI
# ==============================================================================

def run_calibration_pipeline(
    config_path: str | Path = "config.toml",
    max_wall_time_hours: Optional[float] = None,
    target_sim_time_s: Optional[float] = None,
    safety_factor: Optional[float] = None,
    profile: Optional[str] = None,
    write_config: Optional[bool] = None,
    ram_limit_fraction: Optional[float] = None,
    storage_limit_fraction: Optional[float] = None,
    bench_dim: Optional[int] = None,
    bench_warmup_substeps: Optional[int] = None,
    bench_substeps: Optional[int] = None,
    backend_override: Optional[str] = None,
    threads_override: Optional[int] = None,
    stl_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    save_json_path: Optional[str | Path] = None,
    quiet: bool = False,
    persist_selected_backend: Optional[bool] = None,
) -> Tuple[CandidateResolutionPlan, Dict[str, Any]]:
    """
    Execute the complete 5-stage calibration pipeline using settings from `config.toml`
    `[calibration]` (unless explicitly overridden by function/CLI arguments) and return
    the selected `CandidateResolutionPlan` along with the full calibration report dictionary.
    """
    cfg_file = Path(config_path)
    toml_data: Dict[str, Any] = {}
    if cfg_file.exists():
        with open(cfg_file, "rb") as f:
            toml_data = tomllib.load(f)

    run_sec = toml_data.get("run", {})
    hw_sec = toml_data.get("hardware", {})
    stl_sec = toml_data.get("stl", {})
    phys_sec = toml_data.get("physics", {})
    bnd_sec = toml_data.get("boundaries", {})
    sink_sec = toml_data.get("sink", {})
    meas_sec = toml_data.get("measurement", {})
    storage_sec = toml_data.get("storage", {})
    cal_sec = toml_data.get("calibration", {})

    eff_profile = (
        profile
        if profile is not None
        else str(cal_sec.get("profile", "max")).strip().lower()
    )
    eff_wall_hours = (
        max_wall_time_hours
        if max_wall_time_hours is not None
        else float(cal_sec.get("max_wall_time_hours", 3.0))
    )
    default_sim_time = float(run_sec.get("total_frames", 150)) * float(phys_sec.get("dt", 0.015))
    eff_sim_time_s = (
        target_sim_time_s
        if target_sim_time_s is not None
        else float(cal_sec.get("target_sim_time_s", max(5.0, default_sim_time)))
    )
    eff_safety = (
        safety_factor
        if safety_factor is not None
        else float(cal_sec.get("safety_factor", 0.85))
    )
    ram_limit_frac = float(
        np.clip(
            ram_limit_fraction
            if ram_limit_fraction is not None
            else float(cal_sec.get("ram_limit_fraction", 0.70)),
            0.10,
            0.95,
        )
    )
    storage_limit_frac = float(
        np.clip(
            storage_limit_fraction
            if storage_limit_fraction is not None
            else float(cal_sec.get("storage_limit_fraction", 0.50)),
            0.10,
            0.95,
        )
    )
    eff_bench_dim = (
        bench_dim
        if bench_dim is not None
        else int(cal_sec.get("bench_grid_dim", 40))
    )
    eff_bench_warmup = (
        bench_warmup_substeps
        if bench_warmup_substeps is not None
        else int(cal_sec.get("bench_warmup_substeps", 2))
    )
    eff_bench_substeps = (
        bench_substeps
        if bench_substeps is not None
        else int(cal_sec.get("bench_timed_substeps", 8))
    )
    eff_write_config = (
        write_config
        if write_config is not None
        else bool(cal_sec.get("write_config", True))
    )
    cfg_report_json = str(cal_sec.get("report_json", "")).strip()
    eff_json_path: Optional[str | Path] = (
        save_json_path
        if save_json_path is not None
        else (cfg_report_json if cfg_report_json else None)
    )

    output_dir = (
        output_dir_override
        if output_dir_override is not None
        else run_sec.get("output_dir", "data/sim_output/default_sim")
    )
    stl_path = (
        stl_override
        if stl_override is not None
        else stl_sec.get("filepath", str(DEFAULT_SAMPLE_STL_PATH))
    )
    stl_scale = float(stl_sec.get("scale_to_mm", 1.0))

    backend_str = (
        backend_override
        if backend_override is not None
        else hw_sec.get("backend", "auto")
    )
    hw_mode = str(hw_sec.get("mode", "standard")).strip().lower()
    deprecated_backend = str(hw_sec.get("deprecated_backend", "auto")).strip().lower()
    backend_map = {
        "auto": AcceleratorBackend.AUTO,
        "hybrid": AcceleratorBackend.HYBRID,
        "cpu": AcceleratorBackend.CPU,
        "vulkan": AcceleratorBackend.VULKAN,
        "deprecated": AcceleratorBackend.DEPRECATED,
        "cuda": AcceleratorBackend.CUDA,
        "qsv": AcceleratorBackend.QSV,
    }
    threads_cfg = (
        threads_override
        if threads_override is not None
        else int(hw_sec.get("threads", 0))
    )
    num_threads = threads_cfg if (threads_cfg and threads_cfg > 0) else None

    wind_str = bnd_sec.get("wind_mode", "no_wind")
    wind_map = {
        "none": WindMode.NO_WIND,
        "no_wind": WindMode.NO_WIND,
        "laminar": WindMode.LAMINAR,
        "turbulent": WindMode.TURBULENT,
    }

    grav = phys_sec.get("gravity_mm_s2", [0.0, 0.0, -9810.0])
    base_config = SimulationConfig3D(
        voxel_size_mm=float(stl_sec.get("voxel_size_mm", 0.5)),
        min_grid_dim=int(stl_sec.get("min_grid_dim", 36)),
        max_grid_dim=int(stl_sec.get("max_grid_dim", 1296)),
        embedded_boundary=bool(stl_sec.get("embedded_boundary", True)),
        cut_cell_sub_res=int(stl_sec.get("cut_cell_sub_res", 4)),
        stl_side_margin_ratio=float(stl_sec.get("side_margin_ratio", 0.35)),
        stl_min_padding_mm=float(stl_sec.get("min_padding_mm", 18.0)),
        stl_bottom_clearance_mm=float(stl_sec.get("bottom_clearance_mm", 12.0)),
        stl_top_headroom_mm=float(stl_sec.get("top_headroom_mm", 28.0)),
        temperature_c=float(phys_sec.get("temperature_c", 30.0)),
        dt=float(phys_sec.get("dt", 0.015)),
        substeps=int(phys_sec.get("substeps", 2)),
        total_frames=int(run_sec.get("total_frames", 150)),
        save_every_n_frames=int(run_sec.get("save_every_n_frames", 1)),
        pressure_iterations=int(phys_sec.get("pressure_iterations", 35)),
        pressure_solver=str(phys_sec.get("pressure_solver", "sor")).strip().lower(),
        vof_scheme=str(phys_sec.get("vof_scheme", "semi_lagrangian")).strip().lower(),
        adaptive_cfl=bool(phys_sec.get("adaptive_cfl", False)),
        cfl_target=float(phys_sec.get("cfl_target", 12.0)),
        min_substeps=int(phys_sec.get("min_substeps", 1)),
        max_substeps=int(phys_sec.get("max_substeps", 12)),
        sor_omega=float(phys_sec.get("sor_omega", 1.65)),
        vorticity_confinement=float(phys_sec.get("vorticity_confinement", 1.8)),
        gravity_x_mm_s2=float(grav[0]),
        gravity_y_mm_s2=float(grav[1]),
        gravity_z_mm_s2=float(grav[2]),
        wind_mode=wind_map.get(wind_str, WindMode.NO_WIND),
        wind_speed_mm_s=float(bnd_sec.get("wind_speed_mm_s", 650.0)),
        turbulence_intensity=float(bnd_sec.get("turbulence_intensity", 0.45)),
        turbulence_freq_hz=float(bnd_sec.get("turbulence_freq_hz", 4.0)),
        near_floor_height_mm=float(meas_sec.get("near_floor_height_mm", 22.0)),
        box_boundaries=BoxBoundaryConfig(
            left=bool(bnd_sec.get("left", False)),
            right=bool(bnd_sec.get("right", False)),
            front=bool(bnd_sec.get("front", False)),
            back=bool(bnd_sec.get("back", False)),
            bottom=bool(bnd_sec.get("bottom", False)),
            top=bool(bnd_sec.get("top", False)),
        ),
        sink=SinkConfig(
            enabled=bool(sink_sec.get("enabled", True)),
            flow_rate_ml_s=float(sink_sec.get("flow_rate_ml_s", 8.0)),
            nozzle_radius_mm=float(sink_sec.get("nozzle_radius_mm", 8.0)),
            rel_x=float(sink_sec.get("rel_x", 0.50)),
            rel_y=float(sink_sec.get("rel_y", 0.50)),
            rel_z=float(sink_sec.get("rel_z", 0.88)),
        ),
        storage=StorageConfig(
            profile=str(storage_sec.get("profile", "compact")),
            save_velocity=bool(storage_sec.get("save_velocity", False)),
            save_smoke=bool(storage_sec.get("save_smoke", False)),
            quantize_alpha=bool(storage_sec.get("quantize_alpha", True)),
            quantize_velocity=bool(storage_sec.get("quantize_velocity", True)),
        ),
        backend=backend_map.get(backend_str, AcceleratorBackend.AUTO),
        hardware_mode=hw_mode,
        deprecated_backend=deprecated_backend,
        hybrid_gpu_fraction=float(hw_sec.get("hybrid_gpu_fraction", 0.50)),
        hybrid_auto_balance=bool(hw_sec.get("hybrid_auto_balance", True)),
        vulkan_full_substep=bool(hw_sec.get("vulkan_full_substep", False)),
        vulkan_tdr_chunking=hw_sec.get("vulkan_tdr_chunking", "auto"),
        vulkan_tdr_max_iters_per_submit=int(hw_sec.get("vulkan_tdr_max_iters_per_submit", 4)),
        vulkan_tdr_z_slab_size=int(hw_sec.get("vulkan_tdr_z_slab_size", 32)),
        output_dir=output_dir,
    )

    # 2. Analyze STL Geometry & Domain Extents (independent of backend)
    geometry_report = STLGeometryAnalyzer.analyze(
        stl_path=stl_path,
        config=base_config,
        stl_scale_to_mm=stl_scale,
    )

    # Determine candidate backends to benchmark:
    # When backend == AUTO, benchmark all available backends and keep ONLY the fastest one.
    if base_config.backend == AcceleratorBackend.AUTO:
        if base_config.hardware_mode == "deprecated":
            candidate_backends = [
                AcceleratorBackend.CPU,
                AcceleratorBackend.VULKAN,
                AcceleratorBackend.HYBRID,
                AcceleratorBackend.CUDA,
                AcceleratorBackend.QSV,
            ]
        else:
            candidate_backends = [
                AcceleratorBackend.CPU,
                AcceleratorBackend.VULKAN,
                AcceleratorBackend.HYBRID,
            ]
    else:
        candidate_backends = [base_config.backend]

    best_backend = base_config.backend
    best_hardware_report: Optional[SystemHardwareReport] = None
    best_benchmark_report: Optional[MicroBenchmarkResult] = None
    best_vups = -1.0

    for cand in candidate_backends:
        cand_acc: Optional[HardwareAccelerator] = None
        try:
            cand_acc = create_accelerator(
                cand,
                num_threads=num_threads,
                hardware_mode=base_config.hardware_mode,
                deprecated_backend=base_config.deprecated_backend,
                hybrid_gpu_fraction=base_config.hybrid_gpu_fraction,
                hybrid_auto_balance=base_config.hybrid_auto_balance,
            )
            # In AUTO multi-backend sweep, skip GPU/Hybrid candidates if no hardware GPU is present
            if (
                base_config.backend == AcceleratorBackend.AUTO
                and cand in (AcceleratorBackend.VULKAN, AcceleratorBackend.HYBRID)
                and not getattr(cand_acc, "vulkan_available", False)
            ):
                continue
            if (
                base_config.backend == AcceleratorBackend.AUTO
                and cand == AcceleratorBackend.CUDA
                and not getattr(cand_acc, "cuda_available", False)
            ):
                continue

            cand_hw = SystemResourceDetector.inspect(
                accelerator=cand_acc,
                output_dir=output_dir,
                ram_safety_fraction=ram_limit_frac,
                storage_safety_fraction=storage_limit_frac,
            )
            cand_bench = MicroBenchmarker.run(
                accelerator=cand_acc,
                base_config=base_config,
                stl_path=stl_path,
                stl_scale_to_mm=stl_scale,
                bench_dim=eff_bench_dim,
                warmup_substeps=eff_bench_warmup,
                timed_substeps=eff_bench_substeps,
            )
            if cand_bench.vups_raw > best_vups:
                best_vups = cand_bench.vups_raw
                best_backend = cand
                best_hardware_report = cand_hw
                best_benchmark_report = cand_bench
        except Exception:
            if base_config.backend != AcceleratorBackend.AUTO:
                raise
            continue
        finally:
            if cand_acc is not None:
                cand_acc.shutdown()

    if best_hardware_report is None or best_benchmark_report is None:
        # Ultimate fallback: CPU parallel
        fallback_acc = create_accelerator(
            AcceleratorBackend.CPU,
            num_threads=num_threads,
            hardware_mode="standard",
        )
        try:
            best_backend = AcceleratorBackend.CPU
            best_hardware_report = SystemResourceDetector.inspect(
                accelerator=fallback_acc,
                output_dir=output_dir,
                ram_safety_fraction=ram_limit_frac,
                storage_safety_fraction=storage_limit_frac,
            )
            best_benchmark_report = MicroBenchmarker.run(
                accelerator=fallback_acc,
                base_config=base_config,
                stl_path=stl_path,
                stl_scale_to_mm=stl_scale,
                bench_dim=eff_bench_dim,
                warmup_substeps=eff_bench_warmup,
                timed_substeps=eff_bench_substeps,
            )
        finally:
            fallback_acc.shutdown()

    hardware_report = best_hardware_report
    benchmark_report = best_benchmark_report

    # 4. Optimize Voxel Size & Solver Parameters Across Profiles (using fastest backend)
    optimizer = TimeBudgetVoxelOptimizer(
        hardware=hardware_report,
        benchmark=benchmark_report,
        geometry=geometry_report,
        base_config=base_config,
        max_wall_time_hours=eff_wall_hours,
        target_sim_time_s=eff_sim_time_s,
        safety_factor=eff_safety,
    )
    profiles = optimizer.optimize_profiles()
    selected_key = eff_profile if eff_profile in profiles else "max"
    selected_plan = profiles[selected_key]

    if not quiet:
        print_calibration_report(
            hardware=hardware_report,
            benchmark=benchmark_report,
            geometry=geometry_report,
            profiles=profiles,
            selected_key=selected_key,
            max_wall_time_hours=eff_wall_hours,
            target_sim_time_s=eff_sim_time_s,
            safety_factor=eff_safety,
        )

    eff_persist_backend = (
        bool(persist_selected_backend)
        if persist_selected_backend is not None
        else bool(cal_sec.get("persist_selected_backend", False))
    )

    if eff_write_config and cfg_file.exists():
        updated_path = update_config_toml_in_place(
            config_path=cfg_file,
            plan=selected_plan,
            max_wall_time_hours=eff_wall_hours,
            target_sim_time_s=eff_sim_time_s,
            selected_backend=best_backend.value,
            persist_selected_backend=eff_persist_backend,
        )
        if not quiet:
            be_note = f", backend='{best_backend.value}'" if eff_persist_backend else ""
            print(
                f" [CONFIG UPDATED] Wrote calibrated parameters (voxel_size_mm={selected_plan.voxel_size_mm}, "
                f"grid={selected_plan.grid_shape[0]}x{selected_plan.grid_shape[1]}x{selected_plan.grid_shape[2]}, "
                f"dt={selected_plan.dt}, total_frames={selected_plan.total_frames}, "
                f"pressure_iterations={selected_plan.pressure_iterations}, sor_omega={selected_plan.sor_omega}{be_note}) "
                f"to '{updated_path.resolve()}'."
            )
            print("=" * 98)

    full_report = {
        "parameters": {
            "max_wall_time_hours": eff_wall_hours,
            "target_sim_time_s": eff_sim_time_s,
            "safety_factor": eff_safety,
            "ram_limit_fraction": ram_limit_frac,
            "storage_limit_fraction": storage_limit_frac,
            "bench_grid_dim": eff_bench_dim,
            "bench_warmup_substeps": eff_bench_warmup,
            "bench_timed_substeps": eff_bench_substeps,
            "selected_profile": selected_key,
            "selected_backend": best_backend.value,
        },
        "hardware": asdict(hardware_report),
        "benchmark": asdict(benchmark_report),
        "geometry": asdict(geometry_report),
        "profiles": {k: asdict(v) for k, v in profiles.items()},
        "selected_optimal": asdict(selected_plan),
    }

    if eff_json_path is not None:
        json_path = Path(eff_json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)
        if not quiet:
            print(f" [JSON SAVED] Calibration report written to '{json_path.resolve()}'.")

    return selected_plan, full_report


def parse_calibration_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Automated CFD Calibration & Time-Budget Voxel Size Optimizer for the "
            "3D Two-Phase Navier-Stokes Simulation (Air & Water @ 30°C)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="standalone/config.toml",
        help="Path to TOML configuration file (default: standalone/config.toml). All [calibration] settings are loaded from here unless overridden.",
    )
    parser.add_argument(
        "--max-wall-hours",
        "--budget-hours",
        dest="max_wall_hours",
        type=float,
        default=None,
        help="Target maximum wall-clock execution budget in hours (overrides [calibration] max_wall_time_hours).",
    )
    parser.add_argument(
        "--target-sim-time",
        "--sim-time",
        dest="target_sim_time",
        type=float,
        default=None,
        help="Physical duration of the fluid scenario to simulate in seconds (overrides [calibration] target_sim_time_s).",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=None,
        help="Compute wall-time safety factor in (0.5, 0.98) (overrides [calibration] safety_factor).",
    )
    parser.add_argument(
        "--ram-limit",
        type=float,
        default=None,
        help="Max fraction of available RAM allowed for solver fields (overrides [calibration] ram_limit_fraction).",
    )
    parser.add_argument(
        "--storage-limit",
        type=float,
        default=None,
        help="Max fraction of free disk space allowed for frame outputs (overrides [calibration] storage_limit_fraction).",
    )
    parser.add_argument(
        "--profile",
        choices=["low", "balanced", "max"],
        default=None,
        help="Optimization tier to select: 'max', 'balanced', or 'low' (overrides [calibration] profile).",
    )
    write_group = parser.add_mutually_exclusive_group()
    write_group.add_argument(
        "--write-config",
        "--apply",
        dest="write_config",
        action="store_const",
        const=True,
        default=None,
        help="Automatically write the optimized parameters into config.toml (overrides [calibration] write_config).",
    )
    write_group.add_argument(
        "--no-write-config",
        "--dry-run",
        dest="write_config",
        action="store_const",
        const=False,
        help="Do not modify config.toml even if write_config = true in config.toml.",
    )
    parser.add_argument(
        "--stl",
        type=str,
        default=None,
        help="Optional override path to the 3D .stl geometry file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override path for simulation output directory (for disk space inspection).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "hybrid", "cpu", "vulkan", "deprecated", "cuda", "qsv"],
        default=None,
        help="Hardware accelerator backend override ('auto', 'hybrid', 'cpu', 'vulkan', or 'deprecated'/'cuda'/'qsv').",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads for parallel kernels.",
    )
    parser.add_argument(
        "--bench-dim",
        type=int,
        default=None,
        help="Miniature cubic grid dimension N for the N^3 micro-benchmark (overrides [calibration] bench_grid_dim).",
    )
    parser.add_argument(
        "--bench-warmup",
        type=int,
        default=None,
        help="Number of warm-up substeps during micro-benchmark (overrides [calibration] bench_warmup_substeps).",
    )
    parser.add_argument(
        "--bench-substeps",
        type=int,
        default=None,
        help="Number of timed substeps during micro-benchmark (overrides [calibration] bench_timed_substeps).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional file path to save the complete calibration report as JSON (overrides [calibration] report_json).",
    )
    persist_group = parser.add_mutually_exclusive_group()
    persist_group.add_argument(
        "--persist-backend",
        dest="persist_selected_backend",
        action="store_const",
        const=True,
        default=None,
        help="Record the fastest auto-selected backend into [hardware] backend in config.toml.",
    )
    persist_group.add_argument(
        "--no-persist-backend",
        dest="persist_selected_backend",
        action="store_const",
        const=False,
        help="Keep [hardware] backend unchanged in config.toml.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_calibration_args()
    run_calibration_pipeline(
        config_path=args.config,
        max_wall_time_hours=args.max_wall_hours,
        target_sim_time_s=args.target_sim_time,
        safety_factor=args.safety_factor,
        profile=args.profile,
        write_config=args.write_config,
        ram_limit_fraction=args.ram_limit,
        storage_limit_fraction=args.storage_limit,
        bench_dim=args.bench_dim,
        bench_warmup_substeps=args.bench_warmup,
        bench_substeps=args.bench_substeps,
        backend_override=args.backend,
        threads_override=args.threads,
        stl_override=args.stl,
        output_dir_override=args.output_dir,
        save_json_path=args.json_out,
        persist_selected_backend=args.persist_selected_backend,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Interrupted] Calibration stopped by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\n[Error] {exc}", file=sys.stderr)
        sys.exit(1)
