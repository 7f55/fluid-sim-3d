# Project Architecture & Shared Module Dependency Map

This document explains the modular folder layout of the **3D Two-Phase Navier-Stokes Fluid Simulation** and specifies **which scripts are used by which components** (`standalone/`, `host/`, `client/`, and `sim_manager.py`).

---

## Directory Overview

```text
3d-Fluid-Simulation/
├── README.md                  # Quick-start guide & CLI reference
├── ARCHITECTURE.md            # This module dependency map
├── sim_manager.py             # Optional root GUI manager (--host or --standalone / --st)
├── requirements.txt           # Python dependencies
│
├── standalone/                # Single-machine simulation mode
│   ├── main.py                # Entry point (forces role="standalone")
│   ├── config.toml            # Standalone configuration template
│   └── renderer.toml          # Standalone renderer configuration
│
├── host/                      # Local Network HPC Cluster Host mode
│   ├── main.py                # Entry point (forces role="host")
│   ├── hpc_cluster.py         # HPC server, mDNS/UDP discovery, prism decomposition, CRC32 & distributed rendering
│   ├── config.toml            # Host configuration template
│   └── renderer.toml          # Host renderer configuration
│
├── client/                    # Zero-Disk HPC Worker Client
│   └── client.py              # Entry point (sets FLUID_ZERO_DISK_CLIENT=1; zero disk I/O)
│
├── shared/                    # Single source of truth for all shared Python modules
│   ├── accelerator.py         # CPU Parallel, Vulkan GPU, & Hybrid CPU+GPU dispatchers
│   ├── calibrate.py           # Automated CFD calibration & time-budget voxel optimizer
│   ├── cli_common.py          # Shared CLI parser, TOML loader, & SimulationRunner3D
│   ├── fluid_solver.py        # 3D Two-Phase Navier-Stokes + VOF + CSF solver
│   ├── host_dashboard.py      # Browser GUI Dashboard & Real-Time 3D Orbit Preview (:8080)
│   ├── logger_setup.py        # Terminal + file logger
│   ├── parallel_kernels.py    # Numba @njit 3D CFD kernels (auto cache=False for client)
│   ├── physics_config.py      # 30 °C Air/Water properties & config dataclasses
│   ├── renderer.py            # High-Visibility Speed & Classic renderers + PersistentFrameRenderer
│   ├── state_recorder.py      # Async atomic .npz frame recorder, checkpoints & video stitcher
│   ├── stl_receiver.py        # Binary/ASCII STL loader, centering & watertight EB voxelizer
│   └── vulkan_compute.py      # Cross-vendor Vulkan SPIR-V compute shaders (chunked for Windows & Linux)
│
├── data/                      # Active runtime data & new results
│   ├── models/                # Active 3D .stl geometries
│   ├── sim_output/            # New simulation frames, checkpoints, logs & MP4 videos
│   └── sim_profiles/          # Isolated per-dashboard TOML profiles created by sim_manager.py
│
├── archive/                   # Historical simulation results, old profiles, backups & scripts
│   ├── sim_output/
│   ├── sim_profiles/
│   ├── backups/
│   ├── scripts/
│   └── .clean/
│
├── deprecated/                # Legacy backends, old in-program client & executable builder
│   ├── cuda_backend.py
│   ├── qsv_backend.py
│   ├── legacy_cluster_client.py
│   ├── legacy_cluster_client_backup.zip
│   └── executable/            # Moved build_executables.py + compiled dist/ binaries
│
└── tests/
    └── test_production_suite.py
```

---

## Module Usage Matrix (Which Script Is Used By Which)

| Module Path | `standalone/` | `host/` | `client/` | `sim_manager.py` | Purpose & Notes |
|---|:---:|:---:|:---:|:---:|---|
| **`shared/vulkan_compute.py`** | ✅ | ✅ | ✅ | — | Cross-vendor Vulkan SPIR-V compute shaders (EB + Staircase + Momentum), bind-group cache, VRAM/RAM guard, and Linux/Windows TDR chunking. |
| **`shared/parallel_kernels.py`** | ✅ | ✅ | ✅ | — | Numba `@njit` 3D CFD kernels (SOR, Multigrid `mg_sor`, PCG, MULES, ray-marched advection). Automatically sets `cache=False` when `FLUID_ZERO_DISK_CLIENT=1`. |
| **`shared/physics_config.py`** | ✅ | ✅ | ✅ | — | 30 °C Air & Water physical constants (`mm`, `mL`, `mL/s`) and validated configuration dataclasses. |
| **`shared/accelerator.py`** | ✅ | ✅ | ✅ | — | `CPUParallelAccelerator`, `VulkanComputeAccelerator`, `HybridCPUGPUAccelerator` (with 3-fault circuit breaker), and `create_client_accelerator()` (standard mode only). |
| **`shared/renderer.py`** | ✅ | ✅ | ✅ | — | `Speed` & `Classic` 3D/2D/telemetry renderers. `standalone/` & `host/` render to disk (`spawn` multiprocessing pool); `client/` uses `PersistentFrameRenderer.render_frame_to_png_bytes()` strictly in RAM (`io.BytesIO`). |
| **`shared/fluid_solver.py`** | ✅ | ✅ | — | — | Full-domain 3D two-phase solver orchestrator (`TwoPhaseNavierStokesSolver3D`). |
| **`shared/stl_receiver.py`** | ✅ | ✅ | — | — | STL parser, domain adapter, and watertight majority-solid (`fl_frac < 0.50`) Cut-Cell Embedded Boundary voxelizer. Resolves models from `data/models/`. |
| **`shared/state_recorder.py`** | ✅ | ✅ | — | — | Async background `.npz` frame compression, rolling dual checkpoints (`checkpoint_latest.npz` / `checkpoint_prev.npz`), telemetry CSV, and FFmpeg MP4 stitching. |
| **`shared/logger_setup.py`** | ✅ | ✅ | — | — | Structured timestamped console + file logger. |
| **`shared/host_dashboard.py`** | ✅ | ✅ | — | — | Browser GUI at `:8080` (used by `standalone/` for `--live-preview` and by `host/` for HPC cluster node & backend control). |
| **`shared/calibrate.py`** | ✅ | ✅ | — | — | Micro-benchmark & time-budget voxel optimizer (invoked directly, via `standalone/main.py --calibrate`, and by `host/hpc_cluster.py` for cluster calibration presets). |
| **`shared/cli_common.py`** | ✅ | ✅ | — | — | Shared CLI argument parser, TOML loader, and `SimulationRunner3D` (`run_entry(forced_role=...)`). |
| **`standalone/main.py`** | ✅ | — | — | Spawns (`--st`) | Thin entry point enforcing `role="standalone"` and defaulting to `standalone/config.toml` & `standalone/renderer.toml`. |
| **`host/main.py`** | — | ✅ | — | Spawns (`--host`) | Thin entry point enforcing `role="host"` and defaulting to `host/config.toml` & `host/renderer.toml`. |
| **`host/hpc_cluster.py`** | — | ✅ | — | — | Host-only HPC cluster coordinator (mDNS/UDP discovery, rectangular prism decomposition, dynamic rebalancing, delta compression, CRC32 integrity, distributed rendering). |
| **`client/client.py`** | — | — | ✅ | — | Client-only zero-disk worker entry point. Sets `FLUID_ZERO_DISK_CLIENT=1` & `sys.dont_write_bytecode=True` before importing its 5 shared modules from `../shared/`. |
| **`sim_manager.py`** | Spawns | Spawns | — | ✅ | Completely decoupled stdlib-only browser GUI manager (`:8090`). Imports **zero** project modules; can be deleted without affecting `standalone/`, `host/`, or `client/`. |

---

## Deploying a Remote Worker Client (`client/` + `shared/`)

Because shared compute & rendering scripts were unified into `shared/`, deploying a remote worker machine requires **only** `client/client.py` plus the **5 client-used files** from `shared/`:
1. `client/client.py`
2. `shared/accelerator.py`
3. `shared/parallel_kernels.py`
4. `shared/physics_config.py`
5. `shared/renderer.py`
6. `shared/vulkan_compute.py`

> **Zero-Disk Guarantee**: `client/client.py` sets `sys.dont_write_bytecode = True`, `PYTHONDONTWRITEBYTECODE=1`, and `FLUID_ZERO_DISK_CLIENT=1` before importing from `shared/`, ensuring **zero** `.pyc`, Numba `.nbc`/`.nbi`, `.npz`, `.png`, or log files are ever written on worker machines.
