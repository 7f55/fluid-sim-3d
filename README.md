# 3D Two-Phase Navier-Stokes Fluid Simulation (Air & Water at 30 °C)

An object-oriented **3D two-phase incompressible Navier-Stokes fluid simulation** in Python modeling **Air and Water at 30 °C (303.15 K)** with spatial units in **millimeters (`mm`)** and volumetric flow rates in **milliliters per second (`mL/s`)**.

---

## Prerequisites & Setup

### 1. System Requirements
- **Python**: Python 3.11 or newer.
- **FFmpeg** *(recommended for `.mp4` video stitching)*:
  - **Linux (Debian/Ubuntu)**: `sudo apt update && sudo apt install ffmpeg`
  - **Windows**: `winget install Gyan.FFmpeg` (or download from [ffmpeg.org](https://ffmpeg.org/) and add to `PATH`).
- **GPU Acceleration Drivers** *(optional)*:
  - **Vulkan GPU Compute** (Intel Iris/Arc, AMD Radeon, NVIDIA): Ensure Vulkan runtime (`libvulkan1` / `mesa-vulkan-drivers` on Linux, or standard GPU driver on Windows) is installed.
  - **NVIDIA CUDA**: CUDA Toolkit 11.8+ / 12.x if using `--backend cuda`.

### 2. Install Python Dependencies
Install all required Python libraries using `pip` and the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

Or install the packages directly:
```bash
pip install numpy scipy numba matplotlib psutil wgpu
```

| Package | Purpose |
| :--- | :--- |
| `numpy` | 3D field arrays, `.npz` state serialization, and vector math |
| `scipy` | Spatial & scientific routines |
| `numba` | Multi-threaded `@njit(parallel=True)` CPU kernels and `@cuda.jit` GPU kernels |
| `matplotlib` | 3-panel 3D + 2D + telemetry frame rendering (`Agg` backend) |
| `psutil` | Cross-platform RAM, CPU core, and disk resource inspection in `calibrate.py` |
| `wgpu` | Cross-vendor Vulkan GPU Compute shader execution (`vulkan_compute.py`) |

---

## Project Directory Structure

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the complete file-by-file module dependency matrix showing which shared scripts are used by `standalone/`, `host/`, `client/`, and `sim_manager.py`.

```text
.
├── README.md                    # Setup, architecture, and usage documentation
├── ARCHITECTURE.md              # Detailed module dependency map (which file is used by which)
├── sim_manager.py               # Optional root GUI manager (--host or --standalone / --st, TOML search bar)
├── requirements.txt             # Python package dependencies
├── standalone/                  # Single-machine simulation mode
│   ├── main.py                  # Standalone entry point (defaults to standalone/*.toml)
│   ├── config.toml              # Standalone simulation configuration
│   └── renderer.toml            # Standalone renderer configuration
├── host/                        # Local Network HPC Cluster Host mode
│   ├── main.py                  # Host entry point (defaults to host/*.toml)
│   ├── hpc_cluster.py           # HPC Host server, mDNS/UDP discovery, prism decomposition & distributed render
│   ├── config.toml              # Host cluster configuration
│   └── renderer.toml            # Host renderer configuration
├── client/                      # Zero-File-I/O HPC Worker Client
│   └── client.py                # Client entry point (sets FLUID_ZERO_DISK_CLIENT=1; imports shared/ in RAM)
├── shared/                      # Single source of truth for all shared Python modules
│   ├── accelerator.py           # CPU Parallel, Vulkan GPU & Hybrid CPU+GPU dispatchers
│   ├── calibrate.py             # Automated CFD hardware & time-budget calibration
│   ├── cli_common.py            # Shared CLI parser, TOML loader & SimulationRunner3D
│   ├── fluid_solver.py          # 3D Two-Phase Navier-Stokes solver, Sink & FloorOutflowMeter
│   ├── host_dashboard.py        # Browser Host GUI Dashboard & Live 3D Preview (:8080)
│   ├── logger_setup.py          # Dual terminal & file logger
│   ├── parallel_kernels.py      # Numba CPU parallel 3D kernels (cache=False for client)
│   ├── physics_config.py        # 30 °C Air/Water properties & validated config dataclasses
│   ├── renderer.py              # High-Visibility Water Speed & Classic renderers (`spawn` pool)
│   ├── state_recorder.py        # Async atomic .npz state recorder, dual checkpoints & MP4 stitcher
│   ├── stl_receiver.py          # 3D STL loader, centering & watertight majority-solid EB voxelizer
│   └── vulkan_compute.py        # Cross-vendor Vulkan SPIR-V shaders (chunked for Windows & Linux)
├── data/                        # Active runtime data & new results
│   ├── models/                  # Active 3D .stl geometries
│   ├── sim_output/              # New simulation outputs (frames/, renders/, logs, .mp4)
│   └── sim_profiles/            # Isolated per-dashboard TOML profiles managed by sim_manager.py
├── archive/                     # Historical runs, old profiles, backups, scripts & .clean
├── deprecated/                  # Legacy CUDA/QSV backends, legacy client & executable builder
│   ├── cuda_backend.py
│   ├── qsv_backend.py
│   ├── legacy_cluster_client.py
│   ├── legacy_cluster_client_backup.zip
│   └── executable/              # Moved build_executables.py + compiled dist/ binaries
└── tests/
    └── test_production_suite.py # Automated end-to-end verification suite
```

---

## Key Capabilities

1. **3D Two-Phase Navier-Stokes Solver (`mm`, `mL/s`, 30 °C)**:
   - Models **Water** ($\rho = 995.65\text{ kg/m}^3$, $\nu = 0.8007\text{ mm}^2/\text{s}$, $\sigma = 0.0712\text{ N/m}$) and **Air** ($\rho = 1.164\text{ kg/m}^3$, $\nu = 16.05\text{ mm}^2/\text{s}$) at **30 °C**.
   - Includes 3D downward gravity ($g_z = -9810\text{ mm/s}^2$), Continuum Surface Force (CSF) surface tension, 3D vorticity confinement, viscous diffusion, **MULES Algebraic Flux-Corrected Sharp VOF** (`vof_scheme = "mules"`), **Adaptive CFL Time Stepping** (`adaptive_cfl = true`), impinging jet deflection, and selectable 3D Pressure Poisson solvers (`sor`, 2-level Geometric Multigrid `mg_sor`, or Jacobi `pcg`).
   - Supports **Full-Substep Vulkan GPU Offload** (`vulkan_full_substep = true`) and **Asynchronous Background `.npz` Compression** (`async_save = true`).

2. **Cut-Cell / Embedded Boundary & Exact 3D Ray-Casting Voxelizer (`shared/stl_receiver.py`)**:
   - Loads any binary or ASCII `.stl` mesh from `data/models/` (or any custom path), centers the object horizontally in $(X, Y)$ with configurable padding, and automatically adapts the 3D domain (`mm`) and grid (`nx, ny, nz`).
   - Computes sub-voxel **Fluid Volume Fractions ($\theta \in [0, 1]$)** and **Face Area Apertures ($A^x, A^y, A^z \in [0, 1]$)** to eliminate staircase boundary artifacts on angled or curved STL surfaces while saving 70–80% of runtime.

3. **Cross-Vendor Hybrid CPU + GPU Hardware Acceleration (`shared/accelerator.py`, `shared/vulkan_compute.py`)**:
   - **Hybrid CPU + GPU Parallel (`backend = "hybrid"`)**: Runs **Vulkan GPU Compute** and **Multi-Core Numba CPU `prange`** **simultaneously** on overlapping X-axis 3D domain slabs (`halo = 1`) with seam-coupling polish, closed-loop EMA dynamic load balancing (auto-adjusting the GPU/CPU split to equalize step times), NaN/Inf validation, per-step CPU failover, and an automatic **Circuit Breaker** (with cooldown recovery probe) if a GPU driver fault/TDR occurs. Supported on both standalone runs and zero-disk cluster clients (`client/client.py --backend hybrid`).
   - **Vulkan GPU Compute (`backend = "vulkan"` / `"auto"`)**: Runs 3D SPIR-V compute shaders on Intel Iris/Arc, AMD Radeon, and NVIDIA GPUs for divergence, Red-Black SOR pressure iterations, and velocity projection (with automatic Windows TDR chunking).
   - **CPU Parallel Processing (`backend = "cpu"`)**: Numba `@njit(parallel=True, fastmath=True)` across all CPU cores.
   - **Deprecated Legacy Backends (`mode = "deprecated"` in `config.toml`)**: NVIDIA CUDA (`deprecated/cuda_backend.py`) and Intel Quick Sync Video (`deprecated/qsv_backend.py`).

4. **High-Efficiency `.npz` State Storage & Zero-Spike Streaming Recreation (`shared/state_recorder.py`)**:
   - Configurable `[storage]` profiles (`--storage-profile compact|quantized|full`):
     - **`compact` (Default)**: Quantizes water VOF $\alpha \in [0, 1]$ to `uint8` (`0..255`) and omits unused velocity/smoke arrays during visualization runs, reducing `.npz` frame size by **91% to 98%** (~0.45 B/cell).
     - **`quantized`**: Stores `uint8` $\alpha$ plus normalized `int8` velocity vectors $(u, v, w)$ with per-axis scale factors, reducing file sizes by **~55–90%** while preserving full 3D velocity fields.
     - **`full`**: Legacy format storing all 5 fields (`alpha`, `u`, `v`, `w`, `smoke`) in `float16`.
   - Atomic `.npz` writes and graceful `Ctrl+C` (`KeyboardInterrupt`) handling ensure that even an interrupted simulation flushes `telemetry.csv` and can be immediately rendered into an `.mp4` video.

5. **Automated Hardware & Time-Budget CFD Calibration (`shared/calibrate.py`)**:
   - Inspects system RAM, free disk space, and CPU/GPU accelerator limits, runs a non-destructive micro-benchmark to measure **Voxel-Updates-Per-Second (`VUPS`)**, and solves for the optimal `voxel_size_mm`, grid resolution $(n_x, n_y, n_z)$, and CFL time step $dt$ within your wall-clock budget.
   - When `backend = "auto"`, automatically benchmarks all available backends (`cpu`, `vulkan`, `hybrid`) and selects + displays **only the fastest backend** for your machine (and automatically uses that winning backend during `calibrate_and_run` / `calibrate_and_simulate`).

---

## Quick Start & Usage

### 1. Run Standalone Simulation (`standalone/main.py`)
Edit `standalone/config.toml` to configure your STL model (`data/models/...`), run mode, boundaries, sink flow rate (`mL/s`), storage profile, and calibration budget, then run:
```bash
python standalone/main.py
```

### 2. Choose Execution Modes (`[run] mode` in `standalone/config.toml` or `--mode`)
```bash
python standalone/main.py --mode simulate               # Run simulation and save state frames only
python standalone/main.py --mode recreate               # Render PNGs from saved frames and stitch recreation_3d.mp4
python standalone/main.py --mode stitch                 # Stitch existing renders/render_*.png into recreation_3d.mp4 (fastest)
python standalone/main.py --mode both                   # Simulate, then recreate PNGs + MP4
python standalone/main.py --mode calibrate              # Run hardware & time-budget calibration only
python standalone/main.py --mode calibrate_and_run      # Calibrate optimal parameters, then immediately simulate + recreate
python standalone/main.py --mode calibrate_and_simulate # Calibrate optimal parameters, then immediately simulate only
```

### 3. Standalone Hardware & Time-Budget Calibration (`shared/calibrate.py`)
```bash
# Run calibration using [calibration] settings in standalone/config.toml
python shared/calibrate.py

# Run with Hybrid CPU + GPU simultaneous parallelization (auto load-balanced with circuit-breaker failover):
python standalone/main.py --backend hybrid

# Benchmark Hybrid CPU+GPU vs Vulkan vs CPU directly without modifying config.toml:
python shared/calibrate.py --backend hybrid --no-write-config
python shared/calibrate.py --backend vulkan --no-write-config
python shared/calibrate.py --backend cpu --no-write-config

# Calibrate for a specific 3D model and wall-clock budget
python shared/calibrate.py --stl data/models/cup.stl --max-wall-hours 0.5 --target-sim-time 5.0 --profile max
```

### 4. Override Settings via CLI Flags
```bash
python standalone/main.py \
  --stl data/models/stepped_deflector.stl \
  --walls bottom,back \
  --backend vulkan \
  --storage-profile compact \
  --sink on \
  --sink-rate 15.0 \
  --frames 60 \
  --output-dir data/sim_output/custom_run
```

### 5. Local Network HPC Cluster Mode (`host/main.py` + `client/client.py`)
Run a distributed simulation **and distributed PNG frame rendering** across multiple Linux, macOS, and Windows machines on the same LAN using the baked-in default address `fluid-hpc.local:54321` (or an explicit private IPv4 address):
```bash
# On the Host machine (launches Browser GUI Dashboard at http://127.0.0.1:8080 for client & backend management):
python host/main.py --min-clients 1

# Optionally force a default compute backend for all joining clients (or switch per-client live in the Dashboard):
python host/main.py --min-clients 1 --client-backend cpu

# Standalone simulation with Browser Real-Time 3D Orbit Preview (http://127.0.0.1:8080):
python standalone/main.py --live-preview --pressure-solver mg_sor --vof-scheme mules

# Calibrate and persist the fastest auto-selected backend directly into standalone/config.toml:
python shared/calibrate.py --backend auto --persist-backend

# Distributed rendering ONLY for an existing saved frames/ folder across the cluster:
python host/main.py --mode recreate --min-clients 1

# On any Client machine (zero-disk worker; requires client/ + shared/ — see ARCHITECTURE.md):
python client/client.py --backend hybrid

# Or connect to a specific Host private IPv4 address directly:
python client/client.py --host 192.168.1.163 --port 54321
```

### 6. Optional GUI Simulation Manager (`sim_manager.py`), Checkpoint Resume & Extending Simulations
```bash
# Launch GUI Simulation Manager in Standalone mode (default) or Host HPC mode (http://127.0.0.1:8090):
# Profiles are stored in data/sim_profiles/<name>/, outputs in data/sim_output/<name>/,
# with built-in TOML search bar (Ctrl+F, Next/Prev) for both config.toml and renderer.toml!
python sim_manager.py --standalone    # (or shorthand: python sim_manager.py --st)
python sim_manager.py --host          # Defaults to Host HPC mode (host/main.py & host/*.toml)

# Resume an interrupted simulation seamlessly from checkpoint_latest.npz:
python standalone/main.py --resume

# Extend a completed or checkpointed simulation by +50 frames (or +2.5 simulation seconds):
python standalone/main.py --output-dir data/sim_output/run_3d --extend-frames 50
python standalone/main.py --output-dir data/sim_output/run_3d --extend-seconds 2.5

# Run the automated production, SimManager & distributed HPC verification suite:
python -B tests/test_production_suite.py
```

### 7. Deprecated Executable Builder (`deprecated/executable/`) & Archive (`archive/`)
- The PyInstaller executable build script (`build_executables.py`) and compiled `dist/` binaries have been moved to `deprecated/executable/`.
- Historical runs, previous profiles, utility scripts, and earlier backups are preserved in `archive/`.
- Active models, profiles, and new simulation results live cleanly in `data/` (`data/models/`, `data/sim_profiles/`, `data/sim_output/`).

---

## Output Folder Contents (`data/sim_output/<run_name>/`)

- `simulation.log` — Timestamped log of hardware detection, STL centering & grid adaptation, and per-frame floor/near-floor outflow rates (`mL/s`).
- `metadata.json` — Domain dimensions (`mm`), adapted grid shape, 6-side wall flags, sink settings, storage profile, and STL metadata.
- `static_geometry.npz` — Voxelized 3D STL solid mask, Cut-Cell fluid volume fractions $\theta$, and centered 3D mesh triangles (`mm`).
- `checkpoint_latest.npz` — Atomic solver checkpoint for seamless `--resume` recovery.
- `run_summary.json` — Structured JSON production summary (elapsed time, cluster node frame counts, network delta savings, final outflow).
- `telemetry.csv` — Frame-by-frame CSV table of injected water (`mL`), water in box (`mL`), instantaneous & average outflow rates (`mL/s`), and cumulative outflow (`mL`).
- `frames/frame_XXXXX.npz` — Compressed 3D state snapshots (`alpha`, and optional `u`, `v`, `w`, `smoke`).
- `renders/render_XXXXX.png` — Recreated 3-panel 3D + 2D X-Z + flow-rate visualization frames.
- `recreation_3d.mp4` — Encoded MP4 animation of the simulation.
