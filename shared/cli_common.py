"""
Shared CLI, Configuration Loader & Simulation Runner (`shared/cli_common.py`)
used by both `standalone/main.py` and `host/main.py`.
"""
import argparse
from datetime import datetime, timedelta
import multiprocessing
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure `shared/` package directory is on sys.path (works both from source and frozen exe)
_SHARED_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_PROJECT_ROOT = _SHARED_DIR.parent
if _SHARED_DIR.exists() and str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))
_HOST_DIR = _PROJECT_ROOT / "host"
if _HOST_DIR.exists() and str(_HOST_DIR) not in sys.path:
    sys.path.append(str(_HOST_DIR))

from accelerator import create_accelerator
from fluid_solver import TwoPhaseNavierStokesSolver3D
from logger_setup import SimulationLogger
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
    StorageConfig,
    WindMode,
)
from state_recorder import SimulationRecreator, SimulationStateRecorder
from stl_receiver import DEFAULT_SAMPLE_STL_PATH, resolve_stl_path


def _resolve_aux_file(path_like: str | Path, default_config_dir: Optional[Path] = None) -> Path:
    """Resolve config.toml / renderer.toml across CWD, mode folder, project root, and bundle dir."""
    p = Path(path_like)
    if p.exists():
        return p
    if not p.is_absolute():
        exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else _PROJECT_ROOT
        candidates = []
        if default_config_dir is not None:
            candidates.append(default_config_dir)
        candidates.extend([exe_dir, _PROJECT_ROOT, _SHARED_DIR])
        for root in candidates:
            cand = root / p
            if cand.exists():
                return cand
            cand_name = root / p.name
            if cand_name.exists():
                return cand_name
    return p


def load_toml_config(
    config_path: str | Path = "standalone/config.toml",
    default_config_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load configuration dictionary from a TOML file if it exists."""
    path = _resolve_aux_file(config_path, default_config_dir=default_config_dir)
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


class SimulationRunner3D:
    """
    High-level orchestrator that executes the 3D Navier-Stokes simulation,
    logs telemetry to terminal and log file, saves frame state files to a folder,
    and recreates the 3D visualization from the saved folder.
    """

    def __init__(
        self,
        config: SimulationConfig3D,
        stl_path: Optional[str | Path] = None,
        stl_scale_to_mm: float = 1.0,
        sink_off_after_s: Optional[float] = None,
        num_threads: Optional[int] = None,
        config_source: str = "config.toml",
        append_log: bool = False,
    ):
        self.config = config
        self.config_source = config_source
        self.logger = SimulationLogger(config.output_dir, log_filename="simulation.log", append=append_log)
        self.sink_off_after_s = sink_off_after_s if (sink_off_after_s and sink_off_after_s > 0.0) else None

        # Resolve STL file path across data/models/, legacy models/, or custom path
        self.stl_path = resolve_stl_path(stl_path)
        if not self.stl_path.exists():
            raise FileNotFoundError(
                f"STL file not found: '{stl_path}' (also checked 'data/models/{Path(str(stl_path)).name}')"
            )

        # Initialize hardware accelerator (Hybrid CPU+GPU, Vulkan, CPU Parallel, or Deprecated CUDA/QSV)
        self.accelerator = create_accelerator(
            config.backend,
            num_threads=num_threads,
            hardware_mode=config.hardware_mode,
            deprecated_backend=config.deprecated_backend,
            hybrid_gpu_fraction=getattr(config, "hybrid_gpu_fraction", 0.50),
            hybrid_auto_balance=getattr(config, "hybrid_auto_balance", True),
        )

        # Initialize 3D Solver (automatically centers STL & adapts 3D grid in mm)
        self.solver = TwoPhaseNavierStokesSolver3D(
            config=self.config,
            stl_path=self.stl_path,
            stl_scale_to_mm=stl_scale_to_mm,
            accelerator=self.accelerator,
        )

        self.recorder = SimulationStateRecorder(
            output_dir=self.config.output_dir,
            logger=self.logger,
            storage_cfg=self.config.storage,
        )

    def log_configuration_banner(self) -> None:
        cfg = self.config
        meta = self.solver.stl_metadata
        self.logger.info("=" * 88)
        self.logger.info(
            "3D TWO-PHASE NAVIER-STOKES FLUID SIMULATION (AIR & WATER @ 30.0 °C | UNITS: mm, mL/s)"
        )
        self.logger.info("=" * 88)
        self.logger.info(f"Configuration Source : {self.config_source}")
        self.logger.info(f"Hardware Accelerator : {self.accelerator.device_summary()}")
        self.logger.info(
            f"Fluids @ 30.0 °C     : Air (rho={AIR_30C.density_kg_m3} kg/m^3, nu={AIR_30C.kinematic_viscosity_mm2_s:.2f} mm^2/s) | "
            f"Water (rho={WATER_30C.density_kg_m3} kg/m^3, nu={WATER_30C.kinematic_viscosity_mm2_s:.3f} mm^2/s, sigma={WATER_30C.surface_tension_n_m} N/m)"
        )
        if meta is not None:
            self.logger.info(
                f"STL Object Received  : '{meta.filepath}' ({meta.num_triangles} triangles)"
            )
            self.logger.info(
                f"STL Object Size (mm) : {meta.object_size_mm[0]:.1f} x {meta.object_size_mm[1]:.1f} x {meta.object_size_mm[2]:.1f} mm "
                f"-> Centered at [{meta.centered_min_mm[0]:.1f}..{meta.centered_max_mm[0]:.1f}, "
                f"{meta.centered_min_mm[1]:.1f}..{meta.centered_max_mm[1]:.1f}, "
                f"{meta.centered_min_mm[2]:.1f}..{meta.centered_max_mm[2]:.1f}] mm"
            )
            self.logger.info(
                f"Voxelized STL Solid  : {meta.solid_voxel_count} solid voxels ({meta.solid_volume_ml:.2f} mL) | "
                f"Cut-Cell EB = {'ON' if meta.embedded_boundary_enabled else 'OFF'} "
                f"({meta.cut_cell_count} fractional cut-cells, exact vol={meta.exact_solid_volume_ml:.2f} mL)"
            )
        self.logger.info(
            f"Adapted 3D Domain    : {cfg.domain_x_mm:.1f} x {cfg.domain_y_mm:.1f} x {cfg.domain_z_mm:.1f} mm "
            f"| Grid: {cfg.nx} x {cfg.ny} x {cfg.nz} (pitch: {cfg.dx:.2f} x {cfg.dy:.2f} x {cfg.dz:.2f} mm)"
        )
        self.logger.info(f"6-Side Box Boundaries: {cfg.box_boundaries.summary_str()}")
        self.logger.info(
            f"Wind Boundary Cond.  : {cfg.wind_mode.value.upper()} "
            f"(Speed={cfg.wind_speed_mm_s:.1f} mm/s)"
        )
        self.logger.info(
            f"Permanent Water Sink : {'ON' if cfg.sink.enabled else 'OFF'} | "
            f"Flow Rate = {cfg.sink.flow_rate_ml_s:.2f} mL/s | "
            f"Nozzle Radius = {cfg.sink.nozzle_radius_mm:.1f} mm"
        )
        self.logger.info(
            f"Floor Outflow Meter  : Measuring floor (-Z) + walls within {cfg.near_floor_height_mm:.1f} mm of floor"
        )
        self.logger.info(f"Storage Efficiency   : {cfg.storage.summary_str()}")
        self.logger.info(f"Output Save Folder   : '{Path(cfg.output_dir).resolve()}'")
        self.logger.info("=" * 88)

    def run_simulation(
        self,
        resume: bool = False,
        live_preview: bool = False,
        dashboard_port: int = 8080,
        extend_frames: int = 0,
        extend_seconds: float = 0.0,
    ) -> bool:
        """
        Execute the 3D Navier-Stokes simulation, saving state files into the output folder
        and logging progress + flow rates (mL/s) + ETA to both terminal and log file.
        Supports `--resume` checkpoint recovery, `--extend-frames` / `--extend-seconds`
        simulation extension, graceful Ctrl+C checkpoint saving, and optional browser-based
        Real-Time 3D Live Preview (`--live-preview`).
        Returns True if interrupted early (Ctrl+C or dashboard stop), False if completed.
        """
        self.log_configuration_banner()
        start_frame = 1
        do_resume = bool(resume) or (extend_frames > 0) or (extend_seconds > 0.0)
        if do_resume:
            restored_idx = self.recorder.load_checkpoint_into_solver(self.solver)
            if restored_idx > 0:
                start_frame = restored_idx + 1
                extra_f = max(0, int(extend_frames))
                if extend_seconds > 0.0:
                    import math as _math

                    extra_f = max(extra_f, int(_math.ceil(extend_seconds / max(self.config.dt, 1e-6))))
                if extra_f > 0:
                    self.config.total_frames = restored_idx + extra_f
                    self.logger.info(
                        f"[Extend Simulation] Extending run from Frame {restored_idx} "
                        f"(t={self.solver.sim_time:.3f}s) by +{extra_f} frame(s) -> "
                        f"new target total_frames = {self.config.total_frames}"
                    )
            elif self.recorder.checkpoint_path.exists() or (self.recorder.output_dir / "checkpoint_prev.npz").exists():
                raise RuntimeError(
                    f"Cannot resume from existing checkpoint in '{self.recorder.output_dir}' "
                    f"(grid mismatch or corrupt checkpoint for current grid "
                    f"{(self.solver.nx, self.solver.ny, self.solver.nz)}). "
                    f"Aborting without deleting existing frames! "
                    f"Use matching voxel_size_mm/STL to resume, or run without --resume to start fresh."
                )
            elif extend_frames > 0 or extend_seconds > 0.0:
                raise FileNotFoundError(
                    f"Cannot extend simulation: no checkpoint_latest.npz found in '{self.recorder.output_dir}'."
                )
            else:
                self.recorder.save_initial_setup(self.solver)
        else:
            self.recorder.save_initial_setup(self.solver)

        dashboard = None
        domain_mm = (self.config.domain_x_mm, self.config.domain_y_mm, self.config.domain_z_mm)
        if live_preview:
            try:
                from host_dashboard import HostDashboardServer

                dashboard = HostDashboardServer(
                    host_bind="127.0.0.1",
                    port=dashboard_port,
                    mode="standalone",
                )
                dashboard.set_stl_preview(self.solver.stl_bc.stl_solid_mask, domain_mm)
                dashboard.update_state(
                    phase="simulating",
                    total_frames=self.config.total_frames,
                    grid_shape=[self.solver.nx, self.solver.ny, self.solver.nz],
                    voxel_size_mm=round(float(self.config.voxel_size_mm), 4),
                    vof_scheme=self.config.vof_scheme,
                    nodes=[
                        {
                            "node_id": "local-standalone",
                            "ip": "127.0.0.1",
                            "os_name": sys.platform,
                            "cpu_cores": self.accelerator.active_cpu_threads,
                            "accelerator": self.accelerator.device_summary(),
                            "active_backend": self.accelerator.backend_type.value,
                            "vups": 0,
                            "prism": f"X[0:{self.solver.nx}]",
                            "is_host": True,
                        }
                    ],
                )
                url = dashboard.start(open_browser=False)
                self.logger.info(f"[Live 3D Preview] Browser 3D Preview running at {url}")
            except Exception as d_exc:
                self.logger.warning(f"[Live 3D Preview] Could not start browser preview: {d_exc}")
                dashboard = None

        total_frames = self.config.total_frames
        if start_frame > total_frames:
            self.logger.info(
                f"[Resume] Checkpoint is already at Frame {start_frame - 1}/{total_frames}; "
                f"no additional frames to simulate (preserving existing run_summary.json)."
            )
            if dashboard is not None:
                dashboard.update_state(phase="complete")
                dashboard.stop()
            return False

        t_start = time.perf_counter()
        interrupted = False
        ema_frame_s: Optional[float] = None
        save_every = max(1, int(self.config.save_every_n_frames))

        try:
            for frame in range(start_frame, total_frames + 1):
                t_frame_start = time.perf_counter()
                if (
                    self.sink_off_after_s is not None
                    and self.solver.sim_time >= self.sink_off_after_s
                    and self.solver.sink.config.enabled
                ):
                    self.solver.sink.turn_off()
                    self.logger.info(
                        f"[t={self.solver.sim_time:.3f}s] Permanent Water Sink turned OFF as scheduled."
                    )

                telemetry = self.solver.step_frame()

                if frame % save_every == 0 or frame == total_frames:
                    self.recorder.save_frame_state(self.solver, telemetry)

                frame_wall_s = time.perf_counter() - t_frame_start
                ema_frame_s = (
                    frame_wall_s
                    if ema_frame_s is None
                    else (0.25 * frame_wall_s + 0.75 * ema_frame_s)
                )
                rem_frames = total_frames - frame
                eta_rem_s = ema_frame_s * rem_frames
                finish_dt = datetime.now() + timedelta(seconds=eta_rem_s)
                if eta_rem_s >= 60.0:
                    mins = int(eta_rem_s // 60)
                    secs = eta_rem_s - mins * 60
                    rem_str = f"{mins}m {secs:04.1f}s"
                else:
                    rem_str = f"{eta_rem_s:5.1f}s"
                eta_str = f"ETA: {rem_str} (Finish @ {finish_dt.strftime('%H:%M:%S')})"

                self.logger.info(
                    f"Frame {telemetry.frame_index:03d}/{total_frames:03d} | "
                    f"t={telemetry.sim_time_s:6.3f}s | "
                    f"Sink={'ON ' if telemetry.sink_active else 'OFF'} ({telemetry.sink_target_rate_ml_s:5.1f} mL/s, "
                    f"Inj={telemetry.sink_injected_total_ml:6.2f} mL) | "
                    f"InBox={telemetry.water_in_box_ml:6.2f} mL | "
                    f"Floor/Near-Wall Outflow: Inst={telemetry.instantaneous_outflow_ml_s:6.2f} mL/s "
                    f"(Floor={telemetry.floor_outflow_rate_ml_s:5.2f}, Wall={telemetry.near_floor_wall_outflow_rate_ml_s:5.2f}) | "
                    f"Avg={telemetry.average_outflow_ml_s:6.2f} mL/s | "
                    f"CumOut={telemetry.cumulative_outflow_ml:6.2f} mL | {eta_str}"
                )
                if dashboard is not None:
                    dashboard.update_state(
                        current_frame=telemetry.frame_index,
                        total_frames=total_frames,
                        eta_str=eta_str,
                        water_in_box_ml=telemetry.water_in_box_ml,
                        inst_outflow_ml_s=telemetry.instantaneous_outflow_ml_s,
                        cum_outflow_ml=telemetry.cumulative_outflow_ml,
                        adaptive_substeps=getattr(self.solver, "last_adaptive_substeps", self.config.substeps),
                    )
                    dashboard.append_telemetry(
                        telemetry.frame_index,
                        telemetry.instantaneous_outflow_ml_s,
                        telemetry.average_outflow_ml_s,
                    )
                    dashboard.update_preview_fields(
                        self.solver.alpha,
                        self.solver.u,
                        self.solver.v,
                        self.solver.w,
                        domain_mm,
                        frame=telemetry.frame_index,
                    )
                    if dashboard.stop_requested.is_set():
                        interrupted = True
                        self.logger.warning(
                            f"[Live 3D Preview] Graceful stop requested after frame {frame}; saving checkpoint..."
                        )
                        self.recorder.save_checkpoint(self.solver)
                        break

                if frame % 10 == 0 or frame == total_frames:
                    self.recorder.save_checkpoint(self.solver)
        except KeyboardInterrupt:
            interrupted = True
            self.logger.warning(
                f"Simulation interrupted by user (Ctrl+C) after {self.solver.frame_index}/{total_frames} frames; "
                f"saving checkpoint & flushing recorded telemetry..."
            )
            self.recorder.save_checkpoint(self.solver)
        finally:
            self.recorder.flush_telemetry_csv()
            if dashboard is not None:
                dashboard.update_state(phase="stopped" if interrupted else "complete")
                dashboard.stop()

        elapsed_wall = time.perf_counter() - t_start
        summary_payload: Dict[str, Any] = {
            "mode": "standalone",
            "interrupted": interrupted,
            "grid_shape": [self.solver.nx, self.solver.ny, self.solver.nz],
            "completed_frames": self.solver.frame_index,
            "total_frames": total_frames,
            "sim_wall_time_s": round(elapsed_wall, 3),
            "accelerator": self.accelerator.device_summary(),
            "final_injected_ml": round(self.solver.sink.cumulative_injected_ml, 4),
            "final_in_box_ml": round(self.solver.water_volume_in_box_ml(), 4),
            "final_outflow_ml": round(self.solver.outflow_meter.cumulative_total_ml, 4),
        }
        if hasattr(self.accelerator, "get_hybrid_stats"):
            summary_payload["hybrid_stats"] = self.accelerator.get_hybrid_stats()
        self.recorder.save_run_summary(summary_payload)
        status_str = "SIMULATION INTERRUPTED (PARTIAL SAVED)" if interrupted else "SIMULATION COMPLETE"

        self.logger.info("=" * 88)
        self.logger.info(
            f"{status_str} in {elapsed_wall:.2f}s | "
            f"Final Average Floor/Near-Floor Outflow Rate = {self.solver.outflow_meter.average_total_rate_ml_s:.2f} mL/s | "
            f"Final Instantaneous Outflow Rate = {self.solver.outflow_meter.instantaneous_total_rate_ml_s:.2f} mL/s | "
            f"Total Water Exited Near Floor = {self.solver.outflow_meter.cumulative_total_ml:.2f} mL"
        )
        self.logger.info("=" * 88)
        return interrupted

    def run_recreation(
        self,
        fps: Optional[int] = None,
        renderer_config_path: str | Path = "renderer.toml",
        renderer_type: Optional[str] = None,
    ) -> Optional[Path]:
        """Recreate 3D visuals and MP4 video from the saved folder using `renderer.toml`."""
        recreator = SimulationRecreator(
            folder_path=self.config.output_dir,
            logger=self.logger,
            renderer_config_path=renderer_config_path,
            renderer_type=renderer_type,
        )
        active_acc = None if getattr(self, "_gpu_released", False) else self.accelerator
        return recreator.recreate_all_frames_and_video(
            accelerator=active_acc,
            fps=fps,
            renderer_config_path=renderer_config_path,
            renderer_type=renderer_type,
        )

    def release_gpu_before_render(self) -> None:
        """Release Vulkan GPU device/VRAM cleanly BEFORE spawning CPU rendering processes."""
        if getattr(self, "_gpu_released", False):
            return
        self._gpu_released = True
        try:
            self.accelerator.shutdown()
        except Exception:
            pass

    def shutdown(self) -> None:
        self.recorder.shutdown()
        if not getattr(self, "_gpu_released", False):
            self.accelerator.shutdown()
            self._gpu_released = True
        self.logger.close()


def parse_args(default_config: str = "standalone/config.toml") -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Object-Oriented Two-Phase Navier-Stokes Simulation (Air & Water @ 30°C in mm & mL/s)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help=f"Path to TOML configuration file (default: {default_config}). CLI flags override TOML values.",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "simulate",
            "recreate",
            "stitch",
            "both",
            "calibrate",
            "calibrate_and_run",
            "calibrate_and_simulate",
        ],
        default=None,
        help=(
            "Execution mode: 'simulate', 'recreate' (render PNGs + stitch MP4), "
            "'stitch' (stitch existing PNGs to MP4 only), 'both', 'calibrate' (calibrate only), "
            "'calibrate_and_run' (calibrate then simulate + recreate), or "
            "'calibrate_and_simulate' (calibrate then simulate only)."
        ),
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run automated hardware & CFD time-budget calibration before simulation (or standalone with --mode calibrate).",
    )
    parser.add_argument(
        "--max-wall-hours",
        type=float,
        default=None,
        help="Maximum wall-clock budget in hours for automated calibration (overrides [calibration] max_wall_time_hours).",
    )
    parser.add_argument(
        "--target-sim-time",
        type=float,
        default=None,
        help="Target physical simulation time in seconds for automated calibration (overrides [calibration] target_sim_time_s).",
    )
    parser.add_argument(
        "--profile",
        choices=["low", "balanced", "max"],
        default=None,
        help="Calibration optimization tier ('max', 'balanced', 'low'; overrides [calibration] profile).",
    )
    write_group = parser.add_mutually_exclusive_group()
    write_group.add_argument(
        "--write-config",
        dest="write_config",
        action="store_const",
        const=True,
        default=None,
        help="Write calibrated optimal parameters back into config.toml when calibrating.",
    )
    write_group.add_argument(
        "--no-write-config",
        dest="write_config",
        action="store_const",
        const=False,
        help="Do not modify config.toml during calibration even if write_config = true in config.toml.",
    )
    parser.add_argument(
        "--stl",
        type=str,
        default=None,
        help="Path to input .stl 3D object file (centered automatically with side padding & grid adaptation).",
    )
    parser.add_argument(
        "--stl-scale",
        type=float,
        default=None,
        help="Scale multiplier to convert STL coordinates to millimeters (mm).",
    )
    parser.add_argument(
        "--voxel-mm",
        type=float,
        default=None,
        help="Target 3D voxel size in millimeters (mm) when adapting grid to the STL object.",
    )
    eb_group = parser.add_mutually_exclusive_group()
    eb_group.add_argument(
        "--embedded-boundary",
        "--cut-cell",
        dest="embedded_boundary",
        action="store_const",
        const=True,
        default=None,
        help="Enable Cut-Cell / Embedded Boundary fractional volume & face areas (overrides [stl] embedded_boundary).",
    )
    eb_group.add_argument(
        "--no-embedded-boundary",
        "--staircase",
        dest="embedded_boundary",
        action="store_const",
        const=False,
        help="Disable Cut-Cell Embedded Boundary and use binary staircase voxels.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "hybrid", "cpu", "vulkan", "deprecated", "cuda", "qsv"],
        default=None,
        help=(
            "Hardware acceleration backend: 'hybrid' (Simultaneous CPU + Vulkan GPU), 'vulkan' (Vulkan GPU Compute), "
            "'cpu', 'auto', or deprecated backends ('deprecated', 'cuda', 'qsv'; requires deprecated mode)."
        ),
    )
    parser.add_argument(
        "--hardware-mode",
        choices=["standard", "deprecated"],
        default=None,
        help="Hardware backend mode: 'standard' (default: Vulkan/CPU) or 'deprecated' (enables CUDA & Intel Quick Sync).",
    )
    parser.add_argument(
        "--deprecated",
        action="store_true",
        help="Shortcut to enable 'deprecated' hardware mode for legacy CUDA or Intel Quick Sync backends.",
    )
    parser.add_argument(
        "--renderer-config",
        type=str,
        default=None,
        help="Path to renderer TOML configuration file (default: renderer.toml).",
    )
    parser.add_argument(
        "--renderer",
        choices=["speed", "classic", "both"],
        default=None,
        help="Renderer to use: 'speed' (high-visibility water speed colors), 'classic' (VOF cyan/blue), or 'both'.",
    )
    parser.add_argument(
        "--walls",
        type=str,
        default=None,
        help=(
            "Comma-separated list of the 6 box sides to make a Solid Wall "
            "(choose from: none, all, left, right, front, back, bottom, top)."
        ),
    )
    parser.add_argument(
        "--wind",
        choices=["none", "no_wind", "laminar", "turbulent"],
        default=None,
        help="Initial 3D wind boundary condition: 'none', 'laminar', or 'turbulent'.",
    )
    parser.add_argument(
        "--wind-speed",
        type=float,
        default=None,
        help="Wind speed in mm/s when laminar or turbulent wind is selected.",
    )
    parser.add_argument(
        "--sink",
        choices=["on", "off"],
        default=None,
        help="Turn the permanent overhead water sink 'on' or 'off'.",
    )
    parser.add_argument(
        "--sink-rate",
        type=float,
        default=None,
        help="Volumetric flow rate of the permanent water sink in mL/s.",
    )
    parser.add_argument(
        "--sink-nozzle-radius",
        type=float,
        default=None,
        help="Radius of the permanent water sink nozzle in mm.",
    )
    parser.add_argument(
        "--sink-off-after",
        type=float,
        default=None,
        help="Optional simulation time [s] after which the permanent sink turns OFF automatically.",
    )
    parser.add_argument(
        "--near-floor-mm",
        type=float,
        default=None,
        help="Height above the floor [mm] within which water leaving on walls/floor is measured.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Number of frames to simulate and save into the output folder.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Time step per frame in seconds.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Folder path where state files, logs, telemetry CSV, and recreated video are saved.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads for parallel kernels.",
    )
    parser.add_argument(
        "--storage-profile",
        choices=["compact", "quantized", "full"],
        default=None,
        help="Frame .npz storage profile: 'compact' (uint8 alpha only, ~91%% smaller), 'quantized' (+ int8 velocities), or 'full' (legacy fp16).",
    )
    parser.add_argument(
        "--cluster-role",
        choices=["standalone", "host"],
        default=None,
        help="Local Network HPC Cluster role: 'standalone' (default) or 'host' (server + optional local worker). For cluster clients, run `python client/client.py`.",
    )
    parser.add_argument(
        "--host-addr",
        type=str,
        default=None,
        help=f"Cluster Host private IPv4 or mDNS address (default baked-in: '{DEFAULT_CLUSTER_MDNS_HOST}').",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Cluster TCP port (default baked-in: {DEFAULT_CLUSTER_PORT}).",
    )
    parser.add_argument(
        "--min-clients",
        type=int,
        default=None,
        help="Minimum number of remote clients for the Host to wait for before starting.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        dest="auto_confirm",
        action="store_true",
        help="Skip interactive voxel size picker and confirmation prompt in Host mode.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume simulation from the latest saved checkpoint (`checkpoint_latest.npz`).",
    )
    parser.add_argument(
        "--extend-frames",
        type=int,
        default=0,
        help="Extend an existing checkpointed simulation by N additional frames (auto-enables resume).",
    )
    parser.add_argument(
        "--extend-seconds",
        type=float,
        default=0.0,
        help="Extend an existing checkpointed simulation by S additional simulation seconds (auto-enables resume).",
    )
    parser.add_argument(
        "--live-preview",
        action="store_true",
        help="Launch the browser-based Real-Time 3D Orbit Preview & Telemetry Dashboard during standalone runs.",
    )
    dash_group = parser.add_mutually_exclusive_group()
    dash_group.add_argument(
        "--dashboard",
        dest="dashboard_enabled",
        action="store_const",
        const=True,
        default=None,
        help="Enable the browser-based Host GUI Dashboard in cluster Host mode (default: enabled).",
    )
    dash_group.add_argument(
        "--no-dashboard",
        dest="dashboard_enabled",
        action="store_const",
        const=False,
        help="Disable the browser-based Host GUI Dashboard in cluster Host mode.",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=None,
        help="HTTP port for the Host GUI Dashboard / Live 3D Preview (default: 8080).",
    )
    parser.add_argument(
        "--client-backend",
        choices=["auto", "cpu", "vulkan", "hybrid"],
        default=None,
        help="Specify the default compute backend that joining HPC clients will be instructed to use.",
    )
    parser.add_argument(
        "--pressure-solver",
        choices=["sor", "mg_sor", "pcg"],
        default=None,
        help="Pressure Poisson solver: 'sor' (Red-Black SOR), 'mg_sor' (2-Level Multigrid), or 'pcg' (Jacobi PCG).",
    )
    parser.add_argument(
        "--vof-scheme",
        choices=["mules", "semi_lagrangian"],
        default=None,
        help="Free-surface VOF advection scheme: 'mules' (Sharp Flux-Corrected VOF) or 'semi_lagrangian'.",
    )
    parser.add_argument(
        "--persist-backend",
        action="store_true",
        default=None,
        help="When calibrating in 'auto' mode, persist the fastest selected backend to config.toml.",
    )
    return parser.parse_args()


def run_entry(
    forced_role: Optional[str] = None,
    default_config_dir: Optional[Path] = None,
) -> None:
    """
    Unified entry point invoked by `standalone/main.py` (`forced_role="standalone"`)
    and `host/main.py` (`forced_role="host"`).
    """
    cfg_dir = default_config_dir or (_PROJECT_ROOT / ("host" if forced_role == "host" else "standalone"))
    default_cfg_str = str(cfg_dir / "config.toml")
    default_rnd_str = str(cfg_dir / "renderer.toml")

    args = parse_args(default_config=default_cfg_str)
    resolved_cfg = _resolve_aux_file(args.config, default_config_dir=cfg_dir)
    toml_data = load_toml_config(resolved_cfg, default_config_dir=cfg_dir)

    run_sec = toml_data.get("run", {})
    hw_sec = toml_data.get("hardware", {})
    stl_sec = toml_data.get("stl", {})
    phys_sec = toml_data.get("physics", {})
    bnd_sec = toml_data.get("boundaries", {})
    sink_sec = toml_data.get("sink", {})
    meas_sec = toml_data.get("measurement", {})
    storage_sec = toml_data.get("storage", {})
    cluster_sec = toml_data.get("cluster", {})

    mode = args.mode if args.mode is not None else run_sec.get("mode", "both")
    default_out = "data/sim_output/cluster_run" if forced_role == "host" else "data/sim_output/run_3d"
    output_dir = args.output_dir if args.output_dir is not None else run_sec.get("output_dir", default_out)
    total_frames = args.frames if args.frames is not None else int(run_sec.get("total_frames", 25))
    save_every_n = int(run_sec.get("save_every_n_frames", 1))
    recreation_fps = int(run_sec.get("recreation_fps", 15))
    renderer_config_path = str(
        _resolve_aux_file(
            args.renderer_config
            if args.renderer_config is not None
            else str(run_sec.get("renderer_config", default_rnd_str)),
            default_config_dir=cfg_dir,
        )
    )

    backend_str = args.backend if args.backend is not None else hw_sec.get("backend", "auto")
    if args.deprecated:
        hardware_mode = "deprecated"
    elif args.hardware_mode is not None:
        hardware_mode = args.hardware_mode
    else:
        hardware_mode = str(hw_sec.get("mode", "standard")).strip().lower()
    deprecated_backend = str(hw_sec.get("deprecated_backend", "auto")).strip().lower()
    threads_cfg = args.threads if args.threads is not None else int(hw_sec.get("threads", 0))
    num_threads = threads_cfg if (threads_cfg and threads_cfg > 0) else None

    stl_path = args.stl if args.stl is not None else stl_sec.get("filepath", str(DEFAULT_SAMPLE_STL_PATH))
    stl_scale = args.stl_scale if args.stl_scale is not None else float(stl_sec.get("scale_to_mm", 1.0))
    voxel_mm = args.voxel_mm if args.voxel_mm is not None else float(stl_sec.get("voxel_size_mm", 2.0))

    wind_str = args.wind if args.wind is not None else bnd_sec.get("wind_mode", "no_wind")
    wind_map = {
        "none": WindMode.NO_WIND,
        "no_wind": WindMode.NO_WIND,
        "laminar": WindMode.LAMINAR,
        "turbulent": WindMode.TURBULENT,
    }
    backend_map = {
        "auto": AcceleratorBackend.AUTO,
        "hybrid": AcceleratorBackend.HYBRID,
        "cpu": AcceleratorBackend.CPU,
        "vulkan": AcceleratorBackend.VULKAN,
        "deprecated": AcceleratorBackend.DEPRECATED,
        "cuda": AcceleratorBackend.CUDA,
        "qsv": AcceleratorBackend.QSV,
    }

    if args.walls is not None:
        wall_list = [w.strip() for w in args.walls.split(",") if w.strip()]
        box_boundaries = BoxBoundaryConfig.from_wall_list(wall_list)
    else:
        box_boundaries = BoxBoundaryConfig(
            left=bool(bnd_sec.get("left", False)),
            right=bool(bnd_sec.get("right", False)),
            front=bool(bnd_sec.get("front", False)),
            back=bool(bnd_sec.get("back", False)),
            bottom=bool(bnd_sec.get("bottom", False)),
            top=bool(bnd_sec.get("top", False)),
        )

    sink_enabled = (args.sink == "on") if args.sink is not None else bool(sink_sec.get("enabled", True))
    sink_rate = args.sink_rate if args.sink_rate is not None else float(sink_sec.get("flow_rate_ml_s", 35.0))
    sink_radius = (
        args.sink_nozzle_radius
        if args.sink_nozzle_radius is not None
        else float(sink_sec.get("nozzle_radius_mm", 8.0))
    )
    sink_off_after = (
        args.sink_off_after
        if args.sink_off_after is not None
        else float(sink_sec.get("turn_off_after_s", 0.0))
    )

    sink_cfg = SinkConfig(
        enabled=sink_enabled,
        flow_rate_ml_s=sink_rate,
        nozzle_radius_mm=sink_radius,
        rel_x=float(sink_sec.get("rel_x", 0.50)),
        rel_y=float(sink_sec.get("rel_y", 0.50)),
        rel_z=float(sink_sec.get("rel_z", 0.88)),
    )

    storage_profile = (
        args.storage_profile
        if args.storage_profile is not None
        else str(storage_sec.get("profile", "compact"))
    )
    storage_cfg = StorageConfig(
        profile=storage_profile,
        save_velocity=bool(storage_sec.get("save_velocity", False)),
        save_smoke=bool(storage_sec.get("save_smoke", False)),
        quantize_alpha=bool(storage_sec.get("quantize_alpha", True)),
        quantize_velocity=bool(storage_sec.get("quantize_velocity", True)),
        async_save=bool(storage_sec.get("async_save", True)),
        async_max_pending=int(storage_sec.get("async_max_pending", 4)),
    )

    cluster_role = (
        forced_role
        if forced_role is not None
        else (
            args.cluster_role
            if args.cluster_role is not None
            else str(cluster_sec.get("role", "standalone"))
        )
    )
    cluster_host = (
        args.host_addr
        if args.host_addr is not None
        else str(cluster_sec.get("default_host", DEFAULT_CLUSTER_MDNS_HOST))
    )
    cluster_port = (
        args.port
        if args.port is not None
        else int(cluster_sec.get("port", DEFAULT_CLUSTER_PORT))
    )
    cluster_min_clients = (
        args.min_clients
        if args.min_clients is not None
        else int(cluster_sec.get("min_clients", 1))
    )
    cluster_cfg = ClusterConfig(
        role=cluster_role,
        default_host=cluster_host,
        fallback_bind_ip=str(cluster_sec.get("fallback_bind_ip", DEFAULT_CLUSTER_BIND_IP)),
        port=cluster_port,
        discovery_port=int(cluster_sec.get("discovery_port", DEFAULT_DISCOVERY_PORT)),
        enable_mdns=bool(cluster_sec.get("enable_mdns", True)),
        host_as_client=bool(cluster_sec.get("host_as_client", True)),
        host_safety_factor=float(cluster_sec.get("host_safety_factor", 0.65)),
        host_ram_limit_fraction=float(cluster_sec.get("host_ram_limit_fraction", 0.55)),
        min_clients=cluster_min_clients,
        join_timeout_s=float(cluster_sec.get("join_timeout_s", 15.0)),
        delta_compression=bool(cluster_sec.get("delta_compression", True)),
        delta_quantize_eps=float(cluster_sec.get("delta_quantize_eps", 1e-5)),
        rebalance_threshold=float(cluster_sec.get("rebalance_threshold", 0.20)),
        rebalance_interval_frames=int(cluster_sec.get("rebalance_interval_frames", 3)),
        max_boundary_shift_voxels=int(cluster_sec.get("max_boundary_shift_voxels", 6)),
        heartbeat_interval_s=float(cluster_sec.get("heartbeat_interval_s", 2.0)),
        step_timeout_s=float(cluster_sec.get("step_timeout_s", 12.0)),
        max_task_retries=int(cluster_sec.get("max_task_retries", 3)),
        dashboard_enabled=(
            args.dashboard_enabled
            if args.dashboard_enabled is not None
            else bool(cluster_sec.get("dashboard_enabled", True))
        ),
        dashboard_port=(
            args.dashboard_port
            if args.dashboard_port is not None
            else int(cluster_sec.get("dashboard_port", 8080))
        ),
        client_backend=(
            args.client_backend
            if args.client_backend is not None
            else str(cluster_sec.get("client_backend", "auto"))
        ),
    )

    grav = phys_sec.get("gravity_mm_s2", [0.0, 0.0, -9810.0])
    if not isinstance(grav, (list, tuple)) or len(grav) < 3:
        raise ValueError(f"gravity_mm_s2 must be a 3-element list [gx, gy, gz], got: {grav!r}")
    wind_key = str(wind_str).strip().lower()
    if wind_key not in wind_map:
        raise ValueError(f"Unknown wind_mode '{wind_str}'. Choose from: {sorted(wind_map.keys())}")
    backend_key = str(backend_str).strip().lower()
    if backend_key not in backend_map:
        raise ValueError(f"Unknown backend '{backend_str}'. Choose from: {sorted(backend_map.keys())}")

    config = SimulationConfig3D(
        voxel_size_mm=voxel_mm,
        min_grid_dim=int(stl_sec.get("min_grid_dim", 36)),
        max_grid_dim=int(stl_sec.get("max_grid_dim", 1296)),
        embedded_boundary=(
            args.embedded_boundary
            if args.embedded_boundary is not None
            else bool(stl_sec.get("embedded_boundary", True))
        ),
        cut_cell_sub_res=int(stl_sec.get("cut_cell_sub_res", 4)),
        stl_side_margin_ratio=float(stl_sec.get("side_margin_ratio", 0.35)),
        stl_min_padding_mm=float(stl_sec.get("min_padding_mm", 18.0)),
        stl_bottom_clearance_mm=float(stl_sec.get("bottom_clearance_mm", 12.0)),
        stl_top_headroom_mm=float(stl_sec.get("top_headroom_mm", 28.0)),
        temperature_c=float(phys_sec.get("temperature_c", 30.0)),
        dt=args.dt if args.dt is not None else float(phys_sec.get("dt", 0.015)),
        substeps=int(phys_sec.get("substeps", 2)),
        total_frames=total_frames,
        save_every_n_frames=save_every_n,
        pressure_iterations=int(phys_sec.get("pressure_iterations", 35)),
        sor_omega=float(phys_sec.get("sor_omega", 1.65)),
        vorticity_confinement=float(phys_sec.get("vorticity_confinement", 1.8)),
        pressure_solver=(
            args.pressure_solver
            if args.pressure_solver is not None
            else str(phys_sec.get("pressure_solver", "sor"))
        ),
        vof_scheme=(
            args.vof_scheme
            if args.vof_scheme is not None
            else str(phys_sec.get("vof_scheme", "semi_lagrangian"))
        ),
        adaptive_cfl=bool(phys_sec.get("adaptive_cfl", False)),
        cfl_target=float(phys_sec.get("cfl_target", 12.0)),
        min_substeps=int(phys_sec.get("min_substeps", 1)),
        max_substeps=int(phys_sec.get("max_substeps", 8)),
        gravity_x_mm_s2=float(grav[0]),
        gravity_y_mm_s2=float(grav[1]),
        gravity_z_mm_s2=float(grav[2]),
        wind_mode=wind_map[wind_key],
        wind_speed_mm_s=(
            args.wind_speed
            if args.wind_speed is not None
            else float(bnd_sec.get("wind_speed_mm_s", 650.0))
        ),
        turbulence_intensity=float(bnd_sec.get("turbulence_intensity", 0.45)),
        turbulence_freq_hz=float(bnd_sec.get("turbulence_freq_hz", 4.0)),
        near_floor_height_mm=(
            args.near_floor_mm
            if args.near_floor_mm is not None
            else float(meas_sec.get("near_floor_height_mm", 22.0))
        ),
        box_boundaries=box_boundaries,
        sink=sink_cfg,
        storage=storage_cfg,
        backend=backend_map[backend_key],
        hardware_mode=hardware_mode,
        deprecated_backend=deprecated_backend,
        hybrid_gpu_fraction=float(hw_sec.get("hybrid_gpu_fraction", 0.50)),
        hybrid_auto_balance=bool(hw_sec.get("hybrid_auto_balance", True)),
        vulkan_full_substep=bool(hw_sec.get("vulkan_full_substep", False)),
        vulkan_tdr_chunking=hw_sec.get("vulkan_tdr_chunking", "auto"),
        vulkan_tdr_max_iters_per_submit=int(hw_sec.get("vulkan_tdr_max_iters_per_submit", 4)),
        vulkan_tdr_z_slab_size=int(hw_sec.get("vulkan_tdr_z_slab_size", 32)),
        cluster=cluster_cfg,
        output_dir=output_dir,
    )

    # 1. Legacy in-program client mode has been moved to `deprecated/legacy_cluster_client.py`
    if config.cluster.normalized_role == "client":
        print(
            "[Notice] The legacy in-program cluster client has been moved to `deprecated/legacy_cluster_client.py` "
            "(and backed up in `deprecated/legacy_cluster_client_backup.zip`).\n"
            "All cluster client connections are now handled exclusively by the standalone zero-disk client:\n"
            "    python client/client.py"
        )
        return

    extend_frames = max(0, int(args.extend_frames or 0))
    extend_seconds = max(0.0, float(args.extend_seconds or 0.0))
    resume_flag = bool(args.resume) or bool(run_sec.get("resume", False)) or (extend_frames > 0) or (extend_seconds > 0.0)
    out_path = Path(output_dir)
    has_existing_checkpoint = (
        (out_path / "checkpoint_latest.npz").exists()
        or (out_path / "checkpoint_prev.npz").exists()
    )

    if resume_flag and has_existing_checkpoint:
        # Restore exact voxel pitch / grid bounds from saved metadata.json so --resume
        # never mismatches the saved checkpoint grid (e.g. after config edits or calibrate_and_run).
        meta_path = out_path / "metadata.json"
        if meta_path.exists() and args.voxel_mm is None:
            try:
                import json as _json

                with open(meta_path, "r", encoding="utf-8") as _mf:
                    saved_meta = _json.load(_mf)
                saved_grid = saved_meta.get("grid_shape")
                saved_dom = saved_meta.get("domain_mm", {})
                if saved_grid and len(saved_grid) == 3 and "dx_mm" in saved_dom:
                    # Restore exact pitch from the dominant (unclamped) axis and widen min/max bounds
                    dims_int = [max(8, int(d)) for d in saved_grid]
                    extents = [
                        float(saved_dom.get("x_mm", 0.0)),
                        float(saved_dom.get("y_mm", 0.0)),
                        float(saved_dom.get("z_mm", 0.0)),
                    ]
                    if max(extents) > 0.0:
                        dom_idx = int(max(range(3), key=lambda k: extents[k]))
                        pitch_restore = extents[dom_idx] / float(dims_int[dom_idx])
                    else:
                        pitch_restore = max(
                            float(saved_dom.get("dx_mm", 0.0)),
                            float(saved_dom.get("dy_mm", 0.0)),
                            float(saved_dom.get("dz_mm", 0.0)),
                        )
                    if pitch_restore > 0.0:
                        config.voxel_size_mm = pitch_restore
                    config.min_grid_dim = min(config.min_grid_dim, min(dims_int))
                    config.max_grid_dim = max(config.max_grid_dim, max(dims_int))
            except Exception:
                pass

    calibrate_modes = ("calibrate", "calibrate_and_run", "calibrate_and_simulate")
    should_calibrate = (mode in calibrate_modes or args.calibrate)
    if should_calibrate and resume_flag and has_existing_checkpoint and not args.calibrate and mode != "calibrate":
        print(
            f"[Resume] Existing checkpoint detected in '{output_dir}'; "
            f"skipping re-calibration so the saved grid shape is preserved."
        )
        should_calibrate = False

    if should_calibrate:
        from calibrate import run_calibration_pipeline

        plan, cal_report = run_calibration_pipeline(
            config_path=str(resolved_cfg),
            max_wall_time_hours=args.max_wall_hours,
            target_sim_time_s=args.target_sim_time,
            profile=args.profile,
            write_config=args.write_config,
            backend_override=backend_str,
            threads_override=num_threads,
            stl_override=stl_path,
            output_dir_override=output_dir,
            persist_selected_backend=args.persist_backend,
        )
        if mode == "calibrate":
            return
        # Apply calibrated parameters & fastest auto-selected backend to the active run,
        # while always honoring explicit CLI / SimManager top-bar overrides.
        best_backend_str = cal_report.get("parameters", {}).get("selected_backend")
        if config.backend == AcceleratorBackend.AUTO and best_backend_str in backend_map:
            config.backend = backend_map[best_backend_str]
        config.voxel_size_mm = float(args.voxel_mm) if args.voxel_mm is not None else plan.voxel_size_mm
        config.max_grid_dim = max(config.max_grid_dim, max(plan.grid_shape) + 64)
        config.dt = float(args.dt) if args.dt is not None else plan.dt
        config.substeps = plan.substeps
        config.total_frames = int(args.frames) if args.frames is not None else plan.total_frames
        config.save_every_n_frames = plan.save_every_n_frames
        config.pressure_iterations = plan.pressure_iterations
        config.sor_omega = plan.sor_omega
        config.vorticity_confinement = plan.vorticity_confinement

    if mode in ("recreate", "stitch"):
        if mode == "recreate" and config.cluster.normalized_role == "host":
            from hpc_cluster import HPCClusterHost

            host_render = HPCClusterHost(
                config=config,
                stl_path=stl_path,
                stl_scale_to_mm=stl_scale,
                num_threads=num_threads,
                renderer_config_path=renderer_config_path,
                renderer_type=args.renderer,
                auto_confirm=True,
                config_path=str(resolved_cfg),
            )
            try:
                host_render.run_standalone_cluster_recreation(fps=recreation_fps)
            finally:
                host_render.shutdown()
            return

        # Rendering/stitching is 100% CPU — never open a Vulkan device for recreate/stitch!
        logger = SimulationLogger(config.output_dir, log_filename="recreation.log")
        acc = create_accelerator(
            AcceleratorBackend.CPU,
            num_threads=num_threads,
            hardware_mode="standard",
        )
        try:
            recreator = SimulationRecreator(
                folder_path=config.output_dir,
                logger=logger,
                renderer_config_path=renderer_config_path,
                renderer_type=args.renderer,
            )
            recreator.recreate_all_frames_and_video(
                accelerator=acc,
                fps=recreation_fps,
                stitch_only=(mode == "stitch"),
                renderer_config_path=renderer_config_path,
                renderer_type=args.renderer,
            )
        finally:
            acc.shutdown()
            logger.close()
        return

    # 2. HPC Cluster Host Mode: coordinate remote clients + optional host worker
    if config.cluster.normalized_role == "host":
        from hpc_cluster import HPCClusterHost

        host_runner = HPCClusterHost(
            config=config,
            stl_path=stl_path,
            stl_scale_to_mm=stl_scale,
            sink_off_after_s=sink_off_after,
            num_threads=num_threads,
            renderer_config_path=renderer_config_path,
            renderer_type=args.renderer,
            auto_confirm=args.auto_confirm,
            config_path=str(resolved_cfg),
            resume=resume_flag,
            extend_frames=extend_frames,
            extend_seconds=extend_seconds,
        )
        try:
            host_runner.run_cluster_simulation(
                recreate_after=(mode in ("both", "calibrate_and_run")),
                fps=recreation_fps,
            )
        finally:
            host_runner.shutdown()
        return

    runner = SimulationRunner3D(
        config=config,
        stl_path=stl_path,
        stl_scale_to_mm=stl_scale,
        sink_off_after_s=sink_off_after,
        num_threads=num_threads,
        config_source=str(resolved_cfg.resolve()),
        append_log=(resume_flag and has_existing_checkpoint),
    )
    try:
        was_interrupted = runner.run_simulation(
            resume=resume_flag,
            live_preview=bool(args.live_preview),
            dashboard_port=cluster_cfg.dashboard_port,
            extend_frames=extend_frames,
            extend_seconds=extend_seconds,
        )
        if mode in ("both", "calibrate_and_run") and not was_interrupted:
            # Release Vulkan GPU device cleanly BEFORE spawning CPU rendering processes!
            runner.release_gpu_before_render()
            runner.run_recreation(
                fps=recreation_fps,
                renderer_config_path=renderer_config_path,
                renderer_type=args.renderer,
            )
    finally:
        runner.shutdown()


def main() -> None:
    run_entry(forced_role=None)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Interrupted] Execution stopped by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\n[Error] {exc}", file=sys.stderr)
        sys.exit(1)
