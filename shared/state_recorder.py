"""
Offline Save-File Recorder and High-Speed 3D Simulation Recreator.

Instead of real-time animation during solving, `SimulationStateRecorder` saves
each 3D simulation step/frame into a folder (`frames/frame_XXXXX.npz`,
`static_geometry.npz`, `metadata.json`, `telemetry.csv`).

`SimulationRecreator` loads any saved simulation folder and delegates rendering
to the configurable renderers in `shared/renderer.py` controlled by `renderer.toml`:
  - `active = "speed"`   : New High-Visibility Water Speed Renderer (colors water by speed mm/s)
  - `active = "classic"` : Original Water Volume-Fraction (VOF) Renderer
  - `active = "both"`    : Runs both renderers and stitches both MP4 videos
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
import zipfile

import numpy as np

from accelerator import HardwareAccelerator
from fluid_solver import StepFlowTelemetry, TwoPhaseNavierStokesSolver3D
from logger_setup import SimulationLogger
from physics_config import AIR_30C, WATER_30C, StorageConfig


def encode_frame_payload(
    alpha: np.ndarray,
    u: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    w: Optional[np.ndarray] = None,
    smoke: Optional[np.ndarray] = None,
    storage_cfg: Optional[StorageConfig] = None,
    telemetry: Optional[StepFlowTelemetry] = None,
) -> Dict[str, Any]:
    """
    Build the dictionary of arrays and scalars to serialize into a `.npz` frame archive
    according to `storage_cfg` ('compact', 'quantized', or 'full').
    Also stores quantized water `speed` (`uint8` masked to water cells) whenever `u, v, w`
    are provided so the speed renderer has exact 3D water speeds even in `compact` mode.
    """
    cfg = storage_cfg or StorageConfig()
    payload: Dict[str, Any] = {
        "storage_profile": np.bytes_(cfg.normalized_profile),
    }

    if telemetry is not None:
        payload["frame_index"] = np.int32(telemetry.frame_index)
        payload["sim_time_s"] = np.float64(telemetry.sim_time_s)
        payload["sink_active"] = np.bool_(telemetry.sink_active)
        payload["sink_target_rate_ml_s"] = np.float64(telemetry.sink_target_rate_ml_s)
        payload["sink_injected_total_ml"] = np.float64(telemetry.sink_injected_total_ml)
        payload["water_in_box_ml"] = np.float64(telemetry.water_in_box_ml)
        payload["instantaneous_outflow_ml_s"] = np.float64(telemetry.instantaneous_outflow_ml_s)
        payload["average_outflow_ml_s"] = np.float64(telemetry.average_outflow_ml_s)
        payload["floor_outflow_rate_ml_s"] = np.float64(telemetry.floor_outflow_rate_ml_s)
        payload["near_floor_wall_outflow_rate_ml_s"] = np.float64(
            telemetry.near_floor_wall_outflow_rate_ml_s
        )
        payload["cumulative_outflow_ml"] = np.float64(telemetry.cumulative_outflow_ml)
        payload["max_velocity_mm_s"] = np.float64(telemetry.max_velocity_mm_s)

    # 1. Water Volume of Fluid (alpha in [0, 1])
    if cfg.should_quantize_alpha:
        payload["alpha"] = np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        payload["alpha"] = alpha.astype(np.float16)

    # 2. Quantized water-only speed magnitude `speed` (computed ONLY on wet cells -> ~10x fewer ops)
    if u is not None and v is not None and w is not None:
        wat_mask = alpha > 0.005
        if np.any(wat_mask):
            u_w = u[wat_mask]
            v_w = v[wat_mask]
            w_w = w[wat_mask]
            spd_w = np.sqrt(u_w * u_w + v_w * v_w + w_w * w_w)
            spd_scale = float(max(float(np.max(spd_w)), 1.0))
            spd_u8 = np.zeros(alpha.shape, dtype=np.uint8)
            spd_u8[wat_mask] = np.clip(np.rint((spd_w / spd_scale) * 255.0), 0.0, 255.0).astype(
                np.uint8
            )
            payload["speed"] = spd_u8
            payload["speed_scale"] = np.float32(spd_scale)
        else:
            payload["speed"] = np.zeros(alpha.shape, dtype=np.uint8)
            payload["speed_scale"] = np.float32(1.0)

    # 3. Velocity fields (u, v, w) if enabled by storage profile
    if cfg.should_save_velocity and u is not None and v is not None and w is not None:
        if cfg.should_quantize_velocity:
            u_scale = float(max(np.max(np.abs(u)), 1e-6))
            v_scale = float(max(np.max(np.abs(v)), 1e-6))
            w_scale = float(max(np.max(np.abs(w)), 1e-6))
            payload["u"] = np.clip(np.rint((u / u_scale) * 127.0), -128.0, 127.0).astype(np.int8)
            payload["v"] = np.clip(np.rint((v / v_scale) * 127.0), -128.0, 127.0).astype(np.int8)
            payload["w"] = np.clip(np.rint((w / w_scale) * 127.0), -128.0, 127.0).astype(np.int8)
            payload["u_scale"] = np.float32(u_scale)
            payload["v_scale"] = np.float32(v_scale)
            payload["w_scale"] = np.float32(w_scale)
        else:
            payload["u"] = u.astype(np.float16)
            payload["v"] = v.astype(np.float16)
            payload["w"] = w.astype(np.float16)

    # 4. Smoke concentration field if enabled by storage profile
    if cfg.should_save_smoke and smoke is not None:
        if cfg.should_quantize_alpha:
            payload["smoke"] = np.clip(np.rint(smoke * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            payload["smoke"] = smoke.astype(np.float16)

    return payload


def decode_frame_alpha(data: Any) -> np.ndarray:
    """
    Decode the 3D water fraction `alpha` into `float32` in [0.0, 1.0].
    Transparently supports both quantized `uint8` [0..255] and legacy `float16`/`float32` archives.
    """
    raw_alpha = data["alpha"]
    if raw_alpha.dtype == np.uint8:
        return raw_alpha.astype(np.float32) * (1.0 / 255.0)
    return raw_alpha.astype(np.float32)


def decode_frame_arrays(data: Any) -> Dict[str, np.ndarray]:
    """
    Decode all available 3D physical fields (`alpha`, and optional `speed`, `u`, `v`, `w`, `smoke`)
    from a loaded `.npz` archive into `float32` arrays, automatically dequantizing
    `uint8` and scaled `int8` fields when present.
    """
    out: Dict[str, np.ndarray] = {
        "alpha": decode_frame_alpha(data),
    }
    files = set(data.files) if hasattr(data, "files") else set(data.keys())

    if "speed" in files:
        raw_spd = data["speed"]
        if raw_spd.dtype == np.uint8:
            scale = float(data["speed_scale"]) if "speed_scale" in files else 1000.0
            out["speed"] = raw_spd.astype(np.float32) * (scale / 255.0)
        else:
            out["speed"] = raw_spd.astype(np.float32)

    for axis in ("u", "v", "w"):
        if axis in files:
            raw_vel = data[axis]
            scale_key = f"{axis}_scale"
            if raw_vel.dtype == np.int8 and scale_key in files:
                scale = float(data[scale_key])
                out[axis] = raw_vel.astype(np.float32) * (scale / 127.0)
            else:
                out[axis] = raw_vel.astype(np.float32)

    if "smoke" in files:
        raw_smoke = data["smoke"]
        if raw_smoke.dtype == np.uint8:
            out["smoke"] = raw_smoke.astype(np.float32) * (1.0 / 255.0)
        else:
            out["smoke"] = raw_smoke.astype(np.float32)

    return out


class SimulationStateRecorder:
    """
    Saves 3D simulation state files, STL geometry, metadata, and mL/s flow telemetry
    into a structured output directory so the run can be recreated at any time.
    """

    def __init__(
        self,
        output_dir: str | Path,
        logger: SimulationLogger,
        storage_cfg: Optional[StorageConfig] = None,
    ):
        self.output_dir = Path(output_dir)
        self.frames_dir = self.output_dir / "frames"
        self.renders_dir = self.output_dir / "renders"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.storage_cfg = storage_cfg or StorageConfig()

        self.metadata_path = self.output_dir / "metadata.json"
        self.geometry_path = self.output_dir / "static_geometry.npz"
        self.telemetry_csv_path = self.output_dir / "telemetry.csv"
        self.checkpoint_path = self.output_dir / "checkpoint_latest.npz"
        self.summary_path = self.output_dir / "run_summary.json"
        self.telemetry_history: List[StepFlowTelemetry] = []

        # Asynchronous background .npz compression & atomic disk write pool (created lazily only if enabled)
        self._async_save_enabled = bool(getattr(self.storage_cfg, "async_save", True))
        max_pending = max(1, int(getattr(self.storage_cfg, "async_max_pending", 4)))
        self._save_sem = threading.BoundedSemaphore(max_pending)
        self._save_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="npz-async-save")
            if self._async_save_enabled
            else None
        )
        self._pending_futures: List[Any] = []
        self._save_lock = threading.Lock()
        self._save_errors: List[Exception] = []

    def clear_previous_run_files(self) -> None:
        """
        Remove leftover `frame_*.npz` and `render*.png` files from previous runs
        so reducing `total_frames` never leaves stale higher-numbered frames behind.
        """
        removed_npz = 0
        for old_npz in self.frames_dir.glob("*.npz"):
            old_npz.unlink(missing_ok=True)
            removed_npz += 1

        removed_png = 0
        for old_png in self.renders_dir.glob("*.png"):
            old_png.unlink(missing_ok=True)
            removed_png += 1

        if removed_npz > 0 or removed_png > 0:
            self.logger.info(
                f"Cleaned {removed_npz} old frame_*.npz and {removed_png} old render PNG files from '{self.output_dir}'"
            )

    def save_initial_setup(self, solver: TwoPhaseNavierStokesSolver3D) -> None:
        """Clean old run files and save simulation metadata & static 3D STL geometry."""
        self.clear_previous_run_files()

        cfg = solver.config
        meta: Dict[str, Any] = {
            "units": {
                "length": "mm",
                "volume": "mL (1 mL = 1000 mm^3)",
                "flow_rate": "mL/s",
                "temperature": "deg C",
                "velocity": "mm/s",
            },
            "temperature_c": cfg.temperature_c,
            "fluids": {
                "air_30c": asdict(AIR_30C),
                "water_30c": asdict(WATER_30C),
            },
            "domain_mm": {
                "x_mm": cfg.domain_x_mm,
                "y_mm": cfg.domain_y_mm,
                "z_mm": cfg.domain_z_mm,
                "dx_mm": cfg.dx,
                "dy_mm": cfg.dy,
                "dz_mm": cfg.dz,
            },
            "grid_shape": [cfg.nx, cfg.ny, cfg.nz],
            "box_6_sides_walls": cfg.box_boundaries.as_dict(),
            "wind_mode": cfg.wind_mode.value,
            "wind_speed_mm_s": cfg.wind_speed_mm_s,
            "permanent_sink": {
                "enabled": cfg.sink.enabled,
                "flow_rate_ml_s": cfg.sink.flow_rate_ml_s,
                "nozzle_radius_mm": cfg.sink.nozzle_radius_mm,
                "position_mm": [
                    cfg.sink.rel_x * cfg.domain_x_mm,
                    cfg.sink.rel_y * cfg.domain_y_mm,
                    cfg.sink.rel_z * cfg.domain_z_mm,
                ],
                "active_intervals_s": cfg.sink.active_intervals_s,
            },
            "near_floor_height_mm": cfg.near_floor_height_mm,
            "accelerator": solver.accelerator.device_summary(),
            "storage": {
                "profile": self.storage_cfg.normalized_profile,
                "quantize_alpha": self.storage_cfg.should_quantize_alpha,
                "save_velocity": self.storage_cfg.should_save_velocity,
                "quantize_velocity": self.storage_cfg.should_quantize_velocity,
                "save_smoke": self.storage_cfg.should_save_smoke,
                "raw_bytes_per_cell": self.storage_cfg.raw_bytes_per_cell(),
            },
            "stl_object": asdict(solver.stl_metadata) if solver.stl_metadata else None,
        }

        tmp_meta = self.output_dir / f".tmp_metadata.{os.getpid()}.{threading.get_ident()}.json"
        try:
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            os.replace(tmp_meta, self.metadata_path)
        except Exception:
            tmp_meta.unlink(missing_ok=True)
            raise

        tris = (
            solver.stl_receiver.centered_triangles_mm
            if solver.stl_receiver.centered_triangles_mm is not None
            else np.zeros((0, 3, 3), dtype=np.float32)
        )
        tmp_geom = self.output_dir / f".tmp_static_geometry.{os.getpid()}.{threading.get_ident()}.npz"
        try:
            np.savez_compressed(
                tmp_geom,
                stl_solid_mask=solver.stl_bc.stl_solid_mask.astype(np.int8),
                stl_theta=(
                    solver.theta.astype(np.float16)
                    if solver.theta is not None
                    else (1.0 - solver.stl_bc.stl_solid_mask.astype(np.float16))
                ),
                centered_triangles_mm=tris.astype(np.float32),
            )
            os.replace(tmp_geom, self.geometry_path)
        except Exception:
            tmp_geom.unlink(missing_ok=True)
            raise
        self.logger.info(
            f"Saved initial 3D setup & STL geometry to '{self.output_dir}' "
            f"[{self.storage_cfg.summary_str()}]"
        )

    def _write_npz_atomic_task(self, tmp_file: Path, frame_file: Path, payload: Dict[str, Any]) -> None:
        try:
            np.savez_compressed(tmp_file, **payload)
            os.replace(tmp_file, frame_file)
        except Exception as exc:
            try:
                tmp_file.unlink(missing_ok=True)
            except Exception:
                pass
            with self._save_lock:
                self._save_errors.append(exc)
            self.logger.error(f"Async frame save failed for '{frame_file.name}': {exc}")
        finally:
            self._save_sem.release()

    def wait_for_pending_saves(self, raise_on_error: bool = True) -> None:
        """Block until all queued asynchronous .npz frame saves have atomically completed."""
        with self._save_lock:
            futs = list(self._pending_futures)
            self._pending_futures.clear()
        for fut in futs:
            try:
                fut.result()
            except Exception as exc:
                with self._save_lock:
                    self._save_errors.append(exc)
                self.logger.error(f"Pending async frame save raised error: {exc}")
        with self._save_lock:
            errs = list(self._save_errors)
            self._save_errors.clear()
        if errs and raise_on_error:
            raise RuntimeError(f"Async frame save failed ({len(errs)} error(s)): {errs[0]}")

    def shutdown(self) -> None:
        """Flush all pending async .npz frame saves and cleanly shut down the worker pool."""
        try:
            self.wait_for_pending_saves(raise_on_error=False)
        finally:
            if self._save_pool is not None:
                self._save_pool.shutdown(wait=True)
                self._save_pool = None

    def save_frame_state(
        self,
        solver: TwoPhaseNavierStokesSolver3D,
        telemetry: StepFlowTelemetry,
    ) -> Path:
        """
        Save a single frame's 3D fields (`alpha`, quantized water `speed`, and optional
        `u`, `v`, `w`, `smoke`) and telemetry into `frames/frame_XXXXX.npz`.
        When `storage_cfg.async_save = True`, offloads zlib compression & atomic write
        to a bounded background worker pool so the main simulation loop never stalls on I/O.
        """
        # Surface any previous background save error promptly instead of silently dropping frames
        with self._save_lock:
            if self._save_errors:
                first_err = self._save_errors.pop(0)
                raise RuntimeError(f"Previous async frame save failed: {first_err}")

        self.telemetry_history.append(telemetry)
        frame_file = self.frames_dir / f"frame_{telemetry.frame_index:05d}.npz"
        tmp_file = self.frames_dir / f".tmp_frame_{telemetry.frame_index:05d}.{os.getpid()}.{threading.get_ident()}.npz"

        payload = encode_frame_payload(
            alpha=solver.alpha,
            u=solver.u,
            v=solver.v,
            w=solver.w,
            smoke=solver.smoke,
            storage_cfg=self.storage_cfg,
            telemetry=telemetry,
        )
        if self._async_save_enabled and self._save_pool is not None:
            self._save_sem.acquire()
            try:
                fut = self._save_pool.submit(self._write_npz_atomic_task, tmp_file, frame_file, payload)
            except Exception:
                self._save_sem.release()
                raise
            with self._save_lock:
                # Prune completed futures to keep list tiny
                self._pending_futures = [f for f in self._pending_futures if not f.done()]
                self._pending_futures.append(fut)
        else:
            try:
                np.savez_compressed(tmp_file, **payload)
                os.replace(tmp_file, frame_file)
            except Exception:
                tmp_file.unlink(missing_ok=True)
                raise
        return frame_file

    def flush_telemetry_csv(self) -> Path:
        """Wait for all pending async frame saves and atomically write `telemetry.csv`."""
        self.wait_for_pending_saves()
        if not self.telemetry_history:
            return self.telemetry_csv_path

        fieldnames = list(asdict(self.telemetry_history[0]).keys())
        tmp_csv = self.output_dir / f".tmp_telemetry.{os.getpid()}.{threading.get_ident()}.csv"
        try:
            with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in self.telemetry_history:
                    writer.writerow(asdict(row))
            os.replace(tmp_csv, self.telemetry_csv_path)
        except Exception:
            tmp_csv.unlink(missing_ok=True)
            raise

        self.logger.info(f"Saved flow rate telemetry CSV to '{self.telemetry_csv_path}'")
        return self.telemetry_csv_path

    def save_checkpoint(self, solver: TwoPhaseNavierStokesSolver3D) -> Path:
        """
        Atomically save a full solver state checkpoint (`checkpoint_latest.npz`)
        with an atomic rolling previous-checkpoint backup (`checkpoint_prev.npz`) so
        interrupted production runs can recover even if a crash occurs mid-write.
        """
        self.wait_for_pending_saves()
        backup_ckpt = self.output_dir / "checkpoint_prev.npz"
        tmp_ckpt = self.output_dir / f".tmp_checkpoint_latest.{os.getpid()}.{threading.get_ident()}.npz"
        try:
            np.savez_compressed(
                tmp_ckpt,
                frame_index=np.int32(solver.frame_index),
                sim_time=np.float64(solver.sim_time),
                sink_enabled=np.bool_(solver.sink.config.enabled),
                sink_cumulative_injected_ml=np.float64(solver.sink.cumulative_injected_ml),
                cum_floor_ml=np.float64(solver.outflow_meter.cumulative_floor_ml),
                cum_near_wall_ml=np.float64(solver.outflow_meter.cumulative_near_wall_ml),
                cum_upper_open_ml=np.float64(solver.outflow_meter.cumulative_upper_open_ml),
                cum_total_ml=np.float64(solver.outflow_meter.cumulative_total_ml),
                avg_rate_ml_s=np.float64(solver.outflow_meter.average_total_rate_ml_s),
                u=solver.u.astype(np.float32),
                v=solver.v.astype(np.float32),
                w=solver.w.astype(np.float32),
                p=solver.p.astype(np.float32),
                alpha=solver.alpha.astype(np.float32),
                smoke=solver.smoke.astype(np.float32),
            )
            if self.checkpoint_path.exists():
                # Atomically rotate previous checkpoint via os.replace (zero extra I/O & crash-safe)
                try:
                    os.replace(self.checkpoint_path, backup_ckpt)
                except Exception:
                    pass
            os.replace(tmp_ckpt, self.checkpoint_path)
        except Exception as exc:
            try:
                tmp_ckpt.unlink(missing_ok=True)
            except Exception:
                pass
            self.logger.warning(f"Failed to save checkpoint: {exc}")
        return self.checkpoint_path

    def load_checkpoint_into_solver(self, solver: TwoPhaseNavierStokesSolver3D) -> int:
        """
        Restore full solver arrays and telemetry history from `checkpoint_latest.npz`
        (automatically falling back to `checkpoint_prev.npz` if the latest file is corrupt).
        Returns the restored `frame_index` (0 if no compatible checkpoint exists).
        """
        backup_ckpt = self.output_dir / "checkpoint_prev.npz"
        candidates = [p for p in (self.checkpoint_path, backup_ckpt) if p.exists()]
        if not candidates:
            return 0
        for ckpt_file in candidates:
            try:
                with np.load(ckpt_file) as ck:
                    u_ck = ck["u"]
                    if tuple(u_ck.shape) != (solver.nx, solver.ny, solver.nz):
                        self.logger.warning(
                            f"Checkpoint '{ckpt_file.name}' shape {u_ck.shape} != current grid "
                            f"{(solver.nx, solver.ny, solver.nz)}; skipping."
                        )
                        continue
                    v_ck = ck["v"]
                    w_ck = ck["w"]
                    p_ck = ck["p"]
                    a_ck = ck["alpha"]
                    s_ck = ck["smoke"]
                    if not (
                        np.all(np.isfinite(u_ck)) and np.all(np.isfinite(v_ck))
                        and np.all(np.isfinite(w_ck)) and np.all(np.isfinite(p_ck))
                        and np.all(np.isfinite(a_ck)) and np.all(np.isfinite(s_ck))
                    ):
                        raise ValueError("Checkpoint contains non-finite (NaN/Inf) arrays")
                    solver.u[:] = u_ck.astype(np.float64)
                    solver.v[:] = v_ck.astype(np.float64)
                    solver.w[:] = w_ck.astype(np.float64)
                    solver.p[:] = p_ck.astype(np.float64)
                    solver.alpha[:] = a_ck.astype(np.float64)
                    solver.smoke[:] = s_ck.astype(np.float64)
                    solver.frame_index = int(ck["frame_index"])
                    solver.sim_time = float(ck["sim_time"])
                    solver.sink.config.enabled = bool(ck["sink_enabled"])
                    solver.sink.cumulative_injected_ml = float(ck["sink_cumulative_injected_ml"])
                    solver.outflow_meter.cumulative_floor_ml = float(ck["cum_floor_ml"])
                    solver.outflow_meter.cumulative_near_wall_ml = float(ck["cum_near_wall_ml"])
                    solver.outflow_meter.cumulative_upper_open_ml = float(ck["cum_upper_open_ml"])
                    solver.outflow_meter.cumulative_total_ml = float(ck["cum_total_ml"])
                    solver.outflow_meter.average_total_rate_ml_s = float(ck["avg_rate_ml_s"])
                    if ckpt_file == backup_ckpt:
                        self.logger.warning(
                            f"[Checkpoint Redundancy] Restored from backup '{backup_ckpt.name}' at Frame {solver.frame_index}!"
                        )
                    break
            except Exception as exc:
                self.logger.warning(f"Checkpoint '{ckpt_file.name}' unreadable/corrupt ({exc}); trying backup...")
                continue
        else:
            return 0

        # Restore prior telemetry.csv rows up to frame_index (best-effort so corrupt CSV never aborts valid .npz)
        self.telemetry_history.clear()
        if self.telemetry_csv_path.exists():
            try:
                with open(self.telemetry_csv_path, "r", encoding="utf-8") as cf:
                    for row in csv.DictReader(cf):
                        try:
                            f_i = int(row["frame_index"])
                            if f_i <= solver.frame_index:
                                self.telemetry_history.append(
                                    StepFlowTelemetry(
                                        frame_index=f_i,
                                        sim_time_s=float(row["sim_time_s"]),
                                        sink_active=str(row["sink_active"]).lower() == "true",
                                        sink_target_rate_ml_s=float(row["sink_target_rate_ml_s"]),
                                        sink_injected_total_ml=float(row["sink_injected_total_ml"]),
                                        water_in_box_ml=float(row["water_in_box_ml"]),
                                        instantaneous_outflow_ml_s=float(row["instantaneous_outflow_ml_s"]),
                                        average_outflow_ml_s=float(row["average_outflow_ml_s"]),
                                        floor_outflow_rate_ml_s=float(row["floor_outflow_rate_ml_s"]),
                                        near_floor_wall_outflow_rate_ml_s=float(row["near_floor_wall_outflow_rate_ml_s"]),
                                        cumulative_outflow_ml=float(row["cumulative_outflow_ml"]),
                                        max_velocity_mm_s=float(row.get("max_velocity_mm_s", 0.0)),
                                    )
                                )
                        except Exception:
                            continue
            except Exception as exc:
                self.logger.warning(f"[Checkpoint Resume] Could not parse telemetry.csv ({exc}); continuing with checkpoint state.")

        # Prune any stale higher-numbered frame_*.npz files written after the restored checkpoint
        for fp in self.frames_dir.glob("frame_*.npz"):
            m = re.fullmatch(r"frame_(\d+)\.npz", fp.name)
            if m and int(m.group(1)) > solver.frame_index:
                fp.unlink(missing_ok=True)

        self.logger.info(
            f"[Checkpoint Resume] Restored solver state at Frame {solver.frame_index} "
            f"(t={solver.sim_time:.3f}s, {len(self.telemetry_history)} telemetry rows)"
        )
        return solver.frame_index

    def save_run_summary(self, summary: Dict[str, Any]) -> Path:
        """Atomically write structured production run metrics to `run_summary.json`."""
        tmp_sum = self.output_dir / f".tmp_run_summary.{os.getpid()}.{threading.get_ident()}.json"
        try:
            with open(tmp_sum, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            os.replace(tmp_sum, self.summary_path)
        except Exception:
            tmp_sum.unlink(missing_ok=True)
            raise
        self.logger.info(f"Saved production run summary to '{self.summary_path}'")
        return self.summary_path


class SimulationRecreator:
    """
    Loads saved `.npz` state files from a simulation folder (`<output_dir>`) to
    recreate the 3D fluid & STL interaction offline using the renderer settings
    in `renderer.toml` (`"speed"`, `"classic"`, or `"both"`).
    """

    def __init__(
        self,
        folder_path: str | Path,
        logger: Optional[SimulationLogger] = None,
        renderer_config_path: str | Path = "renderer.toml",
        renderer_type: Optional[str] = None,
    ):
        self.folder = Path(folder_path)
        self.frames_dir = self.folder / "frames"
        self.renders_dir = self.folder / "renders"
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self._owns_logger = logger is None
        self.logger = logger or SimulationLogger(str(self.folder), log_filename="recreation.log")
        self.renderer_config_path = Path(renderer_config_path)
        self.renderer_type_override = renderer_type

        meta_path = self.folder / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found in '{self.folder}'")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        geom_path = self.folder / "static_geometry.npz"
        if geom_path.exists():
            with np.load(geom_path) as geom:
                self.stl_solid_mask = geom["stl_solid_mask"]
                self.centered_triangles_mm = geom["centered_triangles_mm"]
        else:
            nx, ny, nz = self.metadata["grid_shape"]
            self.stl_solid_mask = np.zeros((nx, ny, nz), dtype=np.int8)
            self.centered_triangles_mm = np.zeros((0, 3, 3), dtype=np.float32)

    def list_frame_files(self) -> List[Path]:
        valid_files: List[Path] = []
        for fp in sorted(self.frames_dir.glob("frame_*.npz")):
            try:
                if fp.stat().st_size > 64 and zipfile.is_zipfile(fp):
                    valid_files.append(fp)
                else:
                    self.logger.warning(
                        f"Skipping corrupted or incomplete frame archive: '{fp.name}'"
                    )
            except OSError:
                continue
        return valid_files

    def close(self) -> None:
        if self._owns_logger:
            self.logger.close()

    def list_render_files(self, prefix: str = "render_") -> List[Path]:
        pattern = re.compile(rf"^{re.escape(prefix)}\d+\.png$")
        return sorted(p for p in self.renders_dir.glob(f"{prefix}*.png") if pattern.match(p.name))

    def load_frame_arrays(self, frame_path: str | Path) -> Dict[str, np.ndarray]:
        """
        Load and dequantize all 3D physical arrays (`alpha`, and optional `speed`, `u`, `v`, `w`, `smoke`)
        from a single `frame_XXXXX.npz` file into `float32` numpy arrays.
        """
        with np.load(frame_path) as data:
            return decode_frame_arrays(data)

    def stitch_renders_to_video(
        self,
        num_frames: int,
        accelerator: Optional[HardwareAccelerator] = None,
        fps: int = 15,
        filename_prefix: str = "render_",
        video_filename: str = "recreation_3d.mp4",
    ) -> Optional[Path]:
        """
        Directly stitch `renders/<filename_prefix>%05d.png` (up to `num_frames`) into
        `<folder>/<video_filename>` using FFmpeg with `-frames:v <num_frames>`.
        """
        video_path = self.folder / video_filename
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.logger.warning("FFmpeg binary not found on PATH; skipping MP4 stitching.")
            return None

        t0 = time.perf_counter()
        if accelerator is not None:
            encoder_args = accelerator.preferred_video_encoder()
            if "libx264" in encoder_args:
                encoder_args = [
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "21"
                ]
        else:
            encoder_args = [
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "21"
            ]

        input_pattern = str(self.renders_dir / f"{filename_prefix}%05d.png")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-frames:v",
            str(num_frames),
            *encoder_args,
            str(video_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            cmd_fb = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                input_pattern,
                "-frames:v",
                str(num_frames),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                str(video_path),
            ]
            res2 = subprocess.run(
                cmd_fb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            if res2.returncode != 0:
                self.logger.error(f"FFmpeg video stitching failed: {res2.stderr.strip()}")
                return None

        dt_stitch = time.perf_counter() - t0
        if video_path.exists():
            self.logger.info(
                f"Stitched {num_frames} PNG frames into '{video_path}' in {dt_stitch:.2f}s"
            )
            return video_path
        return None

    def _clean_stale_pngs(self, prefix: str, num_frames: int) -> None:
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.png$")
        for old_png in self.renders_dir.glob(f"{prefix}*.png"):
            m = pattern.match(old_png.name)
            if m and int(m.group(1)) >= num_frames:
                old_png.unlink(missing_ok=True)

    def recreate_all_frames_and_video(
        self,
        accelerator: Optional[HardwareAccelerator] = None,
        fps: Optional[int] = None,
        stitch_only: bool = False,
        renderer_config_path: Optional[str | Path] = None,
        renderer_type: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Render saved `.npz` state files in `<folder>/frames` into `<folder>/renders/`
        using the active renderer configured in `renderer.toml` (`speed`, `classic`, or `both`)
        and stitch the output MP4 video(s).
        """
        from renderer import (
            RendererConfig,
            load_renderer_config,
            render_classic_frames,
            render_speed_frames,
        )
        cfg_path = Path(renderer_config_path) if renderer_config_path else self.renderer_config_path
        active_ovr = renderer_type if renderer_type is not None else self.renderer_type_override
        rcfg: RendererConfig = load_renderer_config(
            config_path=cfg_path, active_override=active_ovr, fps_override=fps
        )
        eff_fps = rcfg.fps
        active_mode = rcfg.normalized_active

        if stitch_only:
            existing_pngs = self.list_render_files("render_")
            if not existing_pngs:
                self.logger.warning(
                    f"No existing render_*.png files found in '{self.renders_dir}' to stitch."
                )
                return None
            return self.stitch_renders_to_video(
                num_frames=len(existing_pngs),
                accelerator=accelerator,
                fps=eff_fps,
                filename_prefix="render_",
                video_filename=rcfg.output_video_name,
            )

        frame_files = self.list_frame_files()
        if not frame_files:
            self.logger.warning(f"No saved frame_*.npz files found in '{self.frames_dir}'")
            return None

        num_frames = len(frame_files)
        times_s: List[float] = []
        inst_rates: List[float] = []
        avg_rates: List[float] = []
        sink_rates: List[float] = []

        csv_path = self.folder / "telemetry.csv"
        csv_loaded = False
        if csv_path.exists():
            try:
                with open(csv_path, "r", encoding="utf-8") as cf:
                    rows = list(csv.DictReader(cf))
                if len(rows) == num_frames:
                    for r in rows:
                        times_s.append(float(r["sim_time_s"]))
                        inst_rates.append(float(r["instantaneous_outflow_ml_s"]))
                        avg_rates.append(float(r["average_outflow_ml_s"]))
                        sink_rates.append(float(r["sink_target_rate_ml_s"]))
                    csv_loaded = True
            except Exception:
                times_s.clear()
                inst_rates.clear()
                avg_rates.clear()
                sink_rates.clear()
                csv_loaded = False

        if not csv_loaded:
            valid_fps: List[Path] = []
            for fp in frame_files:
                try:
                    with np.load(fp) as data:
                        times_s.append(float(data["sim_time_s"]))
                        inst_rates.append(float(data["instantaneous_outflow_ml_s"]))
                        avg_rates.append(float(data["average_outflow_ml_s"]))
                        sink_rates.append(float(data["sink_target_rate_ml_s"]))
                        valid_fps.append(fp)
                except Exception as exc:
                    self.logger.warning(f"Skipping unreadable frame '{fp.name}': {exc}")
            frame_files = valid_fps
            num_frames = len(frame_files)
            if num_frames == 0:
                self.logger.warning("No readable frame_*.npz files available to render.")
                return None

        self.logger.info(
            f"Renderer Config      : '{rcfg.config_source}' | Active Renderer = '{active_mode.upper()}' | FPS = {eff_fps}"
        )

        last_video: Optional[Path] = None

        if active_mode == "speed":
            self._clean_stale_pngs("render_", num_frames)
            t0 = time.perf_counter()
            self.logger.info(
                f"Rendering {num_frames} frames with High-Visibility Water Speed Renderer..."
            )
            render_speed_frames(
                frame_files=frame_files,
                renders_dir=self.renders_dir,
                metadata=self.metadata,
                stl_solid_mask=self.stl_solid_mask,
                centered_triangles_mm=self.centered_triangles_mm,
                times_s=times_s,
                inst_rates=inst_rates,
                avg_rates=avg_rates,
                sink_rates=sink_rates,
                decode_alpha_fn=decode_frame_alpha,
                cfg=rcfg,
                logger=self.logger,
                filename_prefix="render_",
            )
            dt_r = time.perf_counter() - t0
            self.logger.info(
                f"Rendered {num_frames} speed-colored PNG frames in {dt_r:.2f}s "
                f"({dt_r / max(1, num_frames):.3f}s/frame)"
            )
            last_video = self.stitch_renders_to_video(
                num_frames=num_frames,
                accelerator=accelerator,
                fps=eff_fps,
                filename_prefix="render_",
                video_filename=rcfg.output_video_name,
            )

        elif active_mode == "classic":
            self._clean_stale_pngs("render_", num_frames)
            t0 = time.perf_counter()
            self.logger.info(
                f"Rendering {num_frames} frames with Classic Water Volume-Fraction Renderer..."
            )
            render_classic_frames(
                frame_files=frame_files,
                renders_dir=self.renders_dir,
                metadata=self.metadata,
                stl_solid_mask=self.stl_solid_mask,
                centered_triangles_mm=self.centered_triangles_mm,
                times_s=times_s,
                inst_rates=inst_rates,
                avg_rates=avg_rates,
                sink_rates=sink_rates,
                decode_alpha_fn=decode_frame_alpha,
                cfg=rcfg,
                logger=self.logger,
                filename_prefix="render_",
            )
            dt_r = time.perf_counter() - t0
            self.logger.info(
                f"Rendered {num_frames} classic PNG frames in {dt_r:.2f}s "
                f"({dt_r / max(1, num_frames):.3f}s/frame)"
            )
            last_video = self.stitch_renders_to_video(
                num_frames=num_frames,
                accelerator=accelerator,
                fps=eff_fps,
                filename_prefix="render_",
                video_filename=rcfg.output_video_name,
            )

        else:
            # active_mode == "both": render both Classic and Speed renderers!
            self._clean_stale_pngs("render_classic_", num_frames)
            t0 = time.perf_counter()
            self.logger.info(
                f"[1/2] Rendering {num_frames} frames with Classic Water Volume-Fraction Renderer..."
            )
            render_classic_frames(
                frame_files=frame_files,
                renders_dir=self.renders_dir,
                metadata=self.metadata,
                stl_solid_mask=self.stl_solid_mask,
                centered_triangles_mm=self.centered_triangles_mm,
                times_s=times_s,
                inst_rates=inst_rates,
                avg_rates=avg_rates,
                sink_rates=sink_rates,
                decode_alpha_fn=decode_frame_alpha,
                cfg=rcfg,
                logger=self.logger,
                filename_prefix="render_classic_",
            )
            self.stitch_renders_to_video(
                num_frames=num_frames,
                accelerator=accelerator,
                fps=eff_fps,
                filename_prefix="render_classic_",
                video_filename=rcfg.classic_video_name,
            )

            self._clean_stale_pngs("render_", num_frames)
            self.logger.info(
                f"[2/2] Rendering {num_frames} frames with High-Visibility Water Speed Renderer..."
            )
            render_speed_frames(
                frame_files=frame_files,
                renders_dir=self.renders_dir,
                metadata=self.metadata,
                stl_solid_mask=self.stl_solid_mask,
                centered_triangles_mm=self.centered_triangles_mm,
                times_s=times_s,
                inst_rates=inst_rates,
                avg_rates=avg_rates,
                sink_rates=sink_rates,
                decode_alpha_fn=decode_frame_alpha,
                cfg=rcfg,
                logger=self.logger,
                filename_prefix="render_",
            )
            dt_r = time.perf_counter() - t0
            self.logger.info(
                f"Completed both Classic and Speed renders ({num_frames} frames each) in {dt_r:.2f}s"
            )
            speed_video = self.stitch_renders_to_video(
                num_frames=num_frames,
                accelerator=accelerator,
                fps=eff_fps,
                filename_prefix="render_",
                video_filename=rcfg.speed_video_name,
            )
            if speed_video is not None and rcfg.output_video_name != rcfg.speed_video_name:
                target_out = self.folder / rcfg.output_video_name
                try:
                    shutil.copy2(speed_video, target_out)
                    last_video = target_out
                except Exception:
                    last_video = self.stitch_renders_to_video(
                        num_frames=num_frames,
                        accelerator=accelerator,
                        fps=eff_fps,
                        filename_prefix="render_",
                        video_filename=rcfg.output_video_name,
                    )
            else:
                last_video = speed_video

        return last_video
