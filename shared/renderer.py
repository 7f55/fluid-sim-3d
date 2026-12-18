"""
Configurable 3D Fluid Simulation Renderers controlled by `renderer.toml`:
  1. `SpeedWaterRenderer` ("speed"):
     Colors water by 3D flow speed |V| = sqrt(u^2 + v^2 + w^2) [mm/s] using a
     high-visibility luminous palette (Electric Cyan #00e5ff at 0 mm/s -> Neon Mint
     #00ff87 -> Sunny Yellow #ffe600 -> Tangerine #ff7b00 -> Hot Red #ff1744) on a
     deep dark canvas with a translucent STL mesh and crisp water-boundary contours
     so you can always effortlessly see both WHERE the water is and HOW FAST it moves.
  2. `ClassicWaterRenderer` ("classic"):
     The original 3-panel water volume-fraction (VOF) renderer, now fully parameterized
     by the `[classic]` and `[renderer]` sections of `renderer.toml`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta
import io
import math
import os
from pathlib import Path
import threading
import time
import tomllib
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb, to_rgba
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


# ==============================================================================
# 1. Renderer Configuration Dataclasses (`renderer.toml`)
# ==============================================================================

@dataclass
class ClassicRendererStyle:
    """Configuration for the original Classic VOF Water Renderer (`[classic]`)."""
    background_color: str = "#101520"
    panel_bg_color: str = "#141c2b"
    water_color_upper: str = "#0984e3"
    water_color_near_floor: str = "#00cec9"
    water_scatter_alpha: float = 0.65
    point_size_min: float = 6.0
    point_size_max: float = 22.0
    xz_cmap_colors: List[str] = field(
        default_factory=lambda: ["#141c2b", "#182b49", "#0984e3", "#00cec9", "#81ecec"]
    )
    xz_vmax_min: float = 0.18
    show_near_floor_line: bool = True
    near_floor_line_color: str = "#00cec9"
    stl_face_color: str = "#a4b0be"
    stl_edge_color: str = "#2f3542"
    stl_alpha: float = 0.58
    stl_slice_center_rgba: List[float] = field(
        default_factory=lambda: [0.82, 0.86, 0.90, 0.92]
    )
    stl_slice_offcenter_rgba: List[float] = field(
        default_factory=lambda: [0.52, 0.58, 0.66, 0.78]
    )
    sink_on_color: str = "#00d2d3"
    sink_off_color: str = "#ff6b6b"
    inst_outflow_color: str = "#00d2d3"
    avg_outflow_color: str = "#feca57"
    sink_inflow_color: str = "#54a0ff"


@dataclass
class SpeedRendererStyle:
    """Configuration for the new High-Visibility Water Speed Renderer (`[speed]`)."""
    background_color: str = "#0b101b"
    panel_bg_color: str = "#101726"
    empty_air_color: str = "#101726"
    speed_cmap_colors: List[str] = field(
        default_factory=lambda: [
            "#00e5ff",  # 0.00: Electric Cyan (0 mm/s slow/pooled water — bright & easy to see!)
            "#00ff87",  # 0.25: Vivid Spring Green / Neon Mint
            "#ffe600",  # 0.50: Bright Sunny Yellow
            "#ff7b00",  # 0.75: Vivid Tangerine Orange
            "#ff1744",  # 1.00: Hot Crimson Red (peak speed)
        ]
    )
    auto_scale_speed: bool = True
    vmin_mm_s: float = 0.0
    vmax_mm_s: float = 1400.0
    auto_vmax_floor_mm_s: float = 450.0
    water_scatter_alpha: float = 0.88
    point_size_min: float = 8.0
    point_size_max: float = 25.0
    water_edge_highlight: bool = True
    water_edge_color: str = "#e0f7fa"
    water_edge_linewidth: float = 0.25
    show_colorbar: bool = True
    show_water_contour: bool = True
    water_contour_color: str = "#e0f7fa"
    water_contour_linewidth: float = 0.9
    show_near_floor_line: bool = True
    near_floor_line_color: str = "#00e5ff"
    stl_face_color: str = "#6c7a89"
    stl_edge_color: str = "#2e3742"
    stl_alpha: float = 0.32
    stl_slice_center_rgba: List[float] = field(
        default_factory=lambda: [0.72, 0.78, 0.84, 0.65]
    )
    stl_slice_offcenter_rgba: List[float] = field(
        default_factory=lambda: [0.45, 0.50, 0.58, 0.48]
    )
    sink_on_color: str = "#00e5ff"
    sink_off_color: str = "#ff5252"
    inst_outflow_color: str = "#00e5ff"
    avg_outflow_color: str = "#ffe600"
    sink_inflow_color: str = "#00ff87"
    show_speed_telemetry: bool = True
    speed_curve_color: str = "#ff5252"


@dataclass
class RendererConfig:
    """Master configuration loaded from `renderer.toml`."""
    active: str = "speed"  # "speed", "classic", or "both"
    fps: int = 15
    figure_size: Tuple[float, float] = (16.0, 6.6)
    dpi: int = 100
    output_video_name: str = "recreation_3d.mp4"
    classic_video_name: str = "recreation_classic_3d.mp4"
    speed_video_name: str = "recreation_speed_3d.mp4"
    camera_elev: float = 23.0
    camera_azim: float = -50.0
    alpha_threshold: float = 0.015
    max_scatter_points: int = 3000
    max_stl_triangles: int = 3500
    parallel_render_workers: int = 0  # 0 = auto multi-core, 1 = sequential
    classic: ClassicRendererStyle = field(default_factory=ClassicRendererStyle)
    speed: SpeedRendererStyle = field(default_factory=SpeedRendererStyle)
    config_source: str = "renderer.toml"

    @property
    def normalized_active(self) -> str:
        val = str(self.active).strip().lower()
        if val in ("classic", "old", "vof", "default", "original"):
            return "classic"
        if val in ("both", "all"):
            return "both"
        return "speed"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "RendererConfig":
        c_allowed = {f.name for f in fields(ClassicRendererStyle)}
        s_allowed = {f.name for f in fields(SpeedRendererStyle)}
        c_dict = {k: v for k, v in dict(raw.get("classic", {})).items() if k in c_allowed}
        s_dict = {k: v for k, v in dict(raw.get("speed", {})).items() if k in s_allowed}
        fig_sz = raw.get("figure_size", [16.0, 6.6])
        return cls(
            active=str(raw.get("active", "speed")),
            fps=int(raw.get("fps", 15)),
            figure_size=(float(fig_sz[0]), float(fig_sz[1])),
            dpi=int(raw.get("dpi", 100)),
            output_video_name=str(raw.get("output_video_name", "recreation_3d.mp4")),
            classic_video_name=str(raw.get("classic_video_name", "recreation_classic_3d.mp4")),
            speed_video_name=str(raw.get("speed_video_name", "recreation_speed_3d.mp4")),
            camera_elev=float(raw.get("camera_elev", 23.0)),
            camera_azim=float(raw.get("camera_azim", -50.0)),
            alpha_threshold=float(raw.get("alpha_threshold", 0.015)),
            max_scatter_points=int(raw.get("max_scatter_points", 3000)),
            max_stl_triangles=int(raw.get("max_stl_triangles", 3500)),
            parallel_render_workers=int(raw.get("parallel_render_workers", 0)),
            classic=ClassicRendererStyle(**c_dict) if c_dict else ClassicRendererStyle(),
            speed=SpeedRendererStyle(**s_dict) if s_dict else SpeedRendererStyle(),
            config_source=str(raw.get("config_source", "host_network")),
        )


def load_renderer_config(
    config_path: str | Path = "renderer.toml",
    active_override: Optional[str] = None,
    fps_override: Optional[int] = None,
) -> RendererConfig:
    """Load `RendererConfig` from `renderer.toml` (falling back to defaults if absent)."""
    path = Path(config_path)
    raw: Dict[str, Any] = {}
    if path.exists():
        with open(path, "rb") as f:
            raw = tomllib.load(f)

    r_sec = raw.get("renderer", {})
    c_sec = raw.get("classic", {})
    s_sec = raw.get("speed", {})

    fig_sz = r_sec.get("figure_size", [16.0, 6.6])
    fig_tuple = (float(fig_sz[0]), float(fig_sz[1])) if len(fig_sz) >= 2 else (16.0, 6.6)

    classic_style = ClassicRendererStyle(
        background_color=str(c_sec.get("background_color", "#101520")),
        panel_bg_color=str(c_sec.get("panel_bg_color", "#141c2b")),
        water_color_upper=str(c_sec.get("water_color_upper", "#0984e3")),
        water_color_near_floor=str(c_sec.get("water_color_near_floor", "#00cec9")),
        water_scatter_alpha=float(c_sec.get("water_scatter_alpha", 0.65)),
        point_size_min=float(c_sec.get("point_size_min", 6.0)),
        point_size_max=float(c_sec.get("point_size_max", 22.0)),
        xz_cmap_colors=list(
            c_sec.get(
                "xz_cmap_colors",
                ["#141c2b", "#182b49", "#0984e3", "#00cec9", "#81ecec"],
            )
        ),
        xz_vmax_min=float(c_sec.get("xz_vmax_min", 0.18)),
        show_near_floor_line=bool(c_sec.get("show_near_floor_line", True)),
        near_floor_line_color=str(c_sec.get("near_floor_line_color", "#00cec9")),
        stl_face_color=str(c_sec.get("stl_face_color", "#a4b0be")),
        stl_edge_color=str(c_sec.get("stl_edge_color", "#2f3542")),
        stl_alpha=float(c_sec.get("stl_alpha", 0.58)),
        stl_slice_center_rgba=[
            float(x) for x in c_sec.get("stl_slice_center_rgba", [0.82, 0.86, 0.90, 0.92])
        ],
        stl_slice_offcenter_rgba=[
            float(x) for x in c_sec.get("stl_slice_offcenter_rgba", [0.52, 0.58, 0.66, 0.78])
        ],
        sink_on_color=str(c_sec.get("sink_on_color", "#00d2d3")),
        sink_off_color=str(c_sec.get("sink_off_color", "#ff6b6b")),
        inst_outflow_color=str(c_sec.get("inst_outflow_color", "#00d2d3")),
        avg_outflow_color=str(c_sec.get("avg_outflow_color", "#feca57")),
        sink_inflow_color=str(c_sec.get("sink_inflow_color", "#54a0ff")),
    )

    speed_style = SpeedRendererStyle(
        background_color=str(s_sec.get("background_color", "#0b101b")),
        panel_bg_color=str(s_sec.get("panel_bg_color", "#101726")),
        empty_air_color=str(s_sec.get("empty_air_color", "#101726")),
        speed_cmap_colors=list(
            s_sec.get(
                "speed_cmap_colors",
                ["#00e5ff", "#00ff87", "#ffe600", "#ff7b00", "#ff1744"],
            )
        ),
        auto_scale_speed=bool(s_sec.get("auto_scale_speed", True)),
        vmin_mm_s=float(s_sec.get("vmin_mm_s", 0.0)),
        vmax_mm_s=float(s_sec.get("vmax_mm_s", 1400.0)),
        auto_vmax_floor_mm_s=float(s_sec.get("auto_vmax_floor_mm_s", 450.0)),
        water_scatter_alpha=float(s_sec.get("water_scatter_alpha", 0.88)),
        point_size_min=float(s_sec.get("point_size_min", 8.0)),
        point_size_max=float(s_sec.get("point_size_max", 25.0)),
        water_edge_highlight=bool(s_sec.get("water_edge_highlight", True)),
        water_edge_color=str(s_sec.get("water_edge_color", "#e0f7fa")),
        water_edge_linewidth=float(s_sec.get("water_edge_linewidth", 0.25)),
        show_colorbar=bool(s_sec.get("show_colorbar", True)),
        show_water_contour=bool(s_sec.get("show_water_contour", True)),
        water_contour_color=str(s_sec.get("water_contour_color", "#e0f7fa")),
        water_contour_linewidth=float(s_sec.get("water_contour_linewidth", 0.9)),
        show_near_floor_line=bool(s_sec.get("show_near_floor_line", True)),
        near_floor_line_color=str(s_sec.get("near_floor_line_color", "#00e5ff")),
        stl_face_color=str(s_sec.get("stl_face_color", "#6c7a89")),
        stl_edge_color=str(s_sec.get("stl_edge_color", "#2e3742")),
        stl_alpha=float(s_sec.get("stl_alpha", 0.32)),
        stl_slice_center_rgba=[
            float(x) for x in s_sec.get("stl_slice_center_rgba", [0.72, 0.78, 0.84, 0.65])
        ],
        stl_slice_offcenter_rgba=[
            float(x) for x in s_sec.get("stl_slice_offcenter_rgba", [0.45, 0.50, 0.58, 0.48])
        ],
        sink_on_color=str(s_sec.get("sink_on_color", "#00e5ff")),
        sink_off_color=str(s_sec.get("sink_off_color", "#ff5252")),
        inst_outflow_color=str(s_sec.get("inst_outflow_color", "#00e5ff")),
        avg_outflow_color=str(s_sec.get("avg_outflow_color", "#ffe600")),
        sink_inflow_color=str(s_sec.get("sink_inflow_color", "#00ff87")),
        show_speed_telemetry=bool(s_sec.get("show_speed_telemetry", True)),
        speed_curve_color=str(s_sec.get("speed_curve_color", "#ff5252")),
    )

    active_val = active_override if active_override is not None else str(r_sec.get("active", "speed"))
    fps_val = fps_override if fps_override is not None else int(r_sec.get("fps", 15))

    return RendererConfig(
        active=active_val,
        fps=fps_val,
        figure_size=fig_tuple,
        dpi=int(r_sec.get("dpi", 100)),
        output_video_name=str(r_sec.get("output_video_name", "recreation_3d.mp4")),
        classic_video_name=str(r_sec.get("classic_video_name", "recreation_classic_3d.mp4")),
        speed_video_name=str(r_sec.get("speed_video_name", "recreation_speed_3d.mp4")),
        camera_elev=float(r_sec.get("camera_elev", 23.0)),
        camera_azim=float(r_sec.get("camera_azim", -50.0)),
        alpha_threshold=float(r_sec.get("alpha_threshold", 0.015)),
        max_scatter_points=int(r_sec.get("max_scatter_points", 3000)),
        max_stl_triangles=int(r_sec.get("max_stl_triangles", 3500)),
        parallel_render_workers=int(r_sec.get("parallel_render_workers", 0)),
        classic=classic_style,
        speed=speed_style,
        config_source=str(path.resolve()) if path.exists() else "renderer.toml (defaults)",
    )


# ==============================================================================
# 2. 3D Water Speed Extraction & Physical Kinematic Reconstruction
# ==============================================================================

def extract_or_estimate_water_speed_3d(
    data: Any,
    alpha: np.ndarray,
    metadata: Dict[str, Any],
    stl_solid_mask: np.ndarray,
    prev_alpha: Optional[np.ndarray] = None,
    dt_frame: float = 0.015,
) -> np.ndarray:
    """
    Extract exact 3D water speed |V| = sqrt(u^2 + v^2 + w^2) [mm/s] from a frame `.npz`
    archive when `speed` or `(u, v, w)` is saved, or reconstruct a physically accurate
    3D speed field [mm/s] for legacy compact archives that only stored `alpha`.
    """
    files = set(data.files) if hasattr(data, "files") else set(data.keys())

    # 1. Exact quantized or float `speed` array saved in the frame archive
    if "speed" in files:
        raw_spd = data["speed"]
        if raw_spd.dtype == np.uint8:
            scale = float(data["speed_scale"]) if "speed_scale" in files else 1000.0
            return raw_spd.astype(np.float32) * (scale / 255.0)
        return raw_spd.astype(np.float32)

    # 2. Exact velocity vector components `(u, v, w)` saved in the frame archive
    if "u" in files and "v" in files and "w" in files:
        vel_arrays = []
        for axis in ("u", "v", "w"):
            raw_v = data[axis]
            scale_key = f"{axis}_scale"
            if raw_v.dtype == np.int8 and scale_key in files:
                scale = float(data[scale_key])
                vel_arrays.append(raw_v.astype(np.float32) * (scale / 127.0))
            else:
                vel_arrays.append(raw_v.astype(np.float32))
        u, v, w = vel_arrays
        return np.sqrt(u * u + v * v + w * w, dtype=np.float32)

    # 3. Kinematic + Temporal VOF Flux reconstruction for legacy `.npz` archives
    #    that only saved `alpha` (e.g. older `compact` runs).
    nx, ny, nz = alpha.shape
    dom = metadata.get("domain_mm", {})
    dx = float(dom.get("dx_mm", 1.0))
    dy = float(dom.get("dy_mm", 1.0))
    dz = float(dom.get("dz_mm", 1.0))

    sink_info = metadata.get("permanent_sink", {})
    sink_pos = sink_info.get("position_mm", [0.5 * nx * dx, 0.5 * ny * dy, 0.88 * nz * dz])
    nozzle_r = max(1.0, float(sink_info.get("nozzle_radius_mm", 4.0)))
    flow_ml_s = float(sink_info.get("flow_rate_ml_s", 10.0))
    sink_active = bool(data["sink_active"]) if "sink_active" in files else True

    nozzle_area_mm2 = math.pi * nozzle_r * nozzle_r
    v_jet = max(420.0, (flow_ml_s * 1000.0) / nozzle_area_mm2) if sink_active else 220.0
    v_jet = min(v_jet, 2400.0)

    # Build coordinate grids solely on water voxels for O(N_water) speed
    speed_3d = np.zeros((nx, ny, nz), dtype=np.float32)
    wat_idx = np.argwhere(alpha > 0.005)
    if len(wat_idx) == 0:
        return speed_3d

    ix = wat_idx[:, 0]
    iy = wat_idx[:, 1]
    iz = wat_idx[:, 2]

    wx = (ix.astype(np.float32) + 0.5) * dx
    wy = (iy.astype(np.float32) + 0.5) * dy
    wz = (iz.astype(np.float32) + 0.5) * dz

    # Radial distance from overhead nozzle axis
    rx = wx - float(sink_pos[0])
    ry = wy - float(sink_pos[1])
    r_horiz = np.sqrt(rx * rx + ry * ry)

    # Gravitational free-fall drop distance from sink nozzle height
    drop_z = np.maximum(0.0, float(sink_pos[2]) - wz)
    g_mm_s2 = 9810.0
    v_freefall = np.sqrt(v_jet * v_jet + 2.0 * g_mm_s2 * drop_z)

    # Core jet factor (1.0 inside nozzle column, decaying radially outward)
    jet_core_weight = np.exp(-0.5 * (r_horiz / max(nozzle_r * 1.8, 2.5)) ** 2)

    # Check proximity to STL solid floor/surfaces below each water voxel (impingement & pooling)
    iz_below1 = np.clip(iz - 1, 0, nz - 1)
    iz_below2 = np.clip(iz - 2, 0, nz - 1)
    on_solid = (stl_solid_mask[ix, iy, iz_below1] > 0) | (stl_solid_mask[ix, iy, iz_below2] > 0)

    # Check if surrounded by water (deep pooled water moves much slower than free surface / jet)
    iz_above1 = np.clip(iz + 1, 0, nz - 1)
    a_self = alpha[ix, iy, iz]
    a_above = alpha[ix, iy, iz_above1]
    is_pooled = on_solid & (a_self > 0.55) & (a_above > 0.45) & (jet_core_weight < 0.25)

    # Base kinematic speed profile
    v_est = (
        jet_core_weight * v_freefall
        + (1.0 - jet_core_weight) * (0.48 * v_freefall)
    )
    # Surface deflection speed boost near impingement zone, slower in deep pooled regions
    v_est = np.where(on_solid & (jet_core_weight >= 0.25), 0.72 * v_freefall, v_est)
    v_est = np.where(is_pooled, 0.18 * v_est, v_est)

    # Incorporate temporal VOF change |alpha(t) - alpha(t-dt)| if previous frame is available
    if prev_alpha is not None and prev_alpha.shape == alpha.shape:
        da = np.abs(alpha[ix, iy, iz] - prev_alpha[ix, iy, iz])
        h_avg = (dx + dy + dz) / 3.0
        v_flux = (da / max(dt_frame, 1e-4)) * h_avg * 6.5
        # Modulate speed so actively changing fronts are faster and static pools are slower
        activity = np.clip(0.35 + 0.65 * (da / 0.18), 0.22, 1.35)
        v_est = 0.75 * (v_est * activity) + 0.25 * v_flux

    if "max_velocity_mm_s" in files:
        recorded_max = float(data["max_velocity_mm_s"])
        if recorded_max > 10.0:
            cur_max = float(np.max(v_est))
            if cur_max > 1e-3:
                v_est = v_est * min(1.5, recorded_max / cur_max)

    speed_3d[ix, iy, iz] = np.clip(v_est, 0.0, 4500.0).astype(np.float32)
    return speed_3d


# ==============================================================================
# 3. Classic Water Volume-Fraction Renderer (`ClassicWaterRenderer`)
# ==============================================================================

def render_classic_frames(
    frame_files: List[Path],
    renders_dir: Path,
    metadata: Dict[str, Any],
    stl_solid_mask: np.ndarray,
    centered_triangles_mm: np.ndarray,
    times_s: List[float],
    inst_rates: List[float],
    avg_rates: List[float],
    sink_rates: List[float],
    decode_alpha_fn: Callable[[Any], np.ndarray],
    cfg: RendererConfig,
    logger: Any,
    filename_prefix: str = "render_",
) -> int:
    """
    Render all saved frames using the Classic Water Volume-Fraction Renderer,
    controlled by `[renderer]` and `[classic]` in `renderer.toml`.
    """
    style = cfg.classic
    num_frames = len(frame_files)
    if _should_use_parallel_local(cfg, num_frames):
        return _render_frames_parallel_local(
            mode="classic",
            frame_files=frame_files,
            renders_dir=renders_dir,
            metadata=metadata,
            stl_solid_mask=stl_solid_mask,
            centered_triangles_mm=centered_triangles_mm,
            times_s=times_s,
            inst_rates=inst_rates,
            avg_rates=avg_rates,
            sink_rates=sink_rates,
            decode_alpha_fn=decode_alpha_fn,
            cfg=cfg,
            logger=logger,
            filename_prefix=filename_prefix,
        )
    dom = metadata["domain_mm"]
    lx, ly, lz = dom["x_mm"], dom["y_mm"], dom["z_mm"]
    dx, dy, dz = dom["dx_mm"], dom["dy_mm"], dom["dz_mm"]
    nx, ny, nz = metadata["grid_shape"]
    near_floor_mm = metadata.get("near_floor_height_mm", 22.0)

    mid_j = ny // 2
    slice_stl_mid = stl_solid_mask[:, mid_j, :].T
    proj_stl_all_y = np.max(stl_solid_mask, axis=1).T

    water_cmap = LinearSegmentedColormap.from_list("classic_water", style.xz_cmap_colors)

    fig = plt.figure(figsize=cfg.figure_size, dpi=cfg.dpi, facecolor=style.background_color)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.11, top=0.86, wspace=0.28)

    # --- Panel 1: 3D Perspective View ---
    ax3d = fig.add_subplot(1, 3, 1, projection="3d", facecolor=style.background_color)
    ax3d.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax3d.xaxis.set_pane_color((0.10, 0.14, 0.21, 0.95))
    ax3d.yaxis.set_pane_color((0.12, 0.16, 0.24, 0.95))
    ax3d.zaxis.set_pane_color((0.09, 0.12, 0.19, 0.95))
    ax3d.set_xlim(0, lx)
    ax3d.set_ylim(0, ly)
    ax3d.set_zlim(0, lz)
    ax3d.set_box_aspect((lx, ly, lz))
    ax3d.set_xlabel("X [mm]", color="#c8d6e5", fontsize=8.5, labelpad=4)
    ax3d.set_ylabel("Y [mm]", color="#c8d6e5", fontsize=8.5, labelpad=4)
    ax3d.set_zlabel("Z [mm]", color="#c8d6e5", fontsize=8.5, labelpad=4)
    ax3d.tick_params(colors="#95afc0", labelsize=7.5)
    title_3d = ax3d.set_title("", color="#f5f6fa", fontsize=10.5, fontweight="bold", pad=10)

    n_tris = len(centered_triangles_mm)
    if n_tris > 0:
        max_display_tris = cfg.max_stl_triangles
        if n_tris > max_display_tris:
            stride = max(1, n_tris // max_display_tris)
            display_tris = centered_triangles_mm[::stride]
            edge_col = "none"
            lw = 0.0
        else:
            display_tris = centered_triangles_mm
            edge_col = style.stl_edge_color
            lw = 0.65
        stl_poly = Poly3DCollection(
            display_tris,
            facecolors=style.stl_face_color,
            edgecolors=edge_col,
            linewidths=lw,
            alpha=style.stl_alpha if n_tris <= max_display_tris else style.stl_alpha * 0.75,
            zsort="average",
        )
        ax3d.add_collection3d(stl_poly)

    sink_pos = metadata["permanent_sink"]["position_mm"]
    sink_scatter = ax3d.scatter(
        [sink_pos[0]], [sink_pos[1]], [sink_pos[2]],
        c=style.sink_on_color, s=75, marker="v", label="Permanent Sink"
    )
    water_scatter_3d = None
    ax3d.view_init(elev=cfg.camera_elev, azim=cfg.camera_azim)

    # --- Panel 2: 2D X-Z View ---
    ax2d = fig.add_subplot(1, 3, 2, facecolor=style.panel_bg_color)
    extent = [0, lx, 0, lz]
    im_water = ax2d.imshow(
        np.zeros((nz, nx), dtype=np.float32),
        origin="lower",
        extent=extent,
        cmap=water_cmap,
        vmin=0.0,
        vmax=0.25,
        aspect="auto",
    )
    stl_rgba = np.zeros((nz, nx, 4), dtype=np.float32)
    off_center_mask = (proj_stl_all_y > 0) & (slice_stl_mid == 0)
    stl_rgba[off_center_mask] = style.stl_slice_offcenter_rgba
    stl_rgba[slice_stl_mid > 0] = style.stl_slice_center_rgba
    ax2d.imshow(stl_rgba, origin="lower", extent=extent, aspect="auto")

    legend_handles = [
        Patch(facecolor=tuple(style.stl_slice_center_rgba), label="STL @ Y=Center"),
        Patch(facecolor=tuple(style.stl_slice_offcenter_rgba), label="STL Off-Center"),
    ]
    if style.show_near_floor_line:
        line_nf = ax2d.axhline(
            near_floor_mm,
            color=style.near_floor_line_color,
            linestyle="--",
            linewidth=1.3,
            label=f"Near-Floor Zone (≤{near_floor_mm:.0f} mm)",
        )
        legend_handles.append(line_nf)

    ax2d.set_title(
        "X-Z Profile (Water Volume Fraction)",
        color="#f5f6fa",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax2d.set_xlabel("X [mm]", color="#c8d6e5", fontsize=9)
    ax2d.set_ylabel("Z [mm] (Gravity ↓)", color="#c8d6e5", fontsize=9, labelpad=6)
    ax2d.tick_params(colors="#95afc0", labelsize=8)
    ax2d.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7.2,
        facecolor="#1e272e",
        labelcolor="white",
    )

    # --- Panel 3: Flow Rate Telemetry Curve ---
    ax_plot = fig.add_subplot(1, 3, 3, facecolor=style.panel_bg_color)
    (line_inst,) = ax_plot.plot(
        [], [], color=style.inst_outflow_color, linewidth=2.0, label="Instantaneous Outflow"
    )
    (line_avg,) = ax_plot.plot(
        [], [], color=style.avg_outflow_color, linewidth=2.0, linestyle="--", label="Average Outflow"
    )
    (line_sink,) = ax_plot.plot(
        [], [], color=style.sink_inflow_color, linewidth=1.3, linestyle=":", label="Sink Inflow"
    )
    ax_plot.set_xlim(0.0, max(times_s[-1] if times_s else 0.05, 0.05))
    max_y = max(max(inst_rates + sink_rates, default=10.0) * 1.15, 5.0)
    ax_plot.set_ylim(0.0, max_y)
    ax_plot.set_title(
        "Floor & Near-Floor Water Outflow Rate (mL/s)",
        color="#f5f6fa",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_plot.set_xlabel("Simulation Time [s]", color="#c8d6e5", fontsize=9)
    ax_plot.set_ylabel("Volumetric Flow Rate [mL/s]", color="#c8d6e5", fontsize=9)
    ax_plot.tick_params(colors="#95afc0", labelsize=8)
    ax_plot.grid(True, color="#2f3640", linestyle="--", linewidth=0.6)
    plot_legend = ax_plot.legend(
        loc="upper left", fontsize=8, facecolor="#1e272e", labelcolor="white"
    )

    suptitle_text = fig.suptitle("", color="#dfe6e9", fontsize=10.5, y=0.97)
    ema_render_s: Optional[float] = None
    log_step = max(1, num_frames // 5)

    try:
        for idx, fp in enumerate(frame_files):
            t_r0 = time.perf_counter()
            with np.load(fp) as data:
                f_num = int(data["frame_index"])
                t_cur = times_s[idx]
                alpha = decode_alpha_fn(data)
                sink_active = bool(data["sink_active"])
                cum_ml = float(data["cumulative_outflow_ml"])
                in_box_ml = float(data["water_in_box_ml"])
                inj_ml = float(data["sink_injected_total_ml"])

            title_3d.set_text(
                f"3D Domain ({lx:.0f}×{ly:.0f}×{lz:.0f} mm)\nt = {t_cur:.3f} s (Frame {f_num})"
            )

            if water_scatter_3d is not None:
                water_scatter_3d.remove()
                water_scatter_3d = None

            wat_idx = np.argwhere(alpha > cfg.alpha_threshold)
            if len(wat_idx) > cfg.max_scatter_points:
                wat_idx = wat_idx[:: max(1, len(wat_idx) // cfg.max_scatter_points)]
            if len(wat_idx) > 0:
                wx = (wat_idx[:, 0] + 0.5) * dx
                wy = (wat_idx[:, 1] + 0.5) * dy
                wz = (wat_idx[:, 2] + 0.5) * dz
                a_vals = alpha[wat_idx[:, 0], wat_idx[:, 1], wat_idx[:, 2]]
                colors = np.where(wz <= near_floor_mm, style.water_color_near_floor, style.water_color_upper)
                span_sz = max(1.0, style.point_size_max - style.point_size_min)
                sizes = np.clip(
                    style.point_size_min + span_sz * np.sqrt(a_vals),
                    style.point_size_min,
                    style.point_size_max,
                )
                water_scatter_3d = ax3d.scatter(
                    wx, wy, wz,
                    c=colors, alpha=style.water_scatter_alpha, s=sizes, edgecolors="none"
                )

            sink_color = style.sink_on_color if sink_active else style.sink_off_color
            sink_scatter.set_color(sink_color)

            water_xz = 0.65 * np.max(alpha, axis=1).T + 0.35 * alpha[:, mid_j, :].T
            vmax_xz = max(style.xz_vmax_min, float(np.max(water_xz)) * 0.85)
            im_water.set_data(water_xz)
            im_water.set_clim(0.0, vmax_xz)

            t_slice = times_s[: idx + 1]
            line_inst.set_data(t_slice, inst_rates[: idx + 1])
            line_avg.set_data(t_slice, avg_rates[: idx + 1])
            line_sink.set_data(t_slice, sink_rates[: idx + 1])

            legend_texts = plot_legend.get_texts()
            legend_texts[0].set_text(f"Instantaneous Outflow: {inst_rates[idx]:.2f} mL/s")
            legend_texts[1].set_text(f"Average Outflow: {avg_rates[idx]:.2f} mL/s")
            legend_texts[2].set_text(f"Sink Inflow: {sink_rates[idx]:.1f} mL/s")

            suptitle_text.set_text(
                f"3D Navier-Stokes [Classic Renderer] (Air & Water @ 30°C)  |  "
                f"Sink Injected: {inj_ml:.2f} mL  |  In Box: {in_box_ml:.2f} mL  |  "
                f"Cumulative Outflow: {cum_ml:.2f} mL"
            )

            out_png = renders_dir / f"{filename_prefix}{idx:05d}.png"
            _buf = io.BytesIO()
            fig.savefig(_buf, format="png", facecolor=fig.get_facecolor())
            write_bytes_atomic(out_png, _buf.getvalue())

            dt_f = time.perf_counter() - t_r0
            ema_render_s = dt_f if ema_render_s is None else (0.25 * dt_f + 0.75 * ema_render_s)
            if logger is not None and (idx == 0 or (idx + 1) % log_step == 0 or idx + 1 == num_frames):
                rem_s = ema_render_s * (num_frames - (idx + 1))
                fin_dt = datetime.now() + timedelta(seconds=rem_s)
                logger.info(
                    f"[Classic Renderer] Frame {idx + 1:03d}/{num_frames:03d} | "
                    f"ETA: {rem_s:5.1f}s (Finish @ {fin_dt.strftime('%H:%M:%S')})"
                )
    finally:
        plt.close(fig)
    return num_frames


# ==============================================================================
# 4. New High-Visibility Water Speed Renderer (`SpeedWaterRenderer`)
# ==============================================================================

def render_speed_frames(
    frame_files: List[Path],
    renders_dir: Path,
    metadata: Dict[str, Any],
    stl_solid_mask: np.ndarray,
    centered_triangles_mm: np.ndarray,
    times_s: List[float],
    inst_rates: List[float],
    avg_rates: List[float],
    sink_rates: List[float],
    decode_alpha_fn: Callable[[Any], np.ndarray],
    cfg: RendererConfig,
    logger: Any,
    filename_prefix: str = "render_",
) -> int:
    """
    Render all saved frames using the new High-Visibility Water Speed Renderer,
    controlled by `[renderer]` and `[speed]` in `renderer.toml`.

    Key visual design for easy water + speed perception:
      - Air (`alpha < alpha_threshold`) is completely transparent in 3D and dark navy
        (`empty_air_color`) in 2D, so ONLY water lights up.
      - Slow/stationary water (`0 mm/s`) starts at vivid Electric Cyan (`#00e5ff`) rather
        than dark blue/black, transitioning through Neon Mint (`#00ff87`), Sunny Yellow
        (`#ffe600`), Tangerine (`#ff7b00`), to Hot Crimson (`#ff1744`) at high speed.
      - The STL container is rendered with a muted translucent slate (`stl_alpha = 0.32`)
        so water inside or behind the container walls is always clearly visible.
      - In the 2D X-Z slice, a crisp light-cyan boundary contour outlines the water region
        and a dedicated Speed Colorbar (`mm/s`) provides an instant speed reference.
    """
    style = cfg.speed
    num_frames = len(frame_files)
    if _should_use_parallel_local(cfg, num_frames):
        return _render_frames_parallel_local(
            mode="speed",
            frame_files=frame_files,
            renders_dir=renders_dir,
            metadata=metadata,
            stl_solid_mask=stl_solid_mask,
            centered_triangles_mm=centered_triangles_mm,
            times_s=times_s,
            inst_rates=inst_rates,
            avg_rates=avg_rates,
            sink_rates=sink_rates,
            decode_alpha_fn=decode_alpha_fn,
            cfg=cfg,
            logger=logger,
            filename_prefix=filename_prefix,
        )
    dom = metadata["domain_mm"]
    lx, ly, lz = dom["x_mm"], dom["y_mm"], dom["z_mm"]
    dx, dy, dz = dom["dx_mm"], dom["dy_mm"], dom["dz_mm"]
    nx, ny, nz = metadata["grid_shape"]
    near_floor_mm = metadata.get("near_floor_height_mm", 22.0)

    mid_j = ny // 2
    slice_stl_mid = stl_solid_mask[:, mid_j, :].T
    proj_stl_all_y = np.max(stl_solid_mask, axis=1).T

    speed_cmap = LinearSegmentedColormap.from_list("high_vis_water_speed", style.speed_cmap_colors)
    air_rgb = np.array(to_rgb(style.empty_air_color), dtype=np.float32)

    # Determine initial speed normalization range [vmin, vmax] in mm/s
    vmin_spd = max(0.0, float(style.vmin_mm_s))
    vmax_spd = max(vmin_spd + 50.0, float(style.vmax_mm_s))
    norm_spd = Normalize(vmin=vmin_spd, vmax=vmax_spd)

    fig = plt.figure(figsize=cfg.figure_size, dpi=cfg.dpi, facecolor=style.background_color)
    fig.subplots_adjust(left=0.04, right=0.95, bottom=0.11, top=0.86, wspace=0.31)

    # --- Panel 1: 3D Perspective View (Water Colored by Speed) ---
    ax3d = fig.add_subplot(1, 3, 1, projection="3d", facecolor=style.background_color)
    ax3d.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax3d.xaxis.set_pane_color((0.07, 0.10, 0.16, 0.96))
    ax3d.yaxis.set_pane_color((0.08, 0.12, 0.19, 0.96))
    ax3d.zaxis.set_pane_color((0.06, 0.09, 0.15, 0.96))
    ax3d.set_xlim(0, lx)
    ax3d.set_ylim(0, ly)
    ax3d.set_zlim(0, lz)
    ax3d.set_box_aspect((lx, ly, lz))
    ax3d.set_xlabel("X [mm]", color="#d2dae2", fontsize=8.5, labelpad=4)
    ax3d.set_ylabel("Y [mm]", color="#d2dae2", fontsize=8.5, labelpad=4)
    ax3d.set_zlabel("Z [mm]", color="#d2dae2", fontsize=8.5, labelpad=4)
    ax3d.tick_params(colors="#95afc0", labelsize=7.5)
    title_3d = ax3d.set_title("", color="#ffffff", fontsize=10.2, fontweight="bold", pad=10)

    n_tris = len(centered_triangles_mm)
    if n_tris > 0:
        max_display_tris = cfg.max_stl_triangles
        if n_tris > max_display_tris:
            stride = max(1, n_tris // max_display_tris)
            display_tris = centered_triangles_mm[::stride]
            edge_col = "none"
            lw = 0.0
        else:
            display_tris = centered_triangles_mm
            edge_col = style.stl_edge_color
            lw = 0.45
        stl_poly = Poly3DCollection(
            display_tris,
            facecolors=style.stl_face_color,
            edgecolors=edge_col,
            linewidths=lw,
            alpha=style.stl_alpha,
            zsort="average",
        )
        ax3d.add_collection3d(stl_poly)

    sink_pos = metadata["permanent_sink"]["position_mm"]
    sink_scatter = ax3d.scatter(
        [sink_pos[0]], [sink_pos[1]], [sink_pos[2]],
        c=style.sink_on_color, s=85, marker="v", edgecolors="#ffffff", linewidths=0.6,
        label="Permanent Sink"
    )
    water_scatter_3d = None
    ax3d.view_init(elev=cfg.camera_elev, azim=cfg.camera_azim)

    # --- Panel 2: 2D X-Z High-Visibility Water + Speed Map ---
    ax2d = fig.add_subplot(1, 3, 2, facecolor=style.panel_bg_color)
    extent = [0, lx, 0, lz]

    # Pre-build composite RGB image for Panel 2 where dry air = empty_air_color
    # and water pixels = bright speed-mapped RGB
    init_rgb = np.broadcast_to(air_rgb, (nz, nx, 3)).copy()
    im_speed_xz = ax2d.imshow(
        init_rgb,
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="bilinear",
    )

    stl_rgba = np.zeros((nz, nx, 4), dtype=np.float32)
    off_center_mask = (proj_stl_all_y > 0) & (slice_stl_mid == 0)
    stl_rgba[off_center_mask] = style.stl_slice_offcenter_rgba
    stl_rgba[slice_stl_mid > 0] = style.stl_slice_center_rgba
    ax2d.imshow(stl_rgba, origin="lower", extent=extent, aspect="auto")

    mid_cmap_color = style.speed_cmap_colors[len(style.speed_cmap_colors) // 2]
    legend_handles = [
        Patch(facecolor=style.speed_cmap_colors[0], edgecolor="#ffffff", label="Slow Water (Cyan)"),
        Patch(facecolor=mid_cmap_color, edgecolor="#ffffff", label="Med Speed (Yellow)"),
        Patch(facecolor=style.speed_cmap_colors[-1], edgecolor="#ffffff", label="Fast Jet (Red)"),
        Patch(facecolor=tuple(style.stl_slice_center_rgba), label="STL Solid"),
    ]
    if style.show_near_floor_line:
        line_nf = ax2d.axhline(
            near_floor_mm,
            color=style.near_floor_line_color,
            linestyle="--",
            linewidth=1.2,
            label=f"Near-Floor (≤{near_floor_mm:.0f} mm)",
        )
        legend_handles.append(line_nf)

    ax2d.set_title(
        "X-Z Water Location & Speed Map [mm/s]",
        color="#ffffff",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax2d.set_xlabel("X [mm]", color="#d2dae2", fontsize=9)
    ax2d.set_ylabel("Z [mm] (Gravity ↓)", color="#d2dae2", fontsize=9, labelpad=6)
    ax2d.tick_params(colors="#95afc0", labelsize=8)
    ax2d.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=6.9,
        facecolor="#141c2b",
        edgecolor="#2f3640",
        labelcolor="white",
    )

    sm = ScalarMappable(norm=norm_spd, cmap=speed_cmap)
    sm.set_array([])
    cbar = None
    if style.show_colorbar:
        cbar = fig.colorbar(sm, ax=ax2d, fraction=0.046, pad=0.03)
        cbar.set_label("Water Speed |V| [mm/s]", color="#f5f6fa", fontsize=8.5)
        cbar.ax.tick_params(colors="#c8d6e5", labelsize=7.5)
        cbar.outline.set_edgecolor("#3d4852")

    # Coordinate grid for optional 2D water boundary contour in Panel 2
    x_centers = (np.arange(nx, dtype=np.float32) + 0.5) * dx
    z_centers = (np.arange(nz, dtype=np.float32) + 0.5) * dz
    xx_2d, zz_2d = np.meshgrid(x_centers, z_centers)
    contour_artist_holder: List[Any] = []

    # --- Panel 3: Flow Rate + Water Speed Telemetry ---
    ax_plot = fig.add_subplot(1, 3, 3, facecolor=style.panel_bg_color)
    (line_inst,) = ax_plot.plot(
        [], [], color=style.inst_outflow_color, linewidth=2.0, label="Instantaneous Outflow"
    )
    (line_avg,) = ax_plot.plot(
        [], [], color=style.avg_outflow_color, linewidth=2.0, linestyle="--", label="Average Outflow"
    )
    (line_sink,) = ax_plot.plot(
        [], [], color=style.sink_inflow_color, linewidth=1.4, linestyle=":", label="Sink Inflow"
    )
    ax_plot.set_xlim(0.0, max(times_s[-1] if times_s else 0.05, 0.05))
    max_y = max(max(inst_rates + sink_rates, default=10.0) * 1.18, 5.0)
    ax_plot.set_ylim(0.0, max_y)
    ax_plot.set_title(
        "Outflow Rate [mL/s] & Mean Water Speed [mm/s]",
        color="#ffffff",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax_plot.set_xlabel("Simulation Time [s]", color="#d2dae2", fontsize=9)
    ax_plot.set_ylabel("Volumetric Flow Rate [mL/s]", color="#d2dae2", fontsize=9)
    ax_plot.tick_params(colors="#95afc0", labelsize=8)
    ax_plot.grid(True, color="#253042", linestyle="--", linewidth=0.6)

    ax_spd = None
    line_spd = None
    legend_lines = [line_inst, line_avg, line_sink]
    legend_labels = ["Instantaneous Outflow", "Average Outflow", "Sink Inflow"]
    if style.show_speed_telemetry:
        ax_spd = ax_plot.twinx()
        (line_spd,) = ax_spd.plot(
            [], [], color=style.speed_curve_color, linewidth=1.6, alpha=0.90, label="Mean Water Speed"
        )
        ax_spd.set_ylim(0.0, vmax_spd * 1.05)
        ax_spd.set_ylabel("Mean Water Speed [mm/s]", color=style.speed_curve_color, fontsize=8.5)
        ax_spd.tick_params(axis="y", colors=style.speed_curve_color, labelsize=7.5)
        legend_lines.append(line_spd)
        legend_labels.append("Mean Water Speed")

    plot_legend = ax_plot.legend(
        legend_lines,
        legend_labels,
        loc="upper left",
        fontsize=7.5,
        facecolor="#141c2b",
        edgecolor="#2f3640",
        labelcolor="white",
    )

    suptitle_text = fig.suptitle("", color="#ffffff", fontsize=10.5, fontweight="bold", y=0.97)

    prev_alpha: Optional[np.ndarray] = None
    mean_speeds_mm_s: List[float] = []
    running_vmax = float(style.auto_vmax_floor_mm_s)
    ema_render_s: Optional[float] = None
    log_step = max(1, num_frames // 5)

    try:
      for idx, fp in enumerate(frame_files):
        t_r0 = time.perf_counter()
        dt_frame = (
            max(1e-4, times_s[idx] - times_s[idx - 1])
            if idx > 0
            else (times_s[0] if times_s and times_s[0] > 0 else 0.015)
        )
        with np.load(fp) as data:
            f_num = int(data["frame_index"])
            t_cur = times_s[idx]
            alpha = decode_alpha_fn(data)
            sink_active = bool(data["sink_active"])
            cum_ml = float(data["cumulative_outflow_ml"])
            in_box_ml = float(data["water_in_box_ml"])
            inj_ml = float(data["sink_injected_total_ml"])
            speed_3d = extract_or_estimate_water_speed_3d(
                data=data,
                alpha=alpha,
                metadata=metadata,
                stl_solid_mask=stl_solid_mask,
                prev_alpha=prev_alpha,
                dt_frame=dt_frame,
            )
        prev_alpha = alpha.copy()

        wat_mask = alpha > cfg.alpha_threshold
        if np.any(wat_mask):
            wat_speeds_all = speed_3d[wat_mask]
            mean_spd = float(np.mean(wat_speeds_all))
            p98_spd = float(np.percentile(wat_speeds_all, 98.0))
            max_spd = float(np.max(wat_speeds_all))
        else:
            mean_spd = 0.0
            p98_spd = 0.0
            max_spd = 0.0
        mean_speeds_mm_s.append(mean_spd)

        if style.auto_scale_speed:
            target_vmax = min(
                float(style.vmax_mm_s),
                max(float(style.auto_vmax_floor_mm_s), p98_spd * 1.15),
            )
            running_vmax = 0.80 * running_vmax + 0.20 * target_vmax
            norm_spd.vmin = vmin_spd
            norm_spd.vmax = max(vmin_spd + 50.0, running_vmax)
            if cbar is not None:
                sm.set_clim(norm_spd.vmin, norm_spd.vmax)
            if ax_spd is not None:
                ax_spd.set_ylim(0.0, max(norm_spd.vmax * 1.05, mean_spd * 1.35))

        title_3d.set_text(
            f"3D Water Speed View ({lx:.0f}×{ly:.0f}×{lz:.0f} mm)\n"
            f"t = {t_cur:.3f} s (Frame {f_num}) | Peak |V| = {max_spd:.0f} mm/s"
        )

        if water_scatter_3d is not None:
            water_scatter_3d.remove()
            water_scatter_3d = None

        wat_idx = np.argwhere(wat_mask)
        if len(wat_idx) > cfg.max_scatter_points:
            wat_idx = wat_idx[:: max(1, len(wat_idx) // cfg.max_scatter_points)]
        if len(wat_idx) > 0:
            ix, iy, iz = wat_idx[:, 0], wat_idx[:, 1], wat_idx[:, 2]
            wx = (ix + 0.5) * dx
            wy = (iy + 0.5) * dy
            wz = (iz + 0.5) * dz
            a_vals = alpha[ix, iy, iz]
            s_vals = speed_3d[ix, iy, iz]

            rgba_pts = speed_cmap(norm_spd(s_vals))
            span_sz = max(1.0, style.point_size_max - style.point_size_min)
            sizes = np.clip(
                style.point_size_min + span_sz * np.sqrt(a_vals),
                style.point_size_min,
                style.point_size_max,
            )
            edge_c = style.water_edge_color if style.water_edge_highlight else "none"
            edge_lw = style.water_edge_linewidth if style.water_edge_highlight else 0.0
            water_scatter_3d = ax3d.scatter(
                wx,
                wy,
                wz,
                c=rgba_pts,
                alpha=style.water_scatter_alpha,
                s=sizes,
                edgecolors=edge_c,
                linewidths=edge_lw,
            )

        sink_color = style.sink_on_color if sink_active else style.sink_off_color
        sink_scatter.set_facecolor(sink_color)

        # --- Update Panel 2: High-Visibility 2D X-Z Water + Speed Map ---
        # Project water fraction and water-weighted speed along Y
        water_max_xz = np.max(alpha, axis=1).T
        water_mid_xz = alpha[:, mid_j, :].T
        water_xz = 0.70 * water_max_xz + 0.30 * water_mid_xz

        # Speed at the maximum-water Y index + centerline Y slice (avoids per-frame meshgrid alloc)
        idx_max_y = np.argmax(alpha, axis=1)
        speed_at_max_w = np.take_along_axis(speed_3d, idx_max_y[:, np.newaxis, :], axis=1)[:, 0, :].T
        speed_mid_xz = speed_3d[:, mid_j, :].T
        speed_xz = np.where(water_mid_xz > cfg.alpha_threshold, 0.55 * speed_at_max_w + 0.45 * speed_mid_xz, speed_at_max_w)

        # Map speed to high-visibility RGB only where water is present; keep dry air dark!
        has_water_2d = water_xz >= (cfg.alpha_threshold * 0.65)
        mapped_rgba = speed_cmap(norm_spd(speed_xz))[..., :3].astype(np.float32)

        # Boost visibility so even thin water sheets have >= 78% brightness against the dark background
        water_vis_weight = np.where(
            has_water_2d,
            np.clip(0.78 + 0.22 * np.sqrt(np.clip(water_xz / 0.25, 0.0, 1.0)), 0.78, 1.0),
            0.0,
        )[..., np.newaxis]

        frame_rgb = air_rgb * (1.0 - water_vis_weight) + mapped_rgba * water_vis_weight
        im_speed_xz.set_data(np.clip(frame_rgb, 0.0, 1.0))

        # Remove previous frame's water contour (supports both Matplotlib >=3.8 and older versions)
        for coll in contour_artist_holder:
            try:
                coll.remove()
            except Exception:
                for sub_c in getattr(coll, "collections", []):
                    try:
                        sub_c.remove()
                    except Exception:
                        pass
        contour_artist_holder.clear()

        if style.show_water_contour and np.any(has_water_2d) and not np.all(has_water_2d):
            try:
                cs = ax2d.contour(
                    xx_2d,
                    zz_2d,
                    water_xz,
                    levels=[cfg.alpha_threshold * 0.85],
                    colors=[style.water_contour_color],
                    linewidths=[style.water_contour_linewidth],
                    alpha=0.85,
                )
                contour_artist_holder.append(cs)
            except Exception:
                pass

        # --- Update Panel 3: Flow Rate & Mean Water Speed Curves ---
        t_slice = times_s[: idx + 1]
        line_inst.set_data(t_slice, inst_rates[: idx + 1])
        line_avg.set_data(t_slice, avg_rates[: idx + 1])
        line_sink.set_data(t_slice, sink_rates[: idx + 1])
        if line_spd is not None:
            line_spd.set_data(t_slice, mean_speeds_mm_s[: idx + 1])

        legend_texts = plot_legend.get_texts()
        legend_texts[0].set_text(f"Inst. Outflow: {inst_rates[idx]:.2f} mL/s")
        legend_texts[1].set_text(f"Avg Outflow: {avg_rates[idx]:.2f} mL/s")
        legend_texts[2].set_text(f"Sink Inflow: {sink_rates[idx]:.1f} mL/s")
        if len(legend_texts) >= 4:
            legend_texts[3].set_text(f"Mean Speed: {mean_spd:.0f} mm/s")

        suptitle_text.set_text(
            f"3D Navier-Stokes [Water Speed Renderer]  |  Mean Speed: {mean_spd:.0f} mm/s (Peak: {max_spd:.0f} mm/s)  |  "
            f"Injected: {inj_ml:.2f} mL  |  In Box: {in_box_ml:.2f} mL  |  Outflow: {cum_ml:.2f} mL"
        )

        out_png = renders_dir / f"{filename_prefix}{idx:05d}.png"
        _buf = io.BytesIO()
        fig.savefig(_buf, format="png", facecolor=fig.get_facecolor())
        write_bytes_atomic(out_png, _buf.getvalue())

        dt_f = time.perf_counter() - t_r0
        ema_render_s = dt_f if ema_render_s is None else (0.25 * dt_f + 0.75 * ema_render_s)
        if logger is not None and (idx == 0 or (idx + 1) % log_step == 0 or idx + 1 == num_frames):
            rem_s = ema_render_s * (num_frames - (idx + 1))
            fin_dt = datetime.now() + timedelta(seconds=rem_s)
            logger.info(
                f"[Speed Renderer] Frame {idx + 1:03d}/{num_frames:03d} | "
                f"ETA: {rem_s:5.1f}s (Finish @ {fin_dt.strftime('%H:%M:%S')})"
            )
    finally:
        plt.close(fig)
    return num_frames


# ==============================================================================
# 5. Frame-Independent Persistent Renderer (for Distributed HPC & Multi-Core)
# ==============================================================================

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def write_bytes_atomic(target_path: Path, data: bytes) -> None:
    """Atomically write bytes to `target_path` via a thread-safe temp file + `os.replace`."""
    tmp_path = target_path.parent / f".tmp_{target_path.name}.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def precompute_render_speed_series(
    frame_files: List[Path],
    metadata: Dict[str, Any],
    stl_solid_mask: np.ndarray,
    times_s: List[float],
    decode_alpha_fn: Callable[[Any], np.ndarray],
    cfg: RendererConfig,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Fast pre-scan across saved frames to compute consistent per-frame
    `(mean_speeds_mm_s, max_speeds_mm_s, norm_vmax_list)` so ANY frame `idx`
    can be rendered independently on any cluster node or local worker process
    with identical Panel 3 telemetry curves and colorbar scales.
    """
    style = cfg.speed
    mean_list: List[float] = []
    max_list: List[float] = []
    norm_vmax_list: List[float] = []
    running_vmax = float(style.auto_vmax_floor_mm_s)
    vmin_spd = max(0.0, float(style.vmin_mm_s))
    prev_alpha: Optional[np.ndarray] = None

    for idx, fp in enumerate(frame_files):
        dt_frame = (
            max(1e-4, times_s[idx] - times_s[idx - 1])
            if idx > 0
            else (times_s[0] if times_s and times_s[0] > 0 else 0.015)
        )
        with np.load(fp) as data:
            alpha = decode_alpha_fn(data)
            speed_3d = extract_or_estimate_water_speed_3d(
                data=data,
                alpha=alpha,
                metadata=metadata,
                stl_solid_mask=stl_solid_mask,
                prev_alpha=prev_alpha,
                dt_frame=dt_frame,
            )
        prev_alpha = alpha

        wat_mask = alpha > cfg.alpha_threshold
        if np.any(wat_mask):
            ws = speed_3d[wat_mask]
            m_spd = float(np.mean(ws))
            p98 = float(np.percentile(ws, 98.0))
            mx_spd = float(np.max(ws))
        else:
            m_spd = 0.0
            p98 = 0.0
            mx_spd = 0.0

        mean_list.append(m_spd)
        max_list.append(mx_spd)

        if style.auto_scale_speed:
            target_vmax = min(
                float(style.vmax_mm_s),
                max(float(style.auto_vmax_floor_mm_s), p98 * 1.15),
            )
            running_vmax = 0.80 * running_vmax + 0.20 * target_vmax
            norm_vmax_list.append(max(vmin_spd + 50.0, running_vmax))
        else:
            norm_vmax_list.append(max(vmin_spd + 50.0, float(style.vmax_mm_s)))

    return mean_list, max_list, norm_vmax_list


class PersistentFrameRenderer:
    """
    Reusable in-memory 3-panel Matplotlib renderer (`"speed"` or `"classic"`) that
    builds the 3D STL mesh, axes, and layout ONCE and renders any arbitrary frame `idx`
    directly to an in-memory PNG `bytes` buffer (`io.BytesIO`, zero disk I/O).

    Used by:
      1. Diskless HPC Cluster Clients (`client/client.py`) receiving `RENDER_FRAME` over TCP
      2. HPC Host local render worker & Multi-Core Parallel Local Rendering
    """

    def __init__(
        self,
        metadata: Dict[str, Any],
        stl_solid_mask: np.ndarray,
        centered_triangles_mm: np.ndarray,
        times_s: List[float],
        inst_rates: List[float],
        avg_rates: List[float],
        sink_rates: List[float],
        mean_speeds_mm_s: List[float],
        cfg: RendererConfig,
        mode: str = "speed",
    ):
        self.metadata = metadata
        self.stl_solid_mask = stl_solid_mask
        self.centered_triangles_mm = centered_triangles_mm
        self.times_s = times_s
        self.inst_rates = inst_rates
        self.avg_rates = avg_rates
        self.sink_rates = sink_rates
        self.mean_speeds_mm_s = mean_speeds_mm_s
        self.cfg = cfg
        self.mode = "classic" if str(mode).strip().lower() == "classic" else "speed"

        dom = metadata["domain_mm"]
        self.lx, self.ly, self.lz = float(dom["x_mm"]), float(dom["y_mm"]), float(dom["z_mm"])
        self.dx, self.dy, self.dz = float(dom["dx_mm"]), float(dom["dy_mm"]), float(dom["dz_mm"])
        self.nx, self.ny, self.nz = (int(x) for x in metadata["grid_shape"])
        self.near_floor_mm = float(metadata.get("near_floor_height_mm", 22.0))
        self.mid_j = self.ny // 2

        slice_stl_mid = stl_solid_mask[:, self.mid_j, :].T
        proj_stl_all_y = np.max(stl_solid_mask, axis=1).T
        extent = [0, self.lx, 0, self.lz]

        self.water_scatter_3d: Any = None
        self.contour_holder: List[Any] = []
        self.cbar: Any = None
        self.sm: Any = None
        self.norm_spd: Any = None
        self.ax_spd: Any = None
        self.line_spd: Any = None

        if self.mode == "speed":
            style = cfg.speed
            self.style_speed = style
            self.speed_cmap = LinearSegmentedColormap.from_list(
                "high_vis_water_speed", style.speed_cmap_colors
            )
            self.air_rgb = np.array(to_rgb(style.empty_air_color), dtype=np.float32)
            vmin_spd = max(0.0, float(style.vmin_mm_s))
            vmax_spd = max(vmin_spd + 50.0, float(style.vmax_mm_s))
            self.norm_spd = Normalize(vmin=vmin_spd, vmax=vmax_spd)

            self.fig = plt.figure(figsize=cfg.figure_size, dpi=cfg.dpi, facecolor=style.background_color)
            self.fig.subplots_adjust(left=0.04, right=0.95, bottom=0.11, top=0.86, wspace=0.31)

            self.ax3d = self.fig.add_subplot(1, 3, 1, projection="3d", facecolor=style.background_color)
            self.ax3d.zaxis._axinfo["juggled"] = (1, 2, 0)
            self.ax3d.xaxis.set_pane_color((0.07, 0.10, 0.16, 0.96))
            self.ax3d.yaxis.set_pane_color((0.08, 0.12, 0.19, 0.96))
            self.ax3d.zaxis.set_pane_color((0.06, 0.09, 0.15, 0.96))
            self.ax3d.set_xlim(0, self.lx)
            self.ax3d.set_ylim(0, self.ly)
            self.ax3d.set_zlim(0, self.lz)
            self.ax3d.set_box_aspect((self.lx, self.ly, self.lz))
            self.ax3d.set_xlabel("X [mm]", color="#d2dae2", fontsize=8.5, labelpad=4)
            self.ax3d.set_ylabel("Y [mm]", color="#d2dae2", fontsize=8.5, labelpad=4)
            self.ax3d.set_zlabel("Z [mm]", color="#d2dae2", fontsize=8.5, labelpad=4)
            self.ax3d.tick_params(colors="#95afc0", labelsize=7.5)
            self.title_3d = self.ax3d.set_title("", color="#ffffff", fontsize=10.2, fontweight="bold", pad=10)

            n_tris = len(centered_triangles_mm)
            if n_tris > 0:
                if n_tris > cfg.max_stl_triangles:
                    stride = max(1, n_tris // cfg.max_stl_triangles)
                    display_tris = centered_triangles_mm[::stride]
                    edge_col, lw = "none", 0.0
                else:
                    display_tris = centered_triangles_mm
                    edge_col, lw = style.stl_edge_color, 0.45
                self.ax3d.add_collection3d(
                    Poly3DCollection(
                        display_tris,
                        facecolors=style.stl_face_color,
                        edgecolors=edge_col,
                        linewidths=lw,
                        alpha=style.stl_alpha,
                        zsort="average",
                    )
                )

            sink_pos = metadata["permanent_sink"]["position_mm"]
            self.sink_scatter = self.ax3d.scatter(
                [sink_pos[0]], [sink_pos[1]], [sink_pos[2]],
                c=style.sink_on_color, s=85, marker="v", edgecolors="#ffffff", linewidths=0.6,
            )
            self.ax3d.view_init(elev=cfg.camera_elev, azim=cfg.camera_azim)

            self.ax2d = self.fig.add_subplot(1, 3, 2, facecolor=style.panel_bg_color)
            init_rgb = np.broadcast_to(self.air_rgb, (self.nz, self.nx, 3)).copy()
            self.im_2d = self.ax2d.imshow(
                init_rgb, origin="lower", extent=extent, aspect="auto", interpolation="bilinear"
            )
            stl_rgba = np.zeros((self.nz, self.nx, 4), dtype=np.float32)
            stl_rgba[(proj_stl_all_y > 0) & (slice_stl_mid == 0)] = style.stl_slice_offcenter_rgba
            stl_rgba[slice_stl_mid > 0] = style.stl_slice_center_rgba
            self.ax2d.imshow(stl_rgba, origin="lower", extent=extent, aspect="auto")

            mid_cmap_color = style.speed_cmap_colors[len(style.speed_cmap_colors) // 2]
            handles = [
                Patch(facecolor=style.speed_cmap_colors[0], edgecolor="#ffffff", label="Slow Water (Cyan)"),
                Patch(facecolor=mid_cmap_color, edgecolor="#ffffff", label="Med Speed (Yellow)"),
                Patch(facecolor=style.speed_cmap_colors[-1], edgecolor="#ffffff", label="Fast Jet (Red)"),
                Patch(facecolor=tuple(style.stl_slice_center_rgba), label="STL Solid"),
            ]
            if style.show_near_floor_line:
                handles.append(
                    self.ax2d.axhline(
                        self.near_floor_mm,
                        color=style.near_floor_line_color,
                        linestyle="--",
                        linewidth=1.2,
                        label=f"Near-Floor (≤{self.near_floor_mm:.0f} mm)",
                    )
                )
            self.ax2d.set_title("X-Z Water Location & Speed Map [mm/s]", color="#ffffff", fontsize=10.2, fontweight="bold", pad=10)
            self.ax2d.set_xlabel("X [mm]", color="#d2dae2", fontsize=9)
            self.ax2d.set_ylabel("Z [mm] (Gravity ↓)", color="#d2dae2", fontsize=9, labelpad=6)
            self.ax2d.tick_params(colors="#95afc0", labelsize=8)
            self.ax2d.legend(handles=handles, loc="upper right", fontsize=6.9, facecolor="#141c2b", edgecolor="#2f3640", labelcolor="white")

            self.sm = ScalarMappable(norm=self.norm_spd, cmap=self.speed_cmap)
            self.sm.set_array([])
            if style.show_colorbar:
                self.cbar = self.fig.colorbar(self.sm, ax=self.ax2d, fraction=0.046, pad=0.03)
                self.cbar.set_label("Water Speed |V| [mm/s]", color="#f5f6fa", fontsize=8.5)
                self.cbar.ax.tick_params(colors="#c8d6e5", labelsize=7.5)
                self.cbar.outline.set_edgecolor("#3d4852")

            x_c = (np.arange(self.nx, dtype=np.float32) + 0.5) * self.dx
            z_c = (np.arange(self.nz, dtype=np.float32) + 0.5) * self.dz
            self.xx_2d, self.zz_2d = np.meshgrid(x_c, z_c)

            self.ax_plot = self.fig.add_subplot(1, 3, 3, facecolor=style.panel_bg_color)
            (self.line_inst,) = self.ax_plot.plot([], [], color=style.inst_outflow_color, linewidth=2.0, label="Inst. Outflow")
            (self.line_avg,) = self.ax_plot.plot([], [], color=style.avg_outflow_color, linewidth=2.0, linestyle="--", label="Avg Outflow")
            (self.line_sink,) = self.ax_plot.plot([], [], color=style.sink_inflow_color, linewidth=1.4, linestyle=":", label="Sink Inflow")
            self.ax_plot.set_xlim(0.0, max(times_s[-1] if times_s else 0.05, 0.05))
            self.ax_plot.set_ylim(0.0, max(max(inst_rates + sink_rates, default=10.0) * 1.18, 5.0))
            self.ax_plot.set_title("Outflow Rate [mL/s] & Mean Water Speed [mm/s]", color="#ffffff", fontsize=10.2, fontweight="bold", pad=10)
            self.ax_plot.set_xlabel("Simulation Time [s]", color="#d2dae2", fontsize=9)
            self.ax_plot.set_ylabel("Volumetric Flow Rate [mL/s]", color="#d2dae2", fontsize=9)
            self.ax_plot.tick_params(colors="#95afc0", labelsize=8)
            self.ax_plot.grid(True, color="#253042", linestyle="--", linewidth=0.6)

            leg_lines = [self.line_inst, self.line_avg, self.line_sink]
            leg_labels = ["Instantaneous Outflow", "Average Outflow", "Sink Inflow"]
            if style.show_speed_telemetry:
                self.ax_spd = self.ax_plot.twinx()
                (self.line_spd,) = self.ax_spd.plot([], [], color=style.speed_curve_color, linewidth=1.6, alpha=0.90)
                self.ax_spd.set_ylim(0.0, vmax_spd * 1.05)
                self.ax_spd.set_ylabel("Mean Water Speed [mm/s]", color=style.speed_curve_color, fontsize=8.5)
                self.ax_spd.tick_params(axis="y", colors=style.speed_curve_color, labelsize=7.5)
                leg_lines.append(self.line_spd)
                leg_labels.append("Mean Water Speed")

            self.plot_legend = self.ax_plot.legend(
                leg_lines, leg_labels, loc="upper left", fontsize=7.5,
                facecolor="#141c2b", edgecolor="#2f3640", labelcolor="white",
            )
            self.suptitle = self.fig.suptitle("", color="#ffffff", fontsize=10.5, fontweight="bold", y=0.97)
        else:
            style = cfg.classic
            self.style_classic = style
            water_cmap = LinearSegmentedColormap.from_list("classic_water", style.xz_cmap_colors)
            self.fig = plt.figure(figsize=cfg.figure_size, dpi=cfg.dpi, facecolor=style.background_color)
            self.fig.subplots_adjust(left=0.05, right=0.98, bottom=0.11, top=0.86, wspace=0.28)

            self.ax3d = self.fig.add_subplot(1, 3, 1, projection="3d", facecolor=style.background_color)
            self.ax3d.zaxis._axinfo["juggled"] = (1, 2, 0)
            self.ax3d.xaxis.set_pane_color((0.10, 0.14, 0.21, 0.95))
            self.ax3d.yaxis.set_pane_color((0.12, 0.16, 0.24, 0.95))
            self.ax3d.zaxis.set_pane_color((0.09, 0.12, 0.19, 0.95))
            self.ax3d.set_xlim(0, self.lx)
            self.ax3d.set_ylim(0, self.ly)
            self.ax3d.set_zlim(0, self.lz)
            self.ax3d.set_box_aspect((self.lx, self.ly, self.lz))
            self.ax3d.set_xlabel("X [mm]", color="#c8d6e5", fontsize=8.5, labelpad=4)
            self.ax3d.set_ylabel("Y [mm]", color="#c8d6e5", fontsize=8.5, labelpad=4)
            self.ax3d.set_zlabel("Z [mm]", color="#c8d6e5", fontsize=8.5, labelpad=4)
            self.ax3d.tick_params(colors="#95afc0", labelsize=7.5)
            self.title_3d = self.ax3d.set_title("", color="#f5f6fa", fontsize=10.5, fontweight="bold", pad=10)

            n_tris = len(centered_triangles_mm)
            if n_tris > 0:
                if n_tris > cfg.max_stl_triangles:
                    stride = max(1, n_tris // cfg.max_stl_triangles)
                    display_tris = centered_triangles_mm[::stride]
                    edge_col, lw = "none", 0.0
                else:
                    display_tris = centered_triangles_mm
                    edge_col, lw = style.stl_edge_color, 0.65
                self.ax3d.add_collection3d(
                    Poly3DCollection(
                        display_tris,
                        facecolors=style.stl_face_color,
                        edgecolors=edge_col,
                        linewidths=lw,
                        alpha=style.stl_alpha if n_tris <= cfg.max_stl_triangles else style.stl_alpha * 0.75,
                        zsort="average",
                    )
                )

            sink_pos = metadata["permanent_sink"]["position_mm"]
            self.sink_scatter = self.ax3d.scatter(
                [sink_pos[0]], [sink_pos[1]], [sink_pos[2]], c=style.sink_on_color, s=75, marker="v"
            )
            self.ax3d.view_init(elev=cfg.camera_elev, azim=cfg.camera_azim)

            self.ax2d = self.fig.add_subplot(1, 3, 2, facecolor=style.panel_bg_color)
            self.im_2d = self.ax2d.imshow(
                np.zeros((self.nz, self.nx), dtype=np.float32),
                origin="lower", extent=extent, cmap=water_cmap, vmin=0.0, vmax=0.25, aspect="auto",
            )
            stl_rgba = np.zeros((self.nz, self.nx, 4), dtype=np.float32)
            stl_rgba[(proj_stl_all_y > 0) & (slice_stl_mid == 0)] = style.stl_slice_offcenter_rgba
            stl_rgba[slice_stl_mid > 0] = style.stl_slice_center_rgba
            self.ax2d.imshow(stl_rgba, origin="lower", extent=extent, aspect="auto")

            handles = [
                Patch(facecolor=tuple(style.stl_slice_center_rgba), label="STL @ Y=Center"),
                Patch(facecolor=tuple(style.stl_slice_offcenter_rgba), label="STL Off-Center"),
            ]
            if style.show_near_floor_line:
                handles.append(
                    self.ax2d.axhline(
                        self.near_floor_mm, color=style.near_floor_line_color, linestyle="--", linewidth=1.3,
                        label=f"Near-Floor Zone (≤{self.near_floor_mm:.0f} mm)",
                    )
                )
            self.ax2d.set_title("X-Z Profile (Water Volume Fraction)", color="#f5f6fa", fontsize=10.5, fontweight="bold", pad=10)
            self.ax2d.set_xlabel("X [mm]", color="#c8d6e5", fontsize=9)
            self.ax2d.set_ylabel("Z [mm] (Gravity ↓)", color="#c8d6e5", fontsize=9, labelpad=6)
            self.ax2d.tick_params(colors="#95afc0", labelsize=8)
            self.ax2d.legend(handles=handles, loc="upper right", fontsize=7.2, facecolor="#1e272e", labelcolor="white")

            self.ax_plot = self.fig.add_subplot(1, 3, 3, facecolor=style.panel_bg_color)
            (self.line_inst,) = self.ax_plot.plot([], [], color=style.inst_outflow_color, linewidth=2.0, label="Instantaneous Outflow")
            (self.line_avg,) = self.ax_plot.plot([], [], color=style.avg_outflow_color, linewidth=2.0, linestyle="--", label="Average Outflow")
            (self.line_sink,) = self.ax_plot.plot([], [], color=style.sink_inflow_color, linewidth=1.3, linestyle=":", label="Sink Inflow")
            self.ax_plot.set_xlim(0.0, max(times_s[-1] if times_s else 0.05, 0.05))
            self.ax_plot.set_ylim(0.0, max(max(inst_rates + sink_rates, default=10.0) * 1.15, 5.0))
            self.ax_plot.set_title("Floor & Near-Floor Water Outflow Rate (mL/s)", color="#f5f6fa", fontsize=10.5, fontweight="bold", pad=10)
            self.ax_plot.set_xlabel("Simulation Time [s]", color="#c8d6e5", fontsize=9)
            self.ax_plot.set_ylabel("Volumetric Flow Rate [mL/s]", color="#c8d6e5", fontsize=9)
            self.ax_plot.tick_params(colors="#95afc0", labelsize=8)
            self.ax_plot.grid(True, color="#2f3640", linestyle="--", linewidth=0.6)
            self.plot_legend = self.ax_plot.legend(loc="upper left", fontsize=8, facecolor="#1e272e", labelcolor="white")
            self.suptitle = self.fig.suptitle("", color="#dfe6e9", fontsize=10.5, y=0.97)

    def render_frame_to_png_bytes(
        self,
        idx: int,
        f_num: int,
        alpha: np.ndarray,
        speed_3d: Optional[np.ndarray],
        sink_active: bool,
        cum_ml: float,
        in_box_ml: float,
        inj_ml: float,
        mean_spd: float = 0.0,
        max_spd: float = 0.0,
        norm_vmax: float = 1200.0,
    ) -> bytes:
        """Render frame `idx` into an in-memory PNG `bytes` object (zero disk I/O)."""
        t_cur = self.times_s[idx]

        if self.water_scatter_3d is not None:
            self.water_scatter_3d.remove()
            self.water_scatter_3d = None

        wat_mask = alpha > self.cfg.alpha_threshold
        wat_idx = np.argwhere(wat_mask)
        if len(wat_idx) > self.cfg.max_scatter_points:
            wat_idx = wat_idx[:: max(1, len(wat_idx) // self.cfg.max_scatter_points)]

        if self.mode == "speed":
            style = self.style_speed
            if speed_3d is None:
                speed_3d = np.zeros_like(alpha, dtype=np.float32)

            self.norm_spd.vmin = max(0.0, float(style.vmin_mm_s))
            self.norm_spd.vmax = max(self.norm_spd.vmin + 50.0, float(norm_vmax))
            if self.cbar is not None:
                self.sm.set_clim(self.norm_spd.vmin, self.norm_spd.vmax)
            if self.ax_spd is not None:
                self.ax_spd.set_ylim(0.0, max(self.norm_spd.vmax * 1.05, mean_spd * 1.35))

            self.title_3d.set_text(
                f"3D Water Speed View ({self.lx:.0f}×{self.ly:.0f}×{self.lz:.0f} mm)\n"
                f"t = {t_cur:.3f} s (Frame {f_num}) | Peak |V| = {max_spd:.0f} mm/s"
            )

            if len(wat_idx) > 0:
                ix, iy, iz = wat_idx[:, 0], wat_idx[:, 1], wat_idx[:, 2]
                wx = (ix + 0.5) * self.dx
                wy = (iy + 0.5) * self.dy
                wz = (iz + 0.5) * self.dz
                a_vals = alpha[ix, iy, iz]
                s_vals = speed_3d[ix, iy, iz]
                rgba_pts = self.speed_cmap(self.norm_spd(s_vals))
                span_sz = max(1.0, style.point_size_max - style.point_size_min)
                sizes = np.clip(style.point_size_min + span_sz * np.sqrt(a_vals), style.point_size_min, style.point_size_max)
                edge_c = style.water_edge_color if style.water_edge_highlight else "none"
                edge_lw = style.water_edge_linewidth if style.water_edge_highlight else 0.0
                self.water_scatter_3d = self.ax3d.scatter(
                    wx, wy, wz, c=rgba_pts, alpha=style.water_scatter_alpha,
                    s=sizes, edgecolors=edge_c, linewidths=edge_lw,
                )

            self.sink_scatter.set_facecolor(style.sink_on_color if sink_active else style.sink_off_color)

            water_max_xz = np.max(alpha, axis=1).T
            water_mid_xz = alpha[:, self.mid_j, :].T
            water_xz = 0.70 * water_max_xz + 0.30 * water_mid_xz

            idx_max_y = np.argmax(alpha, axis=1)
            speed_at_max_w = np.take_along_axis(speed_3d, idx_max_y[:, np.newaxis, :], axis=1)[:, 0, :].T
            speed_mid_xz = speed_3d[:, self.mid_j, :].T
            speed_xz = np.where(water_mid_xz > self.cfg.alpha_threshold, 0.55 * speed_at_max_w + 0.45 * speed_mid_xz, speed_at_max_w)

            has_water_2d = water_xz >= (self.cfg.alpha_threshold * 0.65)
            mapped_rgba = self.speed_cmap(self.norm_spd(speed_xz))[..., :3].astype(np.float32)
            water_vis_weight = np.where(
                has_water_2d,
                np.clip(0.78 + 0.22 * np.sqrt(np.clip(water_xz / 0.25, 0.0, 1.0)), 0.78, 1.0),
                0.0,
            )[..., np.newaxis]
            frame_rgb = self.air_rgb * (1.0 - water_vis_weight) + mapped_rgba * water_vis_weight
            self.im_2d.set_data(np.clip(frame_rgb, 0.0, 1.0))

            for coll in self.contour_holder:
                try:
                    coll.remove()
                except Exception:
                    for sub_c in getattr(coll, "collections", []):
                        try:
                            sub_c.remove()
                        except Exception:
                            pass
            self.contour_holder.clear()
            if style.show_water_contour and np.any(has_water_2d) and not np.all(has_water_2d):
                try:
                    cs = self.ax2d.contour(
                        self.xx_2d, self.zz_2d, water_xz,
                        levels=[self.cfg.alpha_threshold * 0.85],
                        colors=[style.water_contour_color],
                        linewidths=[style.water_contour_linewidth],
                        alpha=0.85,
                    )
                    self.contour_holder.append(cs)
                except Exception:
                    pass

            t_slice = self.times_s[: idx + 1]
            self.line_inst.set_data(t_slice, self.inst_rates[: idx + 1])
            self.line_avg.set_data(t_slice, self.avg_rates[: idx + 1])
            self.line_sink.set_data(t_slice, self.sink_rates[: idx + 1])
            if self.line_spd is not None:
                self.line_spd.set_data(t_slice, self.mean_speeds_mm_s[: idx + 1])

            legend_texts = self.plot_legend.get_texts()
            legend_texts[0].set_text(f"Inst. Outflow: {self.inst_rates[idx]:.2f} mL/s")
            legend_texts[1].set_text(f"Avg Outflow: {self.avg_rates[idx]:.2f} mL/s")
            legend_texts[2].set_text(f"Sink Inflow: {self.sink_rates[idx]:.1f} mL/s")
            if len(legend_texts) >= 4:
                legend_texts[3].set_text(f"Mean Speed: {mean_spd:.0f} mm/s")

            self.suptitle.set_text(
                f"3D Navier-Stokes [Water Speed Renderer]  |  Mean Speed: {mean_spd:.0f} mm/s (Peak: {max_spd:.0f} mm/s)  |  "
                f"Injected: {inj_ml:.2f} mL  |  In Box: {in_box_ml:.2f} mL  |  Outflow: {cum_ml:.2f} mL"
            )
        else:
            style = self.style_classic
            self.title_3d.set_text(
                f"3D Domain ({self.lx:.0f}×{self.ly:.0f}×{self.lz:.0f} mm)\nt = {t_cur:.3f} s (Frame {f_num})"
            )
            if len(wat_idx) > 0:
                wx = (wat_idx[:, 0] + 0.5) * self.dx
                wy = (wat_idx[:, 1] + 0.5) * self.dy
                wz = (wat_idx[:, 2] + 0.5) * self.dz
                a_vals = alpha[wat_idx[:, 0], wat_idx[:, 1], wat_idx[:, 2]]
                colors = np.where(wz <= self.near_floor_mm, style.water_color_near_floor, style.water_color_upper)
                span_sz = max(1.0, style.point_size_max - style.point_size_min)
                sizes = np.clip(style.point_size_min + span_sz * np.sqrt(a_vals), style.point_size_min, style.point_size_max)
                self.water_scatter_3d = self.ax3d.scatter(
                    wx, wy, wz, c=colors, alpha=style.water_scatter_alpha, s=sizes, edgecolors="none"
                )

            self.sink_scatter.set_color(style.sink_on_color if sink_active else style.sink_off_color)
            water_xz = 0.65 * np.max(alpha, axis=1).T + 0.35 * alpha[:, self.mid_j, :].T
            vmax_xz = max(style.xz_vmax_min, float(np.max(water_xz)) * 0.85)
            self.im_2d.set_data(water_xz)
            self.im_2d.set_clim(0.0, vmax_xz)

            t_slice = self.times_s[: idx + 1]
            self.line_inst.set_data(t_slice, self.inst_rates[: idx + 1])
            self.line_avg.set_data(t_slice, self.avg_rates[: idx + 1])
            self.line_sink.set_data(t_slice, self.sink_rates[: idx + 1])

            legend_texts = self.plot_legend.get_texts()
            legend_texts[0].set_text(f"Instantaneous Outflow: {self.inst_rates[idx]:.2f} mL/s")
            legend_texts[1].set_text(f"Average Outflow: {self.avg_rates[idx]:.2f} mL/s")
            legend_texts[2].set_text(f"Sink Inflow: {self.sink_rates[idx]:.1f} mL/s")

            self.suptitle.set_text(
                f"3D Navier-Stokes [Classic Renderer] (Air & Water @ 30°C)  |  "
                f"Sink Injected: {inj_ml:.2f} mL  |  In Box: {in_box_ml:.2f} mL  |  "
                f"Cumulative Outflow: {cum_ml:.2f} mL"
            )

        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", facecolor=self.fig.get_facecolor())
        return buf.getvalue()

    def close(self) -> None:
        plt.close(self.fig)


# ==============================================================================
# 6. Multi-Core Parallel Local Rendering (`ProcessPoolExecutor`)
# ==============================================================================

def _resolve_parallel_workers(cfg: RendererConfig) -> int:
    req = int(getattr(cfg, "parallel_render_workers", 0))
    if req == 1:
        return 1
    cpu_cnt = os.cpu_count() or 1
    if req <= 0:
        return max(1, min(cpu_cnt, max(1, cpu_cnt - 1) if cpu_cnt > 2 else cpu_cnt))
    return max(1, min(req, cpu_cnt))


def _should_use_parallel_local(cfg: RendererConfig, num_frames: int) -> bool:
    return num_frames >= 8 and _resolve_parallel_workers(cfg) > 1


def _decode_alpha_standalone(data: Any) -> np.ndarray:
    """Decode `alpha` into float32 in [0.0, 1.0], properly dequantizing uint8 [0..255] archives."""
    keys = data.files if hasattr(data, "files") else data
    raw = data["alpha_u8"] if "alpha_u8" in keys else data["alpha"]
    if raw.dtype == np.uint8:
        return raw.astype(np.float32) * (1.0 / 255.0)
    return raw.astype(np.float32)


def _parallel_render_chunk_worker(payload: Dict[str, Any]) -> int:
    """Worker process: initializes one PersistentFrameRenderer and renders its assigned frame indices."""
    mode = payload["mode"]
    frame_paths = [Path(p) for p in payload["frame_paths"]]
    indices = payload["indices"]
    renders_dir = Path(payload["renders_dir"])
    filename_prefix = payload["filename_prefix"]
    metadata = payload["metadata"]
    stl_solid_mask = payload["stl_solid_mask"]
    centered_triangles_mm = payload["centered_triangles_mm"]
    times_s = payload["times_s"]
    inst_rates = payload["inst_rates"]
    avg_rates = payload["avg_rates"]
    sink_rates = payload["sink_rates"]
    mean_speeds = payload["mean_speeds"]
    max_speeds = payload["max_speeds"]
    norm_vmax_list = payload["norm_vmax_list"]
    cfg = RendererConfig.from_dict(payload["cfg_dict"])

    renderer = PersistentFrameRenderer(
        metadata=metadata,
        stl_solid_mask=stl_solid_mask,
        centered_triangles_mm=centered_triangles_mm,
        times_s=times_s,
        inst_rates=inst_rates,
        avg_rates=avg_rates,
        sink_rates=sink_rates,
        mean_speeds_mm_s=mean_speeds,
        cfg=cfg,
        mode=mode,
    )
    rendered = 0
    cached_prev_idx = -1
    cached_prev_alpha: Optional[np.ndarray] = None
    try:
        for idx in indices:
            dt_frame = (
                max(1e-4, times_s[idx] - times_s[idx - 1])
                if idx > 0
                else (times_s[0] if times_s and times_s[0] > 0 else 0.015)
            )
            with np.load(frame_paths[idx]) as data:
                f_num = int(data["frame_index"])
                alpha = _decode_alpha_standalone(data)
                sink_active = bool(data["sink_active"])
                cum_ml = float(data["cumulative_outflow_ml"])
                in_box_ml = float(data["water_in_box_ml"])
                inj_ml = float(data["sink_injected_total_ml"])
                speed_3d = None
                if mode == "speed":
                    # Only load previous frame when archive has neither `speed` nor `(u, v, w)`
                    prev_alpha = None
                    files_set = set(data.files)
                    needs_prev = (
                        idx > 0
                        and "speed" not in files_set
                        and not {"u", "v", "w"}.issubset(files_set)
                    )
                    if needs_prev:
                        if cached_prev_idx == idx - 1 and cached_prev_alpha is not None:
                            prev_alpha = cached_prev_alpha
                        else:
                            with np.load(frame_paths[idx - 1]) as pdata:
                                prev_alpha = _decode_alpha_standalone(pdata)
                    speed_3d = extract_or_estimate_water_speed_3d(
                        data=data,
                        alpha=alpha,
                        metadata=metadata,
                        stl_solid_mask=stl_solid_mask,
                        prev_alpha=prev_alpha,
                        dt_frame=dt_frame,
                    )
                    cached_prev_idx = idx
                    cached_prev_alpha = alpha

            png_bytes = renderer.render_frame_to_png_bytes(
                idx=idx,
                f_num=f_num,
                alpha=alpha,
                speed_3d=speed_3d,
                sink_active=sink_active,
                cum_ml=cum_ml,
                in_box_ml=in_box_ml,
                inj_ml=inj_ml,
                mean_spd=mean_speeds[idx] if idx < len(mean_speeds) else 0.0,
                max_spd=max_speeds[idx] if idx < len(max_speeds) else 0.0,
                norm_vmax=norm_vmax_list[idx] if idx < len(norm_vmax_list) else 1200.0,
            )
            out_png = renders_dir / f"{filename_prefix}{idx:05d}.png"
            write_bytes_atomic(out_png, png_bytes)
            rendered += 1
    finally:
        renderer.close()
    return rendered


def _render_frames_parallel_local(
    mode: str,
    frame_files: List[Path],
    renders_dir: Path,
    metadata: Dict[str, Any],
    stl_solid_mask: np.ndarray,
    centered_triangles_mm: np.ndarray,
    times_s: List[float],
    inst_rates: List[float],
    avg_rates: List[float],
    sink_rates: List[float],
    decode_alpha_fn: Callable[[Any], np.ndarray],
    cfg: RendererConfig,
    logger: Any,
    filename_prefix: str = "render_",
) -> int:
    """Multi-core local rendering using ProcessPoolExecutor + PersistentFrameRenderer."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing

    num_frames = len(frame_files)
    workers = min(_resolve_parallel_workers(cfg), num_frames)
    if mode == "speed":
        mean_speeds, max_speeds, norm_vmax_list = precompute_render_speed_series(
            frame_files=frame_files,
            metadata=metadata,
            stl_solid_mask=stl_solid_mask,
            times_s=times_s,
            decode_alpha_fn=decode_alpha_fn,
            cfg=cfg,
        )
    else:
        mean_speeds = [0.0] * num_frames
        max_speeds = [0.0] * num_frames
        norm_vmax_list = [1200.0] * num_frames

    if logger is not None:
        logger.info(
            f"[Parallel Local Renderer:{mode}] Rendering {num_frames} frames across {workers} CPU worker processes..."
        )

    # Assign contiguous frame chunks per worker so legacy prev_alpha stays hot in RAM
    chunks: List[List[int]] = []
    base_sz, rem = divmod(num_frames, workers)
    cursor = 0
    for w_i in range(workers):
        sz = base_sz + (1 if w_i < rem else 0)
        if sz > 0:
            chunks.append(list(range(cursor, cursor + sz)))
            cursor += sz

    frame_path_strs = [str(p) for p in frame_files]
    cfg_dict = cfg.to_dict()
    total_rendered = 0
    t0 = time.perf_counter()

    # Use explicit 'spawn' context so child renderer workers NEVER inherit live Vulkan/wgpu
    # file descriptors or Rust threads (prevents Parent device lost & leaked POSIX semaphores).
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        futures = []
        for ch in chunks:
            if not ch:
                continue
            payload = {
                "mode": mode,
                "frame_paths": frame_path_strs,
                "indices": ch,
                "renders_dir": str(renders_dir),
                "filename_prefix": filename_prefix,
                "metadata": metadata,
                "stl_solid_mask": stl_solid_mask,
                "centered_triangles_mm": centered_triangles_mm,
                "times_s": times_s,
                "inst_rates": inst_rates,
                "avg_rates": avg_rates,
                "sink_rates": sink_rates,
                "mean_speeds": mean_speeds,
                "max_speeds": max_speeds,
                "norm_vmax_list": norm_vmax_list,
                "cfg_dict": cfg_dict,
            }
            futures.append(pool.submit(_parallel_render_chunk_worker, payload))
        for fut in as_completed(futures):
            total_rendered += int(fut.result())

    if logger is not None:
        dt = max(1e-6, time.perf_counter() - t0)
        logger.info(
            f"[Parallel Local Renderer:{mode}] Completed {total_rendered}/{num_frames} frames in {dt:.2f}s ({total_rendered / dt:.2f} fps)"
        )
    return total_rendered

