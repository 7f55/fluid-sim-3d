"""
Object-Oriented 3D Two-Phase Navier-Stokes Fluid Solver (Air & Water at 30 °C)
in millimeters (mm) and milliliters per second (mL/s).

Features:
  - 3D .STL Object Receiver integration (centers object with side padding & adapts 3D grid)
  - 6-Side Box Boundary Condition selector (left, right, front, back, bottom, top:
    each can be a solid Wall or an Open border that fluid disappears into; default = none is a wall)
  - Permanent Water Sink that can be turned ON/OFF with selectable flow rate (mL/s)
  - Floor & Near-Floor Wall Outflow Meter measuring instantaneous flow rate (mL/s),
    average flow rate (mL/s), and cumulative water volume (mL) with exact VOF mass conservation
  - Hardware Acceleration via Vulkan GPU Compute, Hybrid CPU+GPU, or Multi-Core CPU Parallel
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

from accelerator import HardwareAccelerator, create_accelerator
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
    WATER_30C,
    BoxBoundaryConfig,
    FluidProperties,
    SimulationConfig3D,
    SinkConfig,
    WindMode,
)
from stl_receiver import STLObjectMetadata, STLObjectReceiver


@dataclass
class StepFlowTelemetry:
    """Snapshot of 3D simulation & flow rate metrics at a given frame/time."""
    frame_index: int
    sim_time_s: float
    sink_active: bool
    sink_target_rate_ml_s: float
    sink_injected_total_ml: float
    water_in_box_ml: float
    instantaneous_outflow_ml_s: float
    average_outflow_ml_s: float
    floor_outflow_rate_ml_s: float
    near_floor_wall_outflow_rate_ml_s: float
    cumulative_outflow_ml: float
    max_velocity_mm_s: float


class PermanentWaterSink:
    """
    Object-oriented controller for the permanent water sink (spigot/faucet) above the STL object.
    Can be turned ON or OFF at any time and configured with a volumetric flow rate in mL/s.
    """

    def __init__(self, sink_config: SinkConfig):
        self.config = sink_config
        self.cumulative_injected_ml: float = 0.0
        self.last_instantaneous_rate_ml_s: float = 0.0
        self.last_jet_w_mm_s: float = 0.0

    def turn_on(self, flow_rate_ml_s: Optional[float] = None) -> None:
        """Turn ON the permanent water sink, optionally updating its flow rate [mL/s]."""
        self.config.enabled = True
        if flow_rate_ml_s is not None:
            self.set_flow_rate(flow_rate_ml_s)

    def turn_off(self) -> None:
        """Turn OFF the permanent water sink."""
        self.config.enabled = False
        self.last_instantaneous_rate_ml_s = 0.0
        self.last_jet_w_mm_s = 0.0

    def set_flow_rate(self, flow_rate_ml_s: float) -> None:
        """Set the volumetric flow rate of the permanent water sink in [mL/s]."""
        self.config.flow_rate_ml_s = max(0.0, float(flow_rate_ml_s))

    def inject_step(
        self,
        solver: "TwoPhaseNavierStokesSolver3D",
        dt: float,
    ) -> float:
        """
        Inject water into the 3D domain if the sink is currently active.
        Returns injected volume in [mL] during `dt`.
        """
        if not self.config.is_Flowing(solver.sim_time):
            self.last_instantaneous_rate_ml_s = 0.0
            self.last_jet_w_mm_s = 0.0
            return 0.0

        sink_x_mm = self.config.rel_x * solver.config.domain_x_mm
        sink_y_mm = self.config.rel_y * solver.config.domain_y_mm
        sink_z_mm = self.config.rel_z * solver.config.domain_z_mm

        injected_ml, jet_w = inject_permanent_sink_3d_cpu(
            solver.alpha,
            solver.u,
            solver.v,
            solver.w,
            solver.solid,
            sink_x_mm,
            sink_y_mm,
            sink_z_mm,
            self.config.nozzle_radius_mm,
            self.config.flow_rate_ml_s,
            solver.config.dx,
            solver.config.dy,
            solver.config.dz,
            dt,
        )
        self.cumulative_injected_ml += injected_ml
        self.last_instantaneous_rate_ml_s = injected_ml / max(dt, 1e-9)
        self.last_jet_w_mm_s = jet_w
        return injected_ml

    def enforce_jet_and_deflection(self, solver: "TwoPhaseNavierStokesSolver3D") -> None:
        """
        Enforce nozzle stream velocity and radial impingement deflection on STL top faces
        after the pressure projection step so water flows smoothly off the STL blocks.
        """
        sink_x_mm = self.config.rel_x * solver.config.domain_x_mm
        sink_y_mm = self.config.rel_y * solver.config.domain_y_mm
        sink_z_mm = self.config.rel_z * solver.config.domain_z_mm
        enforce_sink_jet_and_surface_deflection_3d_cpu(
            solver.u,
            solver.v,
            solver.w,
            solver.alpha,
            solver.solid,
            sink_x_mm,
            sink_y_mm,
            sink_z_mm,
            self.config.nozzle_radius_mm,
            self.last_jet_w_mm_s,
            solver.config.dx,
            solver.config.dy,
            solver.config.dz,
        )


class FloorOutflowMeter:
    """
    Measures the water leaving by the floor (-Z boundary) and on the lateral walls/borders
    close to the floor (z <= near_floor_height_mm), computing:
      - Instantaneous flow rate [mL/s]
      - Average flow rate [mL/s] over elapsed simulation time
      - Cumulative water outflow volume [mL]
    """

    def __init__(self, near_floor_height_mm: float = 22.0):
        self.near_floor_height_mm = near_floor_height_mm
        self.cumulative_floor_ml: float = 0.0
        self.cumulative_near_wall_ml: float = 0.0
        self.cumulative_upper_open_ml: float = 0.0
        self.cumulative_total_ml: float = 0.0

        self.instantaneous_floor_rate_ml_s: float = 0.0
        self.instantaneous_near_wall_rate_ml_s: float = 0.0
        self.instantaneous_total_rate_ml_s: float = 0.0
        self.average_total_rate_ml_s: float = 0.0

    def record_outflow(
        self,
        floor_ml: float,
        near_wall_ml: float,
        upper_open_ml: float,
        dt: float,
        elapsed_sim_time_s: float,
    ) -> None:
        total_step_ml = floor_ml + near_wall_ml
        self.cumulative_floor_ml += floor_ml
        self.cumulative_near_wall_ml += near_wall_ml
        self.cumulative_upper_open_ml += upper_open_ml
        self.cumulative_total_ml += total_step_ml

        inv_dt = 1.0 / max(dt, 1e-9)
        self.instantaneous_floor_rate_ml_s = floor_ml * inv_dt
        self.instantaneous_near_wall_rate_ml_s = near_wall_ml * inv_dt
        self.instantaneous_total_rate_ml_s = total_step_ml * inv_dt

        if elapsed_sim_time_s > 1e-9:
            self.average_total_rate_ml_s = self.cumulative_total_ml / elapsed_sim_time_s
        else:
            self.average_total_rate_ml_s = 0.0


class BoundaryCondition3D(ABC):
    """Abstract base class for 3D Navier-Stokes boundary conditions."""

    @abstractmethod
    def apply(self, solver: "TwoPhaseNavierStokesSolver3D", dt: float) -> None:
        pass


class SixSideBoxBoundaryCondition3D(BoundaryCondition3D):
    """
    Handles the 6 selectable box sides (left, right, front, back, bottom, top):
      - Any side set to `True` acts as a Solid Wall (no-slip / no-penetration).
      - Any side set to `False` acts as an Open Free Border where fluid disappears.
      - Default: None of the 6 sides is a wall (all False).
      - Also applies 3D Wind Inflow (No Wind, Laminar Wind, Turbulent Wind) and
        updates the FloorOutflowMeter.
    """

    def __init__(self, box_config: BoxBoundaryConfig, wind_mode: WindMode, wind_speed_mm_s: float):
        self.box_config = box_config
        self.wind_mode = wind_mode
        self.wind_speed_mm_s = wind_speed_mm_s

    @property
    def wind_mode_id(self) -> int:
        if self.wind_mode == WindMode.NO_WIND:
            return 0
        elif self.wind_mode == WindMode.LAMINAR:
            return 1
        return 2

    def apply(self, solver: "TwoPhaseNavierStokesSolver3D", dt: float) -> None:
        if solver.config.near_floor_height_mm <= 0.0:
            near_floor_max_k = 0
        else:
            near_floor_max_k = max(
                2, int(round(solver.config.near_floor_height_mm / solver.config.dz))
            )
        floor_ml, near_wall_ml, upper_open_ml = apply_box_boundaries_and_measure_outflow_3d_cpu(
            solver.u,
            solver.v,
            solver.w,
            solver.alpha,
            solver.smoke,
            solver.solid,
            self.box_config.left,
            self.box_config.right,
            self.box_config.front,
            self.box_config.back,
            self.box_config.bottom,
            self.box_config.top,
            self.wind_mode_id,
            self.wind_speed_mm_s,
            solver.config.turbulence_intensity,
            solver.config.turbulence_freq_hz,
            solver.sim_time,
            near_floor_max_k,
            solver.config.dx,
            solver.config.dy,
            solver.config.dz,
            dt,
        )
        solver.outflow_meter.record_outflow(
            floor_ml=floor_ml,
            near_wall_ml=near_wall_ml,
            upper_open_ml=upper_open_ml,
            dt=dt,
            elapsed_sim_time_s=solver.sim_time + dt,
        )


class STLSolidBoundaryCondition3D(BoundaryCondition3D):
    """
    Preserves the voxelized 3D .STL object mask inside `solver.solid` using zero-allocation bitwise OR.
    """

    def __init__(self, stl_solid_mask: np.ndarray):
        self.stl_solid_mask = np.ascontiguousarray(stl_solid_mask, dtype=np.int8)
        self._has_solid = bool(np.any(self.stl_solid_mask))

    def apply(self, solver: "TwoPhaseNavierStokesSolver3D", dt: float) -> None:
        if self._has_solid:
            np.bitwise_or(solver.solid, self.stl_solid_mask, out=solver.solid)


class TwoPhaseInterfaceBoundaryCondition3D(BoundaryCondition3D):
    """
    Updates the 3D Air and Water mixture density and kinematic viscosity at 30 °C.
    """

    def __init__(
        self,
        air_props: FluidProperties = AIR_30C,
        water_props: FluidProperties = WATER_30C,
    ):
        self.air = air_props
        self.water = water_props

    def apply(self, solver: "TwoPhaseNavierStokesSolver3D", dt: float) -> None:
        update_mixture_properties_3d_cpu(
            solver.alpha,
            solver.solid,
            solver.rho,
            solver.nu,
            self.water.density_g_mm3,
            self.air.density_g_mm3,
            self.water.kinematic_viscosity_mm2_s,
            self.air.kinematic_viscosity_mm2_s,
        )


class TwoPhaseNavierStokesSolver3D:
    """
    Main 3D Two-Phase Incompressible Navier-Stokes Solver (Air & Water at 30 °C)
    with .STL object receiver, 6 selectable box boundaries, permanent water sink,
    and floor/near-floor outflow metering in mL/s.
    """

    def __init__(
        self,
        config: SimulationConfig3D,
        stl_path: Optional[str | Path] = None,
        stl_scale_to_mm: float = 1.0,
        accelerator: Optional[HardwareAccelerator] = None,
    ):
        self.config = config
        self.stl_receiver = STLObjectReceiver(scale_to_mm=stl_scale_to_mm)
        self.stl_metadata: Optional[STLObjectMetadata] = None

        if stl_path is not None:
            stl_mask, self.stl_metadata = self.stl_receiver.receive_and_adapt_grid(
                stl_path=stl_path, config=self.config
            )
            self.theta = self.stl_receiver.theta
            self.area_x = self.stl_receiver.area_x
            self.area_y = self.stl_receiver.area_y
            self.area_z = self.stl_receiver.area_z
        else:
            stl_mask = np.zeros((self.config.nx, self.config.ny, self.config.nz), dtype=np.int8)
            self.theta = np.ones((self.config.nx, self.config.ny, self.config.nz), dtype=np.float64)
            self.area_x = np.ones((self.config.nx, self.config.ny, self.config.nz), dtype=np.float64)
            self.area_y = np.ones((self.config.nx, self.config.ny, self.config.nz), dtype=np.float64)
            self.area_z = np.ones((self.config.nx, self.config.ny, self.config.nz), dtype=np.float64)

        self.nx = self.config.nx
        self.ny = self.config.ny
        self.nz = self.config.nz

        self.accelerator = accelerator or create_accelerator(
            self.config.backend,
            hardware_mode=getattr(self.config, "hardware_mode", "standard"),
            deprecated_backend=getattr(self.config, "deprecated_backend", "auto"),
            hybrid_gpu_fraction=getattr(self.config, "hybrid_gpu_fraction", 0.50),
            hybrid_auto_balance=getattr(self.config, "hybrid_auto_balance", True),
        )

        shape = (self.nx, self.ny, self.nz)
        self.u = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.w = np.zeros(shape, dtype=np.float64)
        self.u_temp = np.zeros_like(self.u)
        self.v_temp = np.zeros_like(self.v)
        self.w_temp = np.zeros_like(self.w)

        self.p = np.zeros(shape, dtype=np.float64)
        self.div = np.zeros(shape, dtype=np.float64)
        self.omega_mag = np.zeros(shape, dtype=np.float64)

        self.alpha = np.zeros(shape, dtype=np.float64)
        self.alpha_temp = np.zeros_like(self.alpha)

        self.smoke = np.zeros(shape, dtype=np.float64)
        self.smoke_temp = np.zeros_like(self.smoke)

        self.rho = np.full(shape, AIR_30C.density_g_mm3, dtype=np.float64)
        self.nu = np.full(shape, AIR_30C.kinematic_viscosity_mm2_s, dtype=np.float64)

        self.solid = stl_mask.copy()

        self.stl_bc = STLSolidBoundaryCondition3D(stl_mask)
        self.box_bc = SixSideBoxBoundaryCondition3D(
            box_config=self.config.box_boundaries,
            wind_mode=self.config.wind_mode,
            wind_speed_mm_s=self.config.wind_speed_mm_s,
        )
        self.interface_bc = TwoPhaseInterfaceBoundaryCondition3D(AIR_30C, WATER_30C)
        self.sink = PermanentWaterSink(self.config.sink)
        self.outflow_meter = FloorOutflowMeter(
            near_floor_height_mm=self.config.near_floor_height_mm
        )

        self.sim_time: float = 0.0
        self.frame_index: int = 0
        self.last_adaptive_substeps: int = max(1, int(self.config.substeps))
        self.initial_water_ml: float = 0.0
        self._mules_fx: Optional[np.ndarray] = None
        self._mules_fy: Optional[np.ndarray] = None
        self._mules_fz: Optional[np.ndarray] = None

        self._sync_box_wall_apertures()
        self.stl_bc.apply(self, 0.0)
        self.interface_bc.apply(self, 0.0)

    def _sync_box_wall_apertures(self) -> None:
        """
        Synchronize solid box-boundary walls into `solid`, `theta`, and face apertures
        (`area_x`, `area_y`, `area_z`) before Substep 1 so Cut-Cell EB divergence and
        projection enforce exact no-penetration on solid box walls immediately.
        """
        bc = self.config.box_boundaries
        if bc.left:
            self.solid[0, :, :] = 1
            if self.theta is not None:
                self.theta[0, :, :] = 0.0
                self.area_x[0, :, :] = 0.0
                self.area_x[1, :, :] = 0.0
        if bc.right:
            self.solid[-1, :, :] = 1
            if self.theta is not None:
                self.theta[-1, :, :] = 0.0
                self.area_x[-1, :, :] = 0.0
        if bc.front:
            self.solid[:, 0, :] = 1
            if self.theta is not None:
                self.theta[:, 0, :] = 0.0
                self.area_y[:, 0, :] = 0.0
                self.area_y[:, 1, :] = 0.0
        if bc.back:
            self.solid[:, -1, :] = 1
            if self.theta is not None:
                self.theta[:, -1, :] = 0.0
                self.area_y[:, -1, :] = 0.0
        if bc.bottom:
            self.solid[:, :, 0] = 1
            if self.theta is not None:
                self.theta[:, :, 0] = 0.0
                self.area_z[:, :, 0] = 0.0
                self.area_z[:, :, 1] = 0.0
        if bc.top:
            self.solid[:, :, -1] = 1
            if self.theta is not None:
                self.theta[:, :, -1] = 0.0
                self.area_z[:, :, -1] = 0.0

    def water_volume_in_box_ml(self) -> float:
        """Return total volume of water currently inside the 3D domain in [mL]."""
        if getattr(self.config, "embedded_boundary", True) and self.theta is not None:
            total_mm3 = float(np.sum(self.alpha * self.theta)) * self.config.cell_volume_mm3
        else:
            fluid_alpha = np.where(self.solid == 0, self.alpha, 0.0)
            total_mm3 = float(np.sum(fluid_alpha)) * self.config.cell_volume_mm3
        return total_mm3 / 1000.0

    def step_substep(self, dt: float) -> None:
        """Advance the 3D two-phase Navier-Stokes equations by one substep `dt` [s]."""
        dx, dy, dz = self.config.dx, self.config.dy, self.config.dz
        bc = self.config.box_boundaries

        # 1. Enforce STL solid obstacle & update 30 °C Air-Water mixture properties
        self.stl_bc.apply(self, dt)

        # Optional Full-Substep Vulkan GPU Offload (eliminates intermediate CPU<->GPU transfers)
        used_full_gpu_pre = False
        if (
            getattr(self.config, "vulkan_full_substep", False)
            and hasattr(self.accelerator, "run_vulkan_momentum_pre_step")
        ):
            used_full_gpu_pre = bool(
                self.accelerator.run_vulkan_momentum_pre_step(
                    self.u, self.v, self.w, self.alpha, self.solid, self.config, dt
                )
            )

        if not used_full_gpu_pre:
            self.interface_bc.apply(self, dt)

            # 2. Apply 3D gravity (-9810 mm/s^2) and 3D CSF air-water surface tension
            apply_body_and_surface_forces_3d_cpu(
                self.u,
                self.v,
                self.w,
                self.alpha,
                self.solid,
                self.config.gravity_x_mm_s2,
                self.config.gravity_y_mm_s2,
                self.config.gravity_z_mm_s2,
                WATER_30C.surface_tension_g_s2,
                WATER_30C.density_g_mm3,
                AIR_30C.density_g_mm3,
                dx,
                dy,
                dz,
                dt,
            )

            # 3. Race-free 3D Vorticity & confinement (reuses u_temp/v_temp/w_temp as curl buffers)
            compute_vorticity_confinement_3d_cpu(
                self.u,
                self.v,
                self.w,
                self.omega_mag,
                self.solid,
                self.config.vorticity_confinement,
                dx,
                dy,
                dz,
                dt,
                self.u_temp,
                self.v_temp,
                self.w_temp,
            )

            # 4. 3D Viscous diffusion at 30 °C
            diffuse_velocity_3d_cpu(
                self.u,
                self.v,
                self.w,
                self.u_temp,
                self.v_temp,
                self.w_temp,
                self.nu,
                self.solid,
                dx,
                dy,
                dz,
                dt,
            )
            self.u, self.u_temp = self.u_temp, self.u
            self.v, self.v_temp = self.v_temp, self.v
            self.w, self.w_temp = self.w_temp, self.w

            # 5. Fused 3-component Semi-Lagrangian velocity advection (single backtrace & ray-march)
            advect_velocity_3d_cpu(
                self.u,
                self.v,
                self.w,
                self.u_temp,
                self.v_temp,
                self.w_temp,
                self.solid,
                dx,
                dy,
                dz,
                dt,
                bc.left,
                bc.right,
                bc.front,
                bc.back,
                bc.bottom,
                bc.top,
            )
            self.u, self.u_temp = self.u_temp, self.u
            self.v, self.v_temp = self.v_temp, self.v
            self.w, self.w_temp = self.w_temp, self.w

        # 6. Inject water from the permanent sink (if ON) at exact mL/s rate
        self.sink.inject_step(self, dt)

        # 7. Solve 3D Pressure Poisson & Project Velocity (Vulkan GPU, Hybrid CPU+GPU, or Parallel CPU)
        inflow_left = (not bc.left) and (self.config.wind_mode != WindMode.NO_WIND)
        self.accelerator.solve_pressure_and_project_3d(
            self.u,
            self.v,
            self.w,
            self.p,
            self.div,
            self.solid,
            self.config,
            inflow_left,
            self.theta,
            self.area_x,
            self.area_y,
            self.area_z,
        )

        # 8. Enforce nozzle jet stream velocity & radial impingement deflection on STL blocks
        self.sink.enforce_jet_and_deflection(self)

        # 9. Measure Floor/Near-Floor Outflow & Enforce 6-side Box Boundaries
        self.box_bc.apply(self, dt)
        self.stl_bc.apply(self, dt)

        # Record exact expected water volume in box before VOF advection
        expected_in_box_ml = max(
            0.0,
            self.initial_water_ml
            + self.sink.cumulative_injected_ml
            - self.outflow_meter.cumulative_total_ml
            - self.outflow_meter.cumulative_upper_open_ml,
        )
        target_alpha_sum = expected_in_box_ml / self.config.cell_volume_ml

        # 10. Advect 3D Water VOF (MULES Sharp Interface Compression or Semi-Lagrangian) and Wind Smoke tracer
        if str(getattr(self.config, "vof_scheme", "semi_lagrangian")).strip().lower() == "mules":
            if self._mules_fx is None or self._mules_fx.shape != self.alpha.shape:
                self._mules_fx = np.empty_like(self.alpha)
                self._mules_fy = np.empty_like(self.alpha)
                self._mules_fz = np.empty_like(self.alpha)
            advect_vof_mules_3d_cpu(
                self.alpha,
                self.alpha_temp,
                self.u,
                self.v,
                self.w,
                self.solid,
                dx,
                dy,
                dz,
                dt,
                bc.left,
                bc.right,
                bc.front,
                bc.back,
                bc.bottom,
                bc.top,
                0.50,
                self._mules_fx,
                self._mules_fy,
                self._mules_fz,
            )
        else:
            advect_field_3d_cpu(
                self.alpha,
                self.alpha_temp,
                self.u,
                self.v,
                self.w,
                self.solid,
                dx,
                dy,
                dz,
                dt,
                True,
                bc.left,
                bc.right,
                bc.front,
                bc.back,
                bc.bottom,
                bc.top,
            )
        self.alpha, self.alpha_temp = self.alpha_temp, self.alpha

        if self.config.wind_mode != WindMode.NO_WIND:
            advect_field_3d_cpu(
                self.smoke,
                self.smoke_temp,
                self.u,
                self.v,
                self.w,
                self.solid,
                dx,
                dy,
                dz,
                dt,
                False,
                bc.left,
                bc.right,
                bc.front,
                bc.back,
                bc.bottom,
                bc.top,
            )
            np.multiply(self.smoke_temp, 0.992, out=self.smoke)

        # 11. Conserve exact VOF water mass inside the domain so water never vanishes numerically
        eb_theta = self.theta if getattr(self.config, "embedded_boundary", True) else None
        conserve_and_sharpen_vof_3d_cpu(self.alpha, self.solid, target_alpha_sum, eb_theta)

        self.sim_time += dt

    def step_frame(self) -> StepFlowTelemetry:
        """
        Advance the 3D simulation by `config.substeps` (or adaptive CFL substeps when
        `config.adaptive_cfl = True`) and return a `StepFlowTelemetry` record with
        instantaneous and average floor/near-floor water outflow rates in mL/s.
        """
        eff_substeps = max(1, int(self.config.substeps))
        if getattr(self.config, "adaptive_cfl", False):
            # Dynamically adapt substeps from live max velocity for CFL stability
            max_vel_cur, _ = compute_field_stats_and_sanitize_3d_cpu(
                self.alpha, self.u, self.v, self.w, self.p, self.smoke, self.solid,
                self.theta if getattr(self.config, "embedded_boundary", True) else None,
            )
            h_min = max(1e-4, min(self.config.dx, self.config.dy, self.config.dz))
            cfl_target = max(0.15, float(getattr(self.config, "cfl_target", 12.0)))
            min_sub = max(1, int(getattr(self.config, "min_substeps", 1)))
            max_sub = max(min_sub, int(getattr(self.config, "max_substeps", 8)))
            cfl_substeps = int(np.ceil((max_vel_cur * self.config.dt) / (cfl_target * h_min)))
            eff_substeps = max(min_sub, min(max_sub, max(eff_substeps if max_vel_cur < 1e-3 else min_sub, cfl_substeps)))

        self.last_adaptive_substeps = eff_substeps
        sub_dt = self.config.dt / float(eff_substeps)
        prev_cum_ml = self.outflow_meter.cumulative_total_ml
        prev_floor_ml = self.outflow_meter.cumulative_floor_ml
        prev_wall_ml = self.outflow_meter.cumulative_near_wall_ml

        for _ in range(eff_substeps):
            self.step_substep(sub_dt)

        # Single-pass zero-allocation NaN/Inf sanitization & telemetry stats
        eb_theta = self.theta if getattr(self.config, "embedded_boundary", True) else None
        max_vel, water_alpha_sum = compute_field_stats_and_sanitize_3d_cpu(
            self.alpha, self.u, self.v, self.w, self.p, self.smoke, self.solid, eb_theta
        )
        water_in_box_ml = (water_alpha_sum * self.config.cell_volume_mm3) / 1000.0

        frame_dt = self.config.dt
        frame_outflow_ml = self.outflow_meter.cumulative_total_ml - prev_cum_ml
        frame_floor_ml = self.outflow_meter.cumulative_floor_ml - prev_floor_ml
        frame_wall_ml = self.outflow_meter.cumulative_near_wall_ml - prev_wall_ml

        inst_rate_ml_s = frame_outflow_ml / max(frame_dt, 1e-9)
        floor_rate_ml_s = frame_floor_ml / max(frame_dt, 1e-9)
        wall_rate_ml_s = frame_wall_ml / max(frame_dt, 1e-9)
        avg_rate_ml_s = self.outflow_meter.average_total_rate_ml_s

        self.frame_index += 1
        sink_flowing = self.sink.config.is_Flowing(self.sim_time)

        return StepFlowTelemetry(
            frame_index=self.frame_index,
            sim_time_s=self.sim_time,
            sink_active=sink_flowing,
            sink_target_rate_ml_s=self.sink.config.flow_rate_ml_s if sink_flowing else 0.0,
            sink_injected_total_ml=self.sink.cumulative_injected_ml,
            water_in_box_ml=water_in_box_ml,
            instantaneous_outflow_ml_s=inst_rate_ml_s,
            average_outflow_ml_s=avg_rate_ml_s,
            floor_outflow_rate_ml_s=floor_rate_ml_s,
            near_floor_wall_outflow_rate_ml_s=wall_rate_ml_s,
            cumulative_outflow_ml=self.outflow_meter.cumulative_total_ml,
            max_velocity_mm_s=max_vel,
        )
