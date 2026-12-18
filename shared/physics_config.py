"""
Physical properties and constants for Air and Water at 30 °C (303.15 K)
in millimeter (mm), gram (g), second (s), and milliliter (mL) units,
along with 3D simulation configuration parameters.

Unit conversions used throughout:
  - Length: 1 m = 1000 mm
  - Volume: 1 mL = 1 cm^3 = 1000 mm^3
  - Gravity: g = 9.81 m/s^2 = 9810.0 mm/s^2 (downward along -Z)
  - Kinematic viscosity: 1 m^2/s = 10^6 mm^2/s
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


class WindMode(Enum):
    NO_WIND = "no_wind"
    LAMINAR = "laminar"
    TURBULENT = "turbulent"


class AcceleratorBackend(Enum):
    AUTO = "auto"
    CPU = "cpu"
    VULKAN = "vulkan"          # Cross-vendor Vulkan GPU Compute (NVIDIA, AMD, Intel)
    HYBRID = "hybrid"          # Simultaneous Multi-Core CPU + Vulkan GPU Compute with auto load-balancing
    DEPRECATED = "deprecated"  # Legacy backends in ./deprecated/ (CUDA / Intel Quick Sync)
    CUDA = "cuda"              # Deprecated NVIDIA CUDA GPU backend (requires deprecated mode)
    QSV = "qsv"                # Deprecated Intel Quick Sync Video backend (requires deprecated mode)


class WallSide(Enum):
    """The 6 faces of the 3D simulation box."""
    LEFT = "left"      # -X (i = 0)
    RIGHT = "right"    # +X (i = nx - 1)
    FRONT = "front"    # -Y (j = 0)
    BACK = "back"      # +Y (j = ny - 1)
    BOTTOM = "bottom"  # -Z (k = 0, floor)
    TOP = "top"        # +Z (k = nz - 1, ceiling)


@dataclass(frozen=True)
class FluidProperties:
    """
    Thermophysical properties of a fluid at 30 °C (303.15 K).
    Provides both SI values and millimeter-scaled values.
    """
    name: str
    temperature_c: float            # [°C]
    density_kg_m3: float            # rho [kg/m^3]
    dynamic_viscosity_pa_s: float   # mu [Pa·s]
    kinematic_viscosity_m2_s: float # nu [m^2/s]
    surface_tension_n_m: float      # sigma [N/m] (with air)

    @property
    def density_g_mm3(self) -> float:
        """Density in [g/mm^3] (1 kg/m^3 = 1e-6 g/mm^3)."""
        return self.density_kg_m3 * 1e-6

    @property
    def kinematic_viscosity_mm2_s(self) -> float:
        """Kinematic viscosity in [mm^2/s] (1 m^2/s = 1e6 mm^2/s)."""
        return self.kinematic_viscosity_m2_s * 1e6

    @property
    def surface_tension_g_s2(self) -> float:
        """Surface tension in [g/s^2] == [mN/m] (1 N/m = 1000 g/s^2)."""
        return self.surface_tension_n_m * 1000.0


# Physical constants at T = 30.0 °C (303.15 K), standard atmospheric pressure
AIR_30C = FluidProperties(
    name="Air",
    temperature_c=30.0,
    density_kg_m3=1.164,
    dynamic_viscosity_pa_s=1.868e-5,
    kinematic_viscosity_m2_s=1.605e-5,  # 16.05 mm^2/s
    surface_tension_n_m=0.0,
)

WATER_30C = FluidProperties(
    name="Water",
    temperature_c=30.0,
    density_kg_m3=995.65,
    dynamic_viscosity_pa_s=7.972e-4,
    kinematic_viscosity_m2_s=8.007e-7,  # 0.8007 mm^2/s
    surface_tension_n_m=0.0712,         # 71.2 g/s^2
)


@dataclass
class BoxBoundaryConfig:
    """
    Configuration for the 6 sides of the 3D domain box.
    True  = Solid Wall (no-slip / no-penetration boundary).
    False = Open Border (fluid reaching this side disappears out of the domain).

    Default: All 6 sides are False (none is a wall; everything that goes off disappears).
    """
    left: bool = False    # -X (i = 0)
    right: bool = False   # +X (i = nx - 1)
    front: bool = False   # -Y (j = 0)
    back: bool = False    # +Y (j = ny - 1)
    bottom: bool = False  # -Z (k = 0, floor)
    top: bool = False     # +Z (k = nz - 1, top)

    @classmethod
    def from_wall_list(cls, wall_names: List[str]) -> "BoxBoundaryConfig":
        """
        Create BoxBoundaryConfig from a list of side names, e.g. ['bottom', 'left'].
        Passing ['none'] or [] leaves all 6 sides open (default).
        Passing ['all'] sets all 6 sides as solid walls.
        """
        cfg = cls()
        cleaned = [w.strip().lower() for w in wall_names if w.strip()]
        if not cleaned:
            return cfg
        valid_sides = {"left", "right", "front", "back", "bottom", "top", "floor", "none", "all"}
        for name in cleaned:
            if name not in valid_sides:
                raise ValueError(
                    f"Unknown box side '{name}'. Choose from: none, all, left, right, front, back, bottom, top."
                )
        if "none" in cleaned:
            return cfg
        if "all" in cleaned:
            return cls(left=True, right=True, front=True, back=True, bottom=True, top=True)

        for name in cleaned:
            if name == "floor":
                cfg.bottom = True
            else:
                setattr(cfg, name, True)
        return cfg

    def as_dict(self) -> Dict[str, bool]:
        return {
            "left (-X)": self.left,
            "right (+X)": self.right,
            "front (-Y)": self.front,
            "back (+Y)": self.back,
            "bottom (-Z / floor)": self.bottom,
            "top (+Z)": self.top,
        }

    def summary_str(self) -> str:
        walls = [k for k, is_wall in self.as_dict().items() if is_wall]
        if not walls:
            return "None (All 6 sides are OPEN / disappear boundaries)"
        return "Walls: [" + ", ".join(walls) + "] | Others: OPEN"


@dataclass
class SinkConfig:
    """
    Configuration for the permanent overhead water sink (faucet/inlet).
    Flow rate is specified in mL/s (1 mL/s = 1000 mm^3/s).
    """
    enabled: bool = True
    flow_rate_ml_s: float = 25.0      # Volumetric water flow rate [mL/s]
    nozzle_radius_mm: float = 8.0     # Radius of the circular sink outlet [mm]
    # Relative position in (X, Y, Z) within [0, 1] of domain (default: top-center above STL)
    rel_x: float = 0.50
    rel_y: float = 0.50
    rel_z: float = 0.88
    # Optional schedule: list of (start_time_s, end_time_s) when sink is ON.
    # If empty, sink state is controlled directly by `self.enabled`.
    active_intervals_s: List[tuple[float, float]] = field(default_factory=list)

    def is_Flowing(self, sim_time: float) -> bool:
        if not self.enabled:
            return False
        if not self.active_intervals_s:
            return True
        return any(t0 <= sim_time <= t1 for (t0, t1) in self.active_intervals_s)

    def is_flowing(self, sim_time: float) -> bool:
        return self.is_Flowing(sim_time)


@dataclass
class StorageConfig:
    """
    Configuration for .npz state frame storage efficiency and quantization.
    Profiles:
      - 'compact'   : Saves quantized uint8 VOF alpha (0..255) + telemetry scalars (~90% smaller).
      - 'quantized' : Saves uint8 VOF alpha + int8 normalized velocities (u, v, w) with scale factors (~55% smaller).
      - 'full'      : Legacy format saving all 5 3D fields (alpha, u, v, w, smoke) in float16.
    """
    profile: str = "compact"          # "compact", "quantized", or "full"
    save_velocity: bool = False       # Override to include velocity fields even in compact mode
    save_smoke: bool = False          # Override to include smoke concentration field
    quantize_alpha: bool = True       # Store VOF alpha in [0, 1] as uint8 [0..255] (1 byte/cell)
    quantize_velocity: bool = True    # When velocity is saved (in compact/quantized), store as scaled int8
    async_save: bool = True           # Offload .npz zlib compression & disk writes to background worker threads
    async_max_pending: int = 4        # Backpressure bound on queued in-flight async frame saves

    @property
    def normalized_profile(self) -> str:
        p = str(self.profile).strip().lower()
        return p if p in ("compact", "quantized", "full") else "compact"

    @property
    def should_save_velocity(self) -> bool:
        p = self.normalized_profile
        if p in ("quantized", "full"):
            return True
        return bool(self.save_velocity)

    @property
    def should_save_smoke(self) -> bool:
        p = self.normalized_profile
        if p == "full":
            return True
        return bool(self.save_smoke)

    @property
    def should_quantize_alpha(self) -> bool:
        p = self.normalized_profile
        if p == "full":
            return False
        return bool(self.quantize_alpha)

    @property
    def should_quantize_velocity(self) -> bool:
        p = self.normalized_profile
        if p == "full":
            return False
        if p == "quantized":
            return True
        return bool(self.quantize_velocity)

    def raw_bytes_per_cell(self) -> float:
        """Uncompressed bytes per voxel across enabled 3D arrays."""
        bpc = 1.0 if self.should_quantize_alpha else 2.0
        if self.should_save_velocity:
            bpc += 3.0 if self.should_quantize_velocity else 6.0
        if self.should_save_smoke:
            bpc += 1.0 if self.should_quantize_alpha else 2.0
        return bpc

    def summary_str(self) -> str:
        p = self.normalized_profile.upper()
        alpha_str = "uint8" if self.should_quantize_alpha else "float16"
        vel_str = (
            ("int8-scaled" if self.should_quantize_velocity else "float16")
            if self.should_save_velocity
            else "omitted"
        )
        smoke_str = (
            ("uint8" if self.should_quantize_alpha else "float16")
            if self.should_save_smoke
            else "omitted"
        )
        return (
            f"Profile={p} (alpha={alpha_str}, velocity={vel_str}, smoke={smoke_str}, "
            f"raw={self.raw_bytes_per_cell():.1f} B/cell)"
        )


# Baked-in LAN HPC Cluster default network constants
DEFAULT_CLUSTER_MDNS_HOST = "fluid-hpc.local"
DEFAULT_CLUSTER_BIND_IP = "0.0.0.0"
DEFAULT_CLUSTER_PORT = 54321
DEFAULT_DISCOVERY_PORT = 54320


@dataclass
class ClusterConfig:
    """
    Configuration for the Local Network HPC Cluster (Host/Server + Diskless Clients)
    using Private IPv4 or mDNS (`fluid-hpc.local:54321`).
    """
    role: str = "standalone"              # "standalone", "host", or "client"
    default_host: str = DEFAULT_CLUSTER_MDNS_HOST
    fallback_bind_ip: str = DEFAULT_CLUSTER_BIND_IP
    port: int = DEFAULT_CLUSTER_PORT
    discovery_port: int = DEFAULT_DISCOVERY_PORT
    enable_mdns: bool = True

    # Host also acts as a compute client, but with a stricter safety factor so it
    # reserves CPU/RAM headroom for cluster coordination, state saving, and rendering
    host_as_client: bool = True
    host_safety_factor: float = 0.65
    host_ram_limit_fraction: float = 0.55

    # Cluster formation & connection settings
    min_clients: int = 1
    join_timeout_s: float = 15.0

    # Delta compression (send full frame on step 1, then only sparse zlib deltas)
    delta_compression: bool = True
    delta_quantize_eps: float = 1e-5

    # Dynamic locality-preserving rectangular-prism load rebalancing
    rebalance_threshold: float = 0.20     # Rebalance if node is >=20% slower/faster than target
    rebalance_interval_frames: int = 3
    max_boundary_shift_voxels: int = 6

    # Crash & timeout redundancy
    heartbeat_interval_s: float = 2.0
    step_timeout_s: float = 12.0
    max_task_retries: int = 3

    # Host Browser GUI Dashboard & Remote Client Backend Control
    dashboard_enabled: bool = True
    dashboard_port: int = 8080
    client_backend: str = "auto"          # Default backend requested for joining clients ("auto"|"cpu"|"vulkan"|"hybrid")

    @property
    def normalized_role(self) -> str:
        r = str(self.role).strip().lower()
        if r in ("host", "server", "master", "coordinator"):
            return "host"
        if r in ("client", "worker", "node", "slave"):
            return "client"
        return "standalone"


@dataclass
class SimulationConfig3D:
    """
    Master configuration for the 3D Two-Phase Navier-Stokes Simulation in millimeters (mm).
    Note: When an STL file is loaded by STLObjectReceiver, `nx, ny, nz` and
    `domain_x_mm, domain_y_mm, domain_z_mm` are automatically adapted to fit and center
    the STL object with room on the sides!
    """
    # Default 3D domain size in millimeters [mm] (used if no STL overrides it)
    domain_x_mm: float = 120.0
    domain_y_mm: float = 120.0
    domain_z_mm: float = 120.0

    # Target voxel pitch [mm/cell] used when adapting the grid to an STL model
    voxel_size_mm: float = 2.5
    min_grid_dim: int = 32
    max_grid_dim: int = 96

    # Cut-Cell / Embedded Boundary (Fractional Volume θ & Face Area Fractions Ax, Ay, Az)
    embedded_boundary: bool = True
    cut_cell_sub_res: int = 4

    # Default grid dimensions (nx, ny, nz)
    nx: int = 48
    ny: int = 48
    nz: int = 48

    # STL centering & padding room around the object
    stl_side_margin_ratio: float = 0.35   # 35% extra room on each side of the STL bounding box
    stl_min_padding_mm: float = 18.0      # Minimum clearance [mm] on each side
    stl_bottom_clearance_mm: float = 12.0 # Clearance above bottom border (k=0) [mm]
    stl_top_headroom_mm: float = 30.0     # Clearance above STL for the permanent water sink [mm]

    # Time stepping & solver parameters
    dt: float = 0.015                     # Time step per frame [s]
    substeps: int = 2                     # Substeps per frame for 3D CFL stability
    total_frames: int = 25                # Default number of frames to simulate & save
    save_every_n_frames: int = 1          # Save state file every N frames
    pressure_iterations: int = 35         # 3D Pressure Poisson iterations
    sor_omega: float = 1.65               # SOR relaxation factor
    vorticity_confinement: float = 1.8    # 3D vorticity confinement strength
    pressure_solver: str = "sor"          # "sor" (Red-Black SOR), "mg_sor" (2-Level Multigrid), or "pcg" (Jacobi PCG)
    vof_scheme: str = "semi_lagrangian"   # "semi_lagrangian" (fastest) or "mules" (Flux-Corrected Sharp VOF)
    adaptive_cfl: bool = False            # Opt-in: dynamically adjust substeps per frame from live max_velocity_mm_s
    cfl_target: float = 12.0              # Target semi-Lagrangian CFL number per substep when adaptive_cfl=True
    min_substeps: int = 1
    max_substeps: int = 8

    # Gravity in [mm/s^2] (pointing downward along -Z: -9.81 m/s^2 = -9810 mm/s^2)
    gravity_x_mm_s2: float = 0.0
    gravity_y_mm_s2: float = 0.0
    gravity_z_mm_s2: float = -9810.0

    # Wind settings in [mm/s] (blowing along +X from the left boundary)
    wind_mode: WindMode = WindMode.NO_WIND
    wind_speed_mm_s: float = 650.0        # 650 mm/s = 0.65 m/s
    turbulence_intensity: float = 0.45
    turbulence_freq_hz: float = 4.0

    # Near-floor outflow measurement band height [mm] above bottom (z = 0)
    # Measures water leaving through the floor (-Z) AND on the walls/sides close to the floor
    near_floor_height_mm: float = 22.0

    # Temperature [°C]
    temperature_c: float = 30.0

    # Box 6-side boundary configuration (default: none is a wall)
    box_boundaries: BoxBoundaryConfig = field(default_factory=BoxBoundaryConfig)

    # Permanent water sink configuration
    sink: SinkConfig = field(default_factory=SinkConfig)

    # Storage efficiency and quantization configuration (.npz)
    storage: StorageConfig = field(default_factory=StorageConfig)

    # Hardware accelerator selection (auto, hybrid, vulkan, cpu; or deprecated/cuda/qsv when hardware_mode="deprecated")
    backend: AcceleratorBackend = AcceleratorBackend.AUTO
    hardware_mode: str = "standard"       # "standard" or "deprecated"
    deprecated_backend: str = "auto"      # "auto", "cuda", or "qsv" when hardware_mode="deprecated"
    hybrid_gpu_fraction: float = 0.50     # Initial fraction of X-slabs assigned to Vulkan GPU in hybrid mode
    hybrid_auto_balance: bool = True      # Dynamically rebalance CPU/GPU slab split to equalize step time

    # Windows Vulkan Compute TDR prevention & Full-Substep GPU Offload
    vulkan_full_substep: bool = False         # Opt-in: offload pre-pressure momentum kernels to Vulkan GPU
    vulkan_tdr_chunking: str | bool = "auto"  # "auto" (enabled on Windows), True, or False
    vulkan_tdr_max_iters_per_submit: int = 4
    vulkan_tdr_z_slab_size: int = 32

    # Local Network HPC Cluster configuration
    cluster: ClusterConfig = field(default_factory=ClusterConfig)

    # Save directory for offline state files, logs, and recreated animations
    output_dir: str = "data/sim_output/run_3d"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Sanitize and validate configuration parameters to prevent numerical or runtime crashes."""
        self.domain_x_mm = max(1.0, float(self.domain_x_mm))
        self.domain_y_mm = max(1.0, float(self.domain_y_mm))
        self.domain_z_mm = max(1.0, float(self.domain_z_mm))
        self.voxel_size_mm = max(0.05, float(self.voxel_size_mm))
        self.min_grid_dim = max(8, int(self.min_grid_dim))
        self.max_grid_dim = max(self.min_grid_dim, int(self.max_grid_dim))
        self.cut_cell_sub_res = max(2, min(int(self.cut_cell_sub_res), 8))
        self.nx = max(8, int(self.nx))
        self.ny = max(8, int(self.ny))
        self.nz = max(8, int(self.nz))
        self.dt = max(1e-5, float(self.dt))
        self.substeps = max(1, int(self.substeps))
        self.total_frames = max(1, int(self.total_frames))
        self.save_every_n_frames = max(1, int(self.save_every_n_frames))
        self.pressure_iterations = max(1, int(self.pressure_iterations))
        self.sor_omega = min(1.98, max(0.10, float(self.sor_omega)))
        self.vorticity_confinement = max(0.0, float(self.vorticity_confinement))
        self.near_floor_height_mm = max(0.0, float(self.near_floor_height_mm))
        self.vulkan_tdr_max_iters_per_submit = max(1, int(self.vulkan_tdr_max_iters_per_submit))
        self.vulkan_tdr_z_slab_size = max(4, int(self.vulkan_tdr_z_slab_size))
        self.hybrid_gpu_fraction = min(0.85, max(0.15, float(self.hybrid_gpu_fraction)))
        self.hybrid_auto_balance = bool(self.hybrid_auto_balance)
        self.vulkan_full_substep = bool(self.vulkan_full_substep)
        ps = str(self.pressure_solver).strip().lower()
        self.pressure_solver = ps if ps in ("sor", "mg_sor", "pcg") else "sor"
        vs = str(self.vof_scheme).strip().lower()
        self.vof_scheme = vs if vs in ("mules", "semi_lagrangian") else "semi_lagrangian"
        self.adaptive_cfl = bool(self.adaptive_cfl)
        self.cfl_target = min(30.0, max(0.15, float(self.cfl_target)))
        self.min_substeps = max(1, int(self.min_substeps))
        self.max_substeps = max(self.min_substeps, min(32, int(self.max_substeps)))
        self.wind_speed_mm_s = max(0.0, float(self.wind_speed_mm_s))
        self.turbulence_intensity = min(2.0, max(0.0, float(self.turbulence_intensity)))
        self.turbulence_freq_hz = max(0.0, float(self.turbulence_freq_hz))
        self.stl_side_margin_ratio = max(0.0, float(self.stl_side_margin_ratio))
        self.stl_min_padding_mm = max(0.0, float(self.stl_min_padding_mm))
        self.stl_bottom_clearance_mm = max(0.0, float(self.stl_bottom_clearance_mm))
        self.stl_top_headroom_mm = max(0.0, float(self.stl_top_headroom_mm))
        if self.sink is not None:
            self.sink.flow_rate_ml_s = max(0.0, float(self.sink.flow_rate_ml_s))
            self.sink.nozzle_radius_mm = max(0.5, float(self.sink.nozzle_radius_mm))
            self.sink.rel_x = min(0.95, max(0.05, float(self.sink.rel_x)))
            self.sink.rel_y = min(0.95, max(0.05, float(self.sink.rel_y)))
            self.sink.rel_z = min(0.98, max(0.05, float(self.sink.rel_z)))

    @property
    def dx(self) -> float:
        """Cell size along X in [mm]."""
        return self.domain_x_mm / float(self.nx)

    @property
    def dy(self) -> float:
        """Cell size along Y in [mm]."""
        return self.domain_y_mm / float(self.ny)

    @property
    def dz(self) -> float:
        """Cell size along Z in [mm]."""
        return self.domain_z_mm / float(self.nz)

    @property
    def cell_volume_mm3(self) -> float:
        """Volume of a single 3D grid voxel in [mm^3]."""
        return self.dx * self.dy * self.dz

    @property
    def cell_volume_ml(self) -> float:
        """Volume of a single 3D grid voxel in [mL] (1 mL = 1000 mm^3)."""
        return self.cell_volume_mm3 / 1000.0
