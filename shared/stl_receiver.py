"""
3D .STL File Object Receiver, Domain/Grid Adapter, and Exact Ray-Casting Mesh Voxelizer.

Loads any binary or ASCII .stl file, computes its 3D bounding box in millimeters (mm),
centers the object inside the simulation box with configurable side padding, adapts the 3D
grid dimensions (nx, ny, nz) and physical domain size (domain_x_mm, domain_y_mm, domain_z_mm)
accordingly, and converts (voxelizes) the 3D mesh into the solver's solid boundary mask
using exact 3D ray-casting parity so gaps and spaces between separate STL parts are
preserved without bridging or artificial hole-filling across open channels.
"""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Optional, Tuple
import numpy as np

# Disable Numba disk caching inside PyInstaller frozen executables AND zero-disk HPC clients
_NUMBA_CACHE = (not getattr(sys, "frozen", False)) and (
    os.environ.get("FLUID_ZERO_DISK_CLIENT", "0") != "1"
)

try:
    from numba import njit, prange
except ImportError:
    prange = range  # type: ignore[misc,assignment]

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _decorator(fn):
            return fn

        return _decorator

try:
    from stl import mesh as stl_mesh_lib
    HAS_NUMPY_STL = True
except ImportError:
    HAS_NUMPY_STL = False

from physics_config import SimulationConfig3D


@dataclass
class STLObjectMetadata:
    """Metadata describing the loaded, centered, and voxelized STL object."""
    filepath: str
    num_triangles: int
    original_min_mm: Tuple[float, float, float]
    original_max_mm: Tuple[float, float, float]
    object_size_mm: Tuple[float, float, float]
    centered_min_mm: Tuple[float, float, float]
    centered_max_mm: Tuple[float, float, float]
    adapted_domain_mm: Tuple[float, float, float]
    adapted_grid_shape: Tuple[int, int, int]
    voxel_pitch_mm: Tuple[float, float, float]
    solid_voxel_count: int
    solid_volume_mm3: float
    solid_volume_ml: float
    embedded_boundary_enabled: bool = True
    cut_cell_count: int = 0
    exact_solid_volume_ml: float = 0.0


@njit(fastmath=True, cache=_NUMBA_CACHE)
def _build_xy_triangle_bins(
    tri_xmin: np.ndarray,
    tri_xmax: np.ndarray,
    tri_ymin: np.ndarray,
    tri_ymax: np.ndarray,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Build a compact CSR 2D spatial grid binning triangle indices into overlapping (i, j) XY cells.
    Turns O(nx * ny * sub^2 * n_tri) brute-force ray-triangle scans into near O(1) per ray.
    """
    n_tri = tri_xmin.shape[0]
    n_cells = nx * ny
    counts = np.zeros(n_cells, dtype=np.int32)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy

    for t in range(n_tri):
        i0 = max(1, int(math.floor(tri_xmin[t] * inv_dx)))
        i1 = min(nx - 2, int(math.floor(tri_xmax[t] * inv_dx)))
        j0 = max(1, int(math.floor(tri_ymin[t] * inv_dy)))
        j1 = min(ny - 2, int(math.floor(tri_ymax[t] * inv_dy)))
        if i0 > i1 or j0 > j1:
            continue
        for i in range(i0, i1 + 1):
            base = i * ny
            for j in range(j0, j1 + 1):
                counts[base + j] += 1

    offsets = np.empty(n_cells + 1, dtype=np.int32)
    total = 0
    max_bin = 1
    for c in range(n_cells):
        offsets[c] = total
        cnt = counts[c]
        if cnt > max_bin:
            max_bin = cnt
        total += cnt
    offsets[n_cells] = total

    tri_indices = np.empty(max(1, total), dtype=np.int32)
    cursor = offsets[:-1].copy()
    for t in range(n_tri):
        i0 = max(1, int(math.floor(tri_xmin[t] * inv_dx)))
        i1 = min(nx - 2, int(math.floor(tri_xmax[t] * inv_dx)))
        j0 = max(1, int(math.floor(tri_ymin[t] * inv_dy)))
        j1 = min(ny - 2, int(math.floor(tri_ymax[t] * inv_dy)))
        if i0 > i1 or j0 > j1:
            continue
        for i in range(i0, i1 + 1):
            base = i * ny
            for j in range(j0, j1 + 1):
                cell = base + j
                pos = cursor[cell]
                tri_indices[pos] = t
                cursor[cell] = pos + 1

    return offsets, tri_indices, max_bin


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def voxelize_triangles_raycast_3d(
    triangles: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
) -> np.ndarray:
    """
    Exact 3D mesh voxelizer using vertical (+Z) ray-triangle intersection parity
    (Möller-Trumbore / 2D barycentric projection) accelerated by a 2D XY spatial bin grid.
    Unlike morphological `binary_fill_holes`, this preserves all spaces, channels,
    and gaps between separate rectangular blocks or multi-part STL assemblies!
    """
    solid = np.zeros((nx, ny, nz), dtype=np.int8)
    n_tri = triangles.shape[0]
    if n_tri == 0:
        return solid

    # Precompute per-triangle XY bounding boxes for fast culling
    tri_xmin = np.empty(n_tri, dtype=np.float64)
    tri_xmax = np.empty(n_tri, dtype=np.float64)
    tri_ymin = np.empty(n_tri, dtype=np.float64)
    tri_ymax = np.empty(n_tri, dtype=np.float64)

    for t in range(n_tri):
        x0, x1, x2 = triangles[t, 0, 0], triangles[t, 1, 0], triangles[t, 2, 0]
        y0, y1, y2 = triangles[t, 0, 1], triangles[t, 1, 1], triangles[t, 2, 1]
        tri_xmin[t] = min(x0, min(x1, x2))
        tri_xmax[t] = max(x0, max(x1, x2))
        tri_ymin[t] = min(y0, min(y1, y2))
        tri_ymax[t] = max(y0, max(y1, y2))

    offsets, tri_indices, max_bin = _build_xy_triangle_bins(
        tri_xmin, tri_xmax, tri_ymin, tri_ymax, nx, ny, dx, dy
    )

    # Perturb ray XY slightly by a tiny irrational offset to avoid hitting exact shared edges/vertices
    eps_x = 1e-5 * dx
    eps_y = 1.37e-5 * dy
    inv_dz = 1.0 / dz

    for i in prange(1, nx - 1):
        px = (i + 0.5) * dx + eps_x
        z_hits = np.empty(max_bin, dtype=np.float64)
        unique_z = np.empty(max_bin, dtype=np.float64)
        base = i * ny
        for j in range(1, ny - 1):
            start_idx = offsets[base + j]
            end_idx = offsets[base + j + 1]
            if start_idx == end_idx:
                continue
            py = (j + 0.5) * dy + eps_y

            hit_count = 0
            for idx in range(start_idx, end_idx):
                t = tri_indices[idx]
                if px < tri_xmin[t] or px > tri_xmax[t] or py < tri_ymin[t] or py > tri_ymax[t]:
                    continue

                ax, ay, az = triangles[t, 0, 0], triangles[t, 0, 1], triangles[t, 0, 2]
                bx, by, bz = triangles[t, 1, 0], triangles[t, 1, 1], triangles[t, 1, 2]
                cx, cy, cz = triangles[t, 2, 0], triangles[t, 2, 1], triangles[t, 2, 2]

                v0x, v0y = cx - ax, cy - ay
                v1x, v1y = bx - ax, by - ay
                v2x, v2y = px - ax, py - ay

                denom = v0x * v1y - v1x * v0y
                if abs(denom) < 1e-12:
                    continue

                inv_denom = 1.0 / denom
                u = (v2x * v1y - v1x * v2y) * inv_denom
                if u < 0.0 or u > 1.0:
                    continue
                v = (v0x * v2y - v2x * v0y) * inv_denom
                if v < 0.0 or (u + v) > 1.0:
                    continue

                z_int = az + u * (cz - az) + v * (bz - az)
                z_hits[hit_count] = z_int
                hit_count += 1

            if hit_count < 2:
                continue

            # Insertion sort (fast for small per-ray hit counts)
            for a_idx in range(1, hit_count):
                key = z_hits[a_idx]
                b_idx = a_idx - 1
                while b_idx >= 0 and z_hits[b_idx] > key:
                    z_hits[b_idx + 1] = z_hits[b_idx]
                    b_idx -= 1
                z_hits[b_idx + 1] = key

            u_count = 0
            for h_idx in range(hit_count):
                zh = z_hits[h_idx]
                if u_count == 0 or abs(zh - unique_z[u_count - 1]) > 1e-4 * dz:
                    unique_z[u_count] = zh
                    u_count += 1

            # Pair entry/exit intervals [unique_z[2*m], unique_z[2*m + 1]] so odd grazing hits
            # never produce solid spikes extending down to k = 1.
            num_pairs = u_count // 2
            for p_idx in range(num_pairs):
                z_bot = unique_z[2 * p_idx]
                z_top = unique_z[2 * p_idx + 1]
                k_start = max(1, int(math.floor(z_bot * inv_dz)))
                k_end = min(nz - 2, int(math.floor(z_top * inv_dz)))
                for k in range(k_start, k_end + 1):
                    pz = (k + 0.5) * dz
                    if z_bot <= pz <= z_top:
                        solid[i, j, k] = 1

    return solid


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def compute_embedded_boundary_apertures_3d(
    triangles: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    sub_res: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Cut-Cell / Embedded Boundary (EB) fractional cell apertures using
    hierarchical sub-voxel ray-triangle intersection integration:
      1. `solid`  (int8,   shape=(nx, ny, nz)): Binary solid mask (1 if theta <= 1e-4 else 0)
      2. `theta`  (float64, shape=(nx, ny, nz)): Fluid Volume Fraction in [0.0, 1.0]
      3. `area_x` (float64, shape=(nx, ny, nz)): Open X-face area fraction at face (i - 1/2, j, k)
      4. `area_y` (float64, shape=(nx, ny, nz)): Open Y-face area fraction at face (i, j - 1/2, k)
      5. `area_z` (float64, shape=(nx, ny, nz)): Open Z-face area fraction at face (i, j, k - 1/2)

    Why it works:
      - Along each sub-ray (si, sj) in a `sub_res x sub_res` grid inside column (i, j),
        exact Z entry/exit intervals [z_enter, z_exit] are analytically clipped against
        every cell k's vertical span [k*dz, (k+1)*dz], giving exact 1D fluid length in Z
        and exact 3D fluid volume fraction `theta[i, j, k]`.
      - Eliminates staircase boundary approximations on angled or curved STL facets while
        keeping the background Cartesian grid coarse.
    """
    sub = max(2, min(int(sub_res), 8))
    inv_sub = 1.0 / float(sub)
    inv_sub2 = 1.0 / float(sub * sub)

    theta = np.ones((nx, ny, nz), dtype=np.float64)
    solid = np.zeros((nx, ny, nz), dtype=np.int8)
    area_x = np.ones((nx, ny, nz), dtype=np.float64)
    area_y = np.ones((nx, ny, nz), dtype=np.float64)
    area_z = np.ones((nx, ny, nz), dtype=np.float64)

    n_tri = triangles.shape[0]
    if n_tri == 0:
        return solid, theta, area_x, area_y, area_z

    # Precompute per-triangle XY bounding boxes and global XY bounds for fast culling
    tri_xmin = np.empty(n_tri, dtype=np.float64)
    tri_xmax = np.empty(n_tri, dtype=np.float64)
    tri_ymin = np.empty(n_tri, dtype=np.float64)
    tri_ymax = np.empty(n_tri, dtype=np.float64)

    g_xmin = 1e30
    g_xmax = -1e30
    g_ymin = 1e30
    g_ymax = -1e30

    for t in range(n_tri):
        x0, x1, x2 = triangles[t, 0, 0], triangles[t, 1, 0], triangles[t, 2, 0]
        y0, y1, y2 = triangles[t, 0, 1], triangles[t, 1, 1], triangles[t, 2, 1]
        tx0 = min(x0, min(x1, x2))
        tx1 = max(x0, max(x1, x2))
        ty0 = min(y0, min(y1, y2))
        ty1 = max(y0, max(y1, y2))
        tri_xmin[t] = tx0
        tri_xmax[t] = tx1
        tri_ymin[t] = ty0
        tri_ymax[t] = ty1
        if tx0 < g_xmin:
            g_xmin = tx0
        if tx1 > g_xmax:
            g_xmax = tx1
        if ty0 < g_ymin:
            g_ymin = ty0
        if ty1 > g_ymax:
            g_ymax = ty1

    offsets, tri_indices, max_bin = _build_xy_triangle_bins(
        tri_xmin, tri_xmax, tri_ymin, tri_ymax, nx, ny, dx, dy
    )

    eps_x = 1.13e-5 * dx
    eps_y = 1.71e-5 * dy
    inv_dz = 1.0 / dz

    # 1. Sub-voxel ray integration for fluid volume fraction theta[i, j, k] and Z-face area_z[i, j, k]
    for i in prange(1, nx - 1):
        x_cell_min = i * dx
        x_cell_max = (i + 1) * dx
        if x_cell_max < g_xmin or x_cell_min > g_xmax:
            continue

        # Hoist per-row scratch buffers out of the j loop
        col_solid_frac = np.empty(nz, dtype=np.float64)
        zface_solid_hits = np.empty(nz, dtype=np.float64)
        z_hits = np.empty(max_bin, dtype=np.float64)
        unique_z = np.empty(max_bin, dtype=np.float64)
        base = i * ny

        for j in range(1, ny - 1):
            start_idx = offsets[base + j]
            end_idx = offsets[base + j + 1]
            if start_idx == end_idx:
                continue

            y_cell_min = j * dy
            y_cell_max = (j + 1) * dy
            if y_cell_max < g_ymin or y_cell_min > g_ymax:
                continue

            for k in range(nz):
                col_solid_frac[k] = 0.0
                zface_solid_hits[k] = 0.0

            for si in range(sub):
                px = x_cell_min + (si + 0.5) * inv_sub * dx + eps_x
                for sj in range(sub):
                    py = y_cell_min + (sj + 0.5) * inv_sub * dy + eps_y

                    hit_count = 0
                    for idx in range(start_idx, end_idx):
                        t = tri_indices[idx]
                        if (
                            px < tri_xmin[t]
                            or px > tri_xmax[t]
                            or py < tri_ymin[t]
                            or py > tri_ymax[t]
                        ):
                            continue

                        ax, ay, az = triangles[t, 0, 0], triangles[t, 0, 1], triangles[t, 0, 2]
                        bx, by, bz = triangles[t, 1, 0], triangles[t, 1, 1], triangles[t, 1, 2]
                        cx, cy, cz = triangles[t, 2, 0], triangles[t, 2, 1], triangles[t, 2, 2]

                        v0x, v0y = cx - ax, cy - ay
                        v1x, v1y = bx - ax, by - ay
                        v2x, v2y = px - ax, py - ay

                        denom = v0x * v1y - v1x * v0y
                        if abs(denom) < 1e-12:
                            continue

                        inv_denom = 1.0 / denom
                        u = (v2x * v1y - v1x * v2y) * inv_denom
                        if u < 0.0 or u > 1.0:
                            continue
                        v = (v0x * v2y - v2x * v0y) * inv_denom
                        if v < 0.0 or (u + v) > 1.0:
                            continue

                        z_int = az + u * (cz - az) + v * (bz - az)
                        z_hits[hit_count] = z_int
                        hit_count += 1

                    if hit_count < 2:
                        continue

                    for a_idx in range(1, hit_count):
                        key = z_hits[a_idx]
                        b_idx = a_idx - 1
                        while b_idx >= 0 and z_hits[b_idx] > key:
                            z_hits[b_idx + 1] = z_hits[b_idx]
                            b_idx -= 1
                        z_hits[b_idx + 1] = key

                    u_count = 0
                    for h_idx in range(hit_count):
                        zh = z_hits[h_idx]
                        if u_count == 0 or abs(zh - unique_z[u_count - 1]) > 1e-4 * dz:
                            unique_z[u_count] = zh
                            u_count += 1

                    # Integrate exact solid chord length across each Z interval [z_bot, z_top]
                    num_pairs = u_count // 2
                    for p_idx in range(num_pairs):
                        z_bot = unique_z[2 * p_idx]
                        z_top = unique_z[2 * p_idx + 1]
                        if z_top <= z_bot:
                            continue

                        k_start = max(1, int(math.floor(z_bot * inv_dz)))
                        k_end = min(nz - 2, int(math.floor(z_top * inv_dz)))
                        for k in range(k_start, k_end + 1):
                            c_z0 = k * dz
                            c_z1 = (k + 1) * dz
                            ov_0 = max(z_bot, c_z0)
                            ov_1 = min(z_top, c_z1)
                            if ov_1 > ov_0:
                                col_solid_frac[k] += (ov_1 - ov_0) * inv_dz

                        # Check Z-faces (k * dz) straddled by this solid interval (including exact boundary alignment)
                        kf_start = max(1, int(math.ceil(z_bot * inv_dz)))
                        kf_end = min(nz - 1, int(math.floor(z_top * inv_dz)))
                        for kf in range(kf_start, kf_end + 1):
                            z_face = kf * dz
                            if z_bot - 1e-6 * dz <= z_face <= z_top + 1e-6 * dz:
                                zface_solid_hits[kf] += 1.0

            for k in range(1, nz - 1):
                s_frac = col_solid_frac[k] * inv_sub2
                fl_frac = 1.0 - min(max(s_frac, 0.0), 1.0)
                if fl_frac < 0.50:
                    # Majority-solid cell: seal watertight in both binary solid mask and EB theta/areas
                    # so thin walls (~1.2 mm) never develop pinholes or leak through cut cells.
                    theta[i, j, k] = 0.0
                    solid[i, j, k] = 1
                elif fl_frac >= 1.0 - 1e-4:
                    theta[i, j, k] = 1.0
                    solid[i, j, k] = 0
                else:
                    theta[i, j, k] = fl_frac
                    solid[i, j, k] = 0

            for kf in range(1, nz):
                az_open = 1.0 - min(max(zface_solid_hits[kf] * inv_sub2, 0.0), 1.0)
                area_z[i, j, kf] = 0.0 if az_open <= 1e-4 else az_open

    # 2. Compute consistent open face area fractions Ax, Ay, Az between adjacent cells
    for i in prange(1, nx):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                th_l = theta[i - 1, j, k]
                th_r = theta[i, j, k]
                if th_l <= 1e-4 or th_r <= 1e-4:
                    area_x[i, j, k] = 0.0
                else:
                    ax_val = 0.5 * (th_l + th_r)
                    area_x[i, j, k] = 0.0 if ax_val <= 1e-4 else min(1.0, ax_val)

    for i in prange(1, nx - 1):
        for j in range(1, ny):
            for k in range(1, nz - 1):
                th_f = theta[i, j - 1, k]
                th_b = theta[i, j, k]
                if th_f <= 1e-4 or th_b <= 1e-4:
                    area_y[i, j, k] = 0.0
                else:
                    ay_val = 0.5 * (th_f + th_b)
                    area_y[i, j, k] = 0.0 if ay_val <= 1e-4 else min(1.0, ay_val)

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz):
                th_d = theta[i, j, k - 1]
                th_u = theta[i, j, k]
                if th_d <= 1e-4 or th_u <= 1e-4:
                    area_z[i, j, k] = 0.0
                else:
                    # Combine ray-sampled Z-face aperture with harmonic/arithmetic cell consistency
                    az_val = min(area_z[i, j, k], 0.5 * (th_d + th_u))
                    area_z[i, j, k] = 0.0 if az_val <= 1e-4 else min(1.0, az_val)

    return solid, theta, area_x, area_y, area_z


class SampleSTLGenerator:
    """
    Generates sample 3D .stl geometry files in millimeters (mm) for testing and demonstrations
    when the user has not provided an external .stl file.
    """

    @staticmethod
    def create_stepped_deflector_stl(filepath: str | Path) -> Path:
        """
        Create the 5-block 3D deflector assembly in millimeters (mm):
          - 1 rectangular block in the middle on top (z = 14..21 mm)
          - 4 rectangular blocks on the bottom (z = 0..8 mm) with space in between each
            and vertical space (z = 8..14 mm) between the bottom blocks and the top block.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        triangles = []

        def add_box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> None:
            """Add 12 outward-oriented triangles forming a closed box [x0,x1]x[y0,y1]x[z0,z1]."""
            v = np.array([
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ], dtype=np.float32)
            faces = [
                (0, 2, 1), (0, 3, 2),  # Bottom (-Z)
                (4, 5, 6), (4, 6, 7),  # Top (+Z)
                (0, 1, 5), (0, 5, 4),  # Front (-Y)
                (2, 3, 7), (2, 7, 6),  # Back (+Y)
                (0, 4, 7), (0, 7, 3),  # Left (-X)
                (1, 2, 6), (1, 6, 5),  # Right (+X)
            ]
            for i0, i1, i2 in faces:
                triangles.append([v[i0], v[i1], v[i2]])

        # 1. Top-center rectangular block (1 in the middle on top, z = 14..21 mm)
        add_box(-11.0, -11.0, 14.0, 11.0, 11.0, 21.0)

        # 2. Four bottom rectangular blocks (z = 0..8 mm) with clear space in between each
        #    and 6 mm vertical space (z = 8..14 mm) below the top block
        add_box(-24.0, -20.0, 0.0, -5.0, -4.0, 8.0)  # Bottom-Left-Front
        add_box(5.0, -20.0, 0.0, 24.0, -4.0, 8.0)    # Bottom-Right-Front
        add_box(-24.0, 4.0, 0.0, -5.0, 20.0, 8.0)    # Bottom-Left-Back
        add_box(5.0, 4.0, 0.0, 24.0, 20.0, 8.0)      # Bottom-Right-Back

        tri_array = np.array(triangles, dtype=np.float32)

        if HAS_NUMPY_STL:
            m = stl_mesh_lib.Mesh(np.zeros(len(tri_array), dtype=stl_mesh_lib.Mesh.dtype))
            for idx, f in enumerate(tri_array):
                m.vectors[idx] = f
            m.save(str(path))
        else:
            SampleSTLGenerator._write_ascii_stl(path, tri_array)

        return path

    @staticmethod
    def _write_ascii_stl(path: Path, triangles: np.ndarray) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("solid five_block_deflector\n")
            for tri in triangles:
                v0, v1, v2 = tri[0], tri[1], tri[2]
                normal = np.cross(v1 - v0, v2 - v0)
                norm_len = np.linalg.norm(normal)
                if norm_len > 1e-8:
                    normal /= norm_len
                f.write(f"  facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}\n")
                f.write("    outer loop\n")
                f.write(f"      vertex {v0[0]:.6e} {v0[1]:.6e} {v0[2]:.6e}\n")
                f.write(f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}\n")
                f.write(f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}\n")
                f.write("    endloop\n")
                f.write("  endfacet\n")
            f.write("endsolid five_block_deflector\n")


DEFAULT_SAMPLE_STL_PATH = Path("data/models/stepped_deflector.stl")


def resolve_stl_path(stl_path: Optional[str | Path] = None) -> Path:
    """
    Resolve an STL file path across direct paths, `data/models/`, legacy `models/`,
    project root, frozen exe folder, or sibling folders.
    If the default `stepped_deflector.stl` is requested and does not exist yet, generates it automatically.
    """
    proj_root = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent.parent
    )
    search_roots = [
        Path.cwd(),
        proj_root,
        proj_root.parent,
        proj_root.parent / "fluid_sim",
    ]

    if stl_path is None or str(stl_path).strip() == "":
        for root in search_roots:
            for rel in (DEFAULT_SAMPLE_STL_PATH, Path("models/stepped_deflector.stl")):
                cand = root / rel
                if cand.exists() and cand.is_file():
                    return cand
        target = proj_root / DEFAULT_SAMPLE_STL_PATH
        SampleSTLGenerator.create_stepped_deflector_stl(target)
        return target

    raw_path = Path(str(stl_path).strip())
    if raw_path.exists() and raw_path.is_file():
        return raw_path

    # Search relative path, data/models/<name>, and legacy models/<name> across candidate roots
    for root in search_roots:
        for cand in (
            root / raw_path,
            root / "data" / "models" / raw_path.name,
            root / "models" / raw_path.name,
        ):
            if cand.exists() and cand.is_file():
                return cand

    # If the user requested stepped_deflector.stl under any folder and it is missing, generate it
    if raw_path.name == "stepped_deflector.stl":
        out_path = (
            proj_root / DEFAULT_SAMPLE_STL_PATH
            if raw_path.parent in (Path("."), Path("sample_models"), Path("models"), Path("data/models"))
            else raw_path
        )
        SampleSTLGenerator.create_stepped_deflector_stl(out_path)
        return out_path

    return raw_path


class STLObjectReceiver:
    """
    Receives an .stl file, converts its coordinates into millimeters (mm),
    centers the object within the 3D domain with configurable side padding,
    resizes the 3D grid (nx, ny, nz) and domain dimensions accordingly,
    and voxelizes the 3D geometry into the simulation's solid boundary mask.
    """

    def __init__(self, scale_to_mm: float = 1.0):
        self.scale_to_mm = max(1e-6, float(scale_to_mm))
        self.centered_triangles_mm: Optional[np.ndarray] = None
        self.metadata: Optional[STLObjectMetadata] = None
        self.theta: Optional[np.ndarray] = None
        self.area_x: Optional[np.ndarray] = None
        self.area_y: Optional[np.ndarray] = None
        self.area_z: Optional[np.ndarray] = None

    def load_triangles_mm(self, stl_path: str | Path) -> np.ndarray:
        """
        Load triangle vertices (N, 3, 3) in millimeters from binary or ASCII .stl file,
        automatically filtering out non-finite or zero-area degenerate triangles.
        """
        path = resolve_stl_path(stl_path)
        if not path.exists():
            raise FileNotFoundError(
                f"STL file not found: '{stl_path}' (also checked 'data/models/{Path(stl_path).name}' and 'models/{Path(stl_path).name}')"
            )

        if HAS_NUMPY_STL:
            loaded = stl_mesh_lib.Mesh.from_file(str(path))
            triangles = np.array(loaded.vectors, dtype=np.float64) * self.scale_to_mm
        else:
            triangles = self._parse_stl_fallback(path) * self.scale_to_mm

        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
            raise ValueError(f"Invalid or empty STL mesh in '{path}'")

        # Filter out any triangles with NaN/Inf coordinates or degenerate zero area
        finite_mask = np.all(np.isfinite(triangles), axis=(1, 2))
        triangles = triangles[finite_mask]
        if len(triangles) > 0:
            e1 = triangles[:, 1, :] - triangles[:, 0, :]
            e2 = triangles[:, 2, :] - triangles[:, 0, :]
            cross_norm_sq = np.sum(np.cross(e1, e2) ** 2, axis=1)
            valid_area = cross_norm_sq > 1e-18
            triangles = triangles[valid_area]

        if len(triangles) == 0:
            raise ValueError(f"STL mesh '{path}' contains no valid non-degenerate triangles.")
        return triangles

    @staticmethod
    def _parse_stl_fallback(path: Path) -> np.ndarray:
        """Fallback parser for binary or ASCII STL when numpy-stl is unavailable."""
        data = path.read_bytes()
        if len(data) < 15:
            raise ValueError(f"STL file '{path}' is too small ({len(data)} bytes) to be valid.")

        # Check exact binary STL size match first: 80-byte header + 4-byte count + 50 bytes/triangle
        if len(data) >= 84:
            num_tri = int(np.frombuffer(data[80:84], dtype="<u4")[0])
            expected_bytes = 84 + 50 * num_tri
            if num_tri > 0 and len(data) == expected_bytes:
                dt = np.dtype([
                    ("normal", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ])
                recs = np.frombuffer(data[84:expected_bytes], dtype=dt)
                tris = np.stack([recs["v0"], recs["v1"], recs["v2"]], axis=1)
                return tris.astype(np.float64)

        # Otherwise check if ASCII STL ("solid" ... "facet" ... "vertex", case-insensitive)
        head_lower = data[:4096].lower()
        if b"facet" in head_lower and b"vertex" in head_lower:
            verts = []
            for line in data.decode("utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) == 4 and parts[0].lower() == "vertex":
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(verts) >= 3 and len(verts) % 3 == 0:
                return np.array(verts, dtype=np.float64).reshape(-1, 3, 3)

        # Fallback for binary STL files with trailing padding bytes
        if len(data) >= 84:
            num_tri = int(np.frombuffer(data[80:84], dtype="<u4")[0])
            max_possible = (len(data) - 84) // 50
            count = min(num_tri, max_possible)
            if count > 0:
                dt = np.dtype([
                    ("normal", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ])
                recs = np.frombuffer(data[84 : 84 + 50 * count], dtype=dt)
                tris = np.stack([recs["v0"], recs["v1"], recs["v2"]], axis=1)
                return tris.astype(np.float64)

        raise ValueError(f"Could not parse '{path}' as either binary or ASCII STL.")

    def receive_and_adapt_grid(
        self,
        stl_path: str | Path,
        config: SimulationConfig3D,
    ) -> Tuple[np.ndarray, STLObjectMetadata]:
        """
        1. Load the .stl mesh in mm.
        2. Compute its bounding box and add lateral room (X, Y) and vertical clearance (Z).
        3. Update `config.domain_x_mm`, `config.domain_y_mm`, `config.domain_z_mm`
           and `config.nx`, `config.ny`, `config.nz` to fit the centered object.
        4. Center the mesh inside the adapted 3D box and voxelize it via exact 3D ray-casting.
        """
        resolved_path = resolve_stl_path(stl_path)
        triangles = self.load_triangles_mm(resolved_path)
        all_pts = triangles.reshape(-1, 3)

        orig_min = all_pts.min(axis=0)
        orig_max = all_pts.max(axis=0)
        obj_size = np.maximum(orig_max - orig_min, 1.0)  # (Lx, Ly, Lz) in mm

        # Compute room/padding on the sides in mm
        pad_x = max(config.stl_min_padding_mm, config.stl_side_margin_ratio * float(obj_size[0]))
        pad_y = max(config.stl_min_padding_mm, config.stl_side_margin_ratio * float(obj_size[1]))
        pad_z_bottom = max(config.stl_bottom_clearance_mm, 0.20 * float(obj_size[2]))
        pad_z_top = max(config.stl_top_headroom_mm, 0.55 * float(obj_size[2]))

        domain_x = float(obj_size[0] + 2.0 * pad_x)
        domain_y = float(obj_size[1] + 2.0 * pad_y)
        domain_z = float(obj_size[2] + pad_z_bottom + pad_z_top)

        # Determine effective voxel size (mm) so grid dimensions stay within [min_grid_dim, max_grid_dim]
        max_extent = max(domain_x, domain_y, domain_z)
        target_pitch = config.voxel_size_mm
        if max_extent / target_pitch > config.max_grid_dim:
            target_pitch = max_extent / float(config.max_grid_dim)
        elif max_extent / target_pitch < config.min_grid_dim:
            target_pitch = max_extent / float(config.min_grid_dim)

        nx = int(np.clip(round(domain_x / target_pitch), config.min_grid_dim, config.max_grid_dim))
        ny = int(np.clip(round(domain_y / target_pitch), config.min_grid_dim, config.max_grid_dim))
        nz = int(np.clip(round(domain_z / target_pitch), config.min_grid_dim, config.max_grid_dim))

        # Apply adapted domain (mm) and grid dimensions to config
        config.domain_x_mm = domain_x
        config.domain_y_mm = domain_y
        config.domain_z_mm = domain_z
        config.nx = nx
        config.ny = ny
        config.nz = nz

        # Center the STL object horizontally in (X, Y) and place it with bottom clearance in Z
        obj_center_xy = 0.5 * (orig_min[:2] + orig_max[:2])
        target_center_xy = np.array([0.5 * domain_x, 0.5 * domain_y], dtype=np.float64)

        shift = np.zeros(3, dtype=np.float64)
        shift[0] = target_center_xy[0] - obj_center_xy[0]
        shift[1] = target_center_xy[1] - obj_center_xy[1]
        shift[2] = pad_z_bottom - orig_min[2]

        centered_tris = triangles + shift.reshape(1, 1, 3)
        self.centered_triangles_mm = centered_tris

        centered_pts = centered_tris.reshape(-1, 3)
        c_min = centered_pts.min(axis=0)
        c_max = centered_pts.max(axis=0)

        # Position the permanent water sink directly above the centered STL object
        # (preserve explicit user rel_x/rel_y overrides if they differ from defaults)
        if abs(config.sink.rel_x - 0.50) < 1e-6:
            config.sink.rel_x = 0.50
        if abs(config.sink.rel_y - 0.50) < 1e-6:
            config.sink.rel_y = 0.50
        sink_z_mm = min(domain_z - 3.0 * config.dz, float(c_max[2]) + 0.65 * pad_z_top)
        config.sink.rel_z = float(np.clip(sink_z_mm / domain_z, 0.72, 0.94))

        # Voxelize the centered 3D triangle mesh (Cut-Cell / Embedded Boundary or Binary Staircase)
        if getattr(config, "embedded_boundary", True):
            sub_res = max(2, int(getattr(config, "cut_cell_sub_res", 4)))
            solid_mask, theta, area_x, area_y, area_z = compute_embedded_boundary_apertures_3d(
                centered_tris, nx, ny, nz, config.dx, config.dy, config.dz, sub_res
            )
            self.theta = theta
            self.area_x = area_x
            self.area_y = area_y
            self.area_z = area_z
            cut_cells = int(np.sum((theta > 1e-4) & (theta < 1.0 - 1e-4)))
            exact_solid_vol_mm3 = float(np.sum(1.0 - theta)) * config.cell_volume_mm3
        else:
            solid_mask = voxelize_triangles_raycast_3d(
                centered_tris, nx, ny, nz, config.dx, config.dy, config.dz
            )
            self.theta = (1.0 - solid_mask.astype(np.float64))
            self.area_x = np.ones((nx, ny, nz), dtype=np.float64)
            self.area_y = np.ones((nx, ny, nz), dtype=np.float64)
            self.area_z = np.ones((nx, ny, nz), dtype=np.float64)
            self.area_x[1:, :, :] = np.where(
                (solid_mask[:-1, :, :] == 1) | (solid_mask[1:, :, :] == 1), 0.0, 1.0
            )
            self.area_y[:, 1:, :] = np.where(
                (solid_mask[:, :-1, :] == 1) | (solid_mask[:, 1:, :] == 1), 0.0, 1.0
            )
            self.area_z[:, :, 1:] = np.where(
                (solid_mask[:, :, :-1] == 1) | (solid_mask[:, :, 1:] == 1), 0.0, 1.0
            )
            cut_cells = 0
            exact_solid_vol_mm3 = float(np.sum(solid_mask > 0)) * config.cell_volume_mm3

        vox_count = int(np.sum(solid_mask > 0))
        vox_vol_mm3 = vox_count * config.cell_volume_mm3
        vox_vol_ml = vox_vol_mm3 / 1000.0
        exact_solid_vol_ml = exact_solid_vol_mm3 / 1000.0

        self.metadata = STLObjectMetadata(
            filepath=str(resolved_path.resolve()),
            num_triangles=int(len(centered_tris)),
            original_min_mm=(float(orig_min[0]), float(orig_min[1]), float(orig_min[2])),
            original_max_mm=(float(orig_max[0]), float(orig_max[1]), float(orig_max[2])),
            object_size_mm=(float(obj_size[0]), float(obj_size[1]), float(obj_size[2])),
            centered_min_mm=(float(c_min[0]), float(c_min[1]), float(c_min[2])),
            centered_max_mm=(float(c_max[0]), float(c_max[1]), float(c_max[2])),
            adapted_domain_mm=(domain_x, domain_y, domain_z),
            adapted_grid_shape=(nx, ny, nz),
            voxel_pitch_mm=(config.dx, config.dy, config.dz),
            solid_voxel_count=vox_count,
            solid_volume_mm3=vox_vol_mm3,
            solid_volume_ml=vox_vol_ml,
            embedded_boundary_enabled=bool(getattr(config, "embedded_boundary", True)),
            cut_cell_count=cut_cells,
            exact_solid_volume_ml=exact_solid_vol_ml,
        )
        return solid_mask, self.metadata
