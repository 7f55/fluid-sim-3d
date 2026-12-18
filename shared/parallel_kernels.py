"""
3D Parallel CPU (Numba prange) Kernels for the Two-Phase Incompressible
Navier-Stokes Simulation (Air & Water at 30 °C in mm/g/s/mL units).

Note: Deprecated NVIDIA CUDA GPU (`@cuda.jit`) kernels have been moved to
`deprecated/cuda_backend.py` and require `mode = "deprecated"` in `config.toml`.

Grid Coordinate Convention:
  - i in [0, nx): X axis [mm] (i=0 is Left -X, i=nx-1 is Right +X)
  - j in [0, ny): Y axis [mm] (j=0 is Front -Y, j=ny-1 is Back +Y)
  - k in [0, nz): Z axis [mm] (k=0 is Bottom/Floor -Z, k=nz-1 is Top +Z)
"""
import math
import os
import sys
import numpy as np

# Disable Numba disk caching inside PyInstaller binaries AND for the zero-disk HPC client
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


# ============================================================================
# 1. Parallel CPU 3D Kernels (@njit(parallel=True, fastmath=True))
# ============================================================================

@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def update_mixture_properties_3d_cpu(
    alpha: np.ndarray,
    solid: np.ndarray,
    rho: np.ndarray,
    nu: np.ndarray,
    rho_water: float,
    rho_air: float,
    nu_water: float,
    nu_air: float,
) -> None:
    """
    Update 3D mixture kinematic viscosity [mm^2/s] at 30 °C (constant-density
    projection keeps `rho` signature for API compatibility without redundant writes).
    """
    nx, ny, nz = alpha.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] == 1:
                    nu[i, j, k] = nu_air
                else:
                    a = alpha[i, j, k]
                    if a < 0.0:
                        a = 0.0
                    elif a > 1.0:
                        a = 1.0
                    nu[i, j, k] = a * nu_water + (1.0 - a) * nu_air


@njit(fastmath=True, cache=_NUMBA_CACHE)
def inject_permanent_sink_3d_cpu(
    alpha: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    solid: np.ndarray,
    sink_x_mm: float,
    sink_y_mm: float,
    sink_z_mm: float,
    nozzle_radius_mm: float,
    flow_rate_ml_s: float,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
) -> tuple[float, float]:
    """
    Inject water from the permanent overhead sink at the specified volumetric
    flow rate in mL/s (1 mL/s = 1000 mm^3/s).
    Returns:
      (injected_volume_ml, jet_w_mm_s)
    """
    if flow_rate_ml_s <= 0.0:
        return 0.0, 0.0

    nx, ny, nz = alpha.shape
    flow_rate_mm3_s = flow_rate_ml_s * 1000.0
    target_vol_mm3 = flow_rate_mm3_s * dt
    cell_vol_mm3 = dx * dy * dz

    kc = int(round(sink_z_mm / dz))
    kc = min(max(kc, 3), nz - 3)
    r2 = nozzle_radius_mm * nozzle_radius_mm

    # Clamp search loops to the nozzle XY bounding box
    i_min = max(1, int(math.floor((sink_x_mm - nozzle_radius_mm) / dx)) - 1)
    i_max = min(nx - 2, int(math.ceil((sink_x_mm + nozzle_radius_mm) / dx)) + 1)
    j_min = max(1, int(math.floor((sink_y_mm - nozzle_radius_mm) / dy)) - 1)
    j_max = min(ny - 2, int(math.ceil((sink_y_mm + nozzle_radius_mm) / dy)) + 1)

    # Count fluid cells in the nozzle orifice plane
    nozzle_cells = 0
    for i in range(i_min, i_max + 1):
        x_mm = (i + 0.5) * dx
        dx_c = x_mm - sink_x_mm
        if dx_c * dx_c > r2:
            continue
        for j in range(j_min, j_max + 1):
            y_mm = (j + 0.5) * dy
            dy_c = y_mm - sink_y_mm
            if dx_c * dx_c + dy_c * dy_c <= r2 and solid[i, j, kc] == 0:
                nozzle_cells += 1

    # Fallback for coarse grids where nozzle_radius_mm < 0.5 * dx: inject at nearest center cell
    use_center_fallback = False
    ic_fb = min(max(int(sink_x_mm / dx), 1), nx - 2)
    jc_fb = min(max(int(sink_y_mm / dy), 1), ny - 2)
    if nozzle_cells == 0:
        if solid[ic_fb, jc_fb, kc] == 0:
            nozzle_cells = 1
            use_center_fallback = True
        else:
            return 0.0, 0.0

    nozzle_area_mm2 = float(nozzle_cells) * dx * dy
    # Physical jet velocity w = -Q / A_nozzle (with minimum downward speed so water doesn't linger at nozzle)
    physical_speed = flow_rate_mm3_s / nozzle_area_mm2
    jet_speed_mm_s = max(420.0, physical_speed)
    jet_w = -min(jet_speed_mm_s, 3200.0)

    # Distribute injected volume `target_vol_mm3` downward from nozzle `kc` into unsaturated cells
    # so water never piles up or gets lost at the sink
    remaining_mm3 = target_vol_mm3
    for dk in range(0, kc - 1):
        kk = kc - dk
        if remaining_mm3 <= 1e-6:
            break

        if use_center_fallback:
            if solid[ic_fb, jc_fb, kk] == 0 and alpha[ic_fb, jc_fb, kk] < 0.98:
                old_a = alpha[ic_fb, jc_fb, kk]
                add_a = min(1.0 - old_a, remaining_mm3 / cell_vol_mm3)
                alpha[ic_fb, jc_fb, kk] = old_a + add_a
                remaining_mm3 -= add_a * cell_vol_mm3
                w[ic_fb, jc_fb, kk] = min(w[ic_fb, jc_fb, kk], jet_w)
            continue

        # Count available capacity in this horizontal nozzle disk slice
        avail_cells = 0
        for i in range(i_min, i_max + 1):
            x_mm = (i + 0.5) * dx
            dx_c = x_mm - sink_x_mm
            if dx_c * dx_c > r2:
                continue
            for j in range(j_min, j_max + 1):
                y_mm = (j + 0.5) * dy
                dy_c = y_mm - sink_y_mm
                if dx_c * dx_c + dy_c * dy_c <= r2 and solid[i, j, kk] == 0:
                    if alpha[i, j, kk] < 0.98:
                        avail_cells += 1

        if avail_cells == 0:
            continue

        share_alpha = remaining_mm3 / (float(avail_cells) * cell_vol_mm3)
        for i in range(i_min, i_max + 1):
            x_mm = (i + 0.5) * dx
            dx_c = x_mm - sink_x_mm
            if dx_c * dx_c > r2:
                continue
            for j in range(j_min, j_max + 1):
                y_mm = (j + 0.5) * dy
                dy_c = y_mm - sink_y_mm
                if dx_c * dx_c + dy_c * dy_c <= r2 and solid[i, j, kk] == 0:
                    old_a = alpha[i, j, kk]
                    if old_a < 0.98:
                        add_a = min(1.0 - old_a, share_alpha)
                        alpha[i, j, kk] = old_a + add_a
                        remaining_mm3 -= add_a * cell_vol_mm3
                    w[i, j, kk] = min(w[i, j, kk], jet_w)

    actual_injected_mm3 = target_vol_mm3 - max(0.0, remaining_mm3)
    return actual_injected_mm3 / 1000.0, jet_w


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def enforce_sink_jet_and_surface_deflection_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    alpha: np.ndarray,
    solid: np.ndarray,
    sink_x_mm: float,
    sink_y_mm: float,
    sink_z_mm: float,
    nozzle_radius_mm: float,
    jet_w: float,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    """
    Prescribe the downward nozzle velocity right after pressure projection so the
    pressure solver does not cancel the permanent sink jet, and convert downward
    impinging momentum right above horizontal STL solid surfaces into lateral
    spreading velocity so water sheets smoothly off the edges of the 3D blocks.
    """
    if jet_w >= -1e-6:
        return

    nx, ny, nz = alpha.shape
    kc = min(max(int(round(sink_z_mm / dz)), 3), nz - 3)
    r2 = (nozzle_radius_mm * 1.15) ** 2
    spread_r = max(nozzle_radius_mm * 3.5, 4.0 * max(dx, dy))
    spread_r2 = spread_r * spread_r
    spread_speed = max(240.0, 0.55 * abs(jet_w))

    for i in prange(1, nx - 1):
        x_mm = (i + 0.5) * dx
        dx_c = x_mm - sink_x_mm
        if dx_c * dx_c > spread_r2:
            continue
        for j in range(1, ny - 1):
            y_mm = (j + 0.5) * dy
            dy_c = y_mm - sink_y_mm
            dist2 = dx_c * dx_c + dy_c * dy_c
            if dist2 > spread_r2:
                continue

            # Walk downward from the nozzle `kc` so jet core stops at the first obstacle
            hit_obstacle = False
            for k in range(kc, 1, -1):
                if solid[i, j, k] == 1:
                    hit_obstacle = True
                    continue
                a = alpha[i, j, k]
                if a <= 0.01:
                    continue

                # 1. Maintain downward stream velocity inside the sink core above the first obstacle
                if (not hit_obstacle) and dist2 <= r2 and solid[i, j, k - 1] == 0 and solid[i, j, k - 2] == 0:
                    w[i, j, k] = min(w[i, j, k], 0.85 * jet_w)

                # 2. Impinging deflection on top of interior STL solid blocks (exclude domain floor k=0)
                if k >= 3 and (solid[i, j, k - 1] == 1 or solid[i, j, k - 2] == 1):
                    dist = math.sqrt(dist2) + 1e-3
                    rx = dx_c / dist
                    ry = dy_c / dist
                    if dist < 1.5 * dx:
                        rx = 1.0 if ((i + j) & 1) == 0 else -1.0
                        ry = 1.0 if (i & 1) == 0 else -1.0
                    new_u = u[i, j, k] + 0.65 * (spread_speed * rx - u[i, j, k])
                    new_v = v[i, j, k] + 0.65 * (spread_speed * ry - v[i, j, k])
                    if (new_u > 0.0 and solid[i + 1, j, k] == 1) or (new_u < 0.0 and solid[i - 1, j, k] == 1):
                        new_u = 0.0
                    if (new_v > 0.0 and solid[i, j + 1, k] == 1) or (new_v < 0.0 and solid[i, j - 1, k] == 1):
                        new_v = 0.0
                    u[i, j, k] = new_u
                    v[i, j, k] = new_v
                    if solid[i, j, k - 1] == 1 and w[i, j, k] < 0.0:
                        w[i, j, k] = 0.0


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def apply_body_and_surface_forces_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    alpha: np.ndarray,
    solid: np.ndarray,
    gx: float,
    gy: float,
    gz: float,
    sigma_g_s2: float,
    rho_water: float,
    rho_air: float,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
) -> None:
    """
    Apply 3D gravitational acceleration (along -Z: gz = -9810 mm/s^2) and
    3D Continuum Surface Force (CSF) surface tension at the Air-Water interface.
    """
    nx, ny, nz = alpha.shape
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_2dz = 0.5 / dz
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    u[i, j, k] = 0.0
                    v[i, j, k] = 0.0
                    w[i, j, k] = 0.0
                    continue

                a = alpha[i, j, k]
                if a <= 1e-4:
                    continue

                # Any cell containing water experiences downward gravitational acceleration gz
                # (boosted for dilute spray/sheets so thin water films fall at full physical gravity)
                rho_m = a * rho_water + (1.0 - a) * rho_air
                buoyancy_factor = max(0.85, (a * (rho_water - rho_air)) / rho_m)

                fx = gx * buoyancy_factor
                fy = gy * buoyancy_factor
                fz = gz * buoyancy_factor

                if 0.02 < a < 0.98:
                    da_dx = (alpha[i + 1, j, k] - alpha[i - 1, j, k]) * inv_2dx
                    da_dy = (alpha[i, j + 1, k] - alpha[i, j - 1, k]) * inv_2dy
                    da_dz = (alpha[i, j, k + 1] - alpha[i, j, k - 1]) * inv_2dz
                    grad_mag = math.sqrt(da_dx * da_dx + da_dy * da_dy + da_dz * da_dz)

                    if grad_mag > 1e-4:
                        lap_a = (
                            (alpha[i + 1, j, k] - 2.0 * a + alpha[i - 1, j, k]) * inv_dx2
                            + (alpha[i, j + 1, k] - 2.0 * a + alpha[i, j - 1, k]) * inv_dy2
                            + (alpha[i, j, k + 1] - 2.0 * a + alpha[i, j, k - 1]) * inv_dz2
                        )
                        st_coeff = -sigma_g_s2 * lap_a / (rho_m * (grad_mag + 1e-2))
                        max_acc = 3000.0
                        fx += min(max(st_coeff * da_dx, -max_acc), max_acc)
                        fy += min(max(st_coeff * da_dy, -max_acc), max_acc)
                        fz += min(max(st_coeff * da_dz, -max_acc), max_acc)

                u[i, j, k] += dt * fx
                v[i, j, k] += dt * fy
                w[i, j, k] += dt * fz


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def _vorticity_confinement_3d_core(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    omega_mag: np.ndarray,
    wx_buf: np.ndarray,
    wy_buf: np.ndarray,
    wz_buf: np.ndarray,
    solid: np.ndarray,
    eps: float,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
) -> None:
    """
    Race-free two-pass 3D vorticity confinement:
      Pass 1 computes curl(u) -> (wx_buf, wy_buf, wz_buf) and |curl(u)| -> omega_mag.
      Pass 2 reads only omega_mag & (wx, wy, wz) buffers and updates u, v, w at (i, j, k),
      eliminating the multithreaded prange read/write race and halving curl FLOPs.
    """
    nx, ny, nz = u.shape
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_2dz = 0.5 / dz

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    omega_mag[i, j, k] = 0.0
                    wx_buf[i, j, k] = 0.0
                    wy_buf[i, j, k] = 0.0
                    wz_buf[i, j, k] = 0.0
                    continue
                dw_dy = (w[i, j + 1, k] - w[i, j - 1, k]) * inv_2dy
                dv_dz = (v[i, j, k + 1] - v[i, j, k - 1]) * inv_2dz
                du_dz = (u[i, j, k + 1] - u[i, j, k - 1]) * inv_2dz
                dw_dx = (w[i + 1, j, k] - w[i - 1, j, k]) * inv_2dx
                dv_dx = (v[i + 1, j, k] - v[i - 1, j, k]) * inv_2dx
                du_dy = (u[i, j + 1, k] - u[i, j - 1, k]) * inv_2dy

                wx = dw_dy - dv_dz
                wy = du_dz - dw_dx
                wz = dv_dx - du_dy
                wx_buf[i, j, k] = wx
                wy_buf[i, j, k] = wy
                wz_buf[i, j, k] = wz
                omega_mag[i, j, k] = math.sqrt(wx * wx + wy * wy + wz * wz)

    if eps <= 0.0:
        return

    h_avg = (dx + dy + dz) / 3.0
    scale = dt * eps * h_avg
    for i in prange(2, nx - 2):
        for j in range(2, ny - 2):
            for k in range(2, nz - 2):
                if solid[i, j, k] == 1:
                    continue
                d_om_x = (omega_mag[i + 1, j, k] - omega_mag[i - 1, j, k]) * inv_2dx
                d_om_y = (omega_mag[i, j + 1, k] - omega_mag[i, j - 1, k]) * inv_2dy
                d_om_z = (omega_mag[i, j, k + 1] - omega_mag[i, j, k - 1]) * inv_2dz
                norm = math.sqrt(d_om_x * d_om_x + d_om_y * d_om_y + d_om_z * d_om_z) + 1e-6
                nx_v = d_om_x / norm
                ny_v = d_om_y / norm
                nz_v = d_om_z / norm

                wx = wx_buf[i, j, k]
                wy = wy_buf[i, j, k]
                wz = wz_buf[i, j, k]

                cx = ny_v * wz - nz_v * wy
                cy = nz_v * wx - nx_v * wz
                cz = nx_v * wy - ny_v * wx

                u[i, j, k] += scale * cx
                v[i, j, k] += scale * cy
                w[i, j, k] += scale * cz


def compute_vorticity_confinement_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    omega_mag: np.ndarray,
    solid: np.ndarray,
    eps: float,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    wx_buf: np.ndarray | None = None,
    wy_buf: np.ndarray | None = None,
    wz_buf: np.ndarray | None = None,
) -> None:
    """
    Compute 3D vorticity magnitude |curl(u)| and apply race-free 3D vorticity confinement.
    Optionally accepts pre-allocated scratch buffers (wx_buf, wy_buf, wz_buf) to avoid allocation.
    """
    if wx_buf is not None and wy_buf is not None and wz_buf is not None:
        _vorticity_confinement_3d_core(
            u, v, w, omega_mag, wx_buf, wy_buf, wz_buf, solid, eps, dx, dy, dz, dt
        )
    else:
        _wx = np.empty_like(u)
        _wy = np.empty_like(v)
        _wz = np.empty_like(w)
        _vorticity_confinement_3d_core(
            u, v, w, omega_mag, _wx, _wy, _wz, solid, eps, dx, dy, dz, dt
        )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def diffuse_velocity_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    u_out: np.ndarray,
    v_out: np.ndarray,
    w_out: np.ndarray,
    nu: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
) -> None:
    """
    3D viscous diffusion step using 30 °C kinematic viscosity [mm^2/s].
    """
    nx, ny, nz = u.shape
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    # Preserve boundary faces in u_out/v_out/w_out so buffer swaps never re-introduce stale values
    for j in prange(ny):
        for k in range(nz):
            u_out[0, j, k] = u[0, j, k]
            v_out[0, j, k] = v[0, j, k]
            w_out[0, j, k] = w[0, j, k]
            u_out[nx - 1, j, k] = u[nx - 1, j, k]
            v_out[nx - 1, j, k] = v[nx - 1, j, k]
            w_out[nx - 1, j, k] = w[nx - 1, j, k]

    for i in prange(nx):
        for k in range(nz):
            u_out[i, 0, k] = u[i, 0, k]
            v_out[i, 0, k] = v[i, 0, k]
            w_out[i, 0, k] = w[i, 0, k]
            u_out[i, ny - 1, k] = u[i, ny - 1, k]
            v_out[i, ny - 1, k] = v[i, ny - 1, k]
            w_out[i, ny - 1, k] = w[i, ny - 1, k]

    for i in prange(nx):
        for j in range(ny):
            u_out[i, j, 0] = u[i, j, 0]
            v_out[i, j, 0] = v[i, j, 0]
            w_out[i, j, 0] = w[i, j, 0]
            u_out[i, j, nz - 1] = u[i, j, nz - 1]
            v_out[i, j, nz - 1] = v[i, j, nz - 1]
            w_out[i, j, nz - 1] = w[i, j, nz - 1]

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    u_out[i, j, k] = 0.0
                    v_out[i, j, k] = 0.0
                    w_out[i, j, k] = 0.0
                    continue

                visc = nu[i, j, k]
                rx = min(0.12, visc * dt * inv_dx2)
                ry = min(0.12, visc * dt * inv_dy2)
                rz = min(0.12, visc * dt * inv_dz2)

                uc = u[i, j, k]
                vc = v[i, j, k]
                wc = w[i, j, k]

                u_out[i, j, k] = (
                    uc
                    + rx * (u[i + 1, j, k] - 2.0 * uc + u[i - 1, j, k])
                    + ry * (u[i, j + 1, k] - 2.0 * uc + u[i, j - 1, k])
                    + rz * (u[i, j, k + 1] - 2.0 * uc + u[i, j, k - 1])
                )
                v_out[i, j, k] = (
                    vc
                    + rx * (v[i + 1, j, k] - 2.0 * vc + v[i - 1, j, k])
                    + ry * (v[i, j + 1, k] - 2.0 * vc + v[i, j - 1, k])
                    + rz * (v[i, j, k + 1] - 2.0 * vc + v[i, j, k - 1])
                )
                w_out[i, j, k] = (
                    wc
                    + rx * (w[i + 1, j, k] - 2.0 * wc + w[i - 1, j, k])
                    + ry * (w[i, j + 1, k] - 2.0 * wc + w[i, j - 1, k])
                    + rz * (w[i, j, k + 1] - 2.0 * wc + w[i, j, k - 1])
                )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def advect_field_3d_cpu(
    field: np.ndarray,
    field_new: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    is_vof: bool,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
) -> None:
    """
    3D Solid-Aware Semi-Lagrangian Advection.
    Near STL solid boundaries, weights only fluid corners of the 2x2x2 interpolation
    stencil so water never gets blocked or lost at solid surfaces.
    """
    nx, ny, nz = field.shape
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] == 1:
                    field_new[i, j, k] = 0.0
                    continue

                x = i - u[i, j, k] * dt * inv_dx
                y = j - v[i, j, k] * dt * inv_dy
                z = k - w[i, j, k] * dt * inv_dz

                out_left = (not wall_left) and (x < 0.0)
                out_right = (not wall_right) and (x > nx - 1.001)
                out_front = (not wall_front) and (y < 0.0)
                out_back = (not wall_back) and (y > ny - 1.001)
                out_bottom = (not wall_bottom) and (z < 0.0)
                out_top = (not wall_top) and (z > nz - 1.001)

                if out_left or out_right or out_front or out_back or out_bottom or out_top:
                    if is_vof:
                        field_new[i, j, k] = 0.0
                        continue

                xc = min(max(x, 0.5 if wall_left else 0.0), (nx - 1.5) if wall_right else (nx - 1.001))
                yc = min(max(y, 0.5 if wall_front else 0.0), (ny - 1.5) if wall_back else (ny - 1.001))
                zc = min(max(z, 0.5 if wall_bottom else 0.0), (nz - 1.5) if wall_top else (nz - 1.001))

                # Ray-march along backtrace to prevent tunneling across thin STL walls/floors
                dx_bt = xc - i
                dy_bt = yc - j
                dz_bt = zc - k
                max_disp = max(abs(dx_bt), max(abs(dy_bt), abs(dz_bt)))
                if max_disp > 0.75:
                    steps = int(max_disp * 2.0) + 1
                    if steps > 96:
                        steps = 96
                    inv_s = 1.0 / steps
                    last_x = float(i)
                    last_y = float(j)
                    last_z = float(k)
                    for st in range(1, steps + 1):
                        frac = st * inv_s
                        tx = i + dx_bt * frac
                        ty = j + dy_bt * frac
                        tz = k + dz_bt * frac
                        ti = int(tx + 0.5)
                        tj = int(ty + 0.5)
                        tk = int(tz + 0.5)
                        if ti < 0:
                            ti = 0
                        elif ti >= nx:
                            ti = nx - 1
                        if tj < 0:
                            tj = 0
                        elif tj >= ny:
                            tj = ny - 1
                        if tk < 0:
                            tk = 0
                        elif tk >= nz:
                            tk = nz - 1
                        if solid[ti, tj, tk] == 1:
                            xc = last_x
                            yc = last_y
                            zc = last_z
                            break
                        last_x = tx
                        last_y = ty
                        last_z = tz

                i0 = int(xc)
                j0 = int(yc)
                k0 = int(zc)
                i1 = min(i0 + 1, nx - 1)
                j1 = min(j0 + 1, ny - 1)
                k1 = min(k0 + 1, nz - 1)

                sx = xc - i0
                sy = yc - j0
                sz = zc - k0
                sx0 = 1.0 - sx
                sy0 = 1.0 - sy
                sz0 = 1.0 - sz

                # Solid-aware trilinear interpolation: sum only over fluid (non-solid) stencil corners
                val_sum = 0.0
                wt_sum = 0.0

                for di in range(2):
                    ii = i0 if di == 0 else i1
                    wx = sx0 if di == 0 else sx
                    for dj in range(2):
                        jj = j0 if dj == 0 else j1
                        wy = sy0 if dj == 0 else sy
                        for dk in range(2):
                            kk = k0 if dk == 0 else k1
                            wz = sz0 if dk == 0 else sz
                            if solid[ii, jj, kk] == 0:
                                w_corner = wx * wy * wz
                                val_sum += w_corner * field[ii, jj, kk]
                                wt_sum += w_corner

                if wt_sum > 1e-8:
                    val = val_sum / wt_sum
                else:
                    val = field[i, j, k]

                if is_vof:
                    if val < 1e-5:
                        val = 0.0
                    elif val > 1.0:
                        val = 1.0

                field_new[i, j, k] = val


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def advect_velocity_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    u_new: np.ndarray,
    v_new: np.ndarray,
    w_new: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
) -> None:
    """
    Fused 3-component solid-aware Semi-Lagrangian velocity advection.
    Computes the backtrace, solid ray-march, and 2x2x2 fluid-corner weights ONCE per voxel
    instead of 3 times (~3x faster than calling advect_field_3d_cpu separately for u, v, w).
    """
    nx, ny, nz = u.shape
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] == 1:
                    u_new[i, j, k] = 0.0
                    v_new[i, j, k] = 0.0
                    w_new[i, j, k] = 0.0
                    continue

                x = i - u[i, j, k] * dt * inv_dx
                y = j - v[i, j, k] * dt * inv_dy
                z = k - w[i, j, k] * dt * inv_dz

                xc = min(max(x, 0.5 if wall_left else 0.0), (nx - 1.5) if wall_right else (nx - 1.001))
                yc = min(max(y, 0.5 if wall_front else 0.0), (ny - 1.5) if wall_back else (ny - 1.001))
                zc = min(max(z, 0.5 if wall_bottom else 0.0), (nz - 1.5) if wall_top else (nz - 1.001))

                dx_bt = xc - i
                dy_bt = yc - j
                dz_bt = zc - k
                max_disp = max(abs(dx_bt), max(abs(dy_bt), abs(dz_bt)))
                if max_disp > 0.75:
                    steps = int(max_disp * 2.0) + 1
                    if steps > 96:
                        steps = 96
                    inv_s = 1.0 / steps
                    last_x = float(i)
                    last_y = float(j)
                    last_z = float(k)
                    for st in range(1, steps + 1):
                        frac = st * inv_s
                        tx = i + dx_bt * frac
                        ty = j + dy_bt * frac
                        tz = k + dz_bt * frac
                        ti = int(tx + 0.5)
                        tj = int(ty + 0.5)
                        tk = int(tz + 0.5)
                        if ti < 0:
                            ti = 0
                        elif ti >= nx:
                            ti = nx - 1
                        if tj < 0:
                            tj = 0
                        elif tj >= ny:
                            tj = ny - 1
                        if tk < 0:
                            tk = 0
                        elif tk >= nz:
                            tk = nz - 1
                        if solid[ti, tj, tk] == 1:
                            xc = last_x
                            yc = last_y
                            zc = last_z
                            break
                        last_x = tx
                        last_y = ty
                        last_z = tz

                i0 = int(xc)
                j0 = int(yc)
                k0 = int(zc)
                i1 = min(i0 + 1, nx - 1)
                j1 = min(j0 + 1, ny - 1)
                k1 = min(k0 + 1, nz - 1)

                sx = xc - i0
                sy = yc - j0
                sz = zc - k0
                sx0 = 1.0 - sx
                sy0 = 1.0 - sy
                sz0 = 1.0 - sz

                u_sum = 0.0
                v_sum = 0.0
                w_sum = 0.0
                wt_sum = 0.0

                for di in range(2):
                    ii = i0 if di == 0 else i1
                    wx = sx0 if di == 0 else sx
                    for dj in range(2):
                        jj = j0 if dj == 0 else j1
                        wy = sy0 if dj == 0 else sy
                        for dk in range(2):
                            kk = k0 if dk == 0 else k1
                            wz = sz0 if dk == 0 else sz
                            if solid[ii, jj, kk] == 0:
                                w_corner = wx * wy * wz
                                u_sum += w_corner * u[ii, jj, kk]
                                v_sum += w_corner * v[ii, jj, kk]
                                w_sum += w_corner * w[ii, jj, kk]
                                wt_sum += w_corner

                if wt_sum > 1e-8:
                    inv_wt = 1.0 / wt_sum
                    u_new[i, j, k] = u_sum * inv_wt
                    v_new[i, j, k] = v_sum * inv_wt
                    w_new[i, j, k] = w_sum * inv_wt
                else:
                    u_new[i, j, k] = u[i, j, k]
                    v_new[i, j, k] = v[i, j, k]
                    w_new[i, j, k] = w[i, j, k]


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def conserve_and_sharpen_vof_3d_cpu(
    alpha: np.ndarray,
    solid: np.ndarray,
    target_total_alpha_sum: float,
    theta: np.ndarray | None = None,
) -> None:
    """
    Global VOF Mass Conservation & Interface Compression step:
    Ensures that 3D semi-Lagrangian interpolation never artificially loses or creates
    water mass inside the domain, while keeping the water jet/streams crisp.
    When Cut-Cell / Embedded Boundary `theta` is provided, integrates exact fluid-volume
    weighted water volume: V_water = sum(alpha[i,j,k] * theta[i,j,k]) * dV.
    """
    nx, ny, nz = alpha.shape
    slice_sums = np.zeros(nx, dtype=np.float64)
    if theta is not None:
        for i in prange(1, nx - 1):
            local_sum = 0.0
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    th = theta[i, j, k]
                    if th > 1e-4:
                        a = alpha[i, j, k]
                        if a > 1e-4:
                            local_sum += a * th
            slice_sums[i] = local_sum
    else:
        for i in prange(1, nx - 1):
            local_sum = 0.0
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    if solid[i, j, k] == 0:
                        a = alpha[i, j, k]
                        if a > 1e-4:
                            local_sum += a
            slice_sums[i] = local_sum

    current_sum = 0.0
    for i in range(1, nx - 1):
        current_sum += slice_sums[i]

    if current_sum <= 1e-6 or target_total_alpha_sum <= 0.0:
        return

    scale = target_total_alpha_sum / current_sum
    # Clamp single-step correction factor to a smooth physical range
    scale = min(max(scale, 0.85), 1.35)

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 0:
                    a = alpha[i, j, k] * scale
                    if a < 1e-4:
                        alpha[i, j, k] = 0.0
                    elif a > 1.0:
                        alpha[i, j, k] = 1.0
                    else:
                        alpha[i, j, k] = a


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def compute_divergence_eb_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    div: np.ndarray,
    theta: np.ndarray,
    area_x: np.ndarray,
    area_y: np.ndarray,
    area_z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    """
    Cut-Cell / Embedded Boundary Finite-Volume Velocity Divergence:
      div(u)_{i,j,k} = (Ax_{i+1/2} u_{i+1/2} - Ax_{i-1/2} u_{i-1/2}) / dx
                     + (Ay_{j+1/2} v_{j+1/2} - Ay_{j-1/2} v_{j-1/2}) / dy
                     + (Az_{k+1/2} w_{k+1/2} - Az_{k-1/2} w_{k-1/2}) / dz
    Stores the integrated face-flux divergence in `div[i, j, k]` for the variable-coefficient
    Red-Black SOR pressure solver (eliminating small-cell division instability as theta -> 0).
    """
    nx, ny, nz = u.shape
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if theta[i, j, k] <= 1e-4:
                    div[i, j, k] = 0.0
                    continue

                uc = u[i, j, k]
                vc = v[i, j, k]
                wc = w[i, j, k]

                ax_r = area_x[i + 1, j, k]
                ax_l = area_x[i, j, k]
                ay_b = area_y[i, j + 1, k]
                ay_f = area_y[i, j, k]
                az_t = area_z[i, j, k + 1]
                az_d = area_z[i, j, k]

                ur_f = 0.5 * (uc + u[i + 1, j, k]) if ax_r > 1e-4 else 0.0
                ul_f = 0.5 * (u[i - 1, j, k] + uc) if ax_l > 1e-4 else 0.0
                vb_f = 0.5 * (vc + v[i, j + 1, k]) if ay_b > 1e-4 else 0.0
                vf_f = 0.5 * (v[i, j - 1, k] + vc) if ay_f > 1e-4 else 0.0
                wt_f = 0.5 * (wc + w[i, j, k + 1]) if az_t > 1e-4 else 0.0
                wd_f = 0.5 * (w[i, j, k - 1] + wc) if az_d > 1e-4 else 0.0

                div[i, j, k] = (
                    (ax_r * ur_f - ax_l * ul_f) * inv_dx
                    + (ay_b * vb_f - ay_f * vf_f) * inv_dy
                    + (az_t * wt_f - az_d * wd_f) * inv_dz
                )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def solve_pressure_red_black_eb_3d_cpu(
    p: np.ndarray,
    div: np.ndarray,
    theta: np.ndarray,
    area_x: np.ndarray,
    area_y: np.ndarray,
    area_z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    omega_sor: float,
    iterations: int,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
) -> None:
    """
    Cut-Cell / Embedded Boundary 3D Variable-Coefficient Red-Black SOR Pressure Poisson Solver.
    Each face flux scales by its open face area fraction (Ax, Ay, Az), enforcing exact
    no-penetration Neumann boundary conditions (dp/dn = 0) on angled/curved STL facets.
    """
    nx, ny, nz = p.shape
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    for _ in range(iterations):
        for color in range(2):
            for i in prange(1, nx - 1):
                for j in range(1, ny - 1):
                    start_k = 1 + ((i + j + 1 + color) & 1)
                    for k in range(start_k, nz - 1, 2):
                        if theta[i, j, k] <= 1e-4:
                            p[i, j, k] = 0.0
                            continue

                        wx_r = area_x[i + 1, j, k] * inv_dx2
                        wx_l = area_x[i, j, k] * inv_dx2
                        wy_b = area_y[i, j + 1, k] * inv_dy2
                        wy_f = area_y[i, j, k] * inv_dy2
                        wz_t = area_z[i, j, k + 1] * inv_dz2
                        wz_d = area_z[i, j, k] * inv_dz2

                        diag = wx_r + wx_l + wy_b + wy_f + wz_t + wz_d
                        if diag <= 1e-12:
                            p[i, j, k] = 0.0
                            continue

                        pc = p[i, j, k]
                        rhs_sum = (
                            wx_r * p[i + 1, j, k]
                            + wx_l * p[i - 1, j, k]
                            + wy_b * p[i, j + 1, k]
                            + wy_f * p[i, j - 1, k]
                            + wz_t * p[i, j, k + 1]
                            + wz_d * p[i, j, k - 1]
                            - div[i, j, k]
                        )
                        p_new = rhs_sum / diag
                        p[i, j, k] = (1.0 - omega_sor) * pc + omega_sor * p_new

            for j in prange(ny):
                for k in range(nz):
                    p[0, j, k] = p[1, j, k] if (wall_left or inflow_left) else 0.0
                    p[nx - 1, j, k] = p[nx - 2, j, k] if wall_right else 0.0

            for i in prange(nx):
                for k in range(nz):
                    p[i, 0, k] = p[i, 1, k] if wall_front else 0.0
                    p[i, ny - 1, k] = p[i, ny - 2, k] if wall_back else 0.0

            for i in prange(nx):
                for j in range(ny):
                    p[i, j, 0] = p[i, j, 1] if wall_bottom else 0.0
                    p[i, j, nz - 1] = p[i, j, nz - 2] if wall_top else 0.0


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def project_velocity_eb_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    theta: np.ndarray,
    area_x: np.ndarray,
    area_y: np.ndarray,
    area_z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    """
    Cut-Cell / Embedded Boundary Velocity Projection:
    Weights pressure gradients by open face area fractions (Ax, Ay, Az) and prevents
    normal penetration into closed faces while allowing smooth tangential slip along
    angled or partially open cut cells.
    """
    nx, ny, nz = u.shape
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_2dz = 0.5 / dz

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if theta[i, j, k] <= 1e-4:
                    u[i, j, k] = 0.0
                    v[i, j, k] = 0.0
                    w[i, j, k] = 0.0
                    continue

                pc = p[i, j, k]
                ax_r = area_x[i + 1, j, k]
                ax_l = area_x[i, j, k]
                ay_b = area_y[i, j + 1, k]
                ay_f = area_y[i, j, k]
                az_t = area_z[i, j, k + 1]
                az_d = area_z[i, j, k]

                dp_dx = (ax_r * (p[i + 1, j, k] - pc) + ax_l * (pc - p[i - 1, j, k])) * inv_2dx
                dp_dy = (ay_b * (p[i, j + 1, k] - pc) + ay_f * (pc - p[i, j - 1, k])) * inv_2dy
                dp_dz = (az_t * (p[i, j, k + 1] - pc) + az_d * (pc - p[i, j, k - 1])) * inv_2dz

                u[i, j, k] -= dp_dx
                v[i, j, k] -= dp_dy
                w[i, j, k] -= dp_dz

                if ax_r <= 1e-4 and u[i, j, k] > 0.0:
                    u[i, j, k] = 0.0
                if ax_l <= 1e-4 and u[i, j, k] < 0.0:
                    u[i, j, k] = 0.0
                if ay_b <= 1e-4 and v[i, j, k] > 0.0:
                    v[i, j, k] = 0.0
                if ay_f <= 1e-4 and v[i, j, k] < 0.0:
                    v[i, j, k] = 0.0
                if az_t <= 1e-4 and w[i, j, k] > 0.0:
                    w[i, j, k] = 0.0
                if az_d <= 1e-4 and w[i, j, k] < 0.0:
                    w[i, j, k] = 0.0


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def compute_divergence_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    div: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    """
    Compute 3D velocity divergence div(u) = du/dx + dv/dy + dw/dz in parallel.
    """
    nx, ny, nz = u.shape
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_2dz = 0.5 / dz

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    div[i, j, k] = 0.0
                    continue

                ur = 0.0 if solid[i + 1, j, k] == 1 else u[i + 1, j, k]
                ul = 0.0 if solid[i - 1, j, k] == 1 else u[i - 1, j, k]
                vb = 0.0 if solid[i, j + 1, k] == 1 else v[i, j + 1, k]
                vf = 0.0 if solid[i, j - 1, k] == 1 else v[i, j - 1, k]
                wt = 0.0 if solid[i, j, k + 1] == 1 else w[i, j, k + 1]
                wb = 0.0 if solid[i, j, k - 1] == 1 else w[i, j, k - 1]

                div[i, j, k] = (ur - ul) * inv_2dx + (vb - vf) * inv_2dy + (wt - wb) * inv_2dz


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def solve_pressure_red_black_3d_cpu(
    p: np.ndarray,
    div: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    omega_sor: float,
    iterations: int,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
) -> None:
    """
    3D 7-Point Stencil Red-Black Gauss-Seidel / SOR Pressure Poisson Solver.
    """
    nx, ny, nz = p.shape
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)
    inv_diag = 1.0 / (2.0 * (inv_dx2 + inv_dy2 + inv_dz2))

    for _ in range(iterations):
        for color in range(2):
            for i in prange(1, nx - 1):
                for j in range(1, ny - 1):
                    start_k = 1 + ((i + j + 1 + color) & 1)
                    for k in range(start_k, nz - 1, 2):
                        if solid[i, j, k] == 1:
                            p[i, j, k] = 0.0
                            continue

                        pc = p[i, j, k]
                        pr = pc if solid[i + 1, j, k] == 1 else p[i + 1, j, k]
                        pl = pc if solid[i - 1, j, k] == 1 else p[i - 1, j, k]
                        pb = pc if solid[i, j + 1, k] == 1 else p[i, j + 1, k]
                        pf = pc if solid[i, j - 1, k] == 1 else p[i, j - 1, k]
                        pt = pc if solid[i, j, k + 1] == 1 else p[i, j, k + 1]
                        pd = pc if solid[i, j, k - 1] == 1 else p[i, j, k - 1]

                        p_new = inv_diag * (
                            inv_dx2 * (pr + pl)
                            + inv_dy2 * (pb + pf)
                            + inv_dz2 * (pt + pd)
                            - div[i, j, k]
                        )
                        p[i, j, k] = (1.0 - omega_sor) * pc + omega_sor * p_new

            for j in prange(ny):
                for k in range(nz):
                    p[0, j, k] = p[1, j, k] if (wall_left or inflow_left) else 0.0
                    p[nx - 1, j, k] = p[nx - 2, j, k] if wall_right else 0.0

            for i in prange(nx):
                for k in range(nz):
                    p[i, 0, k] = p[i, 1, k] if wall_front else 0.0
                    p[i, ny - 1, k] = p[i, ny - 2, k] if wall_back else 0.0

            for i in prange(nx):
                for j in range(ny):
                    p[i, j, 0] = p[i, j, 1] if wall_bottom else 0.0
                    p[i, j, nz - 1] = p[i, j, nz - 2] if wall_top else 0.0


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def project_velocity_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    """
    Subtract 3D pressure gradient from velocity field to enforce incompressibility.
    """
    nx, ny, nz = u.shape
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_2dz = 0.5 / dz

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    u[i, j, k] = 0.0
                    v[i, j, k] = 0.0
                    w[i, j, k] = 0.0
                    continue

                pc = p[i, j, k]
                pr = pc if solid[i + 1, j, k] == 1 else p[i + 1, j, k]
                pl = pc if solid[i - 1, j, k] == 1 else p[i - 1, j, k]
                pb = pc if solid[i, j + 1, k] == 1 else p[i, j + 1, k]
                pf = pc if solid[i, j - 1, k] == 1 else p[i, j - 1, k]
                pt = pc if solid[i, j, k + 1] == 1 else p[i, j, k + 1]
                pd = pc if solid[i, j, k - 1] == 1 else p[i, j, k - 1]

                u[i, j, k] -= (pr - pl) * inv_2dx
                v[i, j, k] -= (pb - pf) * inv_2dy
                w[i, j, k] -= (pt - pd) * inv_2dz

                if solid[i + 1, j, k] == 1 and u[i, j, k] > 0.0:
                    u[i, j, k] = 0.0
                if solid[i - 1, j, k] == 1 and u[i, j, k] < 0.0:
                    u[i, j, k] = 0.0
                if solid[i, j + 1, k] == 1 and v[i, j, k] > 0.0:
                    v[i, j, k] = 0.0
                if solid[i, j - 1, k] == 1 and v[i, j, k] < 0.0:
                    v[i, j, k] = 0.0
                if solid[i, j, k + 1] == 1 and w[i, j, k] > 0.0:
                    w[i, j, k] = 0.0
                if solid[i, j, k - 1] == 1 and w[i, j, k] < 0.0:
                    w[i, j, k] = 0.0


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def apply_box_boundaries_and_measure_outflow_3d_cpu(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    alpha: np.ndarray,
    smoke: np.ndarray,
    solid: np.ndarray,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    wind_mode_id: int,
    wind_speed_mm_s: float,
    turb_intensity: float,
    turb_freq_hz: float,
    sim_time: float,
    near_floor_max_k: int,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
) -> tuple[float, float, float]:
    """
    Enforces the 6 selectable box boundaries (True = Solid Wall, False = Open/Disappear)
    and measures the water volume [mL] leaving by:
      1. The open Floor (-Z boundary & bottom drainage plane, ONLY when wall_bottom is False)
      2. The open Lateral Borders close to the floor (k <= near_floor_max_k on open -X/+X/-Y/+Y)
      3. Any upper open boundaries including open Top (+Z) without corner double-counting.

    Returns:
      (floor_outflow_ml, near_floor_wall_outflow_ml, upper_open_outflow_ml) during this substep dt.
    """
    nx, ny, nz = alpha.shape
    cell_vol = dx * dy * dz

    floor_vol_mm3 = 0.0
    near_wall_vol_mm3 = 0.0
    upper_open_vol_mm3 = 0.0

    k_limit = min(max(near_floor_max_k, 0), nz - 2)

    # 1. Measure & drain water reaching the open Floor boundary layer (k = 0..2)
    if not wall_bottom:
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for kk in (1, 2):
                    a_bot = alpha[i, j, kk]
                    if a_bot > 1e-5 and solid[i, j, kk] == 0:
                        w_down = max(0.0, -w[i, j, kk])
                        drained_a = min(a_bot, (w_down * dt / dz) * a_bot)
                        floor_vol_mm3 += drained_a * cell_vol
                        alpha[i, j, kk] -= drained_a
                if alpha[i, j, 0] > 1e-5:
                    floor_vol_mm3 += alpha[i, j, 0] * cell_vol
                    alpha[i, j, 0] = 0.0

    # 2. Measure & drain water leaving on open perimeter borders close to the floor (k <= k_limit)
    # Only accumulate outflow on OPEN sides (never phantom-drain solid walls).
    # Each drain subtracts from `alpha` immediately so corner cells are never double-counted.
    for k in range(1, k_limit + 1):
        # Avoid re-counting vertical drainage already drained by open floor at k in (1, 2)
        w_term_scale = 0.5 if (wall_bottom or k > 2) else 0.0
        for j in range(1, ny - 1):
            # Left (-X)
            if not wall_left:
                for ii in (1, 2):
                    a_l = alpha[ii, j, k]
                    if a_l > 1e-5 and solid[ii, j, k] == 0:
                        u_out = max(0.0, -u[ii, j, k])
                        w_down = max(0.0, -w[ii, j, k])
                        frac = min(1.0, (u_out / dx + w_term_scale * w_down / dz) * dt)
                        drained_a = a_l * frac
                        near_wall_vol_mm3 += drained_a * cell_vol
                        alpha[ii, j, k] -= drained_a
                if alpha[0, j, k] > 1e-5:
                    near_wall_vol_mm3 += alpha[0, j, k] * cell_vol
                    alpha[0, j, k] = 0.0

            # Right (+X)
            if not wall_right:
                for ii in (nx - 3, nx - 2):
                    a_r = alpha[ii, j, k]
                    if a_r > 1e-5 and solid[ii, j, k] == 0:
                        u_out = max(0.0, u[ii, j, k])
                        w_down = max(0.0, -w[ii, j, k])
                        frac = min(1.0, (u_out / dx + w_term_scale * w_down / dz) * dt)
                        drained_a = a_r * frac
                        near_wall_vol_mm3 += drained_a * cell_vol
                        alpha[ii, j, k] -= drained_a
                if alpha[nx - 1, j, k] > 1e-5:
                    near_wall_vol_mm3 += alpha[nx - 1, j, k] * cell_vol
                    alpha[nx - 1, j, k] = 0.0

        for i in range(1, nx - 1):
            # Front (-Y)
            if not wall_front:
                for jj in (1, 2):
                    a_f = alpha[i, jj, k]
                    if a_f > 1e-5 and solid[i, jj, k] == 0:
                        v_out = max(0.0, -v[i, jj, k])
                        w_down = max(0.0, -w[i, jj, k])
                        frac = min(1.0, (v_out / dy + w_term_scale * w_down / dz) * dt)
                        drained_a = a_f * frac
                        near_wall_vol_mm3 += drained_a * cell_vol
                        alpha[i, jj, k] -= drained_a
                if alpha[i, 0, k] > 1e-5:
                    near_wall_vol_mm3 += alpha[i, 0, k] * cell_vol
                    alpha[i, 0, k] = 0.0

            # Back (+Y)
            if not wall_back:
                for jj in (ny - 3, ny - 2):
                    a_b = alpha[i, jj, k]
                    if a_b > 1e-5 and solid[i, jj, k] == 0:
                        v_out = max(0.0, v[i, jj, k])
                        w_down = max(0.0, -w[i, jj, k])
                        frac = min(1.0, (v_out / dy + w_term_scale * w_down / dz) * dt)
                        drained_a = a_b * frac
                        near_wall_vol_mm3 += drained_a * cell_vol
                        alpha[i, jj, k] -= drained_a
                if alpha[i, ny - 1, k] > 1e-5:
                    near_wall_vol_mm3 += alpha[i, ny - 1, k] * cell_vol
                    alpha[i, ny - 1, k] = 0.0

    # 3. Track any splash exiting upper open borders (k > k_limit) and open Top (k = nz - 1)
    # without double-counting vertical corner edges or top perimeter edges
    for k in range(k_limit + 1, nz):
        for j in range(ny):
            if not wall_left and alpha[0, j, k] > 0.0:
                upper_open_vol_mm3 += alpha[0, j, k] * cell_vol
            if not wall_right and alpha[nx - 1, j, k] > 0.0:
                upper_open_vol_mm3 += alpha[nx - 1, j, k] * cell_vol
        for i in range(1, nx - 1):
            if not wall_front and alpha[i, 0, k] > 0.0:
                upper_open_vol_mm3 += alpha[i, 0, k] * cell_vol
            if not wall_back and alpha[i, ny - 1, k] > 0.0:
                upper_open_vol_mm3 += alpha[i, ny - 1, k] * cell_vol

    if not wall_top:
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                if alpha[i, j, nz - 1] > 0.0:
                    upper_open_vol_mm3 += alpha[i, j, nz - 1] * cell_vol

    # ------------------------------------------------------------------------
    # 4. Enforce Boundary Conditions on all 6 Faces of the 3D Box
    #    Apply OPEN borders first, then SOLID walls so solid faces always take
    #    precedence on shared box edges & corners.
    # ------------------------------------------------------------------------
    if not wall_bottom:
        for i in range(nx):
            for j in range(ny):
                solid[i, j, 0] = 0
                u[i, j, 0] = u[i, j, 1]
                v[i, j, 0] = v[i, j, 1]
                w[i, j, 0] = min(w[i, j, 1], 0.0)
                alpha[i, j, 0] = 0.0
                smoke[i, j, 0] = 0.0

    if not wall_top:
        for i in range(nx):
            for j in range(ny):
                solid[i, j, nz - 1] = 0
                u[i, j, nz - 1] = u[i, j, nz - 2]
                v[i, j, nz - 1] = v[i, j, nz - 2]
                w[i, j, nz - 1] = max(w[i, j, nz - 2], 0.0)
                alpha[i, j, nz - 1] = 0.0
                smoke[i, j, nz - 1] = 0.0

    if not wall_front:
        for i in range(nx):
            for k in range(nz):
                solid[i, 0, k] = 0
                u[i, 0, k] = u[i, 1, k]
                v[i, 0, k] = min(v[i, 1, k], 0.0)
                w[i, 0, k] = w[i, 1, k]
                alpha[i, 0, k] = 0.0
                smoke[i, 0, k] = 0.0

    if not wall_back:
        for i in range(nx):
            for k in range(nz):
                solid[i, ny - 1, k] = 0
                u[i, ny - 1, k] = u[i, ny - 2, k]
                v[i, ny - 1, k] = max(v[i, ny - 2, k], 0.0)
                w[i, ny - 1, k] = w[i, ny - 2, k]
                alpha[i, ny - 1, k] = 0.0
                smoke[i, ny - 1, k] = 0.0

    if not wall_right:
        for j in range(ny):
            for k in range(nz):
                solid[nx - 1, j, k] = 0
                u[nx - 1, j, k] = max(u[nx - 2, j, k], 0.0)
                v[nx - 1, j, k] = v[nx - 2, j, k]
                w[nx - 1, j, k] = w[nx - 2, j, k]
                alpha[nx - 1, j, k] = 0.0
                smoke[nx - 1, j, k] = 0.0

    if not wall_left:
        k_wind_start = 1 if wall_bottom else 0
        k_wind_end = (nz - 1) if wall_top else nz
        for j in range(ny):
            for k in range(nz):
                solid[0, j, k] = 0
                if wind_mode_id == 0:
                    u[0, j, k] = min(u[1, j, k], 0.0)
                    v[0, j, k] = v[1, j, k]
                    w[0, j, k] = w[1, j, k]
                    alpha[0, j, k] = 0.0
                    smoke[0, j, k] = 0.0
                elif k < k_wind_start or k >= k_wind_end:
                    u[0, j, k] = 0.0
                    v[0, j, k] = 0.0
                    w[0, j, k] = 0.0
                    alpha[0, j, k] = 0.0
                    smoke[0, j, k] = 0.0
                elif wind_mode_id == 1:
                    z_norm = k / float(nz)
                    bl = min(1.0, (z_norm / 0.10) ** 0.30)
                    u_in = wind_speed_mm_s * bl
                    u[0, j, k] = u_in
                    u[1, j, k] = u_in
                    v[0, j, k] = 0.0
                    w[0, j, k] = 0.0
                    alpha[0, j, k] = 0.0
                    if (k % 6 == 0) and (j % 6 == 0) and 2 < k < nz - 2:
                        smoke[0, j, k] = 0.9
                        smoke[1, j, k] = 0.9
                    else:
                        smoke[0, j, k] = 0.0
                else:
                    y_norm = j / float(ny)
                    z_norm = k / float(nz)
                    bl = min(1.0, (z_norm / 0.08) ** 0.25)
                    ph1 = 2.0 * math.pi * (turb_freq_hz * sim_time + 3.0 * z_norm + 2.0 * y_norm)
                    ph2 = 2.0 * math.pi * (1.67 * turb_freq_hz * sim_time - 4.0 * z_norm + 3.5 * y_norm)
                    gust_u = 1.0 + turb_intensity * (0.6 * math.sin(ph1) + 0.4 * math.cos(ph2))
                    gust_v = wind_speed_mm_s * turb_intensity * 0.45 * math.sin(ph2)
                    gust_w = wind_speed_mm_s * turb_intensity * 0.45 * math.cos(ph1)

                    u_in = max(0.15 * wind_speed_mm_s, wind_speed_mm_s * bl * gust_u)
                    u[0, j, k] = u_in
                    u[1, j, k] = u_in
                    v[0, j, k] = gust_v
                    w[0, j, k] = gust_w
                    alpha[0, j, k] = 0.0
                    if ((k + int(2.0 * math.sin(ph1))) % 6 == 0) and 2 < k < nz - 2:
                        smoke[0, j, k] = 0.95
                        smoke[1, j, k] = 0.95
                    else:
                        smoke[0, j, k] = 0.0

    # Now enforce all SOLID box walls so shared edges/corners remain solid
    if wall_bottom:
        for i in range(nx):
            for j in range(ny):
                solid[i, j, 0] = 1
                u[i, j, 0] = 0.0
                v[i, j, 0] = 0.0
                w[i, j, 0] = 0.0
                alpha[i, j, 0] = 0.0
                if w[i, j, 1] < 0.0:
                    w[i, j, 1] = 0.0

    if wall_top:
        for i in range(nx):
            for j in range(ny):
                solid[i, j, nz - 1] = 1
                u[i, j, nz - 1] = 0.0
                v[i, j, nz - 1] = 0.0
                w[i, j, nz - 1] = 0.0
                alpha[i, j, nz - 1] = 0.0
                if w[i, j, nz - 2] > 0.0:
                    w[i, j, nz - 2] = 0.0

    if wall_front:
        for i in range(nx):
            for k in range(nz):
                solid[i, 0, k] = 1
                u[i, 0, k] = 0.0
                v[i, 0, k] = 0.0
                w[i, 0, k] = 0.0
                alpha[i, 0, k] = 0.0
                if v[i, 1, k] < 0.0:
                    v[i, 1, k] = 0.0

    if wall_back:
        for i in range(nx):
            for k in range(nz):
                solid[i, ny - 1, k] = 1
                u[i, ny - 1, k] = 0.0
                v[i, ny - 1, k] = 0.0
                w[i, ny - 1, k] = 0.0
                alpha[i, ny - 1, k] = 0.0
                if v[i, ny - 2, k] > 0.0:
                    v[i, ny - 2, k] = 0.0

    if wall_right:
        for j in range(ny):
            for k in range(nz):
                solid[nx - 1, j, k] = 1
                u[nx - 1, j, k] = 0.0
                v[nx - 1, j, k] = 0.0
                w[nx - 1, j, k] = 0.0
                alpha[nx - 1, j, k] = 0.0
                if u[nx - 2, j, k] > 0.0:
                    u[nx - 2, j, k] = 0.0

    if wall_left:
        for j in range(ny):
            for k in range(nz):
                solid[0, j, k] = 1
                u[0, j, k] = 0.0
                v[0, j, k] = 0.0
                w[0, j, k] = 0.0
                alpha[0, j, k] = 0.0
                if u[1, j, k] < 0.0:
                    u[1, j, k] = 0.0

    max_vel_mm_s = 4500.0
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] == 1:
                    u[i, j, k] = 0.0
                    v[i, j, k] = 0.0
                    w[i, j, k] = 0.0
                else:
                    u[i, j, k] = min(max(u[i, j, k], -max_vel_mm_s), max_vel_mm_s)
                    v[i, j, k] = min(max(v[i, j, k], -max_vel_mm_s), max_vel_mm_s)
                    w[i, j, k] = min(max(w[i, j, k], -max_vel_mm_s), max_vel_mm_s)

    return floor_vol_mm3 / 1000.0, near_wall_vol_mm3 / 1000.0, upper_open_vol_mm3 / 1000.0


# ==============================================================================
# 4. Advanced Pressure Solvers (2-Level Geometric Multigrid & Jacobi PCG)
#    and MULES Algebraic Flux-Corrected Sharp VOF Interface Compression
# ==============================================================================

@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def _apply_pressure_bc_3d(
    p: np.ndarray,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
) -> None:
    nx, ny, nz = p.shape
    for j in prange(ny):
        for k in range(nz):
            p[0, j, k] = p[1, j, k] if (wall_left or inflow_left) else 0.0
            p[nx - 1, j, k] = p[nx - 2, j, k] if wall_right else 0.0
    for i in prange(nx):
        for k in range(nz):
            p[i, 0, k] = p[i, 1, k] if wall_front else 0.0
            p[i, ny - 1, k] = p[i, ny - 2, k] if wall_back else 0.0
    for i in prange(nx):
        for j in range(ny):
            p[i, j, 0] = p[i, j, 1] if wall_bottom else 0.0
            p[i, j, nz - 1] = p[i, j, nz - 2] if wall_top else 0.0


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def solve_pressure_multigrid_eb_3d_cpu(
    p: np.ndarray,
    div: np.ndarray,
    theta: np.ndarray,
    area_x: np.ndarray,
    area_y: np.ndarray,
    area_z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    omega_sor: float,
    iterations: int,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
) -> None:
    """
    2-Level V-Cycle Geometric Multigrid Pressure Poisson Solver (Cut-Cell EB):
      1. Fine pre-smoothing (Red-Black SOR)
      2. Residual computation & full-weighting restriction to 2x coarse grid
      3. Coarse-grid Red-Black SOR solve (fast low-frequency error elimination)
      4. Trilinear prolongation of coarse correction onto fine grid
      5. Fine post-smoothing (Red-Black SOR)
    Dramatically accelerates convergence on large 3D grids (128^3 - 256^3+).
    """
    nx, ny, nz = p.shape
    if nx < 12 or ny < 12 or nz < 12:
        solve_pressure_red_black_eb_3d_cpu(
            p, div, theta, area_x, area_y, area_z, dx, dy, dz, omega_sor, iterations,
            wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left,
        )
        return

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)
    c_inv_dx2 = 0.25 * inv_dx2
    c_inv_dy2 = 0.25 * inv_dy2
    c_inv_dz2 = 0.25 * inv_dz2
    c_inv_diag = 1.0 / (2.0 * (c_inv_dx2 + c_inv_dy2 + c_inv_dz2))

    # Map interior fine slices [1..nx-2] onto coarse interior [1..cnx-2] without dropping edge slices
    cnx = max(4, (nx - 1) // 2 + 2)
    cny = max(4, (ny - 1) // 2 + 2)
    cnz = max(4, (nz - 1) // 2 + 2)

    # Coarsen fluid mask: mark coarse cell solid only if ALL 8 constituent fine cells are solid
    c_solid = np.zeros((cnx, cny, cnz), dtype=np.int8)
    for ci in prange(1, cnx - 1):
        fi0 = min(nx - 2, max(1, 1 + 2 * (ci - 1)))
        fi1 = min(nx - 2, fi0 + 1)
        for cj in range(1, cny - 1):
            fj0 = min(ny - 2, max(1, 1 + 2 * (cj - 1)))
            fj1 = min(ny - 2, fj0 + 1)
            for ck in range(1, cnz - 1):
                fk0 = min(nz - 2, max(1, 1 + 2 * (ck - 1)))
                fk1 = min(nz - 2, fk0 + 1)
                any_fluid = (
                    theta[fi0, fj0, fk0] > 1e-4 or theta[fi1, fj0, fk0] > 1e-4
                    or theta[fi0, fj1, fk0] > 1e-4 or theta[fi1, fj1, fk0] > 1e-4
                    or theta[fi0, fj0, fk1] > 1e-4 or theta[fi1, fj0, fk1] > 1e-4
                    or theta[fi0, fj1, fk1] > 1e-4 or theta[fi1, fj1, fk1] > 1e-4
                )
                c_solid[ci, cj, ck] = 0 if any_fluid else 1

    res = np.zeros((nx, ny, nz), dtype=np.float64)
    c_rhs = np.zeros((cnx, cny, cnz), dtype=np.float64)
    c_err = np.zeros((cnx, cny, cnz), dtype=np.float64)

    n_cycles = max(1, min(6, iterations // 6))
    pre_smooth = 2
    post_smooth = 3
    coarse_iters = max(8, iterations // max(1, n_cycles))
    om_smooth = min(1.55, omega_sor)

    for _ in range(n_cycles):
        # 1. Fine pre-smooth
        solve_pressure_red_black_eb_3d_cpu(
            p, div, theta, area_x, area_y, area_z, dx, dy, dz, om_smooth, pre_smooth,
            wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left,
        )

        # 2. Compute fine anisotropic residual: r = div - L(p)
        for i in prange(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    if theta[i, j, k] <= 1e-4:
                        res[i, j, k] = 0.0
                        continue
                    wx_r = area_x[i + 1, j, k] * inv_dx2
                    wx_l = area_x[i, j, k] * inv_dx2
                    wy_b = area_y[i, j + 1, k] * inv_dy2
                    wy_f = area_y[i, j, k] * inv_dy2
                    wz_t = area_z[i, j, k + 1] * inv_dz2
                    wz_d = area_z[i, j, k] * inv_dz2
                    diag = wx_r + wx_l + wy_b + wy_f + wz_t + wz_d
                    if diag <= 1e-12:
                        res[i, j, k] = 0.0
                        continue
                    ap = (
                        wx_r * p[i + 1, j, k] + wx_l * p[i - 1, j, k]
                        + wy_b * p[i, j + 1, k] + wy_f * p[i, j - 1, k]
                        + wz_t * p[i, j, k + 1] + wz_d * p[i, j, k - 1]
                        - diag * p[i, j, k]
                    )
                    res[i, j, k] = div[i, j, k] - ap

        # Restrict residual to coarse grid (8-cell averaging covering all interior 1..n-2)
        for ci in prange(1, cnx - 1):
            fi0 = min(nx - 2, max(1, 1 + 2 * (ci - 1)))
            fi1 = min(nx - 2, fi0 + 1)
            for cj in range(1, cny - 1):
                fj0 = min(ny - 2, max(1, 1 + 2 * (cj - 1)))
                fj1 = min(ny - 2, fj0 + 1)
                for ck in range(1, cnz - 1):
                    fk0 = min(nz - 2, max(1, 1 + 2 * (ck - 1)))
                    fk1 = min(nz - 2, fk0 + 1)
                    c_rhs[ci, cj, ck] = 0.125 * (
                        res[fi0, fj0, fk0] + res[fi1, fj0, fk0]
                        + res[fi0, fj1, fk0] + res[fi1, fj1, fk0]
                        + res[fi0, fj0, fk1] + res[fi1, fj0, fk1]
                        + res[fi0, fj1, fk1] + res[fi1, fj1, fk1]
                    )
                    c_err[ci, cj, ck] = 0.0

        # 3. Solve coarse error equation with post-Red and post-Black BCs
        for _c in range(coarse_iters):
            for color in range(2):
                for ci in prange(1, cnx - 1):
                    for cj in range(1, cny - 1):
                        sk = 1 + ((ci + cj + 1 + color) & 1)
                        for ck in range(sk, cnz - 1, 2):
                            if c_solid[ci, cj, ck] == 1:
                                c_err[ci, cj, ck] = 0.0
                                continue
                            ec = c_err[ci, cj, ck]
                            er = ec if c_solid[ci + 1, cj, ck] == 1 else c_err[ci + 1, cj, ck]
                            el = ec if c_solid[ci - 1, cj, ck] == 1 else c_err[ci - 1, cj, ck]
                            eb = ec if c_solid[ci, cj + 1, ck] == 1 else c_err[ci, cj + 1, ck]
                            ef = ec if c_solid[ci, cj - 1, ck] == 1 else c_err[ci, cj - 1, ck]
                            et = ec if c_solid[ci, cj, ck + 1] == 1 else c_err[ci, cj, ck + 1]
                            ed = ec if c_solid[ci, cj, ck - 1] == 1 else c_err[ci, cj, ck - 1]
                            e_new = (
                                c_inv_dx2 * (er + el)
                                + c_inv_dy2 * (eb + ef)
                                + c_inv_dz2 * (et + ed)
                                - c_rhs[ci, cj, ck]
                            ) * c_inv_diag
                            c_err[ci, cj, ck] = (1.0 - omega_sor) * ec + omega_sor * e_new
                _apply_pressure_bc_3d(
                    c_err, wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left
                )

        # 4. Cell-center-aligned fluid-aware trilinear prolongation onto fine grid
        # Coarse index ci represents fine center 2*ci - 0.5 -> fine index i maps to (i + 0.5) * 0.5
        for i in prange(1, nx - 1):
            fi = (i + 0.5) * 0.5
            i0 = min(cnx - 2, max(0, int(fi)))
            i1 = i0 + 1
            wx = min(1.0, max(0.0, fi - i0))
            wx0 = 1.0 - wx
            for j in range(1, ny - 1):
                fj = (j + 0.5) * 0.5
                j0 = min(cny - 2, max(0, int(fj)))
                j1 = j0 + 1
                wy = min(1.0, max(0.0, fj - j0))
                wy0 = 1.0 - wy
                for k in range(1, nz - 1):
                    if theta[i, j, k] <= 1e-4:
                        continue
                    fk = (k + 0.5) * 0.5
                    k0 = min(cnz - 2, max(0, int(fk)))
                    k1 = k0 + 1
                    wz = min(1.0, max(0.0, fk - k0))
                    wz0 = 1.0 - wz

                    c_sum = 0.0
                    w_sum = 0.0
                    if c_solid[i0, j0, k0] == 0:
                        wt = wx0 * wy0 * wz0
                        c_sum += wt * c_err[i0, j0, k0]
                        w_sum += wt
                    if c_solid[i1, j0, k0] == 0:
                        wt = wx * wy0 * wz0
                        c_sum += wt * c_err[i1, j0, k0]
                        w_sum += wt
                    if c_solid[i0, j1, k0] == 0:
                        wt = wx0 * wy * wz0
                        c_sum += wt * c_err[i0, j1, k0]
                        w_sum += wt
                    if c_solid[i1, j1, k0] == 0:
                        wt = wx * wy * wz0
                        c_sum += wt * c_err[i1, j1, k0]
                        w_sum += wt
                    if c_solid[i0, j0, k1] == 0:
                        wt = wx0 * wy0 * wz
                        c_sum += wt * c_err[i0, j0, k1]
                        w_sum += wt
                    if c_solid[i1, j0, k1] == 0:
                        wt = wx * wy0 * wz
                        c_sum += wt * c_err[i1, j0, k1]
                        w_sum += wt
                    if c_solid[i0, j1, k1] == 0:
                        wt = wx0 * wy * wz
                        c_sum += wt * c_err[i0, j1, k1]
                        w_sum += wt
                    if c_solid[i1, j1, k1] == 0:
                        wt = wx * wy * wz
                        c_sum += wt * c_err[i1, j1, k1]
                        w_sum += wt
                    if w_sum > 1e-8:
                        p[i, j, k] += c_sum / w_sum

        # 5. Fine post-smooth
        solve_pressure_red_black_eb_3d_cpu(
            p, div, theta, area_x, area_y, area_z, dx, dy, dz, om_smooth, post_smooth,
            wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left,
        )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def solve_pressure_multigrid_3d_cpu(
    p: np.ndarray,
    div: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    omega_sor: float,
    iterations: int,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
) -> None:
    """2-Level V-Cycle Geometric Multigrid Pressure Poisson Solver (Binary Staircase)."""
    nx, ny, nz = p.shape
    theta_eq = np.empty((nx, ny, nz), dtype=np.float64)
    ax_eq = np.empty((nx, ny, nz), dtype=np.float64)
    ay_eq = np.empty((nx, ny, nz), dtype=np.float64)
    az_eq = np.empty((nx, ny, nz), dtype=np.float64)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                is_f = 0.0 if solid[i, j, k] == 1 else 1.0
                theta_eq[i, j, k] = is_f
                ax_eq[i, j, k] = 1.0 if (i > 0 and solid[i, j, k] == 0 and solid[i - 1, j, k] == 0) else 0.0
                ay_eq[i, j, k] = 1.0 if (j > 0 and solid[i, j, k] == 0 and solid[i, j - 1, k] == 0) else 0.0
                az_eq[i, j, k] = 1.0 if (k > 0 and solid[i, j, k] == 0 and solid[i, j, k - 1] == 0) else 0.0
    solve_pressure_multigrid_eb_3d_cpu(
        p, div, theta_eq, ax_eq, ay_eq, az_eq, dx, dy, dz, omega_sor, iterations,
        wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left,
    )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def solve_pressure_pcg_eb_3d_cpu(
    p: np.ndarray,
    div: np.ndarray,
    theta: np.ndarray,
    area_x: np.ndarray,
    area_y: np.ndarray,
    area_z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    iterations: int,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
    tol: float = 1e-5,
) -> None:
    """
    Jacobi-Preconditioned Conjugate Gradient (PCG) 3D Pressure Poisson Solver (Cut-Cell EB).
    Solves the SPD system A*p = -h^2*div where (A*p)_c = diag*p_c - sum(a_nb * p_nb).
    """
    nx, ny, nz = p.shape
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    r = np.zeros((nx, ny, nz), dtype=np.float64)
    z = np.zeros((nx, ny, nz), dtype=np.float64)
    d = np.zeros((nx, ny, nz), dtype=np.float64)
    ad = np.zeros((nx, ny, nz), dtype=np.float64)
    inv_diag = np.zeros((nx, ny, nz), dtype=np.float64)

    _apply_pressure_bc_3d(
        p, wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left
    )

    # Initial residual r = b - A*p (with b = -div and anisotropic face weights 1/dx^2, 1/dy^2, 1/dz^2)
    rz_old = 0.0
    for i in prange(1, nx - 1):
        local_rz = 0.0
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if theta[i, j, k] <= 1e-4:
                    p[i, j, k] = 0.0
                    continue
                wx_r = area_x[i + 1, j, k] * inv_dx2
                wx_l = area_x[i, j, k] * inv_dx2
                wy_b = area_y[i, j + 1, k] * inv_dy2
                wy_f = area_y[i, j, k] * inv_dy2
                wz_t = area_z[i, j, k + 1] * inv_dz2
                wz_d = area_z[i, j, k] * inv_dz2
                diag = wx_r + wx_l + wy_b + wy_f + wz_t + wz_d
                if diag <= 1e-12:
                    p[i, j, k] = 0.0
                    continue
                inv_d = 1.0 / diag
                inv_diag[i, j, k] = inv_d
                ap_c = (
                    diag * p[i, j, k]
                    - wx_r * p[i + 1, j, k] - wx_l * p[i - 1, j, k]
                    - wy_b * p[i, j + 1, k] - wy_f * p[i, j - 1, k]
                    - wz_t * p[i, j, k + 1] - wz_d * p[i, j, k - 1]
                )
                rc = (-div[i, j, k]) - ap_c
                zc = inv_d * rc
                r[i, j, k] = rc
                z[i, j, k] = zc
                d[i, j, k] = zc
                local_rz += rc * zc
        rz_old += local_rz

    if rz_old <= 1e-18:
        return

    tol2 = tol * tol * max(1.0, rz_old)

    for _ in range(iterations):
        _apply_pressure_bc_3d(
            d, wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left
        )
        dad = 0.0
        for i in prange(1, nx - 1):
            local_dad = 0.0
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    if inv_diag[i, j, k] == 0.0:
                        ad[i, j, k] = 0.0
                        continue
                    wx_r = area_x[i + 1, j, k] * inv_dx2
                    wx_l = area_x[i, j, k] * inv_dx2
                    wy_b = area_y[i, j + 1, k] * inv_dy2
                    wy_f = area_y[i, j, k] * inv_dy2
                    wz_t = area_z[i, j, k + 1] * inv_dz2
                    wz_d = area_z[i, j, k] * inv_dz2
                    diag = wx_r + wx_l + wy_b + wy_f + wz_t + wz_d
                    val = (
                        diag * d[i, j, k]
                        - wx_r * d[i + 1, j, k] - wx_l * d[i - 1, j, k]
                        - wy_b * d[i, j + 1, k] - wy_f * d[i, j - 1, k]
                        - wz_t * d[i, j, k + 1] - wz_d * d[i, j, k - 1]
                    )
                    ad[i, j, k] = val
                    local_dad += d[i, j, k] * val
            dad += local_dad

        if dad <= 1e-18:
            break
        alpha_cg = rz_old / dad

        rz_new = 0.0
        for i in prange(1, nx - 1):
            local_rz = 0.0
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    inv_d = inv_diag[i, j, k]
                    if inv_d == 0.0:
                        continue
                    p[i, j, k] += alpha_cg * d[i, j, k]
                    rc = r[i, j, k] - alpha_cg * ad[i, j, k]
                    zc = inv_d * rc
                    r[i, j, k] = rc
                    z[i, j, k] = zc
                    local_rz += rc * zc
            rz_new += local_rz

        if rz_new <= tol2:
            break

        beta_cg = rz_new / max(rz_old, 1e-30)
        for i in prange(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    if inv_diag[i, j, k] != 0.0:
                        d[i, j, k] = z[i, j, k] + beta_cg * d[i, j, k]
        rz_old = rz_new

    _apply_pressure_bc_3d(
        p, wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left
    )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def solve_pressure_pcg_3d_cpu(
    p: np.ndarray,
    div: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    iterations: int,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    inflow_left: bool,
) -> None:
    """Jacobi-Preconditioned Conjugate Gradient (PCG) Solver (Binary Staircase)."""
    nx, ny, nz = p.shape
    theta_eq = np.empty((nx, ny, nz), dtype=np.float64)
    ax_eq = np.empty((nx, ny, nz), dtype=np.float64)
    ay_eq = np.empty((nx, ny, nz), dtype=np.float64)
    az_eq = np.empty((nx, ny, nz), dtype=np.float64)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                is_f = 0.0 if solid[i, j, k] == 1 else 1.0
                theta_eq[i, j, k] = is_f
                ax_eq[i, j, k] = 1.0 if (i > 0 and solid[i, j, k] == 0 and solid[i - 1, j, k] == 0) else 0.0
                ay_eq[i, j, k] = 1.0 if (j > 0 and solid[i, j, k] == 0 and solid[i, j - 1, k] == 0) else 0.0
                az_eq[i, j, k] = 1.0 if (k > 0 and solid[i, j, k] == 0 and solid[i, j, k - 1] == 0) else 0.0
    solve_pressure_pcg_eb_3d_cpu(
        p, div, theta_eq, ax_eq, ay_eq, az_eq, dx, dy, dz, iterations,
        wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top, inflow_left,
    )


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def _mules_compress_3d_core(
    alpha_out: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    solid: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    fz: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    c_alpha: float,
) -> None:
    """
    Symmetric interior MULES bounded compressive sharpening flux.
    Only computes interior faces (1..n-3) so +/- domain boundaries are symmetric,
    and bounds per-face flux by 0.165 (< 1/6) so 6 faces combined stay strictly in [0, 1].
    """
    nx, ny, nz = alpha_out.shape
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz
    max_face_frac = 0.165

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                fx[i, j, k] = 0.0
                fy[i, j, k] = 0.0
                fz[i, j, k] = 0.0

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    continue
                ac = alpha_out[i, j, k]

                # Interior X-face (i + 1/2) between interior cells i and i+1
                if i < nx - 2 and solid[i + 1, j, k] == 0:
                    ar = alpha_out[i + 1, j, k]
                    af = 0.5 * (ac + ar)
                    if 0.01 < af < 0.99:
                        gx = (ar - ac) * inv_dx
                        gy = 0.25 * (alpha_out[i, j + 1, k] - alpha_out[i, j - 1, k] + alpha_out[i + 1, j + 1, k] - alpha_out[i + 1, j - 1, k]) * inv_dy
                        gz = 0.25 * (alpha_out[i, j, k + 1] - alpha_out[i, j, k - 1] + alpha_out[i + 1, j, k + 1] - alpha_out[i + 1, j, k - 1]) * inv_dz
                        gn = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
                        u_mag = math.sqrt(
                            (0.5 * (u[i, j, k] + u[i + 1, j, k])) ** 2
                            + (0.5 * (v[i, j, k] + v[i + 1, j, k])) ** 2
                            + (0.5 * (w[i, j, k] + w[i + 1, j, k])) ** 2
                        )
                        u_comp = min(c_alpha * u_mag, 0.35 * dx / max(dt, 1e-6))
                        flux = u_comp * (gx / gn) * af * (1.0 - af) * dt * inv_dx
                        if flux > 0.0:
                            flux = min(flux, max_face_frac * ac, max_face_frac * (1.0 - ar))
                        else:
                            flux = max(flux, -max_face_frac * ar, -max_face_frac * (1.0 - ac))
                        fx[i, j, k] = flux

                # Interior Y-face (j + 1/2) between interior cells j and j+1
                if j < ny - 2 and solid[i, j + 1, k] == 0:
                    ab = alpha_out[i, j + 1, k]
                    af = 0.5 * (ac + ab)
                    if 0.01 < af < 0.99:
                        gy = (ab - ac) * inv_dy
                        gx = 0.25 * (alpha_out[i + 1, j, k] - alpha_out[i - 1, j, k] + alpha_out[i + 1, j + 1, k] - alpha_out[i - 1, j + 1, k]) * inv_dx
                        gz = 0.25 * (alpha_out[i, j, k + 1] - alpha_out[i, j, k - 1] + alpha_out[i, j + 1, k + 1] - alpha_out[i, j + 1, k - 1]) * inv_dz
                        gn = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
                        u_mag = math.sqrt(
                            (0.5 * (u[i, j, k] + u[i, j + 1, k])) ** 2
                            + (0.5 * (v[i, j, k] + v[i, j + 1, k])) ** 2
                            + (0.5 * (w[i, j, k] + w[i, j + 1, k])) ** 2
                        )
                        u_comp = min(c_alpha * u_mag, 0.35 * dy / max(dt, 1e-6))
                        flux = u_comp * (gy / gn) * af * (1.0 - af) * dt * inv_dy
                        if flux > 0.0:
                            flux = min(flux, max_face_frac * ac, max_face_frac * (1.0 - ab))
                        else:
                            flux = max(flux, -max_face_frac * ab, -max_face_frac * (1.0 - ac))
                        fy[i, j, k] = flux

                # Interior Z-face (k + 1/2) between interior cells k and k+1
                if k < nz - 2 and solid[i, j, k + 1] == 0:
                    at = alpha_out[i, j, k + 1]
                    af = 0.5 * (ac + at)
                    if 0.01 < af < 0.99:
                        gz = (at - ac) * inv_dz
                        gx = 0.25 * (alpha_out[i + 1, j, k] - alpha_out[i - 1, j, k] + alpha_out[i + 1, j, k + 1] - alpha_out[i - 1, j, k + 1]) * inv_dx
                        gy = 0.25 * (alpha_out[i, j + 1, k] - alpha_out[i, j - 1, k] + alpha_out[i, j + 1, k + 1] - alpha_out[i, j - 1, k + 1]) * inv_dy
                        gn = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
                        u_mag = math.sqrt(
                            (0.5 * (u[i, j, k] + u[i, j, k + 1])) ** 2
                            + (0.5 * (v[i, j, k] + v[i, j, k + 1])) ** 2
                            + (0.5 * (w[i, j, k] + w[i, j, k + 1])) ** 2
                        )
                        u_comp = min(c_alpha * u_mag, 0.35 * dz / max(dt, 1e-6))
                        flux = u_comp * (gz / gn) * af * (1.0 - af) * dt * inv_dz
                        if flux > 0.0:
                            flux = min(flux, max_face_frac * ac, max_face_frac * (1.0 - at))
                        else:
                            flux = max(flux, -max_face_frac * at, -max_face_frac * (1.0 - ac))
                        fz[i, j, k] = flux

    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if solid[i, j, k] == 1:
                    alpha_out[i, j, k] = 0.0
                    continue
                val = (
                    alpha_out[i, j, k]
                    - (fx[i, j, k] - fx[i - 1, j, k])
                    - (fy[i, j, k] - fy[i, j - 1, k])
                    - (fz[i, j, k] - fz[i, j, k - 1])
                )
                if val < 1e-5:
                    val = 0.0
                elif val > 1.0:
                    val = 1.0
                alpha_out[i, j, k] = val


def advect_vof_mules_3d_cpu(
    alpha: np.ndarray,
    alpha_out: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    solid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    wall_left: bool,
    wall_right: bool,
    wall_front: bool,
    wall_back: bool,
    wall_bottom: bool,
    wall_top: bool,
    c_alpha: float = 0.50,
    fx_buf: np.ndarray | None = None,
    fy_buf: np.ndarray | None = None,
    fz_buf: np.ndarray | None = None,
) -> None:
    """
    MULES-Style Algebraic Flux-Corrected Sharp VOF Advection & Interface Compression:
      1. Solid-aware Semi-Lagrangian transport provides unconditional CFL stability.
      2. Conservative bounded anti-diffusive compression flux is applied across symmetric
         interior faces with strict per-face bounds (< 1/6) guaranteeing local [0, 1] boundedness.
    """
    advect_field_3d_cpu(
        alpha, alpha_out, u, v, w, solid, dx, dy, dz, dt, True,
        wall_left, wall_right, wall_front, wall_back, wall_bottom, wall_top,
    )
    if fx_buf is not None and fy_buf is not None and fz_buf is not None:
        _mules_compress_3d_core(alpha_out, u, v, w, solid, fx_buf, fy_buf, fz_buf, dx, dy, dz, dt, c_alpha)
    else:
        nx, ny, nz = alpha.shape
        _fx = np.empty((nx, ny, nz), dtype=np.float64)
        _fy = np.empty((nx, ny, nz), dtype=np.float64)
        _fz = np.empty((nx, ny, nz), dtype=np.float64)
        _mules_compress_3d_core(alpha_out, u, v, w, solid, _fx, _fy, _fz, dx, dy, dz, dt, c_alpha)


@njit(parallel=True, fastmath=True, cache=_NUMBA_CACHE)
def compute_field_stats_and_sanitize_3d_cpu(
    alpha: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    smoke: np.ndarray,
    solid: np.ndarray,
    theta: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Single-pass zero-allocation sanitizer and telemetry reduction.
    Replaces NaN/Inf in alpha, u, v, w, p, smoke in-place and returns:
      (max_speed_mm_s, total_water_alpha_sum)
    """
    nx, ny, nz = alpha.shape
    max_sq_per_i = np.zeros(nx, dtype=np.float64)
    wsum_per_i = np.zeros(nx, dtype=np.float64)
    use_theta = theta is not None

    for i in prange(nx):
        local_max_sq = 0.0
        local_wsum = 0.0
        for j in range(ny):
            for k in range(nz):
                a = alpha[i, j, k]
                if not math.isfinite(a) or a < 0.0:
                    a = 0.0
                    alpha[i, j, k] = 0.0
                elif a > 1.0:
                    a = 1.0
                    alpha[i, j, k] = 1.0

                ui = u[i, j, k]
                vi = v[i, j, k]
                wi = w[i, j, k]
                if not math.isfinite(ui):
                    ui = 0.0
                    u[i, j, k] = 0.0
                elif ui > 5000.0:
                    ui = 5000.0
                    u[i, j, k] = 5000.0
                elif ui < -5000.0:
                    ui = -5000.0
                    u[i, j, k] = -5000.0

                if not math.isfinite(vi):
                    vi = 0.0
                    v[i, j, k] = 0.0
                elif vi > 5000.0:
                    vi = 5000.0
                    v[i, j, k] = 5000.0
                elif vi < -5000.0:
                    vi = -5000.0
                    v[i, j, k] = -5000.0

                if not math.isfinite(wi):
                    wi = 0.0
                    w[i, j, k] = 0.0
                elif wi > 5000.0:
                    wi = 5000.0
                    w[i, j, k] = 5000.0
                elif wi < -5000.0:
                    wi = -5000.0
                    w[i, j, k] = -5000.0

                if not math.isfinite(p[i, j, k]):
                    p[i, j, k] = 0.0
                sm = smoke[i, j, k]
                if not math.isfinite(sm) or sm < 0.0:
                    smoke[i, j, k] = 0.0
                elif sm > 1.0:
                    smoke[i, j, k] = 1.0

                sp2 = ui * ui + vi * vi + wi * wi
                if sp2 > local_max_sq:
                    local_max_sq = sp2

                if use_theta:
                    local_wsum += a * theta[i, j, k]
                elif solid[i, j, k] == 0:
                    local_wsum += a

        max_sq_per_i[i] = local_max_sq
        wsum_per_i[i] = local_wsum

    global_max_sq = 0.0
    water_sum = 0.0
    for i in range(nx):
        if max_sq_per_i[i] > global_max_sq:
            global_max_sq = max_sq_per_i[i]
        water_sum += wsum_per_i[i]

    return math.sqrt(global_max_sq), water_sum


