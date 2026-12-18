"""
Cross-Vendor Vulkan GPU Compute Engine (`backend = "vulkan"`) for the 3D Two-Phase
Incompressible Navier-Stokes Simulation (Air & Water at 30 °C in mm/g/s/mL units).

Executes 3D Divergence, Variable-Coefficient Red-Black SOR Pressure Poisson,
6-Side Box Pressure Boundary Conditions, and Velocity Projection on the GPU via
Vulkan Compute Shaders (`libvulkan` / `wgpu` SPIR-V backend) across NVIDIA, AMD,
and Intel GPUs (including Intel Iris Plus / Arc, AMD Radeon RADV, and NVIDIA Vulkan).

Supports both:
  1. Cut-Cell / Embedded Boundary (EB) mode using fractional volume `theta` and
     open face area fractions (`area_x`, `area_y`, `area_z`).
  2. Binary Staircase mode using binary `solid` mask (`solid[i,j,k] in {0, 1}`).

All Red-Black SOR iterations, boundary enforcement passes, divergence, and velocity
projection are recorded into a SINGLE Vulkan `CommandEncoder` batch submission per
substep to eliminate CPU-GPU synchronization overhead between SOR iterations.
"""
from __future__ import annotations

import platform
import struct
from typing import Any, Dict, Optional, Tuple
import numpy as np

try:
    import wgpu
    HAS_WGPU_VULKAN = True
except Exception:
    HAS_WGPU_VULKAN = False

from physics_config import AIR_30C, WATER_30C, SimulationConfig3D


# ==============================================================================
# WGSL / SPIR-V 3D Compute Shaders (Cut-Cell EB & Binary Staircase)
# ==============================================================================

VULKAN_EB_SHADER_WGSL = """
struct GridParams {
    nx: u32,
    ny: u32,
    nz: u32,
    color: u32,
    inv_dx: f32,
    inv_dy: f32,
    inv_dz: f32,
    inv_2dx: f32,
    inv_2dy: f32,
    inv_2dz: f32,
    h2: f32,
    omega_sor: f32,
    wall_left: u32,
    wall_right: u32,
    wall_front: u32,
    wall_back: u32,
    wall_bottom: u32,
    wall_top: u32,
    inflow_left: u32,
    k_offset: u32,
};

@group(0) @binding(0) var<uniform> params: GridParams;
@group(0) @binding(1) var<storage, read_write> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> p: array<f32>;
@group(0) @binding(5) var<storage, read_write> div_field: array<f32>;
@group(0) @binding(6) var<storage, read> theta: array<f32>;
@group(0) @binding(7) var<storage, read> area_x: array<f32>;
@group(0) @binding(8) var<storage, read> area_y: array<f32>;
@group(0) @binding(9) var<storage, read> area_z: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
    return (i * params.ny + j) * params.nz + k;
}

@compute @workgroup_size(8, 8, 4)
fn compute_divergence_eb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i < 1u || i >= params.nx - 1u || j < 1u || j >= params.ny - 1u || k < 1u || k >= params.nz - 1u) {
        return;
    }
    let c = idx(i, j, k);
    if (theta[c] <= 1e-4) {
        div_field[c] = 0.0;
        return;
    }

    let uc = u[c];
    let vc = v[c];
    let wc = w[c];

    let ax_r = area_x[idx(i + 1u, j, k)];
    let ax_l = area_x[c];
    let ay_b = area_y[idx(i, j + 1u, k)];
    let ay_f = area_y[c];
    let az_t = area_z[idx(i, j, k + 1u)];
    let az_d = area_z[c];

    let ur_f = select(0.0, 0.5 * (uc + u[idx(i + 1u, j, k)]), ax_r > 1e-4);
    let ul_f = select(0.0, 0.5 * (u[idx(i - 1u, j, k)] + uc), ax_l > 1e-4);
    let vb_f = select(0.0, 0.5 * (vc + v[idx(i, j + 1u, k)]), ay_b > 1e-4);
    let vf_f = select(0.0, 0.5 * (v[idx(i, j - 1u, k)] + vc), ay_f > 1e-4);
    let wt_f = select(0.0, 0.5 * (wc + w[idx(i, j, k + 1u)]), az_t > 1e-4);
    let wd_f = select(0.0, 0.5 * (w[idx(i, j, k - 1u)] + wc), az_d > 1e-4);

    div_field[c] = (
        (ax_r * ur_f - ax_l * ul_f) * params.inv_dx
        + (ay_b * vb_f - ay_f * vf_f) * params.inv_dy
        + (az_t * wt_f - az_d * wd_f) * params.inv_dz
    );
}

@compute @workgroup_size(8, 8, 4)
fn solve_pressure_sor_eb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i < 1u || i >= params.nx - 1u || j < 1u || j >= params.ny - 1u || k < 1u || k >= params.nz - 1u) {
        return;
    }
    if (((i + j + k) & 1u) != params.color) {
        return;
    }
    let c = idx(i, j, k);
    if (theta[c] <= 1e-4) {
        p[c] = 0.0;
        return;
    }

    let ax_r = area_x[idx(i + 1u, j, k)];
    let ax_l = area_x[c];
    let ay_b = area_y[idx(i, j + 1u, k)];
    let ay_f = area_y[c];
    let az_t = area_z[idx(i, j, k + 1u)];
    let az_d = area_z[c];

    let inv_dx2 = params.inv_dx * params.inv_dx;
    let inv_dy2 = params.inv_dy * params.inv_dy;
    let inv_dz2 = params.inv_dz * params.inv_dz;

    let wx_r = ax_r * inv_dx2;
    let wx_l = ax_l * inv_dx2;
    let wy_b = ay_b * inv_dy2;
    let wy_f = ay_f * inv_dy2;
    let wz_t = az_t * inv_dz2;
    let wz_d = az_d * inv_dz2;

    let diag = wx_r + wx_l + wy_b + wy_f + wz_t + wz_d;
    if (diag <= 1e-12) {
        p[c] = 0.0;
        return;
    }

    let pc = p[c];
    let rhs_sum = (
        wx_r * p[idx(i + 1u, j, k)]
        + wx_l * p[idx(i - 1u, j, k)]
        + wy_b * p[idx(i, j + 1u, k)]
        + wy_f * p[idx(i, j - 1u, k)]
        + wz_t * p[idx(i, j, k + 1u)]
        + wz_d * p[idx(i, j, k - 1u)]
        - div_field[c]
    );
    let p_new = rhs_sum / diag;
    p[c] = (1.0 - params.omega_sor) * pc + params.omega_sor * p_new;
}

@compute @workgroup_size(8, 8, 4)
fn apply_pressure_bc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i >= params.nx || j >= params.ny || k >= params.nz) {
        return;
    }
    let on_x0 = (i == 0u);
    let on_x1 = (i == params.nx - 1u);
    let on_y0 = (j == 0u);
    let on_y1 = (j == params.ny - 1u);
    let on_z0 = (k == 0u);
    let on_z1 = (k == params.nz - 1u);
    if (!(on_x0 || on_x1 || on_y0 || on_y1 || on_z0 || on_z1)) {
        return;
    }
    // Race-free boundary update: read strictly from interior cells [1..n-2]
    let open_hit = (
        (on_x0 && (params.wall_left == 0u && params.inflow_left == 0u))
        || (on_x1 && params.wall_right == 0u)
        || (on_y0 && params.wall_front == 0u)
        || (on_y1 && params.wall_back == 0u)
        || (on_z0 && params.wall_bottom == 0u)
        || (on_z1 && params.wall_top == 0u)
    );
    if (open_hit) {
        p[idx(i, j, k)] = 0.0;
    } else {
        let ci = clamp(i, 1u, params.nx - 2u);
        let cj = clamp(j, 1u, params.ny - 2u);
        let ck = clamp(k, 1u, params.nz - 2u);
        p[idx(i, j, k)] = p[idx(ci, cj, ck)];
    }
}

@compute @workgroup_size(8, 8, 4)
fn project_velocity_eb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i < 1u || i >= params.nx - 1u || j < 1u || j >= params.ny - 1u || k < 1u || k >= params.nz - 1u) {
        return;
    }
    let c = idx(i, j, k);
    if (theta[c] <= 1e-4) {
        u[c] = 0.0;
        v[c] = 0.0;
        w[c] = 0.0;
        return;
    }

    let pc = p[c];
    let ax_r = area_x[idx(i + 1u, j, k)];
    let ax_l = area_x[c];
    let ay_b = area_y[idx(i, j + 1u, k)];
    let ay_f = area_y[c];
    let az_t = area_z[idx(i, j, k + 1u)];
    let az_d = area_z[c];

    var u_val = u[c] - (ax_r * (p[idx(i + 1u, j, k)] - pc) + ax_l * (pc - p[idx(i - 1u, j, k)])) * params.inv_2dx;
    var v_val = v[c] - (ay_b * (p[idx(i, j + 1u, k)] - pc) + ay_f * (pc - p[idx(i, j - 1u, k)])) * params.inv_2dy;
    var w_val = w[c] - (az_t * (p[idx(i, j, k + 1u)] - pc) + az_d * (pc - p[idx(i, j, k - 1u)])) * params.inv_2dz;

    if (ax_r <= 1e-4 && u_val > 0.0) { u_val = 0.0; }
    if (ax_l <= 1e-4 && u_val < 0.0) { u_val = 0.0; }
    if (ay_b <= 1e-4 && v_val > 0.0) { v_val = 0.0; }
    if (ay_f <= 1e-4 && v_val < 0.0) { v_val = 0.0; }
    if (az_t <= 1e-4 && w_val > 0.0) { w_val = 0.0; }
    if (az_d <= 1e-4 && w_val < 0.0) { w_val = 0.0; }

    u[c] = u_val;
    v[c] = v_val;
    w[c] = w_val;
}
"""


VULKAN_STAIRCASE_SHADER_WGSL = """
struct GridParams {
    nx: u32,
    ny: u32,
    nz: u32,
    color: u32,
    inv_dx: f32,
    inv_dy: f32,
    inv_dz: f32,
    inv_2dx: f32,
    inv_2dy: f32,
    inv_2dz: f32,
    h2: f32,
    omega_sor: f32,
    wall_left: u32,
    wall_right: u32,
    wall_front: u32,
    wall_back: u32,
    wall_bottom: u32,
    wall_top: u32,
    inflow_left: u32,
    k_offset: u32,
};

@group(0) @binding(0) var<uniform> params: GridParams;
@group(0) @binding(1) var<storage, read_write> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> p: array<f32>;
@group(0) @binding(5) var<storage, read_write> div_field: array<f32>;
@group(0) @binding(6) var<storage, read> solid: array<i32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
    return (i * params.ny + j) * params.nz + k;
}

@compute @workgroup_size(8, 8, 4)
fn compute_divergence_staircase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i < 1u || i >= params.nx - 1u || j < 1u || j >= params.ny - 1u || k < 1u || k >= params.nz - 1u) {
        return;
    }
    let c = idx(i, j, k);
    if (solid[c] == 1) {
        div_field[c] = 0.0;
        return;
    }
    let ur = select(u[idx(i + 1u, j, k)], 0.0, solid[idx(i + 1u, j, k)] == 1);
    let ul = select(u[idx(i - 1u, j, k)], 0.0, solid[idx(i - 1u, j, k)] == 1);
    let vb = select(v[idx(i, j + 1u, k)], 0.0, solid[idx(i, j + 1u, k)] == 1);
    let vf = select(v[idx(i, j - 1u, k)], 0.0, solid[idx(i, j - 1u, k)] == 1);
    let wt = select(w[idx(i, j, k + 1u)], 0.0, solid[idx(i, j, k + 1u)] == 1);
    let wb = select(w[idx(i, j, k - 1u)], 0.0, solid[idx(i, j, k - 1u)] == 1);

    div_field[c] = (ur - ul) * params.inv_2dx + (vb - vf) * params.inv_2dy + (wt - wb) * params.inv_2dz;
}

@compute @workgroup_size(8, 8, 4)
fn solve_pressure_sor_staircase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i < 1u || i >= params.nx - 1u || j < 1u || j >= params.ny - 1u || k < 1u || k >= params.nz - 1u) {
        return;
    }
    if (((i + j + k) & 1u) != params.color) {
        return;
    }
    let c = idx(i, j, k);
    if (solid[c] == 1) {
        p[c] = 0.0;
        return;
    }
    let pc = p[c];
    let pr = select(p[idx(i + 1u, j, k)], pc, solid[idx(i + 1u, j, k)] == 1);
    let pl = select(p[idx(i - 1u, j, k)], pc, solid[idx(i - 1u, j, k)] == 1);
    let pb = select(p[idx(i, j + 1u, k)], pc, solid[idx(i, j + 1u, k)] == 1);
    let pf = select(p[idx(i, j - 1u, k)], pc, solid[idx(i, j - 1u, k)] == 1);
    let pt = select(p[idx(i, j, k + 1u)], pc, solid[idx(i, j, k + 1u)] == 1);
    let pd = select(p[idx(i, j, k - 1u)], pc, solid[idx(i, j, k - 1u)] == 1);

    let inv_dx2 = params.inv_dx * params.inv_dx;
    let inv_dy2 = params.inv_dy * params.inv_dy;
    let inv_dz2 = params.inv_dz * params.inv_dz;
    let inv_diag = 1.0 / (2.0 * (inv_dx2 + inv_dy2 + inv_dz2));

    let p_new = (
        inv_dx2 * (pr + pl)
        + inv_dy2 * (pb + pf)
        + inv_dz2 * (pt + pd)
        - div_field[c]
    ) * inv_diag;
    p[c] = (1.0 - params.omega_sor) * pc + params.omega_sor * p_new;
}

@compute @workgroup_size(8, 8, 4)
fn apply_pressure_bc_staircase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i >= params.nx || j >= params.ny || k >= params.nz) {
        return;
    }
    let on_x0 = (i == 0u);
    let on_x1 = (i == params.nx - 1u);
    let on_y0 = (j == 0u);
    let on_y1 = (j == params.ny - 1u);
    let on_z0 = (k == 0u);
    let on_z1 = (k == params.nz - 1u);
    if (!(on_x0 || on_x1 || on_y0 || on_y1 || on_z0 || on_z1)) {
        return;
    }
    let open_hit = (
        (on_x0 && (params.wall_left == 0u && params.inflow_left == 0u))
        || (on_x1 && params.wall_right == 0u)
        || (on_y0 && params.wall_front == 0u)
        || (on_y1 && params.wall_back == 0u)
        || (on_z0 && params.wall_bottom == 0u)
        || (on_z1 && params.wall_top == 0u)
    );
    if (open_hit) {
        p[idx(i, j, k)] = 0.0;
    } else {
        let ci = clamp(i, 1u, params.nx - 2u);
        let cj = clamp(j, 1u, params.ny - 2u);
        let ck = clamp(k, 1u, params.nz - 2u);
        p[idx(i, j, k)] = p[idx(ci, cj, ck)];
    }
}

@compute @workgroup_size(8, 8, 4)
fn project_velocity_staircase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z + params.k_offset;
    if (i < 1u || i >= params.nx - 1u || j < 1u || j >= params.ny - 1u || k < 1u || k >= params.nz - 1u) {
        return;
    }
    let c = idx(i, j, k);
    if (solid[c] == 1) {
        u[c] = 0.0;
        v[c] = 0.0;
        w[c] = 0.0;
        return;
    }
    let pc = p[c];
    let sr = solid[idx(i + 1u, j, k)] == 1;
    let sl = solid[idx(i - 1u, j, k)] == 1;
    let sb = solid[idx(i, j + 1u, k)] == 1;
    let sf = solid[idx(i, j - 1u, k)] == 1;
    let st = solid[idx(i, j, k + 1u)] == 1;
    let sd = solid[idx(i, j, k - 1u)] == 1;

    let pr = select(p[idx(i + 1u, j, k)], pc, sr);
    let pl = select(p[idx(i - 1u, j, k)], pc, sl);
    let pb = select(p[idx(i, j + 1u, k)], pc, sb);
    let pf = select(p[idx(i, j - 1u, k)], pc, sf);
    let pt = select(p[idx(i, j, k + 1u)], pc, st);
    let pd = select(p[idx(i, j, k - 1u)], pc, sd);

    var u_val = u[c] - (pr - pl) * params.inv_2dx;
    var v_val = v[c] - (pb - pf) * params.inv_2dy;
    var w_val = w[c] - (pt - pd) * params.inv_2dz;

    if (sr && u_val > 0.0) { u_val = 0.0; }
    if (sl && u_val < 0.0) { u_val = 0.0; }
    if (sb && v_val > 0.0) { v_val = 0.0; }
    if (sf && v_val < 0.0) { v_val = 0.0; }
    if (st && w_val > 0.0) { w_val = 0.0; }
    if (sd && w_val < 0.0) { w_val = 0.0; }

    u[c] = u_val;
    v[c] = v_val;
    w[c] = w_val;
}
"""


VULKAN_MOMENTUM_SHADER_WGSL = """
struct MomParams {
    nx: u32,
    ny: u32,
    nz: u32,
    wall_flags: u32,    // bit0=left, bit1=right, bit2=front, bit3=back, bit4=bottom, bit5=top
    dx: f32,
    dy: f32,
    dz: f32,
    dt: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    vort_eps: f32,
    nu_water: f32,
    nu_air: f32,
    sigma_g_s2: f32,
    rho_water: f32,
    rho_air: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> mp: MomParams;
@group(0) @binding(1) var<storage, read_write> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> u_tmp: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_tmp: array<f32>;
@group(0) @binding(6) var<storage, read_write> w_tmp: array<f32>;
@group(0) @binding(7) var<storage, read> alpha: array<f32>;
@group(0) @binding(8) var<storage, read> solid: array<i32>;
@group(0) @binding(9) var<storage, read_write> omega_mag: array<f32>;

fn midx(i: u32, j: u32, k: u32) -> u32 {
    return (i * mp.ny + j) * mp.nz + k;
}

@compute @workgroup_size(8, 8, 4)
fn apply_forces_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i < 1u || i >= mp.nx - 1u || j < 1u || j >= mp.ny - 1u || k < 1u || k >= mp.nz - 1u) {
        return;
    }
    let c = midx(i, j, k);
    if (solid[c] == 1) {
        u[c] = 0.0;
        v[c] = 0.0;
        w[c] = 0.0;
        return;
    }
    let a = clamp(alpha[c], 0.0, 1.0);
    if (a > 1e-4) {
        let rho_mix = a * mp.rho_water + (1.0 - a) * mp.rho_air;
        let buoy = max(0.85, (a * (mp.rho_water - mp.rho_air)) / max(rho_mix, 1e-9));
        var fx = mp.gx * buoy;
        var fy = mp.gy * buoy;
        var fz = mp.gz * buoy;

        // 3D CSF surface tension near interface (clamped to match CPU reference)
        if (a > 0.02 && a < 0.98) {
            let inv_2dx = 0.5 / mp.dx;
            let inv_2dy = 0.5 / mp.dy;
            let inv_2dz = 0.5 / mp.dz;
            let da_x = (alpha[midx(i + 1u, j, k)] - alpha[midx(i - 1u, j, k)]) * inv_2dx;
            let da_y = (alpha[midx(i, j + 1u, k)] - alpha[midx(i, j - 1u, k)]) * inv_2dy;
            let da_z = (alpha[midx(i, j, k + 1u)] - alpha[midx(i, j, k - 1u)]) * inv_2dz;
            let grad_mag = sqrt(da_x * da_x + da_y * da_y + da_z * da_z);
            if (grad_mag > 1e-4) {
                let lap = (
                    (alpha[midx(i + 1u, j, k)] - 2.0 * a + alpha[midx(i - 1u, j, k)]) / (mp.dx * mp.dx)
                    + (alpha[midx(i, j + 1u, k)] - 2.0 * a + alpha[midx(i, j - 1u, k)]) / (mp.dy * mp.dy)
                    + (alpha[midx(i, j, k + 1u)] - 2.0 * a + alpha[midx(i, j, k - 1u)]) / (mp.dz * mp.dz)
                );
                let st_coeff = -mp.sigma_g_s2 * lap / (max(rho_mix, 1e-9) * (grad_mag + 1e-2));
                fx = fx + clamp(st_coeff * da_x, -3000.0, 3000.0);
                fy = fy + clamp(st_coeff * da_y, -3000.0, 3000.0);
                fz = fz + clamp(st_coeff * da_z, -3000.0, 3000.0);
            }
        }
        u[c] = u[c] + mp.dt * fx;
        v[c] = v[c] + mp.dt * fy;
        w[c] = w[c] + mp.dt * fz;
    }
}

@compute @workgroup_size(8, 8, 4)
fn compute_vorticity_mag_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= mp.nx || j >= mp.ny || k >= mp.nz) {
        return;
    }
    let c = midx(i, j, k);
    if (i < 1u || i >= mp.nx - 1u || j < 1u || j >= mp.ny - 1u || k < 1u || k >= mp.nz - 1u || solid[c] == 1) {
        omega_mag[c] = 0.0;
        return;
    }
    let dw_dy = (w[midx(i, j + 1u, k)] - w[midx(i, j - 1u, k)]) * (0.5 / mp.dy);
    let dv_dz = (v[midx(i, j, k + 1u)] - v[midx(i, j, k - 1u)]) * (0.5 / mp.dz);
    let du_dz = (u[midx(i, j, k + 1u)] - u[midx(i, j, k - 1u)]) * (0.5 / mp.dz);
    let dw_dx = (w[midx(i + 1u, j, k)] - w[midx(i - 1u, j, k)]) * (0.5 / mp.dx);
    let dv_dx = (v[midx(i + 1u, j, k)] - v[midx(i - 1u, j, k)]) * (0.5 / mp.dx);
    let du_dy = (u[midx(i, j + 1u, k)] - u[midx(i, j - 1u, k)]) * (0.5 / mp.dy);
    let wx = dw_dy - dv_dz;
    let wy = du_dz - dw_dx;
    let wz = dv_dx - du_dy;
    omega_mag[c] = sqrt(wx * wx + wy * wy + wz * wz);
}

// Pass 3a: Vorticity confinement (reads u,v,w + omega_mag + solid, writes u_tmp,v_tmp,w_tmp: 8 storage buffers <= WebGPU limit)
@compute @workgroup_size(8, 8, 4)
fn apply_vorticity_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= mp.nx || j >= mp.ny || k >= mp.nz) {
        return;
    }
    let c = midx(i, j, k);
    if (solid[c] == 1) {
        u_tmp[c] = 0.0;
        v_tmp[c] = 0.0;
        w_tmp[c] = 0.0;
        return;
    }
    var uc = u[c];
    var vc = v[c];
    var wc = w[c];

    if (mp.vort_eps > 1e-6 && i >= 2u && i < mp.nx - 2u && j >= 2u && j < mp.ny - 2u && k >= 2u && k < mp.nz - 2u) {
        let inv_2dx = 0.5 / mp.dx;
        let inv_2dy = 0.5 / mp.dy;
        let inv_2dz = 0.5 / mp.dz;
        let h_avg = (mp.dx + mp.dy + mp.dz) / 3.0;
        let d_om_x = (omega_mag[midx(i + 1u, j, k)] - omega_mag[midx(i - 1u, j, k)]) * inv_2dx;
        let d_om_y = (omega_mag[midx(i, j + 1u, k)] - omega_mag[midx(i, j - 1u, k)]) * inv_2dy;
        let d_om_z = (omega_mag[midx(i, j, k + 1u)] - omega_mag[midx(i, j, k - 1u)]) * inv_2dz;
        let nrm = sqrt(d_om_x * d_om_x + d_om_y * d_om_y + d_om_z * d_om_z) + 1e-6;
        let nx_v = d_om_x / nrm;
        let ny_v = d_om_y / nrm;
        let nz_v = d_om_z / nrm;

        let wx = (w[midx(i, j + 1u, k)] - w[midx(i, j - 1u, k)]) * inv_2dy - (v[midx(i, j, k + 1u)] - v[midx(i, j, k - 1u)]) * inv_2dz;
        let wy = (u[midx(i, j, k + 1u)] - u[midx(i, j, k - 1u)]) * inv_2dz - (w[midx(i + 1u, j, k)] - w[midx(i - 1u, j, k)]) * inv_2dx;
        let wz = (v[midx(i + 1u, j, k)] - v[midx(i - 1u, j, k)]) * inv_2dx - (u[midx(i, j + 1u, k)] - u[midx(i, j - 1u, k)]) * inv_2dy;

        uc = uc + mp.dt * mp.vort_eps * h_avg * (ny_v * wz - nz_v * wy);
        vc = vc + mp.dt * mp.vort_eps * h_avg * (nz_v * wx - nx_v * wz);
        wc = wc + mp.dt * mp.vort_eps * h_avg * (nx_v * wy - ny_v * wx);
    }
    u_tmp[c] = uc;
    v_tmp[c] = vc;
    w_tmp[c] = wc;
}

// Pass 3b: 3D Viscous diffusion (reads u_tmp,v_tmp,w_tmp + alpha + solid, writes u,v,w: 8 storage buffers <= WebGPU limit)
@compute @workgroup_size(8, 8, 4)
fn diffuse_velocity_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= mp.nx || j >= mp.ny || k >= mp.nz) {
        return;
    }
    let c = midx(i, j, k);
    if (solid[c] == 1) {
        u[c] = 0.0;
        v[c] = 0.0;
        w[c] = 0.0;
        return;
    }
    if (i < 1u || i >= mp.nx - 1u || j < 1u || j >= mp.ny - 1u || k < 1u || k >= mp.nz - 1u) {
        // Preserve boundary velocities instead of zeroing them
        u[c] = u_tmp[c];
        v[c] = v_tmp[c];
        w[c] = w_tmp[c];
        return;
    }

    let uc = u_tmp[c];
    let vc = v_tmp[c];
    let wc = w_tmp[c];
    let a = clamp(alpha[c], 0.0, 1.0);
    let visc = a * mp.nu_water + (1.0 - a) * mp.nu_air;
    let rx = min(0.12, visc * mp.dt / (mp.dx * mp.dx));
    let ry = min(0.12, visc * mp.dt / (mp.dy * mp.dy));
    let rz = min(0.12, visc * mp.dt / (mp.dz * mp.dz));

    u[c] = uc
        + rx * (u_tmp[midx(i + 1u, j, k)] - 2.0 * uc + u_tmp[midx(i - 1u, j, k)])
        + ry * (u_tmp[midx(i, j + 1u, k)] - 2.0 * uc + u_tmp[midx(i, j - 1u, k)])
        + rz * (u_tmp[midx(i, j, k + 1u)] - 2.0 * uc + u_tmp[midx(i, j, k - 1u)]);
    v[c] = vc
        + rx * (v_tmp[midx(i + 1u, j, k)] - 2.0 * vc + v_tmp[midx(i - 1u, j, k)])
        + ry * (v_tmp[midx(i, j + 1u, k)] - 2.0 * vc + v_tmp[midx(i, j - 1u, k)])
        + rz * (v_tmp[midx(i, j, k + 1u)] - 2.0 * vc + v_tmp[midx(i, j, k - 1u)]);
    w[c] = wc
        + rx * (w_tmp[midx(i + 1u, j, k)] - 2.0 * wc + w_tmp[midx(i - 1u, j, k)])
        + ry * (w_tmp[midx(i, j + 1u, k)] - 2.0 * wc + w_tmp[midx(i, j - 1u, k)])
        + rz * (w_tmp[midx(i, j, k + 1u)] - 2.0 * wc + w_tmp[midx(i, j, k - 1u)]);
}

// Pass 4: Advect velocity (reads u,v,w + solid, writes u_tmp,v_tmp,w_tmp: 7 storage buffers <= WebGPU limit)
@compute @workgroup_size(8, 8, 4)
fn advect_velocity_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= mp.nx || j >= mp.ny || k >= mp.nz) {
        return;
    }
    let c = midx(i, j, k);
    if (solid[c] == 1) {
        u_tmp[c] = 0.0;
        v_tmp[c] = 0.0;
        w_tmp[c] = 0.0;
        return;
    }

    let wl = (mp.wall_flags & 1u) != 0u;
    let wr = (mp.wall_flags & 2u) != 0u;
    let wf = (mp.wall_flags & 4u) != 0u;
    let wb = (mp.wall_flags & 8u) != 0u;
    let wd = (mp.wall_flags & 16u) != 0u;
    let wt = (mp.wall_flags & 32u) != 0u;

    let x = f32(i) - u[c] * mp.dt / mp.dx;
    let y = f32(j) - v[c] * mp.dt / mp.dy;
    let z = f32(k) - w[c] * mp.dt / mp.dz;

    let x_min = select(0.0, 0.5, wl);
    let x_max = select(f32(mp.nx) - 1.001, f32(mp.nx) - 1.5, wr);
    let y_min = select(0.0, 0.5, wf);
    let y_max = select(f32(mp.ny) - 1.001, f32(mp.ny) - 1.5, wb);
    let z_min = select(0.0, 0.5, wd);
    let z_max = select(f32(mp.nz) - 1.001, f32(mp.nz) - 1.5, wt);

    var xc = clamp(x, x_min, x_max);
    var yc = clamp(y, y_min, y_max);
    var zc = clamp(z, z_min, z_max);

    let dx_bt = xc - f32(i);
    let dy_bt = yc - f32(j);
    let dz_bt = zc - f32(k);
    let max_disp = max(abs(dx_bt), max(abs(dy_bt), abs(dz_bt)));
    if (max_disp > 0.75) {
        let steps = min(u32(max_disp * 2.0) + 1u, 96u);
        let inv_s = 1.0 / f32(steps);
        var last_x = f32(i);
        var last_y = f32(j);
        var last_z = f32(k);
        for (var st: u32 = 1u; st <= steps; st = st + 1u) {
            let frac = f32(st) * inv_s;
            let tx = f32(i) + dx_bt * frac;
            let ty = f32(j) + dy_bt * frac;
            let tz = f32(k) + dz_bt * frac;
            let ti = u32(clamp(tx + 0.5, 0.0, f32(mp.nx - 1u)));
            let tj = u32(clamp(ty + 0.5, 0.0, f32(mp.ny - 1u)));
            let tk = u32(clamp(tz + 0.5, 0.0, f32(mp.nz - 1u)));
            if (solid[midx(ti, tj, tk)] == 1) {
                xc = last_x;
                yc = last_y;
                zc = last_z;
                break;
            }
            last_x = tx;
            last_y = ty;
            last_z = tz;
        }
    }

    let i0 = min(u32(max(xc, 0.0)), mp.nx - 1u);
    let j0 = min(u32(max(yc, 0.0)), mp.ny - 1u);
    let k0 = min(u32(max(zc, 0.0)), mp.nz - 1u);
    let i1 = min(i0 + 1u, mp.nx - 1u);
    let j1 = min(j0 + 1u, mp.ny - 1u);
    let k1 = min(k0 + 1u, mp.nz - 1u);

    let sx = clamp(xc - f32(i0), 0.0, 1.0);
    let sy = clamp(yc - f32(j0), 0.0, 1.0);
    let sz = clamp(zc - f32(k0), 0.0, 1.0);
    let sx0 = 1.0 - sx;
    let sy0 = 1.0 - sy;
    let sz0 = 1.0 - sz;

    var su = 0.0;
    var sv = 0.0;
    var sw = 0.0;
    var wsum = 0.0;

    for (var di: u32 = 0u; di < 2u; di = di + 1u) {
        let ii = select(i0, i1, di == 1u);
        let wx = select(sx0, sx, di == 1u);
        for (var dj: u32 = 0u; dj < 2u; dj = dj + 1u) {
            let jj = select(j0, j1, dj == 1u);
            let wy = select(sy0, sy, dj == 1u);
            for (var dk: u32 = 0u; dk < 2u; dk = dk + 1u) {
                let kk = select(k0, k1, dk == 1u);
                let wz = select(sz0, sz, dk == 1u);
                let nc = midx(ii, jj, kk);
                if (solid[nc] == 0) {
                    let wt_c = wx * wy * wz;
                    su = su + wt_c * u[nc];
                    sv = sv + wt_c * v[nc];
                    sw = sw + wt_c * w[nc];
                    wsum = wsum + wt_c;
                }
            }
        }
    }

    if (wsum > 1e-6) {
        let inv_w = 1.0 / wsum;
        u_tmp[c] = su * inv_w;
        v_tmp[c] = sv * inv_w;
        w_tmp[c] = sw * inv_w;
    } else {
        u_tmp[c] = u[c];
        v_tmp[c] = v[c];
        w_tmp[c] = w[c];
    }
}
"""


class VulkanComputeContext:
    """
    Manages the Vulkan physical device, compute pipelines, persistent GPU storage buffers,
    and batched command encoder submissions for the 3D Navier-Stokes pressure solver.
    """

    UNIFORM_STRUCT = struct.Struct("<4I8f8I")  # 20 x 4 bytes = 80 bytes
    MOM_UNIFORM_STRUCT = struct.Struct("<4I16f")  # 20 x 4 bytes = 80 bytes

    def __init__(self, allow_cpu_adapter: bool = False):
        self.available = False
        self.is_hardware_gpu = False
        self.device_name = "None"
        self.adapter_type = "None"
        self.backend_type = "None"
        self.driver_desc = ""
        self.max_buffer_mb = 0.0

        self.adapter: Any = None
        self.device: Any = None
        self._device_lost = False
        self._max_buf_bytes: int = 512 * 1024 * 1024

        # Compiled Compute Pipelines
        self._eb_pipelines_ready = False
        self._stair_pipelines_ready = False
        self.pipe_div_eb: Any = None
        self.pipe_sor_eb: Any = None
        self.pipe_bc_eb: Any = None
        self.pipe_proj_eb: Any = None

        self.pipe_div_stair: Any = None
        self.pipe_sor_stair: Any = None
        self.pipe_bc_stair: Any = None
        self.pipe_proj_stair: Any = None

        self._mom_pipelines_ready = False
        self._mom_pipelines_failed = False
        self.pipe_forces: Any = None
        self.pipe_vort_mag: Any = None
        self.pipe_vort_apply: Any = None
        self.pipe_diffuse: Any = None
        self.pipe_advect_vel: Any = None

        # Persistent GPU buffer cache keyed by grid shape (nx, ny, nz)
        self._cached_shape: Optional[Tuple[int, int, int]] = None
        self._cached_theta_ref: Optional[np.ndarray] = None
        self._cached_ax_ref: Optional[np.ndarray] = None
        self._cached_ay_ref: Optional[np.ndarray] = None
        self._cached_az_ref: Optional[np.ndarray] = None
        self._cached_theta_checksum: Optional[float] = None
        self._cached_solid_copy: Optional[np.ndarray] = None
        self._buffers: Dict[str, Any] = {}
        self._bind_groups_eb: Optional[Dict[str, Any]] = None
        self._bind_groups_stair: Optional[Dict[str, Any]] = None
        self._bind_groups_mom: Optional[Dict[str, Any]] = None

        if HAS_WGPU_VULKAN:
            self._init_vulkan_device(allow_cpu_adapter=allow_cpu_adapter)

    def _init_vulkan_device(self, allow_cpu_adapter: bool = False) -> None:
        try:
            adapters = wgpu.gpu.enumerate_adapters_sync()
            vulkan_adapters = [
                a for a in adapters if str(a.info.get("backend_type", "")).lower() == "vulkan"
            ]
            if not vulkan_adapters:
                vulkan_adapters = list(adapters)

            if not vulkan_adapters:
                return

            # Priority: 1. DiscreteGPU, 2. IntegratedGPU, 3. VirtualGPU, 4. CPU (llvmpipe)
            def rank_adapter(a: Any) -> int:
                atype = str(a.info.get("adapter_type", ""))
                if atype == "DiscreteGPU":
                    return 0
                if atype == "IntegratedGPU":
                    return 1
                if atype == "VirtualGPU":
                    return 2
                return 3

            vulkan_adapters.sort(key=rank_adapter)
            best = vulkan_adapters[0]
            atype = str(best.info.get("adapter_type", "Unknown"))

            if atype == "CPU" and not allow_cpu_adapter:
                # Only use hardware GPUs unless CPU software Vulkan (llvmpipe) is explicitly allowed
                self.device_name = str(best.info.get("device", "llvmpipe"))
                self.adapter_type = atype
                self.backend_type = str(best.info.get("backend_type", "Vulkan"))
                return

            self.adapter = best
            self.device_name = str(best.info.get("device", "Vulkan GPU"))
            self.adapter_type = atype
            self.backend_type = str(best.info.get("backend_type", "Vulkan"))
            self.driver_desc = str(best.info.get("description", ""))
            self.is_hardware_gpu = atype in ("DiscreteGPU", "IntegratedGPU", "VirtualGPU")

            limits = getattr(best, "limits", {}) or {}
            max_buf_bytes = int(limits.get("max-storage-buffer-binding-size", 128 * 1024 * 1024))
            self._max_buf_bytes = min(max_buf_bytes, 2147483644)
            self.max_buffer_mb = float(self._max_buf_bytes) / (1024.0 * 1024.0)

            # Request only limits reported by this adapter so smaller GPUs never fail device creation
            req_limits: Dict[str, int] = {}
            if "max-storage-buffer-binding-size" in limits:
                req_limits["max-storage-buffer-binding-size"] = self._max_buf_bytes
            if "max-buffer-size" in limits:
                req_limits["max-buffer-size"] = min(int(limits["max-buffer-size"]), 2147483644)
            if "max-storage-buffers-per-shader-stage" in limits:
                req_limits["max-storage-buffers-per-shader-stage"] = min(
                    int(limits["max-storage-buffers-per-shader-stage"]), 10
                )
            self.device = best.request_device_sync(required_limits=req_limits)
            self._device_lost = False
            # Listen for uncaptured / device-lost errors if supported by this wgpu version
            try:
                add_listener = getattr(self.device, "add_event_listener", None)
                if callable(add_listener):
                    def _on_gpu_err(ev: Any) -> None:
                        msg = str(ev).lower()
                        if "lost" in msg or "destroyed" in msg or "out of memory" in msg:
                            self._device_lost = True
                    add_listener("uncapturederror", _on_gpu_err)
            except Exception:
                pass
            self.available = True
        except Exception:
            self.available = False

    def _ensure_eb_pipelines(self) -> None:
        if self._eb_pipelines_ready:
            return
        shader = self.device.create_shader_module(code=VULKAN_EB_SHADER_WGSL)
        for attr, ep in (
            ("pipe_div_eb", "compute_divergence_eb"),
            ("pipe_sor_eb", "solve_pressure_sor_eb"),
            ("pipe_bc_eb", "apply_pressure_bc"),
            ("pipe_proj_eb", "project_velocity_eb"),
        ):
            pipe = self.device.create_compute_pipeline(
                layout="auto", compute={"module": shader, "entry_point": ep}
            )
            setattr(pipe, "_entry_point_name", ep)
            setattr(self, attr, pipe)
        self._eb_pipelines_ready = True

    def _ensure_stair_pipelines(self) -> None:
        if self._stair_pipelines_ready:
            return
        shader = self.device.create_shader_module(code=VULKAN_STAIRCASE_SHADER_WGSL)
        for attr, ep in (
            ("pipe_div_stair", "compute_divergence_staircase"),
            ("pipe_sor_stair", "solve_pressure_sor_staircase"),
            ("pipe_bc_stair", "apply_pressure_bc_staircase"),
            ("pipe_proj_stair", "project_velocity_staircase"),
        ):
            pipe = self.device.create_compute_pipeline(
                layout="auto", compute={"module": shader, "entry_point": ep}
            )
            setattr(pipe, "_entry_point_name", ep)
            setattr(self, attr, pipe)
        self._stair_pipelines_ready = True

    def _ensure_buffers(
        self,
        shape: Tuple[int, int, int],
        solid: np.ndarray,
        theta: Optional[np.ndarray],
        area_x: Optional[np.ndarray],
        area_y: Optional[np.ndarray],
        area_z: Optional[np.ndarray],
        use_eb: bool,
    ) -> None:
        nx, ny, nz = shape
        n_cells = int(nx * ny * nz)
        f32_nbytes = n_cells * 4
        usage_rw = (
            wgpu.BufferUsage.STORAGE
            | wgpu.BufferUsage.COPY_DST
            | wgpu.BufferUsage.COPY_SRC
        )
        usage_ro = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        usage_uni = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST

        if self._cached_shape != shape:
            # Pre-flight VRAM / unified-RAM guard so Vulkan drivers never OOM-reset (VK_ERROR_DEVICE_LOST)
            if f32_nbytes > int(self._max_buf_bytes * 0.90):
                raise MemoryError(
                    f"Vulkan storage buffer ({f32_nbytes / 1e6:.1f} MB) exceeds adapter limit ({self.max_buffer_mb:.1f} MB)"
                )
            est_total_gpu_bytes = 10 * f32_nbytes
            if self.adapter_type == "IntegratedGPU":
                try:
                    import psutil
                    avail_ram = int(psutil.virtual_memory().available)
                    if est_total_gpu_bytes > int(avail_ram * 0.45):
                        raise MemoryError(
                            f"Vulkan iGPU buffer footprint ({est_total_gpu_bytes / 1e6:.0f} MB) exceeds safe unified RAM headroom ({avail_ram * 0.45 / 1e6:.0f} MB)"
                        )
                except ImportError:
                    pass

            for buf in self._buffers.values():
                try:
                    destroy_fn = getattr(buf, "destroy", None)
                    if callable(destroy_fn):
                        destroy_fn()
                except Exception:
                    pass
            self._buffers.clear()
            self._buffers["params_red"] = self.device.create_buffer(
                size=self.UNIFORM_STRUCT.size, usage=usage_uni
            )
            self._buffers["params_black"] = self.device.create_buffer(
                size=self.UNIFORM_STRUCT.size, usage=usage_uni
            )
            for name in ("u", "v", "w", "p", "div"):
                self._buffers[name] = self.device.create_buffer(size=f32_nbytes, usage=usage_rw)
            for name in ("theta", "area_x", "area_y", "area_z", "solid"):
                self._buffers[name] = self.device.create_buffer(size=f32_nbytes, usage=usage_ro)

            self._cached_shape = shape
            self._cached_theta_ref = None
            self._cached_ax_ref = None
            self._cached_ay_ref = None
            self._cached_az_ref = None
            self._cached_theta_checksum = None
            self._cached_solid_copy = None
            self._bind_groups_eb = None
            self._bind_groups_stair = None
            self._bind_groups_mom = None

        # Upload static EB geometry and solid masks safely (eliminates id() ABA reuse & catches in-place edits)
        if use_eb and theta is not None and area_x is not None and area_y is not None and area_z is not None:
            th_sum = float(theta.sum())
            eb_same = (
                theta is self._cached_theta_ref
                and area_x is self._cached_ax_ref
                and area_y is self._cached_ay_ref
                and area_z is self._cached_az_ref
                and self._cached_theta_checksum == th_sum
            )
            if not eb_same:
                self.device.queue.write_buffer(
                    self._buffers["theta"], 0, np.ascontiguousarray(theta, dtype=np.float32)
                )
                self.device.queue.write_buffer(
                    self._buffers["area_x"], 0, np.ascontiguousarray(area_x, dtype=np.float32)
                )
                self.device.queue.write_buffer(
                    self._buffers["area_y"], 0, np.ascontiguousarray(area_y, dtype=np.float32)
                )
                self.device.queue.write_buffer(
                    self._buffers["area_z"], 0, np.ascontiguousarray(area_z, dtype=np.float32)
                )
                self._cached_theta_ref = theta
                self._cached_ax_ref = area_x
                self._cached_ay_ref = area_y
                self._cached_az_ref = area_z
                self._cached_theta_checksum = th_sum
        if solid is not None:
            if (
                self._cached_solid_copy is None
                or self._cached_solid_copy.shape != solid.shape
                or not np.array_equal(solid, self._cached_solid_copy)
            ):
                self.device.queue.write_buffer(
                    self._buffers["solid"], 0, np.ascontiguousarray(solid, dtype=np.int32)
                )
                self._cached_solid_copy = solid.copy()

    def _pack_uniform(
        self,
        nx: int,
        ny: int,
        nz: int,
        color: int,
        config: SimulationConfig3D,
        inflow_left: bool,
        k_offset: int = 0,
    ) -> bytes:
        inv_dx = 1.0 / config.dx
        inv_dy = 1.0 / config.dy
        inv_dz = 1.0 / config.dz
        inv_2dx = 0.5 * inv_dx
        inv_2dy = 0.5 * inv_dy
        inv_2dz = 0.5 * inv_dz
        h2 = (config.dx * config.dx + config.dy * config.dy + config.dz * config.dz) / 3.0
        bc = config.box_boundaries

        return self.UNIFORM_STRUCT.pack(
            int(nx),
            int(ny),
            int(nz),
            int(color),
            float(inv_dx),
            float(inv_dy),
            float(inv_dz),
            float(inv_2dx),
            float(inv_2dy),
            float(inv_2dz),
            float(h2),
            float(config.sor_omega),
            1 if bc.left else 0,
            1 if bc.right else 0,
            1 if bc.front else 0,
            1 if bc.back else 0,
            1 if bc.bottom else 0,
            1 if bc.top else 0,
            1 if inflow_left else 0,
            int(k_offset),
        )

    def _should_use_tdr_chunking(self, config: SimulationConfig3D, total_cells: int = 0) -> Tuple[bool, bool]:
        """
        Determine whether to chunk Vulkan compute command buffers (iteration batching)
        and/or Z-axis slabs to prevent both Windows WDDM TDR resets AND Linux Mesa Intel Xe /
        AMDGPU kernel hangcheck resets (`VK_ERROR_DEVICE_LOST` -> `wgpuDevicePoll` panic).

        Returns `(use_iter_chunks, use_z_slabs)`.
        """
        mode = getattr(config, "vulkan_tdr_chunking", "auto")
        is_win = platform.system().lower() == "windows"
        if isinstance(mode, bool):
            return (mode, mode and is_win)
        mode_str = str(mode).strip().lower()
        if mode_str in ("true", "1", "yes", "on", "always"):
            return (True, is_win or total_cells > 2_500_000)
        if mode_str in ("false", "0", "no", "off", "never"):
            return (False, False)
        # Auto mode:
        #   - Windows: always enable iteration + Z-slab chunking for 2s WDDM TDR safety
        #   - Linux/macOS: enable lightweight iteration-batch chunking on integrated GPUs
        #     or medium/large grids (>= 200k cells) so no single GPU queue submit exceeds ~100ms
        if is_win:
            return (True, total_cells >= 250_000)
        if self.adapter_type == "IntegratedGPU" or total_cells >= 200_000:
            return (True, total_cells > 2_500_000)
        return (False, False)

    def _dispatch_pass_z_chunked(
        self,
        pipeline: Any,
        bind_group: Any,
        nx: int,
        ny: int,
        nz: int,
        color: int,
        param_buf_name: str,
        config: SimulationConfig3D,
        inflow_left: bool,
        z_slab_size: int,
    ) -> None:
        """
        Dispatch a compute pipeline across Z-axis slabs of size `z_slab_size` (aligned to 4)
        using separate command encoder submissions so each GPU dispatch completes in a few ms.
        """
        wg_x = (nx + 7) // 8
        wg_y = (ny + 7) // 8
        slab = max(4, (int(z_slab_size) // 4) * 4)

        for k0 in range(0, nz, slab):
            k_span = min(slab, nz - k0)
            wg_z_slab = (k_span + 3) // 4
            uni = self._pack_uniform(nx, ny, nz, color, config, inflow_left, k_offset=k0)
            self.device.queue.write_buffer(self._buffers[param_buf_name], 0, uni)

            enc = self.device.create_command_encoder()
            cpass = enc.begin_compute_pass()
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(wg_x, wg_y, wg_z_slab)
            cpass.end()
            self.device.queue.submit([enc.finish()])

    def solve_pressure_and_project_3d(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        div: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        inflow_left: bool,
        theta: Optional[np.ndarray] = None,
        area_x: Optional[np.ndarray] = None,
        area_y: Optional[np.ndarray] = None,
        area_z: Optional[np.ndarray] = None,
    ) -> None:
        if not self.available or self.device is None or self._device_lost:
            raise RuntimeError("Vulkan GPU device is unavailable or lost")

        nx, ny, nz = u.shape
        shape = (nx, ny, nz)
        total_cells = int(nx * ny * nz)
        use_eb = (
            bool(getattr(config, "embedded_boundary", True))
            and theta is not None
            and area_x is not None
            and area_y is not None
            and area_z is not None
        )

        if use_eb:
            self._ensure_eb_pipelines()
        else:
            self._ensure_stair_pipelines()

        self._ensure_buffers(shape, solid, theta, area_x, area_y, area_z, use_eb)

        # Upload uniform parameters for Red (color=0) and Black (color=1) passes
        uni_red = self._pack_uniform(nx, ny, nz, 0, config, inflow_left, k_offset=0)
        uni_black = self._pack_uniform(nx, ny, nz, 1, config, inflow_left, k_offset=0)
        self.device.queue.write_buffer(self._buffers["params_red"], 0, uni_red)
        self.device.queue.write_buffer(self._buffers["params_black"], 0, uni_black)

        # Upload dynamic velocity and pressure fields as contiguous FP32
        self.device.queue.write_buffer(
            self._buffers["u"], 0, np.ascontiguousarray(u, dtype=np.float32)
        )
        self.device.queue.write_buffer(
            self._buffers["v"], 0, np.ascontiguousarray(v, dtype=np.float32)
        )
        self.device.queue.write_buffer(
            self._buffers["w"], 0, np.ascontiguousarray(w, dtype=np.float32)
        )
        self.device.queue.write_buffer(
            self._buffers["p"], 0, np.ascontiguousarray(p, dtype=np.float32)
        )

        wg_x = (nx + 7) // 8
        wg_y = (ny + 7) // 8
        wg_z = (nz + 3) // 4

        use_tdr_chunks, allow_z_slabs = self._should_use_tdr_chunking(config, total_cells=total_cells)
        max_iters_per_submit = max(1, int(getattr(config, "vulkan_tdr_max_iters_per_submit", 4)))
        z_slab_size = max(4, int(getattr(config, "vulkan_tdr_z_slab_size", 32)))
        use_z_slabs = allow_z_slabs and (nz > z_slab_size)

        if use_eb:
            pipe_div = self.pipe_div_eb
            pipe_sor = self.pipe_sor_eb
            pipe_bc = self.pipe_bc_eb
            pipe_proj = self.pipe_proj_eb
            if self._bind_groups_eb is None:
                def make_eb_bg(pipeline: Any, param_buf_name: str) -> Any:
                    entries = [
                        {"binding": 0, "resource": {"buffer": self._buffers[param_buf_name]}},
                        {"binding": 1, "resource": {"buffer": self._buffers["u"]}},
                        {"binding": 2, "resource": {"buffer": self._buffers["v"]}},
                        {"binding": 3, "resource": {"buffer": self._buffers["w"]}},
                        {"binding": 4, "resource": {"buffer": self._buffers["p"]}},
                        {"binding": 5, "resource": {"buffer": self._buffers["div"]}},
                        {"binding": 6, "resource": {"buffer": self._buffers["theta"]}},
                        {"binding": 7, "resource": {"buffer": self._buffers["area_x"]}},
                        {"binding": 8, "resource": {"buffer": self._buffers["area_y"]}},
                        {"binding": 9, "resource": {"buffer": self._buffers["area_z"]}},
                    ]
                    filtered = self._get_used_entries(pipeline, entries)
                    return self.device.create_bind_group(
                        layout=pipeline.get_bind_group_layout(0), entries=filtered
                    )

                self._bind_groups_eb = {
                    "div": make_eb_bg(pipe_div, "params_red"),
                    "sor_red": make_eb_bg(pipe_sor, "params_red"),
                    "sor_black": make_eb_bg(pipe_sor, "params_black"),
                    "bc": make_eb_bg(pipe_bc, "params_red"),
                    "proj": make_eb_bg(pipe_proj, "params_red"),
                }
            bg_div = self._bind_groups_eb["div"]
            bg_sor_red = self._bind_groups_eb["sor_red"]
            bg_sor_black = self._bind_groups_eb["sor_black"]
            bg_bc = self._bind_groups_eb["bc"]
            bg_proj = self._bind_groups_eb["proj"]
        else:
            pipe_div = self.pipe_div_stair
            pipe_sor = self.pipe_sor_stair
            pipe_bc = self.pipe_bc_stair
            pipe_proj = self.pipe_proj_stair
            if self._bind_groups_stair is None:
                def make_stair_bg(pipeline: Any, param_buf_name: str) -> Any:
                    entries = [
                        {"binding": 0, "resource": {"buffer": self._buffers[param_buf_name]}},
                        {"binding": 1, "resource": {"buffer": self._buffers["u"]}},
                        {"binding": 2, "resource": {"buffer": self._buffers["v"]}},
                        {"binding": 3, "resource": {"buffer": self._buffers["w"]}},
                        {"binding": 4, "resource": {"buffer": self._buffers["p"]}},
                        {"binding": 5, "resource": {"buffer": self._buffers["div"]}},
                        {"binding": 6, "resource": {"buffer": self._buffers["solid"]}},
                    ]
                    filtered = self._get_used_entries(pipeline, entries)
                    return self.device.create_bind_group(
                        layout=pipeline.get_bind_group_layout(0), entries=filtered
                    )

                self._bind_groups_stair = {
                    "div": make_stair_bg(pipe_div, "params_red"),
                    "sor_red": make_stair_bg(pipe_sor, "params_red"),
                    "sor_black": make_stair_bg(pipe_sor, "params_black"),
                    "bc": make_stair_bg(pipe_bc, "params_red"),
                    "proj": make_stair_bg(pipe_proj, "params_red"),
                }
            bg_div = self._bind_groups_stair["div"]
            bg_sor_red = self._bind_groups_stair["sor_red"]
            bg_sor_black = self._bind_groups_stair["sor_black"]
            bg_bc = self._bind_groups_stair["bc"]
            bg_proj = self._bind_groups_stair["proj"]

        if not use_tdr_chunks:
            # Standard non-Windows single-submission path
            encoder = self.device.create_command_encoder()
            cpass = encoder.begin_compute_pass()

            cpass.set_pipeline(pipe_div)
            cpass.set_bind_group(0, bg_div)
            cpass.dispatch_workgroups(wg_x, wg_y, wg_z)

            for _ in range(config.pressure_iterations):
                cpass.set_pipeline(pipe_sor)
                cpass.set_bind_group(0, bg_sor_red)
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z)

                cpass.set_pipeline(pipe_bc)
                cpass.set_bind_group(0, bg_bc)
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z)

                cpass.set_pipeline(pipe_sor)
                cpass.set_bind_group(0, bg_sor_black)
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z)

                cpass.set_pipeline(pipe_bc)
                cpass.set_bind_group(0, bg_bc)
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z)

            cpass.set_pipeline(pipe_proj)
            cpass.set_bind_group(0, bg_proj)
            cpass.dispatch_workgroups(wg_x, wg_y, wg_z)

            cpass.end()
            self.device.queue.submit([encoder.finish()])
        elif use_z_slabs:
            # Windows TDR protection with both Z-slab spatial chunking & per-pass submissions
            self._dispatch_pass_z_chunked(
                pipe_div, bg_div, nx, ny, nz, 0, "params_red", config, inflow_left, z_slab_size
            )
            for _ in range(config.pressure_iterations):
                self._dispatch_pass_z_chunked(
                    pipe_sor, bg_sor_red, nx, ny, nz, 0, "params_red", config, inflow_left, z_slab_size
                )
                self._dispatch_pass_z_chunked(
                    pipe_bc, bg_bc, nx, ny, nz, 0, "params_red", config, inflow_left, z_slab_size
                )
                self._dispatch_pass_z_chunked(
                    pipe_sor, bg_sor_black, nx, ny, nz, 1, "params_black", config, inflow_left, z_slab_size
                )
                self._dispatch_pass_z_chunked(
                    pipe_bc, bg_bc, nx, ny, nz, 0, "params_red", config, inflow_left, z_slab_size
                )
            self._dispatch_pass_z_chunked(
                pipe_proj, bg_proj, nx, ny, nz, 0, "params_red", config, inflow_left, z_slab_size
            )
        else:
            # TDR protection with command buffer iteration chunking (<= max_iters_per_submit per submit)
            enc_div = self.device.create_command_encoder()
            cp_div = enc_div.begin_compute_pass()
            cp_div.set_pipeline(pipe_div)
            cp_div.set_bind_group(0, bg_div)
            cp_div.dispatch_workgroups(wg_x, wg_y, wg_z)
            cp_div.end()
            self.device.queue.submit([enc_div.finish()])

            rem_iters = int(config.pressure_iterations)
            while rem_iters > 0:
                batch = min(max_iters_per_submit, rem_iters)
                rem_iters -= batch
                enc_sor = self.device.create_command_encoder()
                cp_sor = enc_sor.begin_compute_pass()
                for _ in range(batch):
                    cp_sor.set_pipeline(pipe_sor)
                    cp_sor.set_bind_group(0, bg_sor_red)
                    cp_sor.dispatch_workgroups(wg_x, wg_y, wg_z)

                    cp_sor.set_pipeline(pipe_bc)
                    cp_sor.set_bind_group(0, bg_bc)
                    cp_sor.dispatch_workgroups(wg_x, wg_y, wg_z)

                    cp_sor.set_pipeline(pipe_sor)
                    cp_sor.set_bind_group(0, bg_sor_black)
                    cp_sor.dispatch_workgroups(wg_x, wg_y, wg_z)

                    cp_sor.set_pipeline(pipe_bc)
                    cp_sor.set_bind_group(0, bg_bc)
                    cp_sor.dispatch_workgroups(wg_x, wg_y, wg_z)
                cp_sor.end()
                self.device.queue.submit([enc_sor.finish()])

            enc_proj = self.device.create_command_encoder()
            cp_proj = enc_proj.begin_compute_pass()
            cp_proj.set_pipeline(pipe_proj)
            cp_proj.set_bind_group(0, bg_proj)
            cp_proj.dispatch_workgroups(wg_x, wg_y, wg_z)
            cp_proj.end()
            self.device.queue.submit([enc_proj.finish()])

        # Read back projected velocities and pressure (skip unused `div` readback to save 20% PCIe stalls).
        # Validate finiteness BEFORE mutating caller arrays so CPU failover runs on clean pre-step data.
        u_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["u"]), dtype=np.float32).reshape(shape)
        v_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["v"]), dtype=np.float32).reshape(shape)
        w_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["w"]), dtype=np.float32).reshape(shape)
        p_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["p"]), dtype=np.float32).reshape(shape)
        if not (
            np.all(np.isfinite(u_out))
            and np.all(np.isfinite(v_out))
            and np.all(np.isfinite(w_out))
            and np.all(np.isfinite(p_out))
        ):
            raise RuntimeError("Vulkan GPU returned non-finite (NaN/Inf) pressure/velocity fields")
        u[:] = u_out
        v[:] = v_out
        w[:] = w_out
        p[:] = p_out

    def _get_used_entries(self, pipeline: Any, all_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter bind group entries matching the auto-generated pipeline layout."""
        cached = getattr(pipeline, "_cached_used_bindings", None)
        if cached is not None:
            return [e for e in all_entries if e["binding"] in cached]

        ep = getattr(pipeline, "_entry_point_name", "")
        active_map = {
            "compute_divergence_eb": {0, 1, 2, 3, 5, 6, 7, 8, 9},
            "solve_pressure_sor_eb": {0, 4, 5, 6, 7, 8, 9},
            "apply_pressure_bc": {0, 4},
            "project_velocity_eb": {0, 1, 2, 3, 4, 6, 7, 8, 9},
            "compute_divergence_staircase": {0, 1, 2, 3, 5, 6},
            "solve_pressure_sor_staircase": {0, 4, 5, 6},
            "apply_pressure_bc_staircase": {0, 4},
            "project_velocity_staircase": {0, 1, 2, 3, 4, 6},
            "apply_forces_3d": {0, 1, 2, 3, 7, 8},
            "compute_vorticity_mag_3d": {0, 1, 2, 3, 8, 9},
            "apply_vorticity_3d": {0, 1, 2, 3, 4, 5, 6, 8, 9},
            "diffuse_velocity_3d": {0, 1, 2, 3, 4, 5, 6, 7, 8},
            "advect_velocity_3d": {0, 1, 2, 3, 4, 5, 6, 8},
        }
        if ep in active_map:
            used = active_map[ep]
            setattr(pipeline, "_cached_used_bindings", used)
            return [e for e in all_entries if e["binding"] in used]

        return all_entries

    def _ensure_mom_pipelines(self) -> None:
        if self._mom_pipelines_ready or self.device is None:
            return
        if self._mom_pipelines_failed:
            raise RuntimeError("Vulkan momentum pipelines previously failed to compile")
        try:
            mod = self.device.create_shader_module(code=VULKAN_MOMENTUM_SHADER_WGSL)
            for attr, ep in (
                ("pipe_forces", "apply_forces_3d"),
                ("pipe_vort_mag", "compute_vorticity_mag_3d"),
                ("pipe_vort_apply", "apply_vorticity_3d"),
                ("pipe_diffuse", "diffuse_velocity_3d"),
                ("pipe_advect_vel", "advect_velocity_3d"),
            ):
                pipe = self.device.create_compute_pipeline(
                    layout="auto", compute={"module": mod, "entry_point": ep}
                )
                setattr(pipe, "_entry_point_name", ep)
                setattr(self, attr, pipe)
            self._mom_pipelines_ready = True
        except Exception:
            self._mom_pipelines_failed = True
            raise

    def run_momentum_pre_step_3d(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        alpha: np.ndarray,
        solid: np.ndarray,
        config: SimulationConfig3D,
        dt: float,
    ) -> bool:
        """
        Execute the full pre-pressure momentum substep (forces + CSF surface tension +
        vorticity confinement + viscous diffusion + 3D velocity advection) inside a SINGLE
        batched Vulkan GPU command submission (each shader <= 8 storage buffers for universal
        WebGPU compliance).
        Returns True on success, False if unavailable or if a GPU/NaN fault triggers CPU fallback.
        """
        if not self.available or self.device is None or self._device_lost or self._mom_pipelines_failed:
            return False
        try:
            nx, ny, nz = u.shape
            shape = (nx, ny, nz)
            n_cells = int(nx * ny * nz)
            f32_nbytes = n_cells * 4

            # Pre-flight unified-RAM check accounting for the 4 extra momentum buffers (14 total)
            if self.adapter_type == "IntegratedGPU":
                try:
                    import psutil
                    avail_ram = int(psutil.virtual_memory().available)
                    if 14 * f32_nbytes > int(avail_ram * 0.45):
                        return False
                except ImportError:
                    pass

            self._ensure_mom_pipelines()
            self._ensure_buffers(shape, solid, None, None, None, None, use_eb=False)

            usage_rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
            usage_ro = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
            usage_uni = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST

            if "mom_params" not in self._buffers:
                self._buffers["mom_params"] = self.device.create_buffer(
                    size=self.MOM_UNIFORM_STRUCT.size, usage=usage_uni
                )
            for name in ("u_tmp", "v_tmp", "w_tmp"):
                if name not in self._buffers:
                    self._buffers[name] = self.device.create_buffer(size=f32_nbytes, usage=usage_rw)
            if "alpha_ro" not in self._buffers:
                self._buffers["alpha_ro"] = self.device.create_buffer(size=f32_nbytes, usage=usage_ro)

            bc = config.box_boundaries
            wall_flags = (
                (1 if bc.left else 0)
                | (2 if bc.right else 0)
                | (4 if bc.front else 0)
                | (8 if bc.back else 0)
                | (16 if bc.bottom else 0)
                | (32 if bc.top else 0)
            )
            uni = self.MOM_UNIFORM_STRUCT.pack(
                int(nx), int(ny), int(nz), int(wall_flags),
                float(config.dx), float(config.dy), float(config.dz), float(dt),
                float(config.gravity_x_mm_s2), float(config.gravity_y_mm_s2), float(config.gravity_z_mm_s2),
                float(config.vorticity_confinement),
                float(WATER_30C.kinematic_viscosity_mm2_s),
                float(AIR_30C.kinematic_viscosity_mm2_s),
                float(WATER_30C.surface_tension_g_s2),
                float(WATER_30C.density_g_mm3),
                float(AIR_30C.density_g_mm3),
                0.0, 0.0, 0.0,
            )
            self.device.queue.write_buffer(self._buffers["mom_params"], 0, uni)
            self.device.queue.write_buffer(self._buffers["u"], 0, np.ascontiguousarray(u, dtype=np.float32))
            self.device.queue.write_buffer(self._buffers["v"], 0, np.ascontiguousarray(v, dtype=np.float32))
            self.device.queue.write_buffer(self._buffers["w"], 0, np.ascontiguousarray(w, dtype=np.float32))
            self.device.queue.write_buffer(self._buffers["alpha_ro"], 0, np.ascontiguousarray(alpha, dtype=np.float32))

            if self._bind_groups_mom is None:
                all_entries = [
                    {"binding": 0, "resource": {"buffer": self._buffers["mom_params"]}},
                    {"binding": 1, "resource": {"buffer": self._buffers["u"]}},
                    {"binding": 2, "resource": {"buffer": self._buffers["v"]}},
                    {"binding": 3, "resource": {"buffer": self._buffers["w"]}},
                    {"binding": 4, "resource": {"buffer": self._buffers["u_tmp"]}},
                    {"binding": 5, "resource": {"buffer": self._buffers["v_tmp"]}},
                    {"binding": 6, "resource": {"buffer": self._buffers["w_tmp"]}},
                    {"binding": 7, "resource": {"buffer": self._buffers["alpha_ro"]}},
                    {"binding": 8, "resource": {"buffer": self._buffers["solid"]}},
                    {"binding": 9, "resource": {"buffer": self._buffers["div"]}},  # scratch for omega_mag
                ]

                def _mk_bg(pipe: Any) -> Any:
                    filtered = self._get_used_entries(pipe, all_entries)
                    return self.device.create_bind_group(
                        layout=pipe.get_bind_group_layout(0), entries=filtered
                    )

                self._bind_groups_mom = {
                    "forces": _mk_bg(self.pipe_forces),
                    "vort_mag": _mk_bg(self.pipe_vort_mag),
                    "vort_apply": _mk_bg(self.pipe_vort_apply),
                    "diffuse": _mk_bg(self.pipe_diffuse),
                    "advect_vel": _mk_bg(self.pipe_advect_vel),
                }

            wg_x = (nx + 7) // 8
            wg_y = (ny + 7) // 8
            wg_z = (nz + 3) // 4

            enc = self.device.create_command_encoder()
            cpass = enc.begin_compute_pass()
            for key, pipe in (
                ("forces", self.pipe_forces),
                ("vort_mag", self.pipe_vort_mag),
                ("vort_apply", self.pipe_vort_apply),
                ("diffuse", self.pipe_diffuse),
                ("advect_vel", self.pipe_advect_vel),
            ):
                cpass.set_pipeline(pipe)
                cpass.set_bind_group(0, self._bind_groups_mom[key])
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z)
            cpass.end()
            self.device.queue.submit([enc.finish()])

            # Final pass (advect_velocity_3d) writes into u_tmp, v_tmp, w_tmp
            u_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["u_tmp"]), dtype=np.float32).reshape(shape)
            v_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["v_tmp"]), dtype=np.float32).reshape(shape)
            w_out = np.frombuffer(self.device.queue.read_buffer(self._buffers["w_tmp"]), dtype=np.float32).reshape(shape)

            if not (np.all(np.isfinite(u_out)) and np.all(np.isfinite(v_out)) and np.all(np.isfinite(w_out))):
                return False

            u[:] = u_out
            v[:] = v_out
            w[:] = w_out
            return True
        except Exception:
            return False

    def shutdown(self) -> None:
        self.available = False
        self._device_lost = True
        self._bind_groups_eb = None
        self._bind_groups_stair = None
        self._bind_groups_mom = None
        for buf in self._buffers.values():
            try:
                destroy_fn = getattr(buf, "destroy", None)
                if callable(destroy_fn):
                    destroy_fn()
            except Exception:
                pass
        self._buffers.clear()
        self._cached_shape = None
        self._cached_theta_ref = None
        self._cached_ax_ref = None
        self._cached_ay_ref = None
        self._cached_az_ref = None
        self._cached_theta_checksum = None
        self._cached_solid_copy = None
        self._eb_pipelines_ready = False
        self._stair_pipelines_ready = False
        self._mom_pipelines_ready = False
        self._mom_pipelines_failed = False
        if self.device is not None:
            try:
                destroy_dev = getattr(self.device, "destroy", None)
                if callable(destroy_dev):
                    destroy_dev()
            except Exception:
                pass
            self.device = None
