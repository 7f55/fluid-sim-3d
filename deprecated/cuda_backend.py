"""
Deprecated NVIDIA CUDA GPU Backend and 3D Numba `@cuda.jit` Kernels.

Moved to the `deprecated/` folder because Vulkan GPU Compute (`src/vulkan_compute.py`)
and Multi-Core CPU Parallel (`src/parallel_kernels.py`) are the primary backends.
To use this backend, select `mode = "deprecated"` under `[hardware]` in `config.toml`.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

# Ensure `src/` is importable when loaded from `deprecated/`
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from accelerator import HardwareAccelerator, _check_ffmpeg_encoder
from physics_config import AcceleratorBackend, SimulationConfig3D

try:
    from numba import cuda
    HAS_NUMBA_CUDA = True
except Exception:
    HAS_NUMBA_CUDA = False


# ============================================================================
# Deprecated NVIDIA CUDA 3D GPU Kernels (@cuda.jit)
# ============================================================================

if HAS_NUMBA_CUDA:

    @cuda.jit
    def update_mixture_properties_3d_cuda_kernel(
        alpha, solid, rho, nu, rho_water, rho_air, nu_water, nu_air
    ):
        i, j, k = cuda.grid(3)
        nx, ny, nz = alpha.shape
        if i < nx and j < ny and k < nz:
            if solid[i, j, k] == 1:
                rho[i, j, k] = rho_water
                nu[i, j, k] = nu_air
            else:
                a = alpha[i, j, k]
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0
                rho[i, j, k] = a * rho_water + (1.0 - a) * rho_air
                nu[i, j, k] = a * nu_water + (1.0 - a) * nu_air

    @cuda.jit
    def compute_divergence_3d_cuda_kernel(u, v, w, div, solid, inv_2dx, inv_2dy, inv_2dz):
        i, j, k = cuda.grid(3)
        nx, ny, nz = u.shape
        if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
            if solid[i, j, k] == 1:
                div[i, j, k] = 0.0
                return
            ur = 0.0 if solid[i + 1, j, k] == 1 else u[i + 1, j, k]
            ul = 0.0 if solid[i - 1, j, k] == 1 else u[i - 1, j, k]
            vb = 0.0 if solid[i, j + 1, k] == 1 else v[i, j + 1, k]
            vf = 0.0 if solid[i, j - 1, k] == 1 else v[i, j - 1, k]
            wt = 0.0 if solid[i, j, k + 1] == 1 else w[i, j, k + 1]
            wb = 0.0 if solid[i, j, k - 1] == 1 else w[i, j, k - 1]
            div[i, j, k] = (ur - ul) * inv_2dx + (vb - vf) * inv_2dy + (wt - wb) * inv_2dz

    @cuda.jit
    def solve_pressure_red_black_3d_cuda_kernel(p, div, solid, h2, omega_sor, color):
        i, j, k = cuda.grid(3)
        nx, ny, nz = p.shape
        if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
            if ((i + j + k) & 1) != color:
                return
            if solid[i, j, k] == 1:
                p[i, j, k] = 0.0
                return
            pc = p[i, j, k]
            pr = pc if solid[i + 1, j, k] == 1 else p[i + 1, j, k]
            pl = pc if solid[i - 1, j, k] == 1 else p[i - 1, j, k]
            pb = pc if solid[i, j + 1, k] == 1 else p[i, j + 1, k]
            pf = pc if solid[i, j - 1, k] == 1 else p[i, j - 1, k]
            pt = pc if solid[i, j, k + 1] == 1 else p[i, j, k + 1]
            pd = pc if solid[i, j, k - 1] == 1 else p[i, j, k - 1]
            p_new = (pr + pl + pb + pf + pt + pd - h2 * div[i, j, k]) / 6.0
            p[i, j, k] = (1.0 - omega_sor) * pc + omega_sor * p_new

    @cuda.jit
    def project_velocity_3d_cuda_kernel(u, v, w, p, solid, inv_2dx, inv_2dy, inv_2dz):
        i, j, k = cuda.grid(3)
        nx, ny, nz = u.shape
        if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
            if solid[i, j, k] == 1:
                u[i, j, k] = 0.0
                v[i, j, k] = 0.0
                w[i, j, k] = 0.0
                return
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

    @cuda.jit
    def compute_divergence_eb_3d_cuda_kernel(
        u, v, w, div, theta, area_x, area_y, area_z, inv_dx, inv_dy, inv_dz
    ):
        i, j, k = cuda.grid(3)
        nx, ny, nz = u.shape
        if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
            if theta[i, j, k] <= 1e-4:
                div[i, j, k] = 0.0
                return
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

    @cuda.jit
    def solve_pressure_red_black_eb_3d_cuda_kernel(
        p, div, theta, area_x, area_y, area_z, h2, omega_sor, color
    ):
        i, j, k = cuda.grid(3)
        nx, ny, nz = p.shape
        if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
            if ((i + j + k) & 1) != color:
                return
            if theta[i, j, k] <= 1e-4:
                p[i, j, k] = 0.0
                return
            ax_r = area_x[i + 1, j, k]
            ax_l = area_x[i, j, k]
            ay_b = area_y[i, j + 1, k]
            ay_f = area_y[i, j, k]
            az_t = area_z[i, j, k + 1]
            az_d = area_z[i, j, k]

            diag = ax_r + ax_l + ay_b + ay_f + az_t + az_d
            if diag <= 1e-6:
                p[i, j, k] = 0.0
                return
            pc = p[i, j, k]
            rhs_sum = (
                ax_r * p[i + 1, j, k]
                + ax_l * p[i - 1, j, k]
                + ay_b * p[i, j + 1, k]
                + ay_f * p[i, j - 1, k]
                + az_t * p[i, j, k + 1]
                + az_d * p[i, j, k - 1]
                - h2 * div[i, j, k]
            )
            p_new = rhs_sum / diag
            p[i, j, k] = (1.0 - omega_sor) * pc + omega_sor * p_new

    @cuda.jit
    def project_velocity_eb_3d_cuda_kernel(
        u, v, w, p, theta, area_x, area_y, area_z, inv_2dx, inv_2dy, inv_2dz
    ):
        i, j, k = cuda.grid(3)
        nx, ny, nz = u.shape
        if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
            if theta[i, j, k] <= 1e-4:
                u[i, j, k] = 0.0
                v[i, j, k] = 0.0
                w[i, j, k] = 0.0
                return
            pc = p[i, j, k]
            ax_r = area_x[i + 1, j, k]
            ax_l = area_x[i, j, k]
            ay_b = area_y[i, j + 1, k]
            ay_f = area_y[i, j, k]
            az_t = area_z[i, j, k + 1]
            az_d = area_z[i, j, k]

            u[i, j, k] -= (ax_r * (p[i + 1, j, k] - pc) + ax_l * (pc - p[i - 1, j, k])) * inv_2dx
            v[i, j, k] -= (ay_b * (p[i, j + 1, k] - pc) + ay_f * (pc - p[i, j - 1, k])) * inv_2dy
            w[i, j, k] -= (az_t * (p[i, j, k + 1] - pc) + az_d * (pc - p[i, j, k - 1])) * inv_2dz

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


class CUDAAccelerator(HardwareAccelerator):
    """
    [DEPRECATED] NVIDIA CUDA GPU backend using Numba `@cuda.jit` 3D kernels for the
    3D Navier-Stokes pressure Poisson and projection steps, plus NVENC hardware encoding.
    Automatically falls back to CPU parallel kernels if no CUDA GPU hardware is detected.
    """

    def __init__(self, num_threads: int | None = None):
        super().__init__(AcceleratorBackend.CUDA, num_threads=num_threads)
        self.cuda_available = False
        self.gpu_name = "None (Fallback to CPU Parallel)"
        self.has_nvenc = False

        if HAS_NUMBA_CUDA:
            try:
                if cuda.is_available():
                    dev = cuda.get_current_device()
                    self.gpu_name = (
                        dev.name.decode("utf-8") if isinstance(dev.name, bytes) else str(dev.name)
                    )
                    self.cuda_available = True
            except Exception:
                self.cuda_available = False

        self.has_nvenc = _check_ffmpeg_encoder("h264_nvenc")

    def device_summary(self) -> str:
        if self.cuda_available:
            return (
                f"[DEPRECATED MODE] NVIDIA CUDA GPU Active ({self.gpu_name}) | "
                f"NVENC={'Yes' if self.has_nvenc else 'No'}"
            )
        return (
            f"[DEPRECATED MODE] NVIDIA CUDA Requested (No physical CUDA GPU detected -> "
            f"Running CPU Parallel Fallback on {self.active_cpu_threads} threads)"
        )

    def preferred_video_encoder(self) -> list[str]:
        if self.has_nvenc and self.cuda_available:
            return ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p4"]
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20"]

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
        theta: np.ndarray | None = None,
        area_x: np.ndarray | None = None,
        area_y: np.ndarray | None = None,
        area_z: np.ndarray | None = None,
    ) -> None:
        if not self.cuda_available:
            super().solve_pressure_and_project_3d(
                u, v, w, p, div, solid, config, inflow_left, theta, area_x, area_y, area_z
            )
            return

        nx, ny, nz = u.shape
        threads_per_block = (8, 8, 4)
        blocks_per_grid = (
            (nx + threads_per_block[0] - 1) // threads_per_block[0],
            (ny + threads_per_block[1] - 1) // threads_per_block[1],
            (nz + threads_per_block[2] - 1) // threads_per_block[2],
        )

        d_u = cuda.to_device(u)
        d_v = cuda.to_device(v)
        d_w = cuda.to_device(w)
        d_p = cuda.to_device(p)
        d_div = cuda.to_device(div)

        inv_dx = 1.0 / config.dx
        inv_dy = 1.0 / config.dy
        inv_dz = 1.0 / config.dz
        inv_2dx = 0.5 * inv_dx
        inv_2dy = 0.5 * inv_dy
        inv_2dz = 0.5 * inv_dz
        h2 = (config.dx * config.dx + config.dy * config.dy + config.dz * config.dz) / 3.0

        use_eb = (
            getattr(config, "embedded_boundary", True)
            and theta is not None
            and area_x is not None
            and area_y is not None
            and area_z is not None
        )

        if use_eb:
            d_theta = cuda.to_device(theta)
            d_ax = cuda.to_device(area_x)
            d_ay = cuda.to_device(area_y)
            d_az = cuda.to_device(area_z)

            compute_divergence_eb_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                d_u, d_v, d_w, d_div, d_theta, d_ax, d_ay, d_az, inv_dx, inv_dy, inv_dz
            )
            for _ in range(config.pressure_iterations):
                solve_pressure_red_black_eb_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                    d_p, d_div, d_theta, d_ax, d_ay, d_az, h2, config.sor_omega, 0
                )
                solve_pressure_red_black_eb_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                    d_p, d_div, d_theta, d_ax, d_ay, d_az, h2, config.sor_omega, 1
                )
            project_velocity_eb_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                d_u, d_v, d_w, d_p, d_theta, d_ax, d_ay, d_az, inv_2dx, inv_2dy, inv_2dz
            )
        else:
            d_solid = cuda.to_device(solid)
            compute_divergence_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                d_u, d_v, d_w, d_div, d_solid, inv_2dx, inv_2dy, inv_2dz
            )
            for _ in range(config.pressure_iterations):
                solve_pressure_red_black_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                    d_p, d_div, d_solid, h2, config.sor_omega, 0
                )
                solve_pressure_red_black_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                    d_p, d_div, d_solid, h2, config.sor_omega, 1
                )
            project_velocity_3d_cuda_kernel[blocks_per_grid, threads_per_block](
                d_u, d_v, d_w, d_p, d_solid, inv_2dx, inv_2dy, inv_2dz
            )

        d_u.copy_to_host(u)
        d_v.copy_to_host(v)
        d_w.copy_to_host(w)
        d_p.copy_to_host(p)
        d_div.copy_to_host(div)
