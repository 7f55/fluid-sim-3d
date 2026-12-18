"""
Deprecated Intel Quick Sync Video (QSV) Hardware Accelerator.

Moved to the `deprecated/` folder because Vulkan GPU Compute (`src/vulkan_compute.py`)
and Multi-Core CPU Parallel (`src/parallel_kernels.py`) are the primary backends.
To use this backend, select `mode = "deprecated"` under `[hardware]` in `config.toml`.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

# Ensure `src/` is importable when loaded from `deprecated/`
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from accelerator import HardwareAccelerator, _check_ffmpeg_encoder
from physics_config import AcceleratorBackend


class IntelQuickSyncAccelerator(HardwareAccelerator):
    """
    [DEPRECATED] Intel Quick Sync Video (QSV) & Intel GPU Hardware Accelerator.
    Uses Intel Quick Sync (`h264_qsv` / `hevc_qsv` / `h264_vaapi` via `/dev/dri/renderD128`)
    for hardware-accelerated video recreation and Intel multi-threaded SIMD vectorization
    for 3D Navier-Stokes stencil computation.
    """

    def __init__(self, num_threads: int | None = None):
        super().__init__(AcceleratorBackend.QSV, num_threads=num_threads)
        self.dri_device = Path("/dev/dri/renderD128")
        self.has_dri = self.dri_device.exists()
        self.has_h264_qsv = _check_ffmpeg_encoder("h264_qsv")
        self.has_vaapi = _check_ffmpeg_encoder("h264_vaapi")
        self.qsv_usable = self._verify_qsv_runtime()

    def _verify_qsv_runtime(self) -> bool:
        """Test if FFmpeg can initialize Intel Quick Sync hardware encoding on this host."""
        if not self.has_h264_qsv or not shutil.which("ffmpeg"):
            return False
        try:
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
                "-c:v", "h264_qsv", "-f", "null", "-"
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=4)
            return res.returncode == 0
        except Exception:
            return False

    def device_summary(self) -> str:
        if self.qsv_usable:
            return (
                f"[DEPRECATED MODE] Intel Quick Sync Video (h264_qsv Hardware Active) + "
                f"Intel Parallel SIMD ({self.active_cpu_threads} threads)"
            )
        return (
            f"[DEPRECATED MODE] Intel Quick Sync Mode (FFmpeg h264_qsv driver="
            f"{'Present' if self.has_h264_qsv else 'Absent'}, DRI={self.has_dri} -> "
            f"SIMD Compute on {self.active_cpu_threads} threads + libx264 fallback)"
        )

    def preferred_video_encoder(self) -> list[str]:
        if self.qsv_usable:
            return ["-c:v", "h264_qsv", "-global_quality", "22", "-pix_fmt", "nv12"]
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20"]
