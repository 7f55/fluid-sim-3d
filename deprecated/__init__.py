"""
Deprecated Hardware Acceleration Backends Package (`deprecated/`).

Contains legacy hardware backends that are not commonly used:
  - `cuda_backend.py`          : NVIDIA CUDA GPU (`@cuda.jit` 3D kernels & `CUDAAccelerator`)
  - `qsv_backend.py`           : Intel Quick Sync Video (`IntelQuickSyncAccelerator`)
  - `legacy_cluster_client.py` : Legacy in-program `HPCClusterClient` (superseded by `client/client.py`)
  - `legacy_cluster_client_backup.zip`: Complete zipped snapshot of the legacy in-program client code

To enable these backends, set `mode = "deprecated"` under `[hardware]` in `config.toml`.
"""
from __future__ import annotations

from deprecated.cuda_backend import CUDAAccelerator, HAS_NUMBA_CUDA
from deprecated.qsv_backend import IntelQuickSyncAccelerator

__all__ = [
    "CUDAAccelerator",
    "IntelQuickSyncAccelerator",
    "HAS_NUMBA_CUDA",
    "create_deprecated_accelerator",
]


def create_deprecated_accelerator(
    target: str = "auto",
    num_threads: int | None = None,
):
    """
    Instantiate a deprecated accelerator ('cuda', 'qsv', or 'auto' which tries CUDA then QSV).
    """
    key = str(target).strip().lower()
    if key == "cuda":
        return CUDAAccelerator(num_threads=num_threads)
    if key == "qsv":
        return IntelQuickSyncAccelerator(num_threads=num_threads)

    # 'auto' or 'deprecated': prefer CUDA if available, otherwise QSV
    cuda_acc = CUDAAccelerator(num_threads=num_threads)
    if cuda_acc.cuda_available:
        return cuda_acc
    cuda_acc.shutdown()

    return IntelQuickSyncAccelerator(num_threads=num_threads)
