#!/usr/bin/env python3
"""
Cross-Platform PyInstaller Build Script (Linux & Windows)
for the 3D Two-Phase Navier-Stokes Fluid Simulation.

By default builds fast, self-contained `--onedir` program folders in `dist/`
(avoids `--onefile` temp-directory extraction delays and multiprocessing cleanup bugs,
while making it crystal clear which folder holds each program):

  dist/
  ├── fluid_sim/       <- Main Simulation (+ Calibration + Host HPC + Renderer)
  │   ├── fluid_sim(.exe)
  │   ├── config.toml, renderer.toml, models/
  │   └── _internal/
  ├── fluid_client/    <- Standalone Zero-Disk HPC Worker Client
  │   ├── fluid_client(.exe)
  │   └── _internal/
  └── sim_manager/     <- Optional Multi-Dashboard GUI Manager (auto-detects ../fluid_sim/)
      ├── sim_manager(.exe)
      ├── config.toml, renderer.toml
      └── _internal/

Usage (Linux or Windows):
    python build_executables.py                   # Build fluid_sim + fluid_client (--onedir, default)
    python build_executables.py --target all      # Build fluid_sim + fluid_client + sim_manager
    python build_executables.py --onefile         # Optional single-file mode instead of --onedir
    python build_executables.py --clean           # Wipe build/ and dist/ caches before building
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DIST_DIR = Path(__file__).resolve().parent / "dist"
BUILD_DIR = PROJECT_ROOT / "archive" / "pyinstaller_build"
SPEC_DIR = PROJECT_ROOT / "archive" / "pyinstaller_specs"

# Unused heavy GUI/notebook packages to keep binaries lean (keep `unittest` for pyparsing/matplotlib!)
COMMON_EXCLUDES = [
    "tkinter",
    "_tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
]


def _check_pyinstaller() -> None:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print(
            "[Error] PyInstaller is not installed in this Python environment.\n"
            f"        Install it with: {sys.executable} -m pip install pyinstaller",
            file=sys.stderr,
        )
        sys.exit(1)


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024.0 * 1024.0)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def _copy_runtime_assets(target_dir: Path, include_models: bool = False) -> None:
    """Copy clean config templates (and optional models/) into a contained --onedir folder."""
    for fname in ("config.toml", "renderer.toml"):
        src = PROJECT_ROOT / "standalone" / fname
        if src.exists():
            shutil.copy2(src, target_dir / fname)
    if include_models:
        src_models = PROJECT_ROOT / "data" / "models"
        dst_models = target_dir / "data" / "models"
        if src_models.exists():
            dst_models.mkdir(parents=True, exist_ok=True)
            for stl in src_models.glob("*.stl"):
                shutil.copy2(stl, dst_models / stl.name)


def _run_pyinstaller(name: str, args: List[str], onefile: bool) -> Path:
    exe_suffix = ".exe" if os.name == "nt" else ""
    mode_flag = "--onefile" if onefile else "--onedir"

    # Clean conflicting output type (file vs dir) in dist/ so switching modes never fails
    out_file = DIST_DIR / f"{name}{exe_suffix}"
    out_dir = DIST_DIR / name
    if not onefile and out_file.exists() and out_file.is_file():
        out_file.unlink()
    if onefile and out_dir.exists() and out_dir.is_dir():
        shutil.rmtree(out_dir, ignore_errors=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        mode_flag,
        "--console",
        "--name",
        name,
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR / name),
        "--specpath",
        str(SPEC_DIR),
        *args,
    ]
    print(f"\n[Build] Building '{name}{exe_suffix}' ({mode_flag})...")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"PyInstaller failed for '{name}' (exit code {res.returncode}).")

    expected = out_file if onefile else (out_dir / f"{name}{exe_suffix}")
    if not expected.exists():
        raise FileNotFoundError(f"Expected output binary not found: {expected}")
    size_mb = _dir_size_mb(out_file if onefile else out_dir)
    print(f"[Build] SUCCESS: {expected} (total {size_mb:.1f} MB)")
    return expected


def build_main(onefile: bool) -> Path:
    """Build `fluid_sim` from `standalone/main.py`."""
    args: List[str] = [
        "--paths", str(PROJECT_ROOT),
        "--paths", str(PROJECT_ROOT / "shared"),
        "--paths", str(PROJECT_ROOT / "host"),
        # Collect native Vulkan (wgpu_native) & LLVM (llvmlite) shared libraries + resources
        "--collect-all", "wgpu",
        "--collect-binaries", "llvmlite",
        "--collect-submodules", "numba.core.typing",
        # Lazy-loaded project modules in shared/ & host/
        "--hidden-import", "calibrate",
        "--hidden-import", "cli_common",
        "--hidden-import", "accelerator",
        "--hidden-import", "fluid_solver",
        "--hidden-import", "host_dashboard",
        "--hidden-import", "hpc_cluster",
        "--hidden-import", "logger_setup",
        "--hidden-import", "parallel_kernels",
        "--hidden-import", "physics_config",
        "--hidden-import", "renderer",
        "--hidden-import", "state_recorder",
        "--hidden-import", "stl_receiver",
        "--hidden-import", "vulkan_compute",
        "--hidden-import", "matplotlib.backends.backend_agg",
        "--hidden-import", "scipy.ndimage",
    ]
    for mod in COMMON_EXCLUDES:
        args.extend(["--exclude-module", mod])
    args.append(str(PROJECT_ROOT / "standalone" / "main.py"))
    out = _run_pyinstaller("fluid_sim", args, onefile=onefile)
    if not onefile:
        _copy_runtime_assets(DIST_DIR / "fluid_sim", include_models=True)
    return out


def build_client(onefile: bool) -> Path:
    """Build `fluid_client` from `client/client.py` (using shared/ compute & render modules)."""
    args: List[str] = [
        "--paths", str(PROJECT_ROOT / "client"),
        "--paths", str(PROJECT_ROOT / "shared"),
        "--collect-all", "wgpu",
        "--collect-binaries", "llvmlite",
        "--collect-submodules", "numba.core.typing",
        "--hidden-import", "accelerator",
        "--hidden-import", "vulkan_compute",
        "--hidden-import", "parallel_kernels",
        "--hidden-import", "physics_config",
        "--hidden-import", "renderer",
        "--hidden-import", "matplotlib.backends.backend_agg",
    ]
    for mod in COMMON_EXCLUDES:
        args.extend(["--exclude-module", mod])
    args.append(str(PROJECT_ROOT / "client" / "client.py"))
    return _run_pyinstaller("fluid_client", args, onefile=onefile)


def build_manager(onefile: bool) -> Path:
    """Build lightweight `sim_manager` from `sim_manager.py` (stdlib only)."""
    args: List[str] = []
    for fname in ("config.toml", "renderer.toml"):
        fpath = PROJECT_ROOT / "standalone" / fname
        if fpath.exists():
            args.extend(["--add-data", f"{fpath}{os.pathsep}."])
    heavy_excludes = COMMON_EXCLUDES + [
        "numpy",
        "scipy",
        "numba",
        "llvmlite",
        "matplotlib",
        "PIL",
        "wgpu",
        "psutil",
    ]
    for mod in heavy_excludes:
        args.extend(["--exclude-module", mod])
    args.append(str(PROJECT_ROOT / "sim_manager.py"))
    out = _run_pyinstaller("sim_manager", args, onefile=onefile)
    if not onefile:
        _copy_runtime_assets(DIST_DIR / "sim_manager", include_models=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build contained PyInstaller executables (--onedir default, optional --onefile) for Linux and Windows."
    )
    parser.add_argument(
        "--target",
        choices=["all", "both", "main", "client", "manager"],
        default="all",
        help="What to build: 'all' (fluid_sim + fluid_client + sim_manager, default), 'both' (main+client), 'main', 'client', or 'manager'.",
    )
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Build single-file executables instead of contained --onedir folders.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove cached build/ and dist/ directories before building.",
    )
    args = parser.parse_args()

    _check_pyinstaller()
    if args.clean:
        for d in (BUILD_DIR, SPEC_DIR, DIST_DIR):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    built: List[Path] = []

    if args.target in ("all", "both", "main"):
        built.append(build_main(onefile=args.onefile))
    if args.target in ("all", "both", "client"):
        built.append(build_client(onefile=args.onefile))
    if args.target in ("all", "manager"):
        built.append(build_manager(onefile=args.onefile))

    mode_lbl = "Single-File (--onefile)" if args.onefile else "Contained Folder (--onedir)"
    print("\n============================================================")
    print(f"PyInstaller {mode_lbl} Build Complete:")
    for p in built:
        root_item = p if args.onefile else p.parent
        print(f"  - {p}  [contained in: {root_item} ({_dir_size_mb(root_item):.1f} MB)]")
    print("============================================================")
    if not args.onefile:
        print(
            "Contained Folder Layout:\n"
            "  dist/fluid_sim/    -> Run fluid_sim(.exe) directly (includes config.toml, renderer.toml, models/)\n"
            "  dist/fluid_client/ -> Run fluid_client(.exe) on any LAN machine (100% zero-disk)\n"
            "  dist/sim_manager/  -> Run sim_manager(.exe) (automatically finds ../fluid_sim/ and models/)"
        )


if __name__ == "__main__":
    main()
