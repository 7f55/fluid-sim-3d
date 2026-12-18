#!/usr/bin/env python3
"""
Standalone 3D Fluid Simulation Entry Point (`standalone/main.py`).

Uses shared physics/solver/rendering modules from `../shared/` and defaults to
`standalone/config.toml` and `standalone/renderer.toml`, writing new outputs to `data/sim_output/`.

Usage:
    python standalone/main.py
    python standalone/main.py --stl data/models/Container-Body.stl --backend auto --mode both
    python standalone/main.py --live-preview
"""
import multiprocessing
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_SHARED_DIR = _HERE.parent / "shared"
if str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

from cli_common import run_entry


def main() -> None:
    run_entry(forced_role="standalone", default_config_dir=_HERE)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Interrupted] Execution stopped by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\n[Error] {exc}", file=sys.stderr)
        sys.exit(1)
