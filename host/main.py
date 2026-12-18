#!/usr/bin/env python3
"""
Local Network HPC Cluster Host Entry Point (`host/main.py`).

Coordinates remote zero-disk workers (`client/client.py`), manages the Host Browser GUI Dashboard
(`http://127.0.0.1:8080`), distributes 3D prism simulation & frame rendering, and writes results
to `data/sim_output/`. Defaults to `host/config.toml` and `host/renderer.toml`.

Usage:
    python host/main.py
    python host/main.py --min-clients 1 --stl data/models/Container-Body.stl
"""
import multiprocessing
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_SHARED_DIR = _HERE.parent / "shared"
for _p in (_HERE, _SHARED_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cli_common import run_entry


def main() -> None:
    run_entry(forced_role="host", default_config_dir=_HERE)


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
