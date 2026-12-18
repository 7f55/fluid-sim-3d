#!/usr/bin/env python3
"""
Production Verification & Integration Test Suite (`tests/test_production_suite.py`).

Tests:
  1. Physics Mass Conservation & Finite-Field Integrity (Cut-Cell EB + Binary Staircase)
  2. Production Checkpoint & Resume (`--resume` continuity of sim_time, frames & telemetry.csv)
  3. CRC32 Packet Corruption Detection (`PacketCorruptionError`)
  4. End-to-End Distributed HPC Simulation + Distributed HPC Frame Rendering across Host
     and Standalone Zero-File-I/O `client/client.py` (verifying frames are rendered on BOTH
     Host and Client, PNGs + MP4 + `run_summary.json` are created on Host, and 0 files are
     written on the Client).
"""
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "shared"))
sys.path.insert(0, str(ROOT_DIR / "host"))

from accelerator import create_accelerator
from fluid_solver import TwoPhaseNavierStokesSolver3D
from hpc_cluster import DeltaFrameCompressor, HPCClusterHost, PacketCorruptionError, recv_framed_message
from logger_setup import SimulationLogger
from physics_config import (
    AcceleratorBackend,
    BoxBoundaryConfig,
    ClusterConfig,
    SimulationConfig3D,
    SinkConfig,
    StorageConfig,
)
from renderer import PNG_SIGNATURE, _decode_alpha_standalone
from state_recorder import SimulationRecreator, SimulationStateRecorder


def _alloc_free_port(sock_type: int = socket.SOCK_STREAM) -> int:
    with socket.socket(socket.AF_INET, sock_type) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_1_checkpoint_and_resume() -> None:
    print("=== [Test 1] Production Checkpoint & Resume Continuity ===")
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = SimulationConfig3D(
            voxel_size_mm=3.5,
            min_grid_dim=28,
            max_grid_dim=48,
            dt=0.012,
            substeps=2,
            total_frames=4,
            pressure_iterations=10,
            sink=SinkConfig(enabled=True, flow_rate_ml_s=5.0, nozzle_radius_mm=3.0),
            backend=AcceleratorBackend.CPU,
            output_dir=tmp_dir,
        )
        logger = SimulationLogger(tmp_dir, log_filename="test_resume.log")
        acc = create_accelerator(AcceleratorBackend.CPU, num_threads=2)
        rec1 = None
        rec2 = None
        try:
            solver1 = TwoPhaseNavierStokesSolver3D(cfg, stl_path=ROOT_DIR / "data" / "models" / "cup.stl", accelerator=acc)
            rec1 = SimulationStateRecorder(tmp_dir, logger, cfg.storage)
            rec1.save_initial_setup(solver1)
            for _ in range(2):
                tel = solver1.step_frame()
                rec1.save_frame_state(solver1, tel)
            rec1.save_checkpoint(solver1)
            rec1.flush_telemetry_csv()
            t_at_2 = solver1.sim_time
            assert solver1.frame_index == 2

            # Resume into a brand-new solver instance
            solver2 = TwoPhaseNavierStokesSolver3D(cfg, stl_path=ROOT_DIR / "data" / "models" / "cup.stl", accelerator=acc)
            rec2 = SimulationStateRecorder(tmp_dir, logger, cfg.storage)
            restored = rec2.load_checkpoint_into_solver(solver2)
            assert restored == 2
            assert abs(solver2.sim_time - t_at_2) < 1e-9
            for _ in range(2):
                tel = solver2.step_frame()
                rec2.save_frame_state(solver2, tel)
            rec2.flush_telemetry_csv()
            assert solver2.frame_index == 4
            assert len(rec2.telemetry_history) == 4
            assert len(list((Path(tmp_dir) / "frames").glob("frame_*.npz"))) == 4
            print("  Verified: Resumed cleanly from Frame 2 -> Frame 4 with exact sim_time & 4 telemetry rows.")
        finally:
            if rec1 is not None:
                rec1.shutdown()
            if rec2 is not None:
                rec2.shutdown()
            acc.shutdown()
            logger.close()
    print("  [PASS] Test 1 Passed!\n")


def test_2_crc32_corruption_guard() -> None:
    print("=== [Test 2] CRC32 Packet Corruption Guard ===")
    s1, s2 = socket.socketpair()
    try:
        payload = b"production-fluid-frame-bytes-0123456789"
        hdr = {"type": "RENDER_RESULT", "payload_len": len(payload), "payload_crc32": zlib.crc32(payload) & 0xFFFFFFFF}
        hdr_b = json.dumps(hdr).encode("utf-8")
        corrupt = b"Z" + payload[1:]
        s1.sendall(struct.pack("!I", 4 + len(hdr_b) + len(corrupt)) + struct.pack("!I", len(hdr_b)) + hdr_b + corrupt)
        try:
            recv_framed_message(s2)
            assert False, "Expected PacketCorruptionError"
        except PacketCorruptionError as exc:
            print(f"  Verified CRC32 guard caught tampered payload: {exc}")
    finally:
        s1.close()
        s2.close()
    print("  [PASS] Test 2 Passed!\n")


def test_3_hpc_distributed_sim_and_distributed_rendering() -> None:
    print("=== [Test 3] Distributed HPC Simulation + Distributed HPC Frame Rendering (Host + Standalone Client) ===")
    with tempfile.TemporaryDirectory() as tmp_out, tempfile.TemporaryDirectory() as empty_client_dir:
        tcp_port = _alloc_free_port(socket.SOCK_STREAM)
        udp_port = _alloc_free_port(socket.SOCK_DGRAM)
        cluster_cfg = ClusterConfig(
            role="host",
            default_host="fluid-hpc.local",
            fallback_bind_ip="0.0.0.0",
            port=tcp_port,
            discovery_port=udp_port,
            enable_mdns=False,
            host_as_client=True,
            host_safety_factor=0.65,
            min_clients=1,
            join_timeout_s=35.0,
            delta_compression=True,
            max_task_retries=3,
        )
        sim_cfg = SimulationConfig3D(
            voxel_size_mm=3.5,
            min_grid_dim=28,
            max_grid_dim=48,
            embedded_boundary=True,
            cut_cell_sub_res=2,
            dt=0.012,
            substeps=2,
            total_frames=6,
            save_every_n_frames=1,
            pressure_iterations=10,
            sink=SinkConfig(enabled=True, flow_rate_ml_s=5.0, nozzle_radius_mm=3.0),
            backend=AcceleratorBackend.CPU,
            cluster=cluster_cfg,
            output_dir=tmp_out,
        )

        cli_proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(ROOT_DIR / "client" / "client.py"),
                "--port",
                str(tcp_port),
                "--discovery-port",
                str(udp_port),
                "--threads",
                "2",
                "--non-interactive",
            ],
            cwd=empty_client_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            host = HPCClusterHost(
                config=sim_cfg,
                stl_path=ROOT_DIR / "data" / "models" / "cup.stl",
                num_threads=4,
                renderer_config_path=ROOT_DIR / "host" / "renderer.toml",
                renderer_type="speed",
                auto_confirm=True,
            )
            try:
                host.run_cluster_simulation(recreate_after=True, fps=15)
            finally:
                host.shutdown()

            stdout, stderr = cli_proc.communicate(timeout=20.0)
            assert cli_proc.returncode == 0, f"Client exited {cli_proc.returncode}: {stderr}"
        finally:
            if cli_proc.poll() is None:
                cli_proc.terminate()
                try:
                    cli_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    cli_proc.kill()

        # 1. Verify ZERO files written on client
        assert len(list(Path(empty_client_dir).rglob("*"))) == 0, "Client wrote files to disk!"

        # 2. Verify all 6 PNGs exist on Host and have valid PNG signatures
        pngs = sorted((Path(tmp_out) / "renders").glob("render_*.png"))
        assert len(pngs) == 6, f"Expected 6 rendered PNGs, got {len(pngs)}"
        for p in pngs:
            assert p.read_bytes()[:8] == PNG_SIGNATURE, f"Invalid PNG signature in {p.name}"

        # 3. Verify run_summary.json shows distributed rendering across BOTH Host & Client!
        summary_path = Path(tmp_out) / "run_summary.json"
        assert summary_path.exists(), "Missing run_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        node_counts = summary["distributed_rendering"]["node_frame_counts"]
        print(f"  Distributed Render Per-Node Frame Counts: {node_counts}")
        assert len(node_counts) >= 2, f"Expected frames rendered across >=2 nodes, got {node_counts}"
        assert sum(node_counts.values()) == 6
        assert (Path(tmp_out) / "recreation_3d.mp4").exists(), "Missing recreation_3d.mp4"
        print("  Verified: Both Host and Client rendered frames in parallel, Client wrote 0 files, MP4 & run_summary.json saved!")
    print("  [PASS] Test 3 Passed!\n")


def test_4_hybrid_cpu_gpu_parallel_and_redundancies() -> None:
    print("=== [Test 4] Hybrid CPU+GPU Parallelization, Load Balancing & Circuit-Breaker Redundancy ===")
    from accelerator import HybridCPUGPUAccelerator

    cfg = SimulationConfig3D(
        voxel_size_mm=2.5,
        min_grid_dim=28,
        max_grid_dim=64,
        dt=0.012,
        substeps=2,
        total_frames=5,
        pressure_iterations=16,
        backend=AcceleratorBackend.HYBRID,
        hybrid_gpu_fraction=0.50,
        hybrid_auto_balance=True,
        sink=SinkConfig(enabled=True, flow_rate_ml_s=5.0, nozzle_radius_mm=3.5),
    )

    acc = HybridCPUGPUAccelerator(
        num_threads=4,
        initial_gpu_fraction=0.50,
        auto_balance=True,
        max_gpu_failures=2,
        recovery_probe_interval=20,
    )
    try:
        solver = TwoPhaseNavierStokesSolver3D(
            config=cfg,
            stl_path=ROOT_DIR / "data" / "models" / "cup.stl",
            accelerator=acc,
        )
        # 1. Run 4 normal frames (8 substeps) concurrently across CPU + GPU
        for _ in range(4):
            tel = solver.step_frame()
            assert np.all(np.isfinite(solver.u)) and np.all(np.isfinite(solver.p))
            assert np.all(np.isfinite(solver.alpha))
            assert tel.water_in_box_ml >= 0.0

        stats_before = acc.get_hybrid_stats()
        print(f"  Hybrid Stats (Healthy): {stats_before}")
        if stats_before["vulkan_available"]:
            assert stats_before["circuit_state"] == "CLOSED_HYBRID"
            assert stats_before["steps_completed"] >= 8
            assert stats_before["gpu_ema_ms"] is not None and stats_before["cpu_ema_ms"] is not None

            # 2. Inject a simulated GPU driver fault to verify automatic CPU failover & circuit breaker
            orig_vk_solve = acc.vk_ctx.solve_pressure_and_project_3d

            def _faulty_gpu(*args, **kwargs):
                raise RuntimeError("Simulated Vulkan TDR / Device Lost")

            acc.vk_ctx.solve_pressure_and_project_3d = _faulty_gpu  # type: ignore[method-assign]
            try:
                tel_failover = solver.step_frame()  # 2 substeps -> trips max_gpu_failures=2
                assert np.all(np.isfinite(solver.u)) and np.all(np.isfinite(solver.p))
                assert tel_failover.frame_index == 5
                stats_after = acc.get_hybrid_stats()
                print(f"  Hybrid Stats (After Simulated GPU Fault): {stats_after}")
                assert stats_after["total_gpu_fallbacks"] >= 2
                assert stats_after["circuit_state"] == "OPEN_CPU_FAILOVER"
            finally:
                acc.vk_ctx.solve_pressure_and_project_3d = orig_vk_solve  # type: ignore[method-assign]
        else:
            print("  No hardware Vulkan GPU on test host -> Verified graceful CPU-Only fallback.")
            assert stats_before["circuit_state"] == "OPEN_CPU_FAILOVER"
    finally:
        acc.shutdown()
    print("  [PASS] Test 4 Passed!\n")


def test_5_host_dashboard_and_remote_set_backend() -> None:
    print("=== [Test 5] Host Browser GUI Dashboard, Live 3D Preview & Remote SET_BACKEND ===")
    import urllib.request
    from hpc_cluster import HPCClusterHost

    with tempfile.TemporaryDirectory() as tmp_out, tempfile.TemporaryDirectory() as empty_client_dir:
        tcp_port = _alloc_free_port(socket.SOCK_STREAM)
        udp_port = _alloc_free_port(socket.SOCK_DGRAM)
        cluster_cfg = ClusterConfig(
            role="host",
            port=tcp_port,
            discovery_port=udp_port,
            enable_mdns=False,
            host_as_client=True,
            min_clients=1,
            join_timeout_s=35.0,
            delta_compression=True,
            dashboard_enabled=True,
            dashboard_port=0,  # ephemeral port
            client_backend="auto",
        )
        sim_cfg = SimulationConfig3D(
            voxel_size_mm=3.5,
            min_grid_dim=20,
            max_grid_dim=48,
            dt=0.012,
            substeps=1,
            total_frames=3,
            pressure_iterations=10,
            backend=AcceleratorBackend.CPU,
            sink=SinkConfig(enabled=True, flow_rate_ml_s=6.0, nozzle_radius_mm=3.5),
            storage=StorageConfig(profile="compact", async_save=True),
            cluster=cluster_cfg,
            output_dir=tmp_out,
        )

        cli_proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(ROOT_DIR / "client" / "client.py"),
                "--port",
                str(tcp_port),
                "--discovery-port",
                str(udp_port),
                "--threads",
                "2",
                "--non-interactive",
            ],
            cwd=empty_client_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            host = HPCClusterHost(
                config=sim_cfg,
                stl_path=ROOT_DIR / "data" / "models" / "cup.stl",
                num_threads=2,
                auto_confirm=True,
            )
            assert host.dashboard is not None
            base_url = f"http://127.0.0.1:{host.dashboard.actual_port}"

            # Run host simulation in a background thread so we can exercise live HTTP Dashboard API
            host_err: list[Exception] = []

            def _run_host() -> None:
                try:
                    host.run_cluster_simulation(recreate_after=False, fps=15)
                except Exception as e:
                    host_err.append(e)

            # Instead of racing auto_confirm, test REST API directly during pre-run wait:
            host.auto_confirm = False
            host_thread = threading.Thread(target=_run_host, daemon=True)
            host_thread.start()

            try:
                # 1. Wait until Dashboard reports >= 2 nodes (Host + 1 remote client) & waiting_confirm
                remote_node_id = None
                t_wait = time.perf_counter()
                while time.perf_counter() - t_wait < 40.0:
                    try:
                        with urllib.request.urlopen(f"{base_url}/api/state", timeout=2.0) as resp:
                            st = json.loads(resp.read().decode("utf-8"))
                        remotes = [n for n in st.get("nodes", []) if not n.get("is_host")]
                        if remotes and st.get("phase") == "waiting_confirm":
                            remote_node_id = remotes[0]["node_id"]
                            break
                    except Exception:
                        pass
                    time.sleep(0.25)

                assert remote_node_id is not None, "Remote client did not appear in Host Dashboard!"

                # 2. Verify GET / serves the HTML5 dashboard
                with urllib.request.urlopen(f"{base_url}/", timeout=2.0) as resp:
                    html = resp.read().decode("utf-8")
                assert "3D Fluid HPC Host Dashboard" in html

                # 3. Switch the remote client's backend to 'cpu' via POST /api/client/backend
                req = urllib.request.Request(
                    f"{base_url}/api/client/backend",
                    data=json.dumps({"node_id": remote_node_id, "backend": "cpu"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=25.0) as resp:
                    sw_res = json.loads(resp.read().decode("utf-8"))
                print(f"  Dashboard SET_BACKEND response: {sw_res}")
                assert sw_res.get("ok") is True and sw_res.get("active_backend") == "cpu"

                # 4. Trigger simulation start from the Dashboard GUI (POST /api/control/start)
                req_start = urllib.request.Request(
                    f"{base_url}/api/control/start",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_start, timeout=5.0) as resp:
                    start_res = json.loads(resp.read().decode("utf-8"))
                assert start_res.get("ok") is True

                # Wait for 3-frame simulation to finish
                host_thread.join(timeout=45.0)
                assert not host_err, f"Host failed: {host_err[0]}"
            finally:
                host.shutdown()

            stdout, stderr = cli_proc.communicate(timeout=20.0)
            assert cli_proc.returncode == 0, f"Client exited {cli_proc.returncode}: {stderr}"
        finally:
            if cli_proc.poll() is None:
                cli_proc.terminate()
                try:
                    cli_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    cli_proc.kill()
        assert len(list(Path(empty_client_dir).rglob("*"))) == 0, "Client wrote files to disk!"
        assert len(list((Path(tmp_out) / "frames").glob("frame_*.npz"))) == 3
    print("  [PASS] Test 5 Passed!\n")


def test_6_multigrid_pcg_mules_adaptive_cfl_and_async_save() -> None:
    print("=== [Test 6] Multigrid (mg_sor), PCG (pcg), MULES Sharp VOF, Adaptive CFL & Async .npz ===")
    for psolver in ("mg_sor", "pcg"):
        with tempfile.TemporaryDirectory() as tmp_out:
            cfg = SimulationConfig3D(
                voxel_size_mm=3.0,
                min_grid_dim=20,
                max_grid_dim=48,
                dt=0.014,
                substeps=2,
                total_frames=3,
                pressure_iterations=18,
                pressure_solver=psolver,
                vof_scheme="mules",
                adaptive_cfl=True,
                cfl_target=0.75,
                min_substeps=1,
                max_substeps=6,
                backend=AcceleratorBackend.CPU,
                sink=SinkConfig(enabled=True, flow_rate_ml_s=5.0, nozzle_radius_mm=3.5),
                storage=StorageConfig(profile="compact", async_save=True, async_max_pending=2),
                output_dir=tmp_out,
            )
            logger = SimulationLogger(tmp_out)
            solver = TwoPhaseNavierStokesSolver3D(config=cfg, stl_path=ROOT_DIR / "data" / "models" / "cup.stl")
            rec = SimulationStateRecorder(tmp_out, logger, storage_cfg=cfg.storage)
            try:
                rec.save_initial_setup(solver)
                for _ in range(3):
                    tel = solver.step_frame()
                    rec.save_frame_state(solver, tel)
                    assert np.all(np.isfinite(solver.u)) and np.all(np.isfinite(solver.p))
                    assert float(np.min(solver.alpha)) >= 0.0 and float(np.max(solver.alpha)) <= 1.0 + 1e-6
                rec.flush_telemetry_csv()
                saved = sorted((Path(tmp_out) / "frames").glob("frame_*.npz"))
                assert len(saved) == 3, f"Async save expected 3 frames, got {len(saved)}"
                print(
                    f"  Verified solver='{psolver}' + MULES VOF + Adaptive CFL "
                    f"(substeps={getattr(solver, 'last_adaptive_substeps', 0)}) + Async .npz save!"
                )
            finally:
                rec.shutdown()
                solver.accelerator.shutdown()
                logger.close()
    print("  [PASS] Test 6 Passed!\n")


def test_7_full_substep_vulkan_and_calibration_backend_persist() -> None:
    print("=== [Test 7] Full-Substep Vulkan GPU Offload & Calibration Backend Persistence ===")
    from accelerator import VulkanComputeAccelerator
    from calibrate import run_calibration_pipeline

    # 1. Verify Full-Substep Vulkan momentum shader (or graceful CPU fallback)
    vk_acc = VulkanComputeAccelerator(num_threads=4)
    try:
        cfg_vk = SimulationConfig3D(
            voxel_size_mm=3.0,
            min_grid_dim=20,
            max_grid_dim=48,
            dt=0.012,
            substeps=2,
            total_frames=2,
            pressure_iterations=12,
            vulkan_full_substep=True,
            backend=AcceleratorBackend.VULKAN,
            sink=SinkConfig(enabled=True, flow_rate_ml_s=5.0, nozzle_radius_mm=3.5),
        )
        solver = TwoPhaseNavierStokesSolver3D(
            config=cfg_vk, stl_path=ROOT_DIR / "data" / "models" / "cup.stl", accelerator=vk_acc
        )
        for _ in range(2):
            solver.step_frame()
            assert np.all(np.isfinite(solver.u)) and np.all(np.isfinite(solver.p))
        if vk_acc.vulkan_available:
            assert vk_acc.vk_ctx._bind_groups_eb is not None, "Vulkan EB bind groups should be cached!"
            # Verify large-grid Linux/Windows chunking guard triggers automatically
            use_chunks, _ = vk_acc.vk_ctx._should_use_tdr_chunking(cfg_vk, total_cells=500_000)
            assert use_chunks is True, "Expected automatic iteration chunking on >= 500k cells!"
        print(f"  Verified Full-Substep Vulkan GPU path + bind-group cache + TDR chunking (vulkan_available={vk_acc.vulkan_available})")
    finally:
        vk_acc.shutdown()

    # Verify standalone/main.py --backend vulkan --mode both exits cleanly with ZERO leaked semaphore warnings!
    with tempfile.TemporaryDirectory() as tmp_vk_run:
        proc_vk = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT_DIR / "standalone" / "main.py"),
                "--stl",
                str(ROOT_DIR / "data" / "models" / "stepped_deflector.stl"),
                "--voxel-mm",
                "2.5",
                "--backend",
                "vulkan",
                "--mode",
                "both",
                "--frames",
                "3",
                "--output-dir",
                tmp_vk_run,
                "--yes",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc_vk.returncode == 0, f"standalone/main.py vulkan+both failed ({proc_vk.returncode}):\n{proc_vk.stderr[-1000:]}"
        assert "leaked semaphore" not in proc_vk.stderr.lower(), f"Leaked semaphore warning detected:\n{proc_vk.stderr}"
        assert (Path(tmp_vk_run) / "recreation_3d.mp4").exists(), "Missing MP4 from standalone vulkan+both run"
        print("  Verified standalone/main.py Vulkan simulate + spawn-pool recreate completed with 0 leaked semaphores!")

    # 2. Verify calibrate.py --persist-backend writes winning selected_backend into temp config.toml
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_cfg = Path(tmp_dir) / "config.toml"
        tmp_cfg.write_text((ROOT_DIR / "standalone" / "config.toml").read_text(encoding="utf-8"), encoding="utf-8")
        _, report = run_calibration_pipeline(
            config_path=tmp_cfg,
            backend_override="auto",
            bench_dim=20,
            bench_warmup_substeps=1,
            bench_substeps=2,
            write_config=True,
            persist_selected_backend=True,
            quiet=True,
        )
        winner = report["parameters"]["selected_backend"]
        updated_txt = tmp_cfg.read_text(encoding="utf-8")
        assert f'backend = "{winner}"' in updated_txt, f"Expected backend = \"{winner}\" in persisted config!"
        print(f"  Verified calibrate.py persisted fastest auto-selected backend: '{winner}'")
    print("  [PASS] Test 7 Passed!\n")


def test_8_sim_manager_extend_and_legacy_client_deprecation() -> None:
    print("=== [Test 8] Standalone GUI SimManager, Isolated TOMLs, --extend-frames & Legacy Client Deprecation ===")
    import urllib.error
    import urllib.request
    import zipfile
    import sim_manager

    # 1. Verify legacy client moved to deprecated/ + executable moved to deprecated/executable/ + ARCHITECTURE.md
    assert not hasattr(__import__("hpc_cluster"), "HPCClusterClient"), "HPCClusterClient should be removed from host/hpc_cluster.py!"
    assert (ROOT_DIR / "deprecated" / "legacy_cluster_client.py").exists()
    assert (ROOT_DIR / "deprecated" / "executable" / "build_executables.py").exists()
    assert (ROOT_DIR / "ARCHITECTURE.md").exists()
    legacy_zip = ROOT_DIR / "deprecated" / "legacy_cluster_client_backup.zip"
    assert legacy_zip.exists()
    with zipfile.ZipFile(legacy_zip, "r") as zf:
        assert zf.testzip() is None
        assert "deprecated/legacy_cluster_client.py" in zf.namelist()
    # Verify standalone/main.py and host/main.py have zero imports of sim_manager
    assert "sim_manager" not in (ROOT_DIR / "standalone" / "main.py").read_text(encoding="utf-8")
    assert "sim_manager" not in (ROOT_DIR / "host" / "main.py").read_text(encoding="utf-8")

    # 2. Exercise SimManagerServer with isolated per-dashboard TOML profiles, search bar & --host / --st routing
    st_cfg_before = (ROOT_DIR / "standalone" / "config.toml").read_text(encoding="utf-8")
    host_cfg_before = (ROOT_DIR / "host" / "config.toml").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp_profiles, tempfile.TemporaryDirectory() as tmp_out:
        srv = sim_manager.SimManagerServer(
            port=0, host="127.0.0.1", profiles_dir=Path(tmp_profiles), default_role="standalone"
        )
        base_url = srv.start(open_browser=False)
        try:
            # Verify TOML editor search bar exists in rendered HTML
            with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp_html:
                html_txt = resp_html.read().decode("utf-8")
            assert "tomlSearchInput" in html_txt and "runTomlSearch" in html_txt and "stepTomlMatch" in html_txt
            # Verify _resolve_main_command routes standalone -> standalone/main.py and host -> host/main.py
            assert Path(sim_manager._resolve_main_command("standalone")[-1]).as_posix().endswith("standalone/main.py")
            assert Path(sim_manager._resolve_main_command("host")[-1]).as_posix().endswith("host/main.py")
            # Create isolated profile
            req_create = urllib.request.Request(
                f"{base_url}/api/profiles",
                data=json.dumps({"name": "test_dash", "output_dir": tmp_out}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_create, timeout=5.0) as resp:
                c_res = json.loads(resp.read().decode("utf-8"))
            assert c_res["ok"] is True
            assert (Path(tmp_profiles) / "test_dash" / "config.toml").exists()
            assert (Path(tmp_profiles) / "test_dash" / "renderer.toml").exists()

            # Verify invalid TOML is rejected with HTTP 400
            req_bad = urllib.request.Request(
                f"{base_url}/api/toml",
                data=json.dumps({"profile": "test_dash", "file": "config.toml", "content": "[run\nbroken = !!!"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            got_400 = False
            try:
                urllib.request.urlopen(req_bad, timeout=5.0)
            except urllib.error.HTTPError as he:
                got_400 = (he.code == 400)
            assert got_400, "Expected HTTP 400 on invalid TOML syntax!"

            # Launch a fast 2-frame CPU simulation through SimManager pointing main.py to test_dash/config.toml
            req_run = urllib.request.Request(
                f"{base_url}/api/run/start",
                data=json.dumps({
                    "profile": "test_dash",
                    "output_dir": tmp_out,
                    "mode": "simulate",
                    "backend": "cpu",
                    "stl": "data/models/cup.stl",
                    "voxel_mm": 3.5,
                    "frames": 2,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_run, timeout=5.0) as resp:
                r_res = json.loads(resp.read().decode("utf-8"))
            assert r_res["ok"] is True and "test_dash/config.toml" in r_res["cmd"]

            # Wait for 2-frame simulation to finish
            t0 = time.perf_counter()
            run1_done = False
            while time.perf_counter() - t0 < 45.0:
                with urllib.request.urlopen(f"{base_url}/api/logs?profile=test_dash", timeout=5.0) as resp:
                    lg = json.loads(resp.read().decode("utf-8"))
                if not lg.get("running"):
                    assert lg.get("returncode") == 0, f"Run 1 failed:\n" + "\n".join(lg.get("logs", [])[-15:])
                    run1_done = True
                    break
                time.sleep(0.25)
            assert run1_done, "Run 1 timed out in SimManager!"

            assert len(list((Path(tmp_out) / "frames").glob("frame_*.npz"))) == 2

            # Now EXTEND the completed 2-frame simulation by +2 frames -> 4 total frames!
            req_ext = urllib.request.Request(
                f"{base_url}/api/run/start",
                data=json.dumps({
                    "profile": "test_dash",
                    "output_dir": tmp_out,
                    "mode": "simulate",
                    "backend": "cpu",
                    "stl": "data/models/cup.stl",
                    "resume": True,
                    "extend_frames": 2,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ext, timeout=5.0) as resp:
                e_res = json.loads(resp.read().decode("utf-8"))
            assert e_res["ok"] is True and "--extend-frames 2" in e_res["cmd"]

            t0 = time.perf_counter()
            run2_done = False
            while time.perf_counter() - t0 < 45.0:
                with urllib.request.urlopen(f"{base_url}/api/logs?profile=test_dash", timeout=5.0) as resp:
                    lg2 = json.loads(resp.read().decode("utf-8"))
                if not lg2.get("running"):
                    assert lg2.get("returncode") == 0, f"Extend run failed:\n" + "\n".join(lg2.get("logs", [])[-15:])
                    run2_done = True
                    break
                time.sleep(0.25)
            assert run2_done, "Extend run timed out in SimManager!"

            assert len(list((Path(tmp_out) / "frames").glob("frame_*.npz"))) == 4
            csv_lines = (Path(tmp_out) / "telemetry.csv").read_text(encoding="utf-8").strip().splitlines()
            assert len(csv_lines) == 5, f"Expected 1 header + 4 telemetry rows, got {len(csv_lines)}"
        finally:
            srv.stop()

    # Confirm standalone/config.toml & host/config.toml were NEVER modified by SimManager
    assert (ROOT_DIR / "standalone" / "config.toml").read_text(encoding="utf-8") == st_cfg_before
    assert (ROOT_DIR / "host" / "config.toml").read_text(encoding="utf-8") == host_cfg_before
    print("  Verified: SimManager isolated TOMLs, search bar, --host/--st routing, invalid TOML rejected, 2->4 frame extension, standalone/host configs untouched!")
    print("  [PASS] Test 8 Passed!\n")


def test_9_parallel_renderer_uint8_dequantization_and_glob_isolation() -> None:
    print("=== [Test 9] Parallel Local Renderer uint8 Alpha Dequantization & Glob Isolation ===")
    # 1. Direct unit check of _decode_alpha_standalone for uint8 quantized alpha
    raw_u8 = np.array([[[0, 128, 255]]], dtype=np.uint8)
    dec = _decode_alpha_standalone({"alpha_u8": raw_u8})
    assert dec.dtype == np.float32
    assert np.isclose(dec[0, 0, 0], 0.0, atol=1e-5)
    assert np.isclose(dec[0, 0, 1], 128.0 / 255.0, atol=1e-5)
    assert np.isclose(dec[0, 0, 2], 1.0, atol=1e-5)

    # 2. Run 8 compact-profile frames and render in parallel (>= 8 frames threshold)
    with tempfile.TemporaryDirectory() as tmp_out:
        cfg = SimulationConfig3D(
            voxel_size_mm=4.0,
            min_grid_dim=18,
            max_grid_dim=32,
            dt=0.012,
            substeps=1,
            total_frames=8,
            pressure_iterations=8,
            sink=SinkConfig(enabled=True, flow_rate_ml_s=6.0, nozzle_radius_mm=3.5),
            storage=StorageConfig(profile="compact", async_save=False),
            backend=AcceleratorBackend.CPU,
            output_dir=tmp_out,
        )
        logger = SimulationLogger(tmp_out, log_filename="test_par_render.log")
        acc = create_accelerator(AcceleratorBackend.CPU, num_threads=2)
        rec = None
        recreator = None
        try:
            solver = TwoPhaseNavierStokesSolver3D(
                cfg, stl_path=ROOT_DIR / "data" / "models" / "cup.stl", accelerator=acc
            )
            rec = SimulationStateRecorder(tmp_out, logger, cfg.storage)
            rec.save_initial_setup(solver)
            for _ in range(8):
                tel = solver.step_frame()
                rec.save_frame_state(solver, tel)
            rec.flush_telemetry_csv()

            # Drop a classic-named PNG to confirm list_render_files("render_") ignores it
            renders_dir = Path(tmp_out) / "renders"
            renders_dir.mkdir(parents=True, exist_ok=True)
            (renders_dir / "render_classic_00000.png").write_bytes(PNG_SIGNATURE + b"dummy")

            recreator = SimulationRecreator(
                folder_path=tmp_out,
                logger=logger,
                renderer_config_path=ROOT_DIR / "standalone" / "renderer.toml",
                renderer_type="speed",
            )
            mp4_path = recreator.recreate_all_frames_and_video(fps=12)
            assert mp4_path is not None and mp4_path.exists()
            speed_pngs = recreator.list_render_files("render_")
            assert len(speed_pngs) == 8, f"Expected 8 speed PNGs, got {len(speed_pngs)}"
            assert all(p.name.startswith("render_") and not p.name.startswith("render_classic_") for p in speed_pngs)
            for p in speed_pngs:
                assert p.read_bytes()[:8] == PNG_SIGNATURE
        finally:
            if recreator is not None:
                recreator.close()
            if rec is not None:
                rec.shutdown()
            acc.shutdown()
            logger.close()
    print("  [PASS] Test 9 Passed!\n")


def test_10_solid_wall_mass_conservation_and_anisotropic_poisson() -> None:
    print("=== [Test 10] Solid-Wall Mass Conservation & Anisotropic Poisson Projection ===")
    # 1. Closed solid box must have 0.0 phantom outflow and conserve water mass
    cfg_closed = SimulationConfig3D(
        domain_x_mm=60.0,
        domain_y_mm=60.0,
        domain_z_mm=60.0,
        nx=20,
        ny=20,
        nz=20,
        dt=0.010,
        substeps=2,
        total_frames=4,
        pressure_iterations=20,
        box_boundaries=BoxBoundaryConfig(
            left=True, right=True, front=True, back=True, bottom=True, top=True
        ),
        sink=SinkConfig(enabled=False, flow_rate_ml_s=0.0, nozzle_radius_mm=4.0),
        backend=AcceleratorBackend.CPU,
    )
    acc = create_accelerator(AcceleratorBackend.CPU, num_threads=2)
    try:
        solver = TwoPhaseNavierStokesSolver3D(cfg_closed, stl_path=None, accelerator=acc)
        # Seed a water block above the solid floor so gravity pulls it onto k=1 without exiting
        solver.alpha[6:14, 6:14, 2:8] = 1.0
        solver.initial_water_ml = solver.water_volume_in_box_ml()
        init_ml = solver.initial_water_ml
        tel = None
        for _ in range(4):
            tel = solver.step_frame()
            assert tel.instantaneous_outflow_ml_s == 0.0, f"Phantom outflow on solid box: {tel.instantaneous_outflow_ml_s}"
            assert tel.cumulative_outflow_ml == 0.0
        assert tel is not None and tel.water_in_box_ml > 0.0
        rel_err = abs(tel.water_in_box_ml - init_ml) / max(init_ml, 1e-9)
        assert rel_err < 0.05, f"Closed-box mass drift too large: {rel_err:.3%}"
        print(
            f"  Verified closed box: 0.0 mL phantom outflow, initial={init_ml:.3f} mL, "
            f"final={tel.water_in_box_ml:.3f} mL (drift={rel_err:.2%})"
        )
    finally:
        acc.shutdown()

    # 2. Anisotropic grid (dx != dy != dz) divergence reduction across SOR, MG-SOR, PCG, and Vulkan
    nx, ny, nz = 20, 18, 16
    dx, dy, dz = 1.0, 2.5, 4.0
    solid = np.zeros((nx, ny, nz), dtype=np.int8)
    solid[0, :, :] = solid[-1, :, :] = 1
    solid[:, 0, :] = solid[:, -1, :] = 1
    solid[:, :, 0] = solid[:, :, -1] = 1
    theta = (1 - solid).astype(np.float64)
    ax = np.ones((nx, ny, nz), dtype=np.float64)
    ay = np.ones((nx, ny, nz), dtype=np.float64)
    az = np.ones((nx, ny, nz), dtype=np.float64)
    ax[0:2, :, :] = 0.0
    ax[-1, :, :] = 0.0
    ay[:, 0:2, :] = 0.0
    ay[:, -1, :] = 0.0
    az[:, :, 0:2] = 0.0
    az[:, :, -1] = 0.0

    xs = np.linspace(0.0, np.pi, nx)[:, None, None]
    ys = np.linspace(0.0, np.pi, ny)[None, :, None]
    zs = np.linspace(0.0, np.pi, nz)[None, None, :]
    u0 = np.sin(xs) * np.sin(ys) * np.sin(zs) * (1 - solid)
    v0 = 0.5 * np.sin(xs) * np.cos(ys) * np.sin(zs) * (1 - solid)
    w0 = -0.7 * np.sin(xs) * np.sin(ys) * np.cos(zs) * (1 - solid)

    def _div_l2(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        d = (
            (u[2:, 1:-1, 1:-1] - u[:-2, 1:-1, 1:-1]) / (2.0 * dx)
            + (v[1:-1, 2:, 1:-1] - v[1:-1, :-2, 1:-1]) / (2.0 * dy)
            + (w[1:-1, 1:-1, 2:] - w[1:-1, 1:-1, :-2]) / (2.0 * dz)
        )
        return float(np.sqrt(np.mean(d * d)))

    div_init = _div_l2(u0, v0, w0)
    cpu_acc = create_accelerator(AcceleratorBackend.CPU, num_threads=2)
    try:
        for psolver in ("sor", "mg_sor", "pcg"):
            cfg_aniso = SimulationConfig3D(
                domain_x_mm=nx * dx,
                domain_y_mm=ny * dy,
                domain_z_mm=nz * dz,
                nx=nx,
                ny=ny,
                nz=nz,
                pressure_iterations=50,
                sor_omega=1.6,
                pressure_solver=psolver,
                embedded_boundary=True,
                box_boundaries=BoxBoundaryConfig(
                    left=True, right=True, front=True, back=True, bottom=True, top=True
                ),
            )
            u, v, w = u0.copy(), v0.copy(), w0.copy()
            p = np.zeros_like(u)
            d = np.zeros_like(u)
            cpu_acc.solve_pressure_and_project_3d(u, v, w, p, d, solid, cfg_aniso, False, theta, ax, ay, az)
            assert np.all(np.isfinite(u)) and np.all(np.isfinite(p))
            div_after = _div_l2(u, v, w)
            assert div_after < div_init * 0.45, f"Anisotropic {psolver} failed to reduce divergence: {div_init:.4f} -> {div_after:.4f}"
            print(f"  Verified anisotropic CPU {psolver}: div L2 {div_init:.4f} -> {div_after:.4f}")
    finally:
        cpu_acc.shutdown()

    vk_acc = create_accelerator(AcceleratorBackend.VULKAN, num_threads=2)
    try:
        if getattr(vk_acc, "vulkan_available", False):
            cfg_aniso_vk = SimulationConfig3D(
                domain_x_mm=nx * dx,
                domain_y_mm=ny * dy,
                domain_z_mm=nz * dz,
                nx=nx,
                ny=ny,
                nz=nz,
                pressure_iterations=50,
                sor_omega=1.6,
                pressure_solver="sor",
                embedded_boundary=True,
                box_boundaries=BoxBoundaryConfig(
                    left=True, right=True, front=True, back=True, bottom=True, top=True
                ),
            )
            u, v, w = u0.copy(), v0.copy(), w0.copy()
            p = np.zeros_like(u)
            d = np.zeros_like(u)
            vk_acc.solve_pressure_and_project_3d(u, v, w, p, d, solid, cfg_aniso_vk, False, theta, ax, ay, az)
            assert getattr(vk_acc, "_gpu_failures", 0) == 0, "Vulkan anisotropic SOR fell back to CPU!"
            assert np.all(np.isfinite(u)) and np.all(np.isfinite(p))
            div_after = _div_l2(u, v, w)
            assert div_after < div_init * 0.45, f"Anisotropic Vulkan SOR failed to reduce divergence: {div_init:.4f} -> {div_after:.4f}"
            print(f"  Verified anisotropic Vulkan SOR: div L2 {div_init:.4f} -> {div_after:.4f}")
    finally:
        vk_acc.shutdown()
    print("  [PASS] Test 10 Passed!\n")


def test_11_checkpoint_fallback_and_corrupt_telemetry_resume() -> None:
    print("=== [Test 11] Checkpoint Fallback (checkpoint_prev.npz) & Corrupt telemetry.csv Resume ===")
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = SimulationConfig3D(
            voxel_size_mm=4.0,
            min_grid_dim=18,
            max_grid_dim=32,
            dt=0.012,
            substeps=1,
            total_frames=4,
            pressure_iterations=8,
            sink=SinkConfig(enabled=True, flow_rate_ml_s=5.0, nozzle_radius_mm=3.0),
            backend=AcceleratorBackend.CPU,
            output_dir=tmp_dir,
        )
        logger = SimulationLogger(tmp_dir, log_filename="test_ckpt_fb.log")
        acc = create_accelerator(AcceleratorBackend.CPU, num_threads=2)
        rec1 = None
        rec2 = None
        try:
            s1 = TwoPhaseNavierStokesSolver3D(cfg, stl_path=None, accelerator=acc)
            rec1 = SimulationStateRecorder(tmp_dir, logger, cfg.storage)
            rec1.save_initial_setup(s1)
            tel1 = s1.step_frame()
            rec1.save_frame_state(s1, tel1)
            rec1.save_checkpoint(s1)  # Frame 1 -> checkpoint_latest.npz
            tel2 = s1.step_frame()
            rec1.save_frame_state(s1, tel2)
            rec1.save_checkpoint(s1)  # Rotates Frame 1 -> checkpoint_prev.npz, saves Frame 2 -> latest
            rec1.flush_telemetry_csv()

            # Corrupt checkpoint_latest.npz and append a malformed line to telemetry.csv
            (Path(tmp_dir) / "checkpoint_latest.npz").write_bytes(b"corrupted-zip-header")
            with open(Path(tmp_dir) / "telemetry.csv", "a", encoding="utf-8") as fh:
                fh.write("bad,row,with,missing,cols\n")

            s2 = TwoPhaseNavierStokesSolver3D(cfg, stl_path=None, accelerator=acc)
            rec2 = SimulationStateRecorder(tmp_dir, logger, cfg.storage)
            restored_frame = rec2.load_checkpoint_into_solver(s2)
            assert restored_frame == 1, f"Expected fallback to Frame 1 (checkpoint_prev.npz), got {restored_frame}"
            # Stale frame_00002.npz should have been pruned on resume to Frame 1
            remaining = sorted((Path(tmp_dir) / "frames").glob("frame_*.npz"))
            assert len(remaining) == 1, f"Expected stale higher frames pruned to 1, got {len(remaining)}"
            assert len(rec2.telemetry_history) == 1
            print("  Verified fallback to checkpoint_prev.npz, malformed telemetry tolerance & stale frame pruning.")
        finally:
            if rec1 is not None:
                rec1.shutdown()
            if rec2 is not None:
                rec2.shutdown()
            acc.shutdown()
            logger.close()
    print("  [PASS] Test 11 Passed!\n")


def test_12_security_csrf_validation_and_wire_safety() -> None:
    print("=== [Test 12] Dashboard/SimManager CSRF & Input Hardening + Wire/Config Safety ===")
    from host_dashboard import HostDashboardServer
    import sim_manager

    # 1. BoxBoundaryConfig rejects invalid wall names
    try:
        BoxBoundaryConfig.from_wall_list(["left", "typo_wall"])
        assert False, "Expected ValueError on invalid wall name"
    except ValueError:
        pass

    # 2. DeltaFrameCompressor rebalance reset & zlib bomb guard
    enc_comp = DeltaFrameCompressor(eps=1e-4, enabled=True)
    dec_comp = DeltaFrameCompressor(eps=1e-4, enabled=True)
    a1 = np.ones((4, 4, 4), dtype=np.float32) * 0.5
    meta1, raw1 = enc_comp.encode({"u": a1}, bounds=(0, 4, 0, 4, 0, 4))
    out1 = dec_comp.decode(meta1, raw1, expected_shape=(4, 4, 4))
    assert np.allclose(out1["u"], a1, atol=1e-4)
    # Bounds change must force full frame cleanly (no rebalance desync)
    meta2, raw2 = enc_comp.encode({"u": a1}, bounds=(1, 5, 0, 4, 0, 4))
    assert meta2["fields"]["u"]["mode"] == "full"
    out2 = dec_comp.decode(meta2, raw2, expected_shape=(4, 4, 4))
    assert np.allclose(out2["u"], a1, atol=1e-4)
    enc_comp.reset()
    assert not enc_comp.baseline and enc_comp.baseline_bounds is None
    # Oversized zlib bomb payload (2 MB zeros compressed) rejected when shape is 4x4x4
    bomb = zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
    try:
        dec_comp.decode(meta2, bomb, expected_shape=(4, 4, 4))
        assert False, "Expected PacketCorruptionError on zlib bomb"
    except PacketCorruptionError:
        pass

    # 3. HostDashboardServer CSRF & invalid payload rejection
    dash = HostDashboardServer(port=0, host_bind="127.0.0.1")
    d_url = dash.start(open_browser=False)
    try:
        # Cross-origin Origin header must be rejected with 403
        req_csrf = urllib.request.Request(
            f"{d_url}/api/control/stop",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_csrf, timeout=3.0)
            assert False, "Expected HTTP 403 on cross-origin POST"
        except urllib.error.HTTPError as he:
            assert he.code == 403

        # Wrong Content-Type must be rejected with 403
        req_ct = urllib.request.Request(
            f"{d_url}/api/control/stop",
            data=b"{}",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_ct, timeout=3.0)
            assert False, "Expected HTTP 403 on text/plain POST"
        except urllib.error.HTTPError as he:
            assert he.code == 403

        # Non-dict JSON & NaN/negative voxel must be rejected with 400
        for path, body in (
            ("/api/control/stop", b"[1, 2, 3]"),
            ("/api/config/voxel", json.dumps({"voxel_size_mm": -5.0}).encode("utf-8")),
            ("/api/config/voxel", json.dumps({"voxel_size_mm": "not-a-number"}).encode("utf-8")),
        ):
            req_bad = urllib.request.Request(
                f"{d_url}{path}",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_bad, timeout=3.0)
                assert False, f"Expected HTTP 400 for {path} with {body!r}"
            except urllib.error.HTTPError as he:
                assert he.code == 400
    finally:
        dash.stop()

    # 4. SimManagerServer CSRF & output_dir traversal rejection
    with tempfile.TemporaryDirectory() as tmp_profiles:
        srv = sim_manager.SimManagerServer(port=0, host="127.0.0.1", profiles_dir=Path(tmp_profiles))
        s_url = srv.start(open_browser=False)
        try:
            req_csrf = urllib.request.Request(
                f"{s_url}/api/profiles",
                data=json.dumps({"name": "evil"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": "https://attacker.invalid"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_csrf, timeout=3.0)
                assert False, "Expected HTTP 403 on cross-origin SimManager POST"
            except urllib.error.HTTPError as he:
                assert he.code == 403

            req_trav = urllib.request.Request(
                f"{s_url}/api/profiles",
                data=json.dumps({"name": "escape_test", "output_dir": "/etc/fluid_escape_test"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_trav, timeout=3.0)
                assert False, "Expected HTTP 400 on out-of-workspace output_dir"
            except urllib.error.HTTPError as he:
                assert he.code == 400
        finally:
            srv.stop()
    print("  Verified CSRF blocking, payload validation, path-traversal guard, and zlib bomb protection!")
    print("  [PASS] Test 12 Passed!\n")


if __name__ == "__main__":
    test_1_checkpoint_and_resume()
    test_2_crc32_corruption_guard()
    test_3_hpc_distributed_sim_and_distributed_rendering()
    test_4_hybrid_cpu_gpu_parallel_and_redundancies()
    test_5_host_dashboard_and_remote_set_backend()
    test_6_multigrid_pcg_mules_adaptive_cfl_and_async_save()
    test_7_full_substep_vulkan_and_calibration_backend_persist()
    test_8_sim_manager_extend_and_legacy_client_deprecation()
    test_9_parallel_renderer_uint8_dequantization_and_glob_isolation()
    test_10_solid_wall_mass_conservation_and_anisotropic_poisson()
    test_11_checkpoint_fallback_and_corrupt_telemetry_resume()
    test_12_security_csrf_validation_and_wire_safety()
    print("ALL 12 PRODUCTION, SIM MANAGER, DASHBOARD, HYBRID, SECURITY & CFD ENGINE TESTS PASSED!")
