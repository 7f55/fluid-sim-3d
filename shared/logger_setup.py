"""
Dual-output logging manager (Terminal stdout + Log File) for the 3D Fluid Simulation.
"""
import logging
import sys
from pathlib import Path


class SimulationLogger:
    """
    Configures and manages a dual logger that writes detailed timestamps and
    simulation events simultaneously to the terminal and to a persistent log file.
    """

    def __init__(self, output_dir: str, log_filename: str = "simulation.log", append: bool = False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / log_filename

        # Key logger uniquely by resolved log file path so sibling folders or
        # simulation.log vs recreation.log never collide and wipe each other's handlers.
        self.logger = logging.getLogger(f"FluidSim3D_{self.log_path.resolve()}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        # Close and clear any existing handlers on re-initialization
        if self.logger.handlers:
            for h in list(self.logger.handlers):
                try:
                    h.close()
                except Exception:
                    pass
            self.logger.handlers.clear()

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 1. Terminal (stdout) handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # 2. Persistent Log File handler inside output_dir
        try:
            file_mode = "a" if append else "w"
            file_handler = logging.FileHandler(self.log_path, mode=file_mode, encoding="utf-8")
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        except OSError:
            pass

    def close(self) -> None:
        for h in list(self.logger.handlers):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
        self.logger.handlers.clear()

    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        self.logger.error(msg)
