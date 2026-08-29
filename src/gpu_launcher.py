"""Relaunch a CLI through RAPIDS cuML accelerator when ``--gpu`` is requested."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


GPU_FLAG = "--gpu"
GPU_CHILD_ENV = "TRAFFIC_DENSITY_CUML_ACCEL"


def relaunch_with_gpu(script_path: str) -> None:
    """Replace the current process with ``python -m cuml.accel <script>``.

    The flag is consumed before the real CLI parser runs.  CPU remains the
    default so the repository still works on machines without CUDA/RAPIDS.
    """
    if GPU_FLAG not in sys.argv[1:]:
        return

    sys.argv.remove(GPU_FLAG)
    if os.environ.get(GPU_CHILD_ENV) == "1":
        return

    try:
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            check=True,
        )
        import cuml  # noqa: F401
    except (FileNotFoundError, ImportError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Đã yêu cầu --gpu nhưng CUDA/RAPIDS cuML chưa sẵn sàng. "
            "Trên Colab hãy chọn Runtime > Change runtime type > GPU rồi chạy "
            "cell cài RAPIDS trước."
        ) from exc

    env = os.environ.copy()
    env[GPU_CHILD_ENV] = "1"
    command = [
        sys.executable,
        "-m",
        "cuml.accel",
        str(Path(script_path).resolve()),
        *sys.argv[1:],
    ]
    print("$", " ".join(command), flush=True)
    os.execve(sys.executable, command, env)
