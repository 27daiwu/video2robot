"""Shared utilities for video2robot."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

from video2robot.config import DATA_DIR


def emit_progress(stage: str, value: float, message: str, **kwargs):
    """Emit a standardized progress marker for TaskManager parsing.

    Format: [Progress] stage=<name> value=<0.0-1.0> message=<text> [key=value ...]

    Args:
        stage: Stage identifier (e.g., "init", "generating", "done")
        value: Progress value between 0.0 and 1.0
        message: Human-readable status message
        **kwargs: Additional key-value pairs (e.g., frames="100/200")
    """
    value = max(0.0, min(1.0, value))
    parts = [f"[Progress] stage={stage} value={value:.2f} message={message}"]
    for k, v in kwargs.items():
        parts.append(f"{k}={v}")
    print(" ".join(parts), flush=True)


def get_next_project_dir(prefix: str = "video") -> Path:
    """Get next available project directory (video_001, video_002, ...)"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(DATA_DIR.glob(f"{prefix}_*"))

    if not existing:
        num = 1
    else:
        nums = []
        for d in existing:
            try:
                nums.append(int(d.name.split("_")[-1]))
            except ValueError:
                continue
        num = max(nums) + 1 if nums else 1

    return DATA_DIR / f"{prefix}_{num:03d}"


def ensure_project_dir(
    project_path: Optional[str | Path] = None,
    name: Optional[str] = None,
) -> Path:
    """Ensure project directory exists and return its path.

    Args:
        project_path: Explicit project path (takes priority)
        name: Folder name under DATA_DIR (used if project_path is None)

    Returns:
        Resolved project directory path

    Examples:
        >>> ensure_project_dir("/path/to/project")  # Use explicit path
        >>> ensure_project_dir(name="my_project")   # DATA_DIR/my_project
        >>> ensure_project_dir()                    # Auto-generate video_XXX
    """
    if project_path:
        path = Path(project_path)
    elif name:
        path = DATA_DIR / name
    else:
        path = get_next_project_dir()

    path.mkdir(parents=True, exist_ok=True)
    return path


def _subprocess_env() -> dict[str, str]:
    """Return an environment compatible with HTTP clients used by PromptHMR.

    Some desktop proxy tools export the legacy ``socks://`` scheme. Python's
    HTTP clients (including httpx2, used by huggingface_hub here) require the
    explicit ``socks5://`` scheme and otherwise fail before making a request.
    """
    env = os.environ.copy()
    for name in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        value = env.get(name)
        if value and value.lower().startswith("socks://"):
            env[name] = "socks5://" + value[len("socks://") :]
    return env


def run_in_conda(env_name: str, argv: list[str], cwd: Path, *, raise_on_error: bool = True):
    """Run a command inside a conda environment.

    Args:
        env_name: Conda environment name
        argv: Command arguments
        cwd: Working directory
        raise_on_error: If True, raise RuntimeError on failure; if False, print error
    """
    cmd = ["conda", "run", "--no-capture-output", "-n", env_name, *argv]
    try:
        result = subprocess.run(cmd, cwd=str(cwd), env=_subprocess_env())
    except KeyboardInterrupt:
        if raise_on_error:
            raise RuntimeError("Interrupted by user.") from None
        print("\n[Info] Interrupted.")
        return
    if result.returncode != 0:
        msg = f"Command failed (env={env_name}): {' '.join(argv)}"
        if raise_on_error:
            raise RuntimeError(msg)
        print(f"[Error] {msg}")
