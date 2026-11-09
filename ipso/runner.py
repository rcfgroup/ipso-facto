"""Run a package in the environment it records

The prototype assumes uv (a Python packaging tool) is installed. The package's recorded dependency versions are
installed into a fresh virtual environment and the script runs (and recreates) the package in the environment it was built in, not the one that
is running.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from .environment import (ENVIRONMENT_DIR, PYTHON_VERSION_FILENAME,
                          REQUIREMENTS_FILENAME, read_environment)

#: Environment variable naming the package being run.
PACKAGE_ENV = "IPSO_PACKAGE"

#: Environment variable naming the environment the script is running in.
ENVIRONMENT_ENV = "IPSO_ENVIRONMENT"


def run(package, script, *, args=(), timeout=None, check=True) -> subprocess.CompletedProcess:
    """Run ``script`` in the environment ``package`` records.

    Args:
        package: The package — an RO-Crate ZIP archive or an unpacked directory.
        script: Python file to run. The package is named by ``IPSO_PACKAGE`` and
            the environment by ``IPSO_ENVIRONMENT``; ipso itself is importable.
        args: Arguments to pass to the script.
        timeout: Seconds to allow the script.
        check: Raise if the script exits non-zero.

    Returns:
        The completed process.
    """
    recorded = read_environment(package)

    with tempfile.TemporaryDirectory() as workdir:
        environment_dir = _create_environment(recorded, Path(workdir))
        return subprocess.run(
            [str(environment_dir / "bin" / "python"), str(script),
             *(str(argument) for argument in args)],
            check=check,
            timeout=timeout,
            env=_script_environment(package, environment_dir),
        )


def _create_environment(recorded: dict[str, str], workdir: Path) -> Path:
    """Materialise the recorded environment as a virtual environment."""
    environment_dir = workdir / "venv"
    command = ["uv", "venv", str(environment_dir)]
    pin = recorded.get(
        f"{ENVIRONMENT_DIR}/{PYTHON_VERSION_FILENAME}", "").strip()
    if pin:
        command += ["--python", pin]
    subprocess.run(command, check=True)

    requirements = workdir / REQUIREMENTS_FILENAME
    requirements.write_text(recorded.get(
        f"{ENVIRONMENT_DIR}/{REQUIREMENTS_FILENAME}", ""))
    subprocess.run(
        ["uv", "pip", "install",
         "--python", str(environment_dir / "bin" / "python"),
         "-r", str(requirements)],
        check=True,
    )
    return environment_dir


def _script_environment(package, environment_dir: Path) -> dict[str, str]:
    """The script's environment: the package, its environment, and ipso."""
    ipso_root = str(Path(__file__).resolve().parent.parent)
    python_path = os.pathsep.join(
        filter(None, (ipso_root, os.environ.get("PYTHONPATH")))
    )
    return {
        **os.environ,
        "PYTHONPATH": python_path,
        PACKAGE_ENV: str(Path(package)),
        ENVIRONMENT_ENV: str(environment_dir),
    }
