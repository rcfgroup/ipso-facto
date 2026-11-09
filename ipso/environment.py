"""Environment checks and build-environment capture.

``mmdc_available``/``in_jupyter`` cover EASUL's rendering assumptions. The rest
records the environment a package was built in — the Python version and the
pinned versions of its dependencies — under ``env/`` in the package.

This is a record and dependencies are resolved when
the environment is rebuilt. Nothing here is hash-verified. ``ipso.run`` uses
it to run a package where it was built, and ``verify_environment`` reports how the
running environment differs from it.
"""

from __future__ import annotations

import platform
import re
import shutil
import zipfile
from pathlib import Path

#: Directory in the package holding the recorded environment.
ENVIRONMENT_DIR = "env"

#: Pinned dependency versions.
REQUIREMENTS_FILENAME = "requirements.txt"

#: The interpreter version the package was built with.
PYTHON_VERSION_FILENAME = "python-version"

#: RO-Crate properties describing each recorded file.
FILE_PROPERTIES = {
    REQUIREMENTS_FILENAME: {
        "name": "Python dependencies",
        "description": "Pinned package versions for the computational environment",
    },
    PYTHON_VERSION_FILENAME: {"name": "Python version"},
}

#: Distribution whose declared requirements define a package's environment.
DISTRIBUTION = "ipso-facto"

#: Distributions only needed when a package carries their objects.
OPTIONAL_DISTRIBUTIONS = ("lime", "shap")


def build_environment() -> dict:
    """Describe the environment this package is being built in.

    Returns:
        A dict with ``python``, ``implementation`` and ``platform``.
    """
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
    }


def requirements_text() -> str:
    """The build environment as a requirements file: versions, no hashes."""
    environment = build_environment()
    header = (
        f"# Built with {environment['implementation']} {environment['python']}"
        f" on {environment['platform']}"
    )
    return "\n".join(
        [header, *(f"{name}=={pinned}" for name, pinned in _dependencies().items())]
    ) + "\n"


def environment_files() -> dict[str, str]:
    """The environment files to record, keyed by their path in the package."""
    return {
        f"{ENVIRONMENT_DIR}/{REQUIREMENTS_FILENAME}": requirements_text(),
        f"{ENVIRONMENT_DIR}/{PYTHON_VERSION_FILENAME}": f"{build_environment()['python']}\n",
    }


def read_environment(package) -> dict[str, str]:
    """The environment files recorded in a package (ZIP archive or directory)."""
    package = Path(package)
    if package.is_dir():
        directory = package / ENVIRONMENT_DIR
        if not directory.is_dir():
            return {}
        return {
            f"{ENVIRONMENT_DIR}/{path.name}": path.read_text()
            for path in sorted(directory.iterdir()) if path.is_file()
        }

    with zipfile.ZipFile(package) as archive:
        return {
            name: archive.read(name).decode()
            for name in archive.namelist() if name.startswith(f"{ENVIRONMENT_DIR}/")
        }


def verify_environment(recorded: dict[str, str],
                       environment: dict | None = None) -> list[str]:
    """Report how the running environment differs from the recorded one.

    Args:
        recorded: Files as returned by :func:`read_environment`.
        environment: The running environment (defaults to :func:`build_environment`).

    Returns:
        One message per divergence; empty when nothing differs. Packages that are
        not installed are ignored — what matters is a *wrong* version of one that
        is, or a different Python.
    """
    environment = build_environment() if environment is None else environment
    divergences = []

    pinned_python = recorded.get(
        f"{ENVIRONMENT_DIR}/{PYTHON_VERSION_FILENAME}", "").strip()
    if pinned_python and _minor(pinned_python) != _minor(environment["python"]):
        divergences.append(
            f"python {pinned_python} recorded, running {environment['python']}")

    requirements = recorded.get(f"{ENVIRONMENT_DIR}/{REQUIREMENTS_FILENAME}", "")
    for name, pinned in _pins(requirements).items():
        installed = _installed(name)
        if installed is not None and installed != pinned:
            divergences.append(f"{name} {pinned} recorded, running {installed}")

    return divergences


def _dependencies() -> dict[str, str]:
    """Pin the distributions a package needs, from ipso's declared requirements."""
    from importlib.metadata import PackageNotFoundError, requires, version

    try:
        declared = requires(DISTRIBUTION) or []
    except PackageNotFoundError:
        declared = []

    names = []
    for requirement in declared:
        base, _, marker = requirement.partition(";")
        if "extra ==" in marker:
            continue
        name = re.split(r"[\[<>=!~ ]", base.strip(), maxsplit=1)[0].strip()
        if name:
            names.append(name)
    names.extend(OPTIONAL_DISTRIBUTIONS)

    pinned = {}
    for name in names:
        if name not in pinned:
            try:
                pinned[name] = version(name)
            except PackageNotFoundError:
                continue
    return dict(sorted(pinned.items()))


def _pins(requirements: str) -> dict[str, str]:
    """The ``name==version`` pairs of a requirements file."""
    pins = {}
    for line in requirements.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, pinned = line.partition(";")[0].partition("==")
        if separator:
            pins[name.strip()] = pinned.strip()
    return pins


def _installed(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _minor(version: str) -> str:
    """``major.minor`` of a version — patch differences are not divergences."""
    return ".".join(version.split(".")[:2])


def mmdc_available() -> bool:
    """True if mermaid-cli (``mmdc``) is on the PATH.

    EASUL's CLI flowchart shells out to ``mmdc`` and ignores failures, so
    without it a plan flowchart silently renders empty.
    """
    return shutil.which("mmdc") is not None


def in_jupyter() -> bool:
    """True when running inside a Jupyter kernel.

    EASUL's ``visualise_*`` helpers default to a ``JupyterRenderer``, which only
    displays anything inside a notebook.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"
