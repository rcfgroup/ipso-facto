"""Import any code a package includes.

A package may include code as well as data. For instance, the
CAP package has an input encoder. Loading makes modules importable: every
``.py`` file in the crate is extracted (from a ZIP) and its directory added to
``sys.path``, so a plan can name one — ``{"is": "tabular_encoder.TabularEncoder"}``.

Loading a package therefore **runs code from it**.
"""

from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

#: Directories already added to ``sys.path``, so repeated loads don't grow it.
_ADDED: set[str] = set()

#: Directories extracted from crates, kept for the life of the process.
_EXTRACTED: list[str] = []


def make_importable(package) -> list[str]:
    """Put the package's Python modules on ``sys.path``.

    Args:
        package: A crate — a ZIP archive or an unpacked directory.

    Returns:
        The directories added (empty when the crate carries no modules).
    """
    package = Path(package)

    if package.is_dir():
        roots = [path.parent for path in package.rglob("*.py")]
    else:
        with zipfile.ZipFile(package) as archive:
            members = [name for name in archive.namelist() if name.endswith(".py")]
            if not members:
                return []
            extracted = Path(tempfile.mkdtemp(prefix="ipso-package-code-"))
            _EXTRACTED.append(str(extracted))
            archive.extractall(extracted, members=members)
            roots = [(extracted / name).parent for name in members]

    added = []
    for directory in dict.fromkeys(str(root.resolve()) for root in roots):
        if directory not in _ADDED and directory not in sys.path:
            sys.path.insert(0, directory)
            _ADDED.add(directory)
            added.append(directory)
    return added
