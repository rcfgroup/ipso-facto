"""IPSO FACTO prototype software tool.
Demonstrates packaging of AI-based clinical decision support tools.

Public API:
    ipso.new(name, description=...)  -> initialise a new Package
    ipso.load(path)                  -> load an existing package
    ipso.run(package, script)        -> run a script in the package's environment
"""

from .environment import in_jupyter, mmdc_available
from .package import LIFECYCLE_STAGES, Package, load
from .runner import run

__all__ = ["Package", "LIFECYCLE_STAGES", "in_jupyter", "load", "mmdc_available",
           "new", "run"]


def new(name: str, *, description: str, creator: dict | None = None) -> Package:
    """Create a new IPSO FACTO package.

    Args:
        name: Short package identifier.
        description: One-sentence summary of what the tool does.
        creator: Optional provenance identity ("name", "email", "identifier").
            Defaults to the current OS user.

    Returns:
        A new :class:`Package` at the "design" lifecycle stage.
    """
    fields = {} if creator is None else {"creator": creator}
    return Package(name=name, description=description, **fields)
