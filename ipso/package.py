"""Package creation

A package bundles what is needed to set up, evaluate and run an AI-CDS tool:
the EASUL plan (algorithm design), trained model parameters, and an RO-Crate
provenance manifest.

A package *is* an RO-Crate and creation initialises a rocrate-py
:class:`~rocrate.rocrate.ROCrate` with identity metadata, and ``save`` writes
the plan (``core/plan.json``) plus its external components (``algorithms/``,
``visuals/``, …) into the crate.
"""

from __future__ import annotations

import datetime as _datetime
import getpass
import json
import logging
import tempfile
import warnings
import zipfile
from functools import cached_property
from pathlib import Path

from attrs import define, field
from easul.plan import Plan
from rocrate.model.person import Person
from rocrate.rocrate import ROCrate

from . import code, environment
from .plan import register_step_components
from .serial.plan import (
    decode_plan,
    default_rules,
    encode_plan,
    external_payloads,
    plan_from_json,
    plan_to_json,
)

LOG = logging.getLogger(__name__)

LIFECYCLE_STAGES = ("design", "training", "evaluation", "validation", "deployment")

PLAN_FILENAME = "core/plan.json"


def _utcnow() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def _next_version(version: str) -> str:
    """Increment the last numeric component of ``version``."""
    head, _, patch = version.rpartition(".")
    if head and patch.isdigit():
        return f"{head}.{int(patch) + 1}"
    raise ValueError(
        f"Cannot increment version {version!r}; pass version=... or "
        f"no_version_increment=True"
    )


def _recorded_version(path: Path) -> str | None:
    """The version recorded in an existing package archive, if it has one."""
    try:
        with zipfile.ZipFile(path) as archive:
            metadata = json.loads(archive.read("ro-crate-metadata.json"))
    except (zipfile.BadZipFile, KeyError, OSError, json.JSONDecodeError):
        return None
    for entity in metadata.get("@graph", []):
        if entity.get("@id") == "./":
            return entity.get("version")
    return None


def _default_creator() -> dict:
    """Default creator is the current OS user (see DESIGN.md — no researcher input)."""
    return {"name": getpass.getuser()}


@define(kw_only=True)
class Package:
    """An IPSO FACTO package.

    Attributes:
        name: Short package identifier (e.g. "cap").
        description: One-sentence summary. The only required human input.
        version: Package version.
        lifecycle_stage: One of :data:`LIFECYCLE_STAGES`.
        creator: Provenance identity for the package author. Defaults to the
            current OS user; may carry "name", "email" and "identifier" (ORCID).
        date_created: UTC ISO-8601 creation timestamp.
        plan: The EASUL plan defining algorithm design and step logic.
        crate: The underlying RO-Crate.
        content: Files the package carries beyond the plan's artefacts — the code
            it needs to run (see :meth:`include` and :mod:`ipso.code`).
    """

    name: str = field()
    description: str = field()
    version: str = field(default="0.1.0")
    lifecycle_stage: str = field(default="design")
    creator: dict = field(factory=_default_creator)
    date_created: str = field(factory=_utcnow)
    plan: Plan = field(init=False)
    crate: ROCrate = field(init=False)
    content: list = field(factory=list, init=False)
    _saved: bool = field(default=False, init=False)

    def __attrs_post_init__(self) -> None:
        if self.lifecycle_stage not in LIFECYCLE_STAGES:
            raise ValueError(
                f"Unknown lifecycle stage '{self.lifecycle_stage}'. "
                f"Expected one of: {LIFECYCLE_STAGES}"
            )
        self.crate = self._create_crate()
        self.plan = Plan(title=self.name)
        LOG.info(
            "Initialised package '%s' (version %s) at lifecycle stage '%s'",
            self.name, self.version, self.lifecycle_stage,
        )

    def _create_crate(self) -> ROCrate:
        """Initialise the RO-Crate, its creator entity and identity metadata."""
        crate = ROCrate()
        creator = dict(self.creator)
        identifier = creator.pop("identifier", None) or f"#{creator.get('name', 'unknown')}"
        person = Person(crate, identifier=identifier, properties=creator)
        crate.creator = person
        crate.add(person)
        self._sync_crate(crate)
        return crate

    def _sync_crate(self, crate: ROCrate | None = None) -> None:
        """Write the package's scalar identity metadata to the RO-Crate root dataset."""
        crate = self.crate if crate is None else crate
        crate.name = self.name
        crate.description = self.description
        crate.datePublished = self.date_created
        crate.root_dataset["version"] = self.version
        crate.root_dataset["lifecycle_stage"] = self.lifecycle_stage

    def save(self, path=None, version=None, no_version_increment=False,
             overwrite=False) -> Path:
        """Write the package (plan + artefacts + RO-Crate) to a ZIP archive.

        Also records the build environment under ``env/`` — the Python version and
        the pinned versions of the package's dependencies (see DESIGN.md) — and an
        updated ``dateModified``.

        A new package keeps its initial version; once it has been saved (or was
        loaded from an artefact), saving again bumps the version, so a resave never
        silently replaces a released artefact under the same version.

        Args:
            path: Target ZIP file. Defaults to ``<cwd>/<name>.zip``.
            version: Version to record. Overrides both the bump and the current
                version.
            no_version_increment: Keep the current version instead of bumping it.
            overwrite: Replace an existing archive that records the same version.

        Raises:
            FileExistsError: ``path`` exists, records the version being saved, and
                ``overwrite`` is not set.
        """
        out = Path(path) if path is not None else Path.cwd() / f"{self.name}.zip"

        saved_before = self._saved or out.exists()
        if version is not None:
            self.version = version
        elif not no_version_increment and saved_before:
            self.version = _next_version(self.version)

        if not overwrite and out.exists():
            recorded = _recorded_version(out)
            if recorded == self.version:
                raise FileExistsError(
                    f"'{out}' already records version {recorded}; pass "
                    f"version=... to change it or overwrite=True to replace it"
                )

        self._sync_crate()
        self.crate.root_dataset["dateModified"] = _utcnow()
        register_step_components(self.plan)

        structure = encode_plan(self.plan, default_rules())
        payloads = external_payloads(structure)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            plan_file = root / "plan.json"
            plan_file.write_text(plan_to_json(structure))
            self.crate.add_file(
                str(plan_file), dest_path=PLAN_FILENAME,
                properties={"@type": ["File", "ComputationalWorkflow"]},
            )
            self.crate.root_dataset["mainEntity"] = self.crate.dereference(PLAN_FILENAME)

            for relative_path, node in payloads.items():
                artefact = root / relative_path
                artefact.parent.mkdir(parents=True, exist_ok=True)
                artefact.write_text(json.dumps(node, indent=2))
                self.crate.add_file(str(artefact), dest_path=relative_path)

            for relative_path, text in self._environment_files().items():
                artefact = root / relative_path
                artefact.parent.mkdir(parents=True, exist_ok=True)
                artefact.write_text(text)
                self.crate.add_file(
                    str(artefact), dest_path=relative_path,
                    properties=environment.FILE_PROPERTIES.get(Path(relative_path).name),
                )

            for source, dest_path in self.content:
                self.crate.add_file(str(source), dest_path=dest_path)

            self.crate.write_zip(str(out))

        self._saved = True
        LOG.info("Saved package '%s' to '%s' (%d artefacts) (version %s)",
                 self.name, out, len(payloads), self.version)
        return out

    def include(self, source, dest_path=None) -> str:
        """Add a file the package must carry — code or data of its own.

        The file is copied into the crate on :meth:`save` and described in the
        manifest. A ``.py`` file made importable by :func:`~ipso.load` lets a plan
        name it — e.g. a package that ships the input encoder its algorithm needs.

        Args:
            source: File to include.
            dest_path: Where it goes in the package. Defaults to ``core/<name>``.

        Returns:
            The path it will have in the package.
        """
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = str(dest_path) if dest_path else f"core/{source.name}"
        self.content.append((source, destination))
        return destination

    def _environment_files(self) -> dict[str, str]:
        """The environment to record — the Python version and pinned dependencies."""
        return environment.environment_files()

    @cached_property
    def files(self) -> list[str]:
        """The package's files, as their paths within it.

        Read from the RO-Crate on first access, so it is empty until
        :meth:`save` writes the package and populated when :func:`load` reads one.
        The manifest (``ro-crate-metadata.json``) is not listed: it describes the
        files rather than being payload.
        """
        return sorted(entity.id for entity in self.crate.data_entities)

    def visualise(self, step=None, data=None, renderer=None, **kwargs):
        """Render the plan, or a step's visuals.

        With no ``step``, renders the whole plan (a journey flowchart). With a
        ``step``, renders that step's visuals using ``data``. Extra keyword
        arguments (e.g. ``use_external``, ``start_step``) pass through to
        :func:`easul.notebook.visualise_plan`.
        """
        from easul.notebook import visualise_plan, visualise_step

        if renderer is None and not environment.in_jupyter():
            warnings.warn(
                "visualise() uses EASUL's Jupyter renderer by default, but no "
                "Jupyter/IPython session was detected, so nothing will be "
                "displayed; pass renderer=... to render outside a notebook.",
                UserWarning,
                stacklevel=2,
            )

        if data is None:
            data = {}

        register_step_components(self.plan)

        if step is None:
            if not kwargs.get("use_external", False) and not environment.mmdc_available():
                warnings.warn(
                    "Plans are visualised using MermaidJS. Please install 'mermaid-cli' ('mmdc') to visualise the plan flowchart or pass 'use_external=True' to use an exernal version of MermaidJS.",
                    UserWarning,
                    stacklevel=2,
                )
            return visualise_plan(self.plan, renderer=renderer, **kwargs)
        return visualise_step(step, self.plan, data, renderer=renderer)

    def simulate(self, step=None, data=None, renderer=None, **kwargs):
        """Simulate the plan, or a step's decision.

        With no ``step``, runs the plan with ``data`` and returns
        ``(steps, states)``. With a ``step``, returns that step's decision
        (``as_data=True`` returns a dict instead of a rendered table).
        """
        from easul.notebook import simulate_decision, simulate_run

        if data is None:
            data = {}

        register_step_components(self.plan)

        if step is None:
            return simulate_run(self.plan, data)

        if renderer is None and not kwargs.get("as_data", False) and not environment.in_jupyter():
            warnings.warn(
                "simulate(step=...) renders its decision with EASUL's Jupyter "
                "renderer by default, but no Jupyter/IPython session was "
                "detected, so nothing will be displayed; pass renderer=..., or "
                "use as_data=True to get the result as a dict.",
                UserWarning,
                stacklevel=2,
            )
        return simulate_decision(step, self.plan, data, renderer=renderer, **kwargs)

    def describe(self, step=None, renderer=None):
        """Describe the plan or a step

        With no ``step``, describes the plan.
        With a ``step``, returns a description of that step.
        """
        from easul.notebook import describe_step, describe_plan

        register_step_components(self.plan)

        if step is None:
            return describe_plan(self.plan, renderer=renderer)

        if renderer is None and not environment.in_jupyter():
            warnings.warn(
                "describe(step=...) renders its decision with EASUL's Jupyter "
                "renderer by default, but no Jupyter/IPython session was "
                "detected, so nothing will be displayed",
                UserWarning,
                stacklevel=2,
            )
        return describe_step(step, self.plan, renderer=renderer)

    def __repr__(self) -> str:
        return (
            f"Package(name={self.name!r}, version={self.version!r}, "
            f"lifecycle_stage={self.lifecycle_stage!r}, steps={len(self.plan.steps)})"
        )


def _creator_from_crate(crate: ROCrate) -> dict | None:
    """Reconstruct the creator dict from the crate's Person entity."""
    person = crate.creator
    if person is None:
        return None
    props = person.as_jsonld()
    creator = {k: v for k, v in props.items() if not k.startswith("@")}
    identifier = props.get("@id")
    if identifier and not identifier.startswith("#"):
        creator["identifier"] = identifier
    return creator or None


def load(path) -> Package:
    """Load a package from an RO-Crate ZIP archive (or directory).

    Args:
        path: Path to the RO-Crate ZIP archive written by :meth:`Package.save`.
    """
    crate = ROCrate(str(path))
    creator = _creator_from_crate(crate)
    fields = {} if creator is None else {"creator": creator}
    package = Package(
        name=crate.name,
        description=crate.description or "",
        version=crate.root_dataset.get("version") or "0.1.0",
        lifecycle_stage=crate.root_dataset.get("lifecycle_stage") or "design",
        date_created=crate.datePublished or _utcnow(),
        **fields,
    )
    package.crate = crate
    package._saved = True

    # A package may carry code (its input encoder, say); the plan names it.
    code.make_importable(path)

    with zipfile.ZipFile(path) as archive:
        if PLAN_FILENAME in archive.namelist():
            structure = plan_from_json(archive.read(PLAN_FILENAME).decode())
            loader = lambda name: json.loads(archive.read(name))
            package.plan = decode_plan(structure, package.name, default_rules(), load=loader)

    divergences = environment.verify_environment(environment.read_environment(path))
    if divergences:
        warnings.warn(
            "Package was built in a different environment:\n  - "
            + "\n  - ".join(divergences),
            UserWarning,
            stacklevel=2,
        )

    LOG.info("Loaded package '%s' from '%s' {version: {%s})", package.name, path, package.version)
    return package
