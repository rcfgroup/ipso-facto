"""Tests for package creation and saving — ipso.new() / Package."""

import getpass
import json
import warnings
import zipfile
from importlib.metadata import version
from pathlib import Path

import pytest
from easul.plan import Plan
from easul.step import EndStep
from rocrate.rocrate import ROCrate

import ipso
from ipso import Package
from ipso.environment import build_environment


class TestCreation:
    def test_new_returns_package_with_metadata(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        assert isinstance(p, Package)
        assert p.name == "cap"
        assert p.description == "Predicts in-hospital mortality for CAP patients"
        assert p.version == "0.1.0"
        assert p.lifecycle_stage == "design"
        assert p.date_created

    def test_new_creates_empty_easul_plan_titled_with_name(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        assert isinstance(p.plan, Plan)
        assert p.plan.title == "cap"
        assert len(p.plan.steps) == 0

    def test_package_plan_accepts_easul_steps(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        p.plan.add_step("end", EndStep(title="End"))
        assert isinstance(p.plan.steps["end"], EndStep)
        assert p.plan.steps["end"].name == "end"

    def test_unknown_lifecycle_stage_is_rejected(self):
        with pytest.raises(ValueError):
            Package(name="cap", description="x", lifecycle_stage="bogus")


class TestCrate:
    def test_creation_initialises_ro_crate_identity(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        assert isinstance(p.crate, ROCrate)
        assert p.crate.name == "cap"
        assert p.crate.description == "Predicts in-hospital mortality for CAP patients"

    def test_creator_defaults_to_current_user(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        assert p.crate.creator.id == f"#{getpass.getuser()}"

    def test_explicit_creator_is_recorded(self):
        p = ipso.new(
            "cap",
            description="Predicts in-hospital mortality for CAP patients",
            creator={
                "name": "Rob Free",
                "email": "rcfree@pm.me",
                "identifier": "https://orcid.org/0000-0000-0000-0000",
            },
        )
        assert p.crate.creator.id == "https://orcid.org/0000-0000-0000-0000"
        assert p.crate.creator["email"] == "rcfree@pm.me"
        assert p.crate.creator["name"] == "Rob Free"


class TestSave:
    def test_save_writes_a_zip(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = Path(p.save(tmp_path / "cap.zip"))
        assert out.exists()
        assert zipfile.is_zipfile(out)

    def test_saved_crate_is_readable_with_identity(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        crate = ROCrate(out)
        assert crate.name == "cap"
        assert crate.description == "Predicts in-hospital mortality for CAP patients"

    def test_save_defaults_to_cwd_named_after_package(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = Path(p.save())
        assert out == tmp_path / "cap.zip"
        assert out.exists()


class TestSaveVersioning:
    """A save bumps the version, so a released artefact is never overwritten silently."""

    def _new(self):
        return ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")

    def test_first_save_keeps_the_initial_version(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip")

        assert p.version == "0.1.0"
        assert ipso.load(out).version == "0.1.0"

    def test_later_saves_increment_the_version(self, tmp_path):
        p = self._new()
        p.save(tmp_path / "first.zip")
        p.save(tmp_path / "second.zip")

        assert p.version == "0.1.1"

    def test_a_loaded_package_bumps_on_save(self, tmp_path):
        first = self._new().save(tmp_path / "first.zip")

        second = ipso.load(first).save(tmp_path / "second.zip")

        assert ipso.load(second).version == "0.1.1"

    def test_save_uses_the_version_given_to_it(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip", version="3.1.4")

        assert p.version == "3.1.4"
        assert ipso.load(out).version == "3.1.4"

    def test_no_version_increment_keeps_the_version(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip", no_version_increment=True)

        assert p.version == "0.1.0"
        assert ipso.load(out).version == "0.1.0"

    def test_save_records_date_modified(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip")
        graph = json.loads(zipfile.ZipFile(out).read("ro-crate-metadata.json"))["@graph"]
        root = next(e for e in graph if e.get("@id") == "./")

        assert root["dateModified"] >= root["datePublished"]

    def test_save_refuses_to_overwrite_the_same_version(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip")

        with pytest.raises(FileExistsError, match="version"):
            p.save(out, no_version_increment=True)

    def test_save_overwrites_when_asked(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip")

        p.save(out, no_version_increment=True, overwrite=True)

        assert ipso.load(out).version == "0.1.0"

    def test_a_bumped_version_may_replace_the_archive(self, tmp_path):
        p = self._new()
        out = p.save(tmp_path / "cap.zip")

        p.save(out)

        assert ipso.load(out).version == "0.1.1"


class TestLoad:
    def test_load_restores_identity(self, tmp_path):
        p = ipso.new(
            "cap",
            description="Predicts in-hospital mortality for CAP patients",
            creator={"name": "Rob Free", "email": "rcfree@pm.me"},
        )
        out = p.save(tmp_path / "cap.zip")
        q = ipso.load(out)
        assert isinstance(q, Package)
        assert q.name == "cap"
        assert q.description == "Predicts in-hospital mortality for CAP patients"
        assert q.creator["name"] == "Rob Free"
        assert q.creator["email"] == "rcfree@pm.me"

    def test_load_restores_version_and_lifecycle_stage(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        p.version = "2.0.0"
        p.lifecycle_stage = "evaluation"
        out = p.save(tmp_path / "cap.zip", no_version_increment=True)
        q = ipso.load(out)
        assert q.version == "2.0.0"
        assert q.lifecycle_stage == "evaluation"

    def test_load_restores_default_creator(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        q = ipso.load(out)
        assert q.creator["name"] == getpass.getuser()

    def test_loaded_package_reuses_the_saved_crate(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        q = ipso.load(out)
        assert q.crate.name == "cap"
        assert q.crate.description == "Predicts in-hospital mortality for CAP patients"


class TestBuildEnvironment:
    """DESIGN.md: the package records the environment it was built in, under env/."""

    def test_crate_records_the_build_environment(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        entries = zipfile.ZipFile(out).namelist()
        assert "env/requirements.txt" in entries
        assert "env/python-version" in entries

    def test_requirements_are_pinned_versions(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        text = zipfile.ZipFile(out).read("env/requirements.txt").decode()
        assert f"easul=={version('easul')}" in text
        assert "--hash" not in text
        assert build_environment()["python"] in text

    def test_manifest_types_the_plan_as_a_computational_workflow(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        graph = json.loads(zipfile.ZipFile(out).read("ro-crate-metadata.json"))["@graph"]
        entry = next(e for e in graph if e.get("@id") == "core/plan.json")
        assert entry["@type"] == ["File", "ComputationalWorkflow"]

    def test_manifest_names_the_plan_as_the_main_entity(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        graph = json.loads(zipfile.ZipFile(out).read("ro-crate-metadata.json"))["@graph"]
        root = next(e for e in graph if e.get("@id") == "./")
        assert root["mainEntity"] == {"@id": "core/plan.json"}

    def test_manifest_describes_the_requirements_file(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        graph = json.loads(zipfile.ZipFile(out).read("ro-crate-metadata.json"))["@graph"]
        entry = next(e for e in graph if e.get("@id") == "env/requirements.txt")
        assert entry["name"] == "Python dependencies"
        assert "Pinned package versions" in entry["description"]


def _rewrite_requirements(archive_path, text):
    """Replace env/requirements.txt inside a saved package."""
    replaced = archive_path.with_suffix(".rewritten.zip")
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(replaced, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "env/requirements.txt":
                data = text.encode()
            target.writestr(item, data)
    replaced.replace(archive_path)


class TestEnvironmentVerification:
    """Loading warns when the running environment differs from the recorded one."""

    def test_loading_warns_when_a_recorded_version_differs(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")
        _rewrite_requirements(out, "easul==0.0.1 \\\n    --hash=sha256:00\n")

        with pytest.warns(UserWarning, match="easul"):
            ipso.load(out)

    def test_loading_is_quiet_for_the_same_environment(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        out = p.save(tmp_path / "cap.zip")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ipso.load(out)

        assert not [w for w in caught if "different environment" in str(w.message)]


class TestFiles:
    """The package's file listing — lazy, read from the RO-Crate."""

    def test_is_empty_until_save_writes_the_package(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        assert p.files == []

    def test_lists_the_files_written_by_save(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        p.plan.add_step("end", EndStep(title="End"))
        p.save(tmp_path / "cap.zip")

        assert "core/plan.json" in p.files
        assert p.files == sorted(p.files)
        # The manifest describes the files rather than being payload.
        assert "ro-crate-metadata.json" not in p.files

    def test_loading_lists_the_same_files(self, tmp_path):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        p.plan.add_step("end", EndStep(title="End"))
        out = p.save(tmp_path / "cap.zip")

        assert ipso.load(out).files == p.files

    def test_is_computed_once(self):
        p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")
        assert p.files is p.files


def test_replacing_a_step_algorithm_updates_the_package(tmp_path):
    """The step owns its algorithm: a replacement replaces it everywhere."""
    import zipfile

    from easul.algorithm import ClassifierAlgorithm
    from easul.tests.example import load_diabetes
    from sklearn.linear_model import LogisticRegression

    from ipso.example import build_diabetes_package

    package = build_diabetes_package()
    package.save(tmp_path / "first.zip", no_version_increment=True)

    dataset = load_diabetes(raw=True, as_classifier=True)
    train, _ = dataset.train_test_split(train_size=0.75)
    replacement = ClassifierAlgorithm(
        title="Replacement",
        model=LogisticRegression(C=0.5, max_iter=5000),
        schema=dataset.schema,
    )
    replacement.fit(train)
    package.plan.steps["assess"].algorithm = replacement
    second = package.save(tmp_path / "second.zip", no_version_increment=True,
                          overwrite=True)

    loaded = ipso.load(second)
    assert loaded.plan.algorithms["assess"].model.C == 0.5
    assert loaded.plan.steps["assess"].algorithm.model.C == 0.5
    assert loaded.plan.visuals["assess"].algorithm.model.C == 0.5
    # Metadata computed from the previous algorithm is dropped, not left stale.
    assert loaded.plan.visuals["assess"].metadata == {}
    assert loaded.plan.visuals["metrics"].metadata == {}

    with zipfile.ZipFile(second) as archive:
        names = archive.namelist()
    assert "steps/assess.json" not in names
    assert not any(name.endswith(".model.json") for name in names)
