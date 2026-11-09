"""Package.visualise / Package.simulate — thin wrappers over easul.notebook."""

import warnings

import pytest
from easul.plan import Plan
from easul.step import StartStep, EndStep
from easul.visual.render import PlainRenderer

import ipso


class _Recorder(PlainRenderer):
    """PlainRenderer that records what it was asked to render."""

    def __init__(self):
        super().__init__()
        self.created = []

    def create(self, *args, **kwargs):
        self.created.append((args, kwargs))
        return super().create(*args, **kwargs)


@pytest.fixture
def package():
    package = ipso.new("demo", description="Demonstration package")
    plan = Plan(title="demo")
    plan.add_step("end", EndStep(title="End"))
    plan.add_step("start", StartStep(title="Start", next_step=plan.get_step("end")))
    package.plan = plan
    return package


class TestSimulate:
    def test_without_step_returns_the_journey(self, package):
        steps, states = package.simulate(data={})
        assert {"start", "end"} <= {step["name"] for step in steps}

    def test_with_step_simulates_that_step(self, package):
        with pytest.raises(ValueError, match="has no outcome"):
            package.simulate(step="nowhere", data={}, renderer=_Recorder())


class TestSimulateJupyterCheck:
    def test_without_step_does_not_warn(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            package.simulate(data={})
        assert not caught

    def test_with_step_warns_outside_jupyter(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="has no outcome"):
                package.simulate(step="nowhere", data={})
        assert any("Jupyter" in str(w.message) for w in caught)

    def test_with_step_is_quiet_inside_jupyter(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="has no outcome"):
                package.simulate(step="nowhere", data={})
        assert not [w for w in caught if "Jupyter" in str(w.message)]

    def test_with_step_as_data_does_not_warn(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="has no outcome"):
                package.simulate(step="nowhere", data={}, as_data=True)
        assert not [w for w in caught if "Jupyter" in str(w.message)]

    def test_with_step_quiet_when_renderer_given(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="has no outcome"):
                package.simulate(step="nowhere", data={}, renderer=_Recorder())
        assert not [w for w in caught if "Jupyter" in str(w.message)]


class TestVisualise:
    def test_without_step_renders_the_plan(self, package):
        renderer = _Recorder()
        package.visualise(use_external=True, renderer=renderer)
        assert renderer.created  # the plan was rendered through the renderer

    def test_with_step_renders_that_step(self, package):
        with pytest.raises(ValueError, match="does not exist"):
            package.visualise(step="nowhere", data={}, renderer=_Recorder())


class TestMmdcCheck:
    def test_available_when_on_path(self, monkeypatch):
        monkeypatch.setattr("ipso.environment.shutil.which", lambda name: "/usr/bin/mmdc")
        assert ipso.mmdc_available() is True

    def test_unavailable_when_not_on_path(self, monkeypatch):
        monkeypatch.setattr("ipso.environment.shutil.which", lambda name: None)
        assert ipso.mmdc_available() is False

    def test_visualise_warns_when_mmdc_missing(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.shutil.which", lambda name: None)
        monkeypatch.setattr("os.system", lambda command: 0)  # don't shell out
        with pytest.warns(UserWarning, match="mmdc"):
            package.visualise(renderer=_Recorder())

    def test_visualise_does_not_warn_for_the_web_chart(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.shutil.which", lambda name: None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            package.visualise(use_external=True, renderer=_Recorder())
        assert not [w for w in caught if issubclass(w.category, UserWarning)]


class TestJupyterCheck:
    def test_in_jupyter_is_false_without_a_shell(self):
        assert ipso.in_jupyter() is False

    def test_visualise_warns_outside_jupyter(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: False)
        monkeypatch.setattr("ipso.environment.mmdc_available", lambda: True)
        monkeypatch.setattr("os.system", lambda command: 0)
        with pytest.warns(UserWarning, match="Jupyter"):
            package.visualise()

    def test_visualise_is_quiet_inside_jupyter(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: True)
        monkeypatch.setattr("ipso.environment.mmdc_available", lambda: True)
        monkeypatch.setattr("os.system", lambda command: 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            package.visualise()
        assert not [w for w in caught if "Jupyter" in str(w.message)]

    def test_visualise_is_quiet_when_a_renderer_is_given(self, monkeypatch, package):
        monkeypatch.setattr("ipso.environment.in_jupyter", lambda: False)
        monkeypatch.setattr("ipso.environment.mmdc_available", lambda: True)
        monkeypatch.setattr("os.system", lambda command: 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            package.visualise(renderer=_Recorder())
        assert not caught
