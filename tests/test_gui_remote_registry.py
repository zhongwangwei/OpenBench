import ast
import json
from types import SimpleNamespace

import pytest

from openbench.data.registry.schema import ModelProfile, ReferenceDataset, VariableMapping
from tests.conftest import require_qt_widgets


def _ref(name="RemoteRef_LowRes", variable="Runoff"):
    return ReferenceDataset(
        name=name,
        description="remote ref",
        category="Water",
        data_type="grid",
        tim_res="Day",
        data_groupby="Year",
        timezone=0,
        years=[2000, 2001],
        variables={variable: VariableMapping(varname="ro", varunit="mm day-1")},
        grid_res=0.5,
        root_dir="/remote/ref",
    )


def _model(name="RemoteModel"):
    return ModelProfile(
        name=name,
        description="remote model",
        data_type="grid",
        tim_res="Day",
        variables={"Runoff": VariableMapping(varname="mrro", varunit="mm day-1")},
    )


class FakeSSH:
    is_connected = True

    def __init__(self, identity):
        self.identity = identity
        self.calls = []

    def get_active_target_identity(self):
        return self.identity


class FakeController:
    def __init__(self, ssh, settings=None, remote=True):
        self.ssh_manager = ssh
        self._settings = settings or {}
        self._remote = remote

    def is_remote_mode(self):
        return self._remote

    def remote_settings(self):
        return dict(self._settings)


def _snapshot(refs=None, models=None):
    if refs is None:
        refs = [_ref()]
    if models is None:
        models = [_model()]
    return {
        "references": [ref.to_dict() for ref in refs],
        "models": [model.to_dict() for model in models],
    }


def test_local_provider_returns_existing_local_registry(monkeypatch):
    from openbench.data.registry import manager as local_manager
    from openbench.gui import remote_registry

    sentinel = object()
    monkeypatch.setattr(local_manager, "get_registry", lambda: sentinel)

    assert remote_registry.get_registry(SimpleNamespace(is_remote_mode=lambda: False)) is sentinel


def test_remote_snapshot_does_not_call_local_registry_or_write_paths(monkeypatch):
    from openbench.data.registry import manager as local_manager
    from openbench.gui import remote_python, remote_registry

    remote_registry.clear_registry(FakeController(FakeSSH(("direct", "old"))))
    ssh = FakeSSH(("direct", "alice", "login", 22))
    controller = FakeController(
        ssh,
        {
            "python_path": "~/venv/bin/python",
            "conda_env": "ob",
            "openbench_path": "~/OpenBench",
            "openbench_source_path": "~/OpenBench",
        },
    )
    calls = []

    def fake_run(ssh_manager, script, **kwargs):
        calls.append((ssh_manager, script, kwargs))
        return _snapshot()

    monkeypatch.setattr(local_manager, "get_registry", lambda: (_ for _ in ()).throw(AssertionError("local read")))
    monkeypatch.setattr(
        local_manager,
        "get_writable_reference_catalog_path",
        lambda: (_ for _ in ()).throw(AssertionError("local write path")),
    )
    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    registry = remote_registry.get_registry(controller)

    assert registry.list_references()[0].name == "RemoteRef_LowRes"
    assert registry.get_reference("RemoteRef_LowRes").root_dir == "/remote/ref"
    assert registry.references_for_variable("runoff")[0].name == "RemoteRef_LowRes"
    assert registry.get_resolution_variants("RemoteRef") == {"LowRes": registry.get_reference("RemoteRef_LowRes")}
    assert registry.get_model("RemoteModel").variables["Total_Runoff"].varname == "mrro"
    assert calls[0][0] is ssh
    assert calls[0][2] == {"python_path": "~/venv/bin/python", "conda_env": "ob"}
    assert "sys.path.insert" in calls[0][1]
    assert "~/OpenBench/src" in calls[0][1]


def test_remote_snapshot_preserves_deleted_references_on_load_and_refresh(monkeypatch):
    import io
    from contextlib import redirect_stdout

    from openbench.data.registry import manager, overlay_audit
    from openbench.gui import remote_registry

    name = "GIEMS_MC_LowRes"
    modern = "GIEMS-MC_v1.1_LowRes"
    server = SimpleNamespace(
        list_references=lambda: [_ref(modern)], list_models=lambda: [], _deleted_references={name.lower()}
    )
    monkeypatch.setattr(manager, "get_registry", lambda: server)
    monkeypatch.setattr(overlay_audit, "overlay_hints", lambda: [])

    def execute(_controller, script):
        with redirect_stdout(io.StringIO()) as output:
            exec(compile(script, "<remote-snapshot>", "exec"), {})
        return json.loads(output.getvalue())

    monkeypatch.setattr(remote_registry, "_remote_json", execute)
    controller = FakeController(FakeSSH(("direct", "snapshot", 22)))
    registry = remote_registry.get_registry(controller, refresh=True)
    assert registry.get_reference(modern).name == modern
    assert registry.get_reference(name) is None
    assert registry.get_resolution_variants("GIEMS_MC") == {}

    del server._deleted_references  # Older servers have no deletion metadata.
    registry.refresh()
    assert registry.get_reference(name).name == modern
    server._deleted_references = {name.lower()}
    registry.refresh()
    assert registry.get_reference(name) is None
    assert registry.get_resolution_variants(name) == {}


def test_remote_snapshot_collapses_old_colm_profiles():
    from openbench.gui.remote_registry import RemoteRegistrySnapshot

    target = ("direct", "alice", "login", 22)
    payload = _snapshot(models=[_model("CoLM"), _model("CoLM2024")])
    payload["model_aliases"] = {"colm": "colm2024", "mymodel": "colm2024"}
    registry = RemoteRegistrySnapshot(FakeController(FakeSSH(target)), target, payload)
    assert [model.name for model in registry.list_models()] == ["CoLM"]
    assert registry.get_model("CoLM2024") is registry.get_model("CoLM") is registry.get_model("mymodel")


def test_remote_snapshot_never_expands_paths_from_local_environment(monkeypatch):
    from openbench.gui.remote_registry import RemoteRegistrySnapshot

    monkeypatch.setenv("OPENBENCH_REF_ROOT", "/local/ref")
    reference = _ref().to_dict()
    reference["root_dir"] = "${OPENBENCH_REF_ROOT}/Grid/RemoteRef"
    reference["fulllist"] = "$OPENBENCH_REF_ROOT/stations.csv"
    reference["variables"]["Runoff"]["fulllist"] = "$OPENBENCH_REF_ROOT/runoff.csv"

    registry = RemoteRegistrySnapshot(
        FakeController(FakeSSH(("direct", "alice", "login", 22))),
        ("direct", "alice", "login", 22),
        {"references": [reference], "models": []},
    )

    remote_ref = registry.get_reference("RemoteRef_LowRes")
    assert remote_ref is not None
    assert remote_ref.root_dir == "${OPENBENCH_REF_ROOT}/Grid/RemoteRef"
    assert remote_ref.fulllist == "$OPENBENCH_REF_ROOT/stations.csv"
    assert remote_ref.variables["Total_Runoff"].fulllist == "$OPENBENCH_REF_ROOT/runoff.csv"


def test_remote_registry_does_not_import_from_workspace(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    controller = FakeController(
        FakeSSH(("direct", "alice", "login", 22)),
        {"python_path": "/env/bin/python", "openbench_path": "/stale/OpenBench"},
    )
    captured = {}

    def fake_run(_ssh, script, **_kwargs):
        captured["script"] = script
        return _snapshot()

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    remote_registry.get_registry(controller, refresh=True)

    assert "/stale/OpenBench" not in captured["script"]


def test_remote_registry_recovers_source_root_from_detected_src_package(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    controller = FakeController(
        FakeSSH(("direct", "alice", "login", 22)),
        {
            "python_path": "/env/bin/python",
            "openbench_path": "/workspace",
            "openbench_package_path": "/tera/OpenBench/src/openbench",
        },
    )
    captured = {}

    def fake_run(_ssh, script, **_kwargs):
        captured["script"] = script
        return _snapshot()

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    remote_registry.get_registry(controller, refresh=True)

    assert "/tera/OpenBench/src" in captured["script"]


def test_remote_cache_is_bound_to_active_target_identity(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh_a = FakeSSH(("direct", "alice", "login-a", 22))
    ssh_b = FakeSSH(("direct", "alice", "login-b", 22))
    controller_a = FakeController(ssh_a)
    controller_b = FakeController(ssh_b)
    calls = []

    def fake_run(ssh_manager, script, **kwargs):
        calls.append(ssh_manager.identity)
        name = "ARef_LowRes" if ssh_manager is ssh_a else "BRef_LowRes"
        return _snapshot(refs=[_ref(name)])

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    reg_a1 = remote_registry.get_registry(controller_a)
    reg_a2 = remote_registry.get_registry(controller_a)
    reg_b = remote_registry.get_registry(controller_b)

    assert reg_a1 is reg_a2
    assert reg_a1 is not reg_b
    assert [ref.name for ref in reg_a1.list_references()] == ["ARef_LowRes"]
    assert [ref.name for ref in reg_b.list_references()] == ["BRef_LowRes"]
    assert calls == [ssh_a.identity, ssh_b.identity]


def test_remote_cache_is_bound_to_execution_context(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login", 22))
    controller_a = FakeController(
        ssh,
        {
            "python_path": "/envs/a/bin/python",
            "conda_env": "a",
            "openbench_path": "/work/A",
            "openbench_source_path": "/opt/OpenBenchA",
        },
    )
    controller_b = FakeController(
        ssh,
        {
            "python_path": "/envs/b/bin/python",
            "conda_env": "b",
            "openbench_path": "/work/B",
            "openbench_source_path": "/opt/OpenBenchB",
        },
    )
    calls = []

    def fake_run(ssh_manager, script, **kwargs):
        calls.append((ssh_manager.identity, kwargs, script))
        name = "ARef_LowRes" if kwargs["python_path"] == "/envs/a/bin/python" else "BRef_LowRes"
        return _snapshot(refs=[_ref(name)])

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    reg_a1 = remote_registry.get_registry(controller_a)
    reg_a2 = remote_registry.get_registry(controller_a)
    reg_b = remote_registry.get_registry(controller_b)

    assert reg_a1 is reg_a2
    assert reg_a1 is not reg_b
    assert [ref.name for ref in reg_a1.list_references()] == ["ARef_LowRes"]
    assert [ref.name for ref in reg_b.list_references()] == ["BRef_LowRes"]
    assert [call[1] for call in calls] == [
        {"python_path": "/envs/a/bin/python", "conda_env": "a"},
        {"python_path": "/envs/b/bin/python", "conda_env": "b"},
    ]
    assert "/opt/OpenBenchA/src" in calls[0][2]
    assert "/opt/OpenBenchB/src" in calls[1][2]


def test_remote_registry_cache_ignores_workspace_only_changes(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login", 22))
    controller = FakeController(
        ssh,
        {
            "python_path": "/env/bin/python",
            "openbench_path": "/work/A",
            "openbench_source_path": "/src/OpenBench",
        },
    )
    calls = []

    def fake_run(_ssh, _script, **_kwargs):
        calls.append(1)
        return _snapshot()

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    first = remote_registry.get_registry(controller)
    controller._settings["openbench_path"] = "/work/B"
    second = remote_registry.get_registry(controller)

    assert second is first
    assert len(calls) == 1


def test_stale_remote_snapshot_refuses_write_after_execution_context_switch(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login", 22))
    settings = {
        "python_path": "/envs/a/bin/python",
        "conda_env": "a",
        "openbench_path": "/work/A",
        "openbench_source_path": "/opt/OpenBenchA",
    }
    controller = FakeController(ssh, settings)
    calls = []

    def fake_run(ssh_manager, script, **kwargs):
        calls.append(kwargs)
        return _snapshot()

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    registry = remote_registry.get_registry(controller)
    controller._settings = {
        "python_path": "/envs/b/bin/python",
        "conda_env": "b",
        "openbench_path": "/work/B",
        "openbench_source_path": "/opt/OpenBenchB",
    }

    with pytest.raises(RuntimeError, match="target or execution context changed"):
        registry.save_reference("RemoteRef_LowRes", _ref())

    assert calls == [{"python_path": "/envs/a/bin/python", "conda_env": "a"}]


def test_clear_remote_cache_for_target_removes_all_contexts(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login", 22))
    other_ssh = FakeSSH(("direct", "bob", "login", 22))
    calls = []

    def fake_run(ssh_manager, script, **kwargs):
        calls.append((ssh_manager.identity, kwargs))
        return _snapshot(refs=[_ref(f"Ref{len(calls)}_LowRes")])

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)
    remote_registry.get_registry(FakeController(ssh, {"python_path": "/a", "openbench_path": "/oa"}))
    remote_registry.get_registry(FakeController(ssh, {"python_path": "/b", "openbench_path": "/ob"}))
    other = remote_registry.get_registry(FakeController(other_ssh, {"python_path": "/c", "openbench_path": "/oc"}))

    remote_registry.clear_remote_cache_for_target(ssh)

    remote_registry.get_registry(FakeController(ssh, {"python_path": "/a", "openbench_path": "/oa"}))
    other_again = remote_registry.get_registry(
        FakeController(other_ssh, {"python_path": "/c", "openbench_path": "/oc"})
    )
    assert other_again is other
    assert len(calls) == 4


def test_remote_registry_rejects_manager_when_controller_is_not_remote_storage():
    from openbench.gui import remote_registry

    controller = FakeController(FakeSSH(("direct", "alice", "login", 22)))
    controller.storage = object()

    with pytest.raises(RuntimeError, match="connected SSH manager"):
        remote_registry.get_registry(controller, refresh=True)


def test_remote_save_delete_execute_on_remote_and_refresh_same_snapshot(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login", 22))
    controller = FakeController(ssh)
    scripts = []
    snapshots = [
        _snapshot(refs=[_ref("Before_LowRes")], models=[_model("BeforeModel")]),
        {"ok": True},
        _snapshot(refs=[_ref("AfterSave_LowRes")], models=[_model("BeforeModel")]),
        {"ok": True},
        _snapshot(refs=[], models=[_model("BeforeModel")]),
        {"ok": True},
        _snapshot(refs=[], models=[_model("AfterModel")]),
        {"ok": True},
        _snapshot(refs=[], models=[]),
    ]

    def fake_run(ssh_manager, script, **kwargs):
        scripts.append(script)
        return snapshots.pop(0)

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    registry = remote_registry.get_registry(controller)
    assert [ref.name for ref in registry.list_references()] == ["Before_LowRes"]

    registry.save_reference("AfterSave_LowRes", _ref("AfterSave_LowRes"))
    assert [ref.name for ref in registry.list_references()] == ["AfterSave_LowRes"]

    registry.delete_reference("AfterSave_LowRes")
    assert registry.list_references() == []

    registry.save_model("AfterModel", _model("AfterModel"))
    assert [model.name for model in registry.list_models()] == ["AfterModel"]

    registry.delete_model("AfterModel")
    assert registry.list_models() == []

    joined = "\n".join(scripts)
    assert "registry.save_reference" in joined
    assert "registry.delete_reference" in joined
    assert "registry.save_model" in joined
    assert "registry.delete_model" in joined
    assert remote_registry.get_registry(controller) is registry


def test_stale_remote_snapshot_refuses_write_after_target_switch(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login-a", 22))
    controller = FakeController(ssh)
    calls = []

    def fake_run(ssh_manager, script, **kwargs):
        calls.append(script)
        return _snapshot()

    monkeypatch.setattr(remote_python, "run_remote_python_json", fake_run)

    registry = remote_registry.get_registry(controller)
    ssh.identity = ("direct", "alice", "login-b", 22)

    with pytest.raises(RuntimeError, match="target or execution context changed"):
        registry.save_reference("RemoteRef_LowRes", _ref())

    assert len(calls) == 1


def test_stale_remote_snapshot_refuses_reads_after_target_switch(monkeypatch):
    from openbench.gui import remote_python, remote_registry

    remote_registry._REMOTE_CACHE.clear()
    ssh = FakeSSH(("direct", "alice", "login-a", 22))
    controller = FakeController(ssh)
    monkeypatch.setattr(remote_python, "run_remote_python_json", lambda *args, **kwargs: _snapshot())

    registry = remote_registry.get_registry(controller)
    ssh.identity = ("direct", "alice", "login-b", 22)

    readers = [
        lambda: registry.list_references(),
        lambda: registry.get_reference("RemoteRef_LowRes"),
        lambda: registry.get_resolution_variants("RemoteRef"),
        lambda: registry.references_for_variable("Runoff"),
        lambda: registry.list_models(),
        lambda: registry.get_model("RemoteModel"),
    ]
    for read in readers:
        with pytest.raises(RuntimeError, match="target or execution context changed"):
            read()


def test_remote_crud_payload_is_a_mapping():
    from openbench.gui.remote_registry import _remote_crud_script

    script = _remote_crud_script("save_model", "RemoteModel", _model().to_dict())
    tree = ast.parse(script)
    payload_assign = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "payload" for target in node.targets)
    )
    encoded = ast.literal_eval(payload_assign.value.args[0])

    assert isinstance(json.loads(encoded), dict)
    compile(script, "<remote-registry-crud>", "exec")


def test_remote_pages_select_remote_registry_without_local_fallback(monkeypatch):
    require_qt_widgets()
    from openbench.gui import remote_registry
    from openbench.gui.pages import page_ref_data, page_registry, page_sim_data

    sentinel = SimpleNamespace(
        list_models=lambda: [_model()],
        list_references=lambda: [_ref()],
        get_model=lambda name: _model(name),
    )
    controller = SimpleNamespace(is_remote_mode=lambda: True)
    monkeypatch.setattr(remote_registry, "get_registry", lambda current: sentinel)
    monkeypatch.setattr(
        page_registry,
        "_get_registry",
        lambda: (_ for _ in ()).throw(AssertionError("local registry fallback")),
    )

    registry_page = SimpleNamespace(controller=controller)
    ref_page = SimpleNamespace(controller=controller)
    sim_page = SimpleNamespace(controller=controller)

    assert page_registry.PageRegistry._registry(registry_page) is sentinel
    assert page_ref_data.PageRefData._registry(ref_page) is sentinel
    assert page_sim_data.PageSimData._registry_model_names(sim_page) == ["RemoteModel"]
    assert page_sim_data.PageSimData._registry_model_variables(sim_page, "RemoteModel") == ["Runoff"]


def test_remote_ref_page_preserves_saved_config_when_registry_is_offline(monkeypatch):
    require_qt_widgets()
    from openbench.gui.pages.page_ref_data import PageRefData
    from openbench.remote.storage import RemoteStorage
    from tests.gui_fakes import FakeLineEdit

    class Controller:
        def __init__(self):
            self.config = {
                "evaluation_items": {"Runoff": True},
                "ref_data": {
                    "general": {"Runoff_ref_source": "RemoteRef"},
                    "source_configs": {
                        "Runoff::RemoteRef": {
                            "general": {"root_dir": "/remote/ref"},
                            "varname": "remote_runoff",
                        }
                    },
                },
            }
            self.storage = RemoteStorage("/remote/project", SimpleNamespace())
            self.ssh_manager = None

        def is_remote_mode(self):
            return True

        def update_section(self, section, data):
            self.config[section] = data

        def sync_namelists(self):
            pass

    class Label:
        def setText(self, text):
            self.text = text

    page = PageRefData.__new__(PageRefData)
    page.controller = Controller()
    page.registry_label = Label()
    page.data_root_input = FakeLineEdit("")
    page._source_configs = {}
    page._var_combos = {}
    page._var_advanced_fields = {}
    page._rebuild_variable_groups = lambda: None
    monkeypatch.setattr(
        "openbench.data.registry.manager.get_registry",
        lambda: (_ for _ in ()).throw(AssertionError("local registry read")),
    )

    PageRefData.load_from_config(page)

    saved = page.controller.config["ref_data"]["source_configs"]["Runoff::RemoteRef"]
    assert saved["general"]["root_dir"] == "/remote/ref"
    assert saved["varname"] == "remote_runoff"
    assert "unavailable" in page.registry_label.text


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_remote_reference_statuses_are_batched_and_stay_on_target(monkeypatch, legacy, custom):
    import io
    from contextlib import redirect_stdout

    from openbench.data import path_guidance
    from openbench.data.registry import manager
    from openbench.gui import remote_python, remote_registry

    ssh = FakeSSH(("direct", "preview", 22))
    controller = FakeController(ssh, {"python_path": "/opt/ob/bin/python"})
    registry = remote_registry.RemoteRegistrySnapshot(
        controller, ssh.identity, _snapshot(), cache_key=remote_registry._cache_key(controller, ssh)
    )
    requests = []
    variables = ["Latent_Heat", "Precipitation"]
    root = "/remote/user's directory"
    overrides = {"Rain": {"root_dir": "/remote/override"}}
    expected = {"Latent_Heat": {"Flux": "Partial + Zenodo"}, "Precipitation": {"Rain": "Local"}}
    target_registry = object()
    monkeypatch.setattr(manager, "get_registry", lambda: target_registry)

    options = (
        {"zenodo": {"Rain": {"variables": {"Precipitation": {"concept_doi": "10.5281/zenodo.1234"}}}}} if custom else {}
    )

    def preview(target, *, zenodo=None, **kwargs):
        assert zenodo == options.get("zenodo")
        assert target is target_registry
        assert kwargs == dict(variables=variables, years=[2000, 2002], data_root=root, overrides=overrides)
        return expected

    def execute(target, script, **kwargs):
        assert target is ssh and kwargs["python_path"] == "/opt/ob/bin/python"
        requests.append(script)
        with redirect_stdout(io.StringIO()) as output:
            exec(compile(script, "<reference-preview>", "exec"), {})
        return json.loads(output.getvalue())

    monkeypatch.setattr(remote_python, "run_remote_python_json", execute)
    if legacy and custom:
        monkeypatch.setattr(path_guidance, "reference_statuses", lambda *a, **k: pytest.fail("incompatible server"))
    elif legacy:
        monkeypatch.delattr(path_guidance, "reference_statuses")
    else:
        monkeypatch.setattr(path_guidance, "reference_statuses", preview)

    result = registry.reference_statuses(variables, (2000, 2002), data_root=root, overrides=overrides, **options)
    assert result == (None if legacy else expected)
    assert len(requests) == 1
    ssh.identity = ("direct", "other-target", 22)
    with pytest.raises(RuntimeError, match="target or execution context changed"):
        registry.reference_statuses(variables, (2000, 2002))
    assert len(requests) == 1


def test_remote_reference_preview_propagates_transitive_import_failure(monkeypatch):
    import importlib

    from openbench.gui import remote_registry

    ssh = FakeSSH(("direct", "preview", 22))
    controller = FakeController(ssh, {})
    registry = remote_registry.RemoteRegistrySnapshot(controller, ssh.identity, _snapshot())

    def execute(_controller, script):
        def unavailable(name):
            assert name == "openbench.data.path_guidance"
            raise ModuleNotFoundError("missing runtime dependency", name="yaml")

        with monkeypatch.context() as patch:
            patch.setattr(importlib, "import_module", unavailable)
            exec(compile(script, "<remote-preview>", "exec"), {})

    monkeypatch.setattr(remote_registry, "_remote_json", execute)
    with pytest.raises(ModuleNotFoundError, match="missing runtime dependency"):
        registry.reference_statuses(["Precipitation"], (2000, 2002))


def test_remote_registry_exact_lookup_and_sibling_deleted_aliases():
    from openbench.gui import remote_registry

    ssh = FakeSSH(("direct", "preview", 22))
    controller = FakeController(ssh, {})
    modern = _ref("GIEMS-MC_v1.1_LowRes")
    snap = remote_registry.RemoteRegistrySnapshot(controller, ssh.identity, _snapshot(refs=[modern]))
    assert snap.get_reference("GIEMS_MC_LowRes") is not None
    assert snap.get_reference("GIEMS_MC_LowRes", resolve_retired_alias=False) is None

    payload = _snapshot(refs=[modern])
    payload["deleted_references"] = ["GIEMS_MC_LowRes"]
    deleted_snap = remote_registry.RemoteRegistrySnapshot(controller, ssh.identity, payload)
    for spelling in ("GIEMS_MC_LowRes", "GIEMS_MC", "GIEMS-MC", "GIEMS-MC_LowRes"):
        assert deleted_snap.get_reference(spelling) is None
    assert deleted_snap.get_reference("GIEMS-MC_v1.1_LowRes") is not None
    assert snap.get_reference("GIEMS_MC_LowRes", "Month", 0.25, resolve_retired_alias=False) is None
