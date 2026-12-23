"""Indexed routing outputs need station mapping, never a station CSV scan."""

import pytest
import xarray as xr

from openbench.cli.sim import _grid_label
from openbench.data.registry.scanner import detect_open_data_type
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_mesh_nodes import nodes
from tests.test_native_ids import _field


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
@pytest.mark.parametrize("dim,key", [("reach", "link"), ("nEdges", "edgeID"), ("reservoir", "resv_GRAND_ID")])
def test_indexed_grid_without_coordinates(tmp_path, dim, key, mode):
    raw = _field(2001, [1, 2], dim).drop_vars(["lat", "lon"]).rename(link=key)
    assert detect_open_data_type(raw, xarray=True) == "grid"
    raw.to_netcdf(tmp_path / "flow_2001.nc")
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert (case.data_type, case.grid_res, case.variables) == ("grid", None, ["flow"])
    assert case.native_id_fields == {"flow": [key]}
    assert _grid_label(case, "°") == "native IDs"


@pytest.mark.parametrize("dim", ["station", "site", "gauges", "points"])
def test_link_alone_does_not_make_a_routing_grid(dim):
    assert detect_open_data_type(_field(2001, [1, 2], dim), xarray=True) == "stn"


def test_id_must_be_on_the_same_axis():
    ds = _field(2001, [1, 2]).drop_vars(["lat", "lon", "link"])
    ds["link"] = ("river", [1, 2])
    assert detect_open_data_type(ds, xarray=True) == "stn"


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
@pytest.mark.parametrize("mixed", [False, True])
def test_edge_scan(tmp_path, mode, mixed):
    data = nodes("nEdges", ("latEdge", "lonEdge")).rename(nodeID="indexToEdgeID")
    data.T_2M.attrs["location"] = "edge"
    if mixed:
        data = xr.merge([data, nodes().rename(T_2M="node_temp").drop_vars("valid")])
    data.to_netcdf(tmp_path / "icon_20010101.nc")
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert sorted(case.variables) == (["T_2M", "node_temp"] if mixed else ["T_2M"])
    assert _grid_label(case, "°") == ("unstructured nodes and edges" if mixed else "unstructured edges")


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_reach_snapshots_keep_domain_and_use_valid_time(tmp_path, mode):
    for hour in (0, 1):
        ds = xr.Dataset(
            {
                "streamflow": ("feature_id", [1.0, 2.0], {"units": "m3 s-1"}),
                "order": ("feature_id", [3, 4]),
                "elevation": ("feature_id", [8.0, 9.0]),
            },
            coords={
                "feature_id": ("feature_id", [101, 102], {"cf_role": "timeseries_id"}),
                "time": ("time", [hour], {"units": "hours since 2012-02-29"}),
                "reference_time": ("reference_time", [0], {"units": "hours since 2008-01-01"}),
                "longitude": ("feature_id", [-66.0, -67.0]),
                "latitude": ("feature_id", [18.0, 18.5]),
            },
        )
        assert detect_open_data_type(ds, xarray=True) == "grid"
        ds.to_netcdf(tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1")
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert _grid_label(case, "°") == "native IDs"
    assert (case.data_type, case.grid_res, case.variables) == ("grid", None, ["streamflow"])
    assert case.model != "WRF-Hydro"
    assert (case.prefix, case.suffix) == ("", ".CHRTOUT_DOMAIN1")
    assert (case.tim_res, case.data_groupby) == ("Hour", "Day")


@pytest.mark.parametrize("count,role", [(2, "timeseries_id"), (1, "")])
def test_reach_snapshot_needs_a_unique_time_and_cf_role(count, role):
    ds = xr.Dataset(
        {"streamflow": ("feature_id", [2.0, 4.0])},
        coords={"time": list(range(count)), "feature_id": ("feature_id", [101, 102], {"cf_role": role})},
    )
    assert detect_open_data_type(ds, xarray=True) == "stn"


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_channel_model_uses_header_and_preserves_manual_choice(tmp_path, mode):
    from openbench.cli.sim import _simulation_yaml
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.loader import _build_simulation
    from openbench.data.registry.manager import get_registry
    from tests.test_native_ids import _reach_snapshot

    for hour in (0, 1):
        ds = _reach_snapshot(hour)
        ds.attrs["TITLE"] = "OUTPUT FROM WRF-Hydro v5.3.0-alpha1"
        ds.to_netcdf(tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1")
    scanned = scan_simulation_roots([tmp_path], **mode)
    (case,) = scanned.cases
    assert case.model == "WRF-Hydro"
    assert scan_simulation_roots([tmp_path], model_name="Other", **mode).cases[0].model == "Other"
    profile = get_registry().get_model(case.model)
    (entry,) = _build_simulation(_simulation_yaml(scanned)["simulation"]).values()
    layout = simulation_file_layout(entry, profile, "Streamflow")
    assert layout["profile_var"].varname == "streamflow"
    assert layout["time_position"] == "instant"
    assert "station_mapping" in layout["routing_error"]
    entry.variables = {
        "Streamflow": {"varname": "streamflow", "station_mapping": {"file": "ids.csv", "id_var": "feature_id"}}
    }
    assert not simulation_file_layout(entry, profile, "Streamflow")["routing_error"]


@pytest.mark.parametrize("method", ["csv", "shared", "later"])
def test_init_prompts_for_verified_assignment_only_after_selection(tmp_path, monkeypatch, method, capsys):
    from types import SimpleNamespace

    from openbench.cli.init_cmd import _scan_simulation_config
    from openbench.config.loader import _build_simulation
    from tests.test_native_ids import _reach_snapshot

    for hour in (0, 1):
        field = _reach_snapshot(hour).assign_attrs(TITLE="OUTPUT FROM WRF-Hydro")
        field.to_netcdf(tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1")
    table = tmp_path / "站点.csv"
    table.write_text("reference,ID,native_id\nRiver,001,901\n")
    ref = SimpleNamespace(name="River", data_type="stn", station_matching=SimpleNamespace(dataset_file="gauges.nc"))
    answers = iter([method, '"站点.csv"' if method == "csv" else "verified_id"])
    monkeypatch.setattr("openbench.cli.init_cmd._wizard_confirm", lambda *args, **kw: True)
    monkeypatch.setattr("openbench.cli.init_cmd._wizard_prompt", lambda *args, **kw: next(answers))
    selected = _scan_simulation_config(
        [str(tmp_path)],
        model_name="auto",
        output_path=tmp_path / "openbench.yaml",
        variables=["Streamflow"],
        selected_refs={"Streamflow": [ref]},
        case_depth=5,
        case_pattern=None,
        exclude=(),
        climatology="auto",
    )
    (entry,) = _build_simulation(selected).values()
    assert "feature_id" in capsys.readouterr().out
    spec = (entry.variables or {}).get("Streamflow", {}).get("station_mapping")
    if method == "later":
        assert spec is None
    elif method == "csv":
        assert spec == {"id_var": "feature_id", "file": table.name}
    else:
        assert spec == {"id_var": "feature_id", "reference_id_var": "verified_id"}


def test_inherit_only_unambiguous_native_field(tmp_path):
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.schema import SimulationEntry
    from openbench.data.registry.manager import get_registry

    for model, variable, expected in (("WRF-Hydro", "Streamflow", "streamflow"), ("CoLM", "Dam_Inflow", None)):
        spec = {"id_var": "feature_id", "file": "sites.csv"}
        entry = SimulationEntry(model, str(tmp_path), variables={variable: {"station_mapping": spec}})
        layout = simulation_file_layout(entry, get_registry().get_model(model), variable, inspect_files=False)
        assert layout["inline_vars"].get("varname") == expected
        assert "varname" not in entry.variables[variable]


def test_fallback_probe_preserves_native_file_suffix(tmp_path):
    from openbench.config.adapter import _resolve_varname
    from openbench.data.registry.schema import FallbackVar, VariableMapping
    from tests.test_native_ids import _reach_snapshot

    _reach_snapshot(0).to_netcdf(tmp_path / "201202290000.CHRTOUT_DOMAIN1")
    var = VariableMapping("flow", "m3 s-1", fallbacks=[FallbackVar("streamflow")])
    assert _resolve_varname(var, str(tmp_path), suffix=".CHRTOUT_DOMAIN1")[0] == "streamflow"


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
@pytest.mark.parametrize("with_history", [False, True])
def test_mixed_routing_ids_belong_only_to_reservoir_fields(tmp_path, mode, with_history):
    from tests.test_sim_scanner import _write_grid_nc

    if with_history:
        _write_grid_nc(tmp_path / "test_hist_2000.nc", "f_fsen")
    path = tmp_path / "test_hist_unitcat_setgrid_2000.nc"
    _write_grid_nc(path, "f_discharge")
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds["resv_GRAND_ID"] = ("reservoir", [10, 20])
    ds["qresv_in"] = (("time", "reservoir"), [[1.0, 2.0]] * 12)
    ds.to_netcdf(path)
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM", **mode).cases
    assert case.native_id_fields == {"qresv_in": ["resv_GRAND_ID"]}
    assert case.grid_res == 0.5


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_route_link_is_a_mapping_candidate_not_a_simulated_field(tmp_path, mode, capsys):
    from openbench.cli.sim import _show_native_streams, _simulation_yaml
    from tests.test_native_ids import _reach_snapshot

    for hour in (0, 1):
        _reach_snapshot(hour).assign_attrs(TITLE="OUTPUT FROM WRF-Hydro").to_netcdf(
            tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1"
        )
    table = xr.Dataset({"link": ("feature_id", [901]), "gages": ("feature_id", ["001"])})
    table.to_netcdf(tmp_path / "RouteLink_PRVI.nc")
    scan = scan_simulation_roots([tmp_path], **mode)
    (case,) = scan.cases
    assert case.model == "WRF-Hydro" and case.variables == ["streamflow"]
    assert case.tim_res == "Hour" and not case.unresolved
    assert case.provenance["routelink"] == "RouteLink_PRVI.nc"
    _show_native_streams(case)
    assert "RouteLink_PRVI.nc" in capsys.readouterr().out
    assert "station_mapping" not in str(_simulation_yaml(scan))
    table.to_netcdf(tmp_path / "RouteLink_2.nc")
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert "routelink" not in case.provenance
    assert not case.unresolved and case.variables == ["streamflow"]


@pytest.mark.parametrize("reference, default", [("USGS_PR_Hourly", "routelink"), ("Other", "later")])
def test_init_offers_unique_route_link_for_one_station_reference(tmp_path, monkeypatch, reference, default):
    from types import SimpleNamespace

    from openbench.cli.init_cmd import _choose_native_mapping
    from openbench.data.registry.manager import get_registry
    from tests.test_native_ids import _reach_snapshot

    _reach_snapshot(0).assign_attrs(TITLE="OUTPUT FROM WRF-Hydro").to_netcdf(tmp_path / "201202290000.CHRTOUT_DOMAIN1")
    table = xr.Dataset({"link": ("feature_id", [901]), "gages": ("feature_id", ["001"])})
    table.to_netcdf(tmp_path / "RouteLink.nc")
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    prompts = []

    def answer(text, **kw):
        prompts.append(kw["default"])
        return kw["default"]

    monkeypatch.setattr("openbench.cli.init_cmd._wizard_prompt", answer)
    ref = SimpleNamespace(name=reference, data_type="stn")
    _choose_native_mapping(case, "Streamflow", [ref], get_registry().get_model(case.model))
    assert prompts[0] == default
    mapping = case.variable_overrides.get("Streamflow", {}).get("station_mapping")
    if reference == "USGS_PR_Hourly":
        assert mapping == {"id_var": "feature_id", "file": "RouteLink.nc"}
    else:
        assert not mapping
