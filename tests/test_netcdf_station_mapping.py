"""Explicit joins of shared NetCDF identifiers must agree in check and run."""

import numpy as np
import pytest
import xarray as xr
import yaml
from click.testing import CliRunner

from openbench.cli.check import _simulation_findings, reference_data_findings
from openbench.cli.main import cli
from openbench.config import adapter, loader
from openbench.config.resolver import resolve_all_references
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig, SimulationEntry
from openbench.data.registry.manager import RegistryManager

SOURCE = "OpenBench_ResOpsUS_Inflow_Daily"
ITEM = "Dam_Inflow"
SPEC = {"id_var": "resv_GRAND_ID", "reference_id_var": "resops_grand_id"}


def _write_sim(folder, year, ids):
    xr.Dataset(
        {"qresv_in": (("time", "reservoir"), [[1.0, 2.0]], {"units": "m3 s-1"}), "resv_GRAND_ID": ("reservoir", ids)},
        coords={"time": ("time", [0], {"units": f"days since {year}-01-01"})},
    ).to_netcdf(folder / f"q_{year}.nc")


@pytest.fixture
def joined(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    obs = tmp_path / "Station/Anth/Dam/ResOpsUS"
    obs.mkdir(parents=True)
    path = obs / "OpenBench_ResOpsUS_Daily_dist.nc"
    ds = xr.Dataset(
        {
            "station_id": ("station", ["001", "002", "003", "004"]),
            "resops_grand_id": ("station", [11.0, 12.0, 13.0, np.nan]),
            "resops_grand_match_status": ("station", ["matched", "rejected", "matched", "unconfigured"]),
        }
    )
    ds.to_netcdf(path)
    _write_sim(tmp_path, 2001, [12, 11])
    _write_sim(tmp_path, 2002, [11, 12])
    cfg = OpenBenchConfig(
        ProjectConfig("sites", str(tmp_path / "out"), [2001, 2002], tim_res="Day"),
        EvaluationConfig([ITEM]),
        ReferenceConfig(sources={ITEM: SOURCE}),
        {
            "sim": SimulationEntry(
                "CoLM",
                str(tmp_path),
                prefix="q_",
                data_groupby="Year",
                variables={ITEM: {"varname": "qresv_in", "station_mapping": SPEC}},
            )
        },
    )
    registry = RegistryManager(user_dir=tmp_path / "registry")

    def read():
        refs = resolve_all_references(cfg, registry, strict=False)
        layout = adapter.simulation_file_layout(cfg.simulation["sim"], None, ITEM)
        return adapter.station_mapping_for_references(cfg, refs, ITEM, layout)

    def check():
        return _simulation_findings(cfg, registry, comparison_only=False, mode="deep")["sim"]

    return read, check, ds, path


def test_exact_join_uses_verified_ids_and_checks_later_files(joined, tmp_path):
    read, check, ds, path = joined
    assert read() == {"id_var": "resv_GRAND_ID", "by_reference": {SOURCE: {"001": "11"}}}
    assert check()["errors"] == []
    assert "1/4" in str(check()["info"])
    assert "upstream reservoir releases" in str(check()["warnings"])
    _write_sim(tmp_path, 2002, [12, 13])
    assert "missing native ID 11" in str(check()["errors"])


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("status", "resops_grand_match_status"),
        ("axis", "dimension"),
        ("duplicate", "duplicate"),
        ("fraction", "integer"),
        ("none", "no shared"),
        ("station", "Duplicate station"),
    ],
)
def test_invalid_reference_is_a_finding(joined, bad, reason):
    _, check, ds, path = joined
    if bad == "status":
        ds = ds.drop_vars("resops_grand_match_status")
    elif bad == "axis":
        ds["resops_grand_id"] = ("other", [11, 12, 13, 14])
    elif bad == "station":
        ds["station_id"] = ("station", ["A", "B", "A", "D"])
    else:
        ds["resops_grand_id"][0] = {"duplicate": 13.0, "fraction": 11.5, "none": 99.0}[bad]
    ds.to_netcdf(path)
    assert reason in str(check()["errors"])


def test_mapping_schema_requires_one_source():
    def validate(spec):
        loader._validated_variables_mapping({ITEM: {"station_mapping": spec}}, "simulation.case.variables")

    validate(SPEC)
    for bad in (
        {**SPEC, "file": "ids.csv"},
        {"reference_id_var": "shared"},
        {"id_var": "native"},
        {**SPEC, "reference_id_var": " "},
    ):
        with pytest.raises(loader.ConfigError, match="station_mapping"):
            validate(bad)


def test_generic_text_ids_single_file_and_cf_station_id(tmp_path):
    from openbench.data.native_ids import match_netcdf_ids
    from openbench.data.registry.schema import StationMatchingConfig

    xr.Dataset(
        {
            "station_id": ("station", ["A", "B", "C"], {"cf_role": "timeseries_id"}),
            "outlet": ("station", ["007", "7", "99"]),
        },
        coords={"station": [1, 2, 3]},
    ).to_netcdf(tmp_path / "gauges.nc")
    xr.Dataset({"flow": (("time", "reach"), [[0.0, 1.0]]), "link": ("reach", ["7", "007"])}).to_netcdf(
        tmp_path / "flow.nc"
    )
    layout = {
        "inline_vars": {"station_mapping": {"id_var": "link", "reference_id_var": "outlet"}, "varname": "flow"},
        "dir": str(tmp_path),
        "prefix": "flow",
        "suffix": "",
        "prefix_fallback": None,
        "data_groupby": "Single",
    }
    sources = {"gauges": (tmp_path, StationMatchingConfig(dataset_file="gauges.nc"))}
    assert match_netcdf_ids(layout, [2010], "Streamflow", sources, None)["by_reference"] == {
        "gauges": {"A": "007", "B": "7"}
    }


def test_bad_simulation_id_or_missing_source_reports_reason(joined, tmp_path):
    _, check, _, path = joined
    _write_sim(tmp_path, 2001, [11, 11])
    assert "duplicate native ID" in str(check()["errors"])
    _write_sim(tmp_path, 2001, [11, 12])
    path.unlink()
    assert "OpenBench_ResOpsUS_Daily_full.nc" in str(check()["errors"])


@pytest.mark.parametrize("args", [("check",), ("check", "--deep"), ("run", "--dry-run")])
def test_planned_station_download_defers_only_reference_join(tmp_path, monkeypatch, args):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "Reference"))
    pin = dict(record_id=111, filename="OpenBench_ResOpsUS_Daily_full.nc", size=1, sha256="1" * 64)
    config = tmp_path / "cfg.yaml"
    case = dict(
        model="CoLM",
        root_dir=str(tmp_path),
        prefix="q_",
        data_groupby="Year",
        tim_res="Day",
        variables={ITEM: {"varname": "qresv_in", "station_mapping": SPEC}},
    )
    project = dict(name="flow", output_dir=str(tmp_path / "out"), years=[2001, 2001], tim_res="Day")
    config.write_text(
        yaml.safe_dump(
            dict(
                project=project,
                evaluation={"variables": [ITEM]},
                reference={ITEM: SOURCE, "zenodo": {SOURCE: pin}},
                simulation={"case": case},
            )
        )
    )
    _write_sim(tmp_path, 2001, [11, 12])
    result = CliRunner().invoke(cli, [*args, str(config)])
    assert result.exit_code == 0, result.output
    assert "Zenodo download: 1 file" in result.output
    if args[0] == "check":
        assert "station IDs will be matched after download" in result.output
    assert not list(tmp_path.rglob(pin["filename"]))
    _write_sim(tmp_path, 2001, [11, 11])
    result = CliRunner().invoke(cli, [*args, str(config)])
    assert result.exit_code != 0 and "duplicate native ID" in result.output, result.output


def test_station_path_only_check_does_not_open_the_distribution(tmp_path):
    ref = RegistryManager(user_dir=tmp_path / "registry").get_reference("OpenBench_Streamflow_Lite_Daily")
    args = ref, ref.variables["Streamflow"], str(tmp_path), str(tmp_path)
    assert reference_data_findings(*args, check_station_fields=False)[0]
    (tmp_path / ref.station_matching.dataset_file).touch()
    assert not reference_data_findings(*args, check_station_fields=False)[0]
    assert reference_data_findings(*args)[0]


def _routelink(path, ids=(102, 101, 103), gauges=(" 001", "    ", "1"), axis="feature_id"):
    import netCDF4 as nc

    with nc.Dataset(path, "w") as ds:
        ds.createDimension("feature_id", len(ids))
        ds.createDimension("IDLength", 15)
        if axis != "feature_id":
            ds.createDimension(axis, len(ids))
        ds.createVariable("link", "i4", ("feature_id",))[:] = ids
        ds.createVariable("gages", "S1", (axis, "IDLength"))[:] = (
            np.array(gauges, dtype="S15").view("S1").reshape(-1, 15)
        )


def test_routelink_joins_exact_gages_and_checks_simulation(tmp_path, monkeypatch):
    from openbench.config.zenodo import _download_identity
    from openbench.data.native_ids import read_mapping

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    obs = tmp_path / "Station/Water/StreamFlow/Hourly"
    obs.mkdir(parents=True)
    path = obs / "OpenBench_Streamflow_Hourly_full.nc"
    source = "OpenBench_Streamflow_Hourly"
    xr.Dataset(coords={"station": ["001", "2"]}).to_netcdf(path)
    route = tmp_path / "RouteLink_PRVI.nc"
    _routelink(route)
    assert read_mapping({"file": route, "id_var": "feature_id"}, [source])["by_reference"][source] == {
        "001": "102",
        "1": "103",
    }
    channels = tmp_path / "channels"
    channels.mkdir()
    xr.Dataset(
        {"streamflow": ("feature_id", [2.0, 3.0], {"units": "m3 s-1"})},
        coords={
            "feature_id": ("feature_id", [101, 102], {"cf_role": "timeseries_id"}),
            "time": ("time", [0], {"units": "hours since 2012-02-29"}),
        },
    ).to_netcdf(channels / "201202290000.CHRTOUT_DOMAIN1")
    spec = {"file": "../RouteLink_PRVI.nc", "id_var": "feature_id"}
    cfg = OpenBenchConfig(
        ProjectConfig("sites", str(tmp_path / "out"), [2012, 2012], tim_res="Hour"),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": source}),
        {"sim": SimulationEntry("WRF-Hydro", str(channels), variables={"Streamflow": {"station_mapping": spec}})},
    )
    registry = RegistryManager(user_dir=tmp_path / "registry")

    def check(*downloads):
        return _simulation_findings(cfg, registry, comparison_only=False, mode="deep", planned_downloads=downloads)[
            "sim"
        ]

    findings = check()
    assert findings["errors"] == []
    assert "1/2" in str(findings["info"])
    _routelink(route, ids=(999, 101, 103))
    assert "missing native ID 999" in str(check()["errors"])
    _routelink(route, gauges=("A", " ", "1"))
    assert "no shared" in str(check()["errors"])
    xr.Dataset(coords={"other": ["001", "2"]}).to_netcdf(path)
    assert "station_id_var" in str(check()["errors"])
    planned = _download_identity(path)
    assert "station_id_var" in str(check(planned)["errors"])
    path.unlink()
    assert "cannot find" in str(check(_download_identity(route))["errors"])
    assert not check(planned)["errors"]
    _routelink(route, ids=(101, 101, 102))
    assert "duplicate" in str(check(planned)["errors"])


@pytest.mark.parametrize(
    "bad,reason",
    [
        ({"ids": (101, 101, 103)}, "duplicate"),
        ({"gauges": ("001", " 001", "")}, "duplicate"),
        ({"gauges": (" ", " ", "")}, "no mapped"),
        ({"axis": "other"}, "axis"),
    ],
)
def test_routelink_rejects_ambiguous_mapping(tmp_path, bad, reason):
    from openbench.data.native_ids import read_mapping

    path = tmp_path / "RouteLink.nc"
    _routelink(path, **bad)
    spec = {"file": path, "id_var": "feature_id"}
    with pytest.raises(ValueError, match=reason):
        read_mapping(spec, ["R"])
    with pytest.raises(ValueError, match="one station reference"):
        read_mapping(spec, ["R", "S"])
    with pytest.raises(ValueError, match="feature_id"):
        read_mapping({"file": path}, ["R"])
