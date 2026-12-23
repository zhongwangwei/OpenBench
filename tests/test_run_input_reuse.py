"""Runner startup should not probe the same files repeatedly."""

from types import SimpleNamespace

import pytest
import xarray as xr

from openbench.config import adapter
from openbench.runner import local
from tests.test_runner.test_local import _make_cfg


@pytest.mark.parametrize("mode", ["off", "comparison", "drawing", "on"])
def test_station_dask_probe_only_when_scheduler_can_start(tmp_path, monkeypatch, mode):
    cfg = _make_cfg(tmp_path)
    cfg.project.only_drawing = mode == "drawing"
    monkeypatch.setenv("OPENBENCH_DASK", "0" if mode == "off" else "1")
    probes = []
    monkeypatch.setattr(local, "_config_uses_station_data", lambda config: probes.append(config) or False)
    monkeypatch.setattr(local, "_start_optional_dask_client", lambda *a, **kw: None)
    monkeypatch.setattr(local, "_run_evaluation_impl", lambda *a, **kw: {})
    local.run_evaluation(cfg, comparison_only=mode == "comparison")
    assert probes == ([cfg] if mode == "on" else [])


def test_shared_stream_field_probe_reuses_names_and_not_decisions(tmp_path, monkeypatch):
    cache = {}
    source = tmp_path / "hist_2000.nc"
    xr.Dataset({"H": ("time", [2.0]), "LE": ("time", [1.0])}).to_netcdf(source)
    original = adapter.open_nc_dataset
    paths = []

    def record(opener, path, **kwargs):
        paths.append(path)
        return original(opener, path, **kwargs)

    monkeypatch.setattr(adapter, "open_nc_dataset", record)

    def resolve(name):
        fallback = SimpleNamespace(varname="le", varunit="J", convert="value * 2")
        field = SimpleNamespace(varname=name, varunit="W", fallbacks=[fallback])
        return adapter._resolve_varname(field, tmp_path, prefix="hist_", field_cache=cache)

    assert resolve("h") == ("H", "W", "")
    assert resolve("latent") == ("LE", "W", "value * 2")
    assert paths == [source]
    replacement = tmp_path / "replacement.nc"
    xr.Dataset({"Latent": ("time", [2.0])}).to_netcdf(replacement)
    replacement.replace(source)
    assert resolve("latent") == ("Latent", "W", "")
    assert paths == [source, source]
