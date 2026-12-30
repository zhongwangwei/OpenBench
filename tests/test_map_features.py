from pathlib import Path

import pytest

from openbench.config.adapter import build_fig_nml
from openbench.visualization._geo_axes import add_rivers


class _Axis:
    def __init__(self):
        self.calls = []

    def add_feature(self, feature, **kwargs):
        self.calls.append((feature, kwargs))
        return "artist"


def test_map_defaults_propagate_and_station_yaml_overrides():
    figures = build_fig_nml()

    assert figures["map_features"]["river_resolution"] == "10m"
    assert figures["make_geo_plot_index"]["river_resolution"] == "10m"
    assert figures["Comparison"]["Diff_Plot"]["river_resolution"] == "10m"
    assert figures["Statistic"]["Correlation"]["river_resolution"] == "10m"
    assert figures["make_stn_plot_index"]["river_color"] == "#4088b8"
    assert figures["make_stn_plot_index"]["river_linewidth"] == 0.5


def test_add_rivers_uses_configured_style():
    axis = _Axis()
    result = add_rivers(
        axis,
        {
            "river_resolution": "50m",
            "river_color": "navy",
            "river_linewidth": 0.7,
            "river_alpha": 0.4,
        },
    )

    assert result == "artist"
    feature, kwargs = axis.calls[0]
    assert feature.scale == "50m"
    assert feature.kwargs["edgecolor"] == "navy"
    assert kwargs == {"linewidth": 0.7, "alpha": 0.4}


def test_show_rivers_false_adds_nothing():
    axis = _Axis()
    assert add_rivers(axis, {"show_rivers": False}) is None
    assert axis.calls == []


@pytest.mark.parametrize(
    "option, message",
    [
        ({"show_rivers": "false"}, "show_rivers"),
        ({"river_resolution": "25m"}, "river_resolution"),
        ({"river_color": "not-a-color"}, "river_color"),
        ({"river_linewidth": -0.1}, "river_linewidth"),
        ({"river_alpha": 1.1}, "river_alpha"),
    ],
)
def test_invalid_river_options_fail_clearly(option, message):
    with pytest.raises(ValueError, match=message):
        add_rivers(_Axis(), option)


def test_river_feature_is_not_hardcoded_in_plot_modules():
    directory = Path(__file__).parents[1] / "src" / "openbench" / "visualization"
    offenders = []
    for path in directory.glob("Fig_*.py"):
        if "rivers_lake_centerlines" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert offenders == []


@pytest.fixture
def river_cache(tmp_path, monkeypatch):
    import cartopy
    import cartopy.feature as cfeature
    from cartopy.io.shapereader import NEShpDownloader

    monkeypatch.setitem(cartopy.config, "data_dir", tmp_path)
    monkeypatch.setitem(cartopy.config, "pre_existing_data_dir", tmp_path / "shared")
    monkeypatch.setattr(cfeature, "_NATURAL_EARTH_GEOM_CACHE", {})
    downloader = NEShpDownloader.default_downloader()
    monkeypatch.setitem(cartopy.config["downloaders"], ("shapefiles", "natural_earth"), downloader)
    axis = _Axis()
    add_rivers(axis, {})
    feature = axis.calls[0][0]
    target = tmp_path / "shapefiles/natural_earth/physical/ne_10m_rivers_lake_centerlines.shp"
    target.parent.mkdir(parents=True)
    return feature, target, downloader


def _write_test_river(path):
    import shapefile

    with shapefile.Writer(str(path)) as writer:
        writer.field("name", "C")
        writer.line([[(0, 1), (2, 3)]])
        writer.record("river")


@pytest.mark.parametrize("broken", [None, ".shp", ".dbf", ".shx"])
def test_partial_river_cache_is_repaired_before_reading(river_cache, monkeypatch, broken):
    feature, target, downloader = river_cache
    if broken is None:
        target.write_bytes(b"interrupted")
    else:
        _write_test_river(target)
        part = target.with_suffix(broken)
        part.write_bytes(part.read_bytes()[:-4])
    previous = target.read_bytes()
    downloads = []

    def acquire(path, params):
        assert path != target
        assert target.read_bytes() == previous
        _write_test_river(path)
        downloads.append(params["resolution"])
        return path

    monkeypatch.setattr(downloader, "acquire_resource", acquire)
    assert len(list(feature.geometries())) == 1
    assert downloads == ["10m"]


@pytest.mark.parametrize("rescale", [False, True])
def test_cold_cache_rechecks_after_waiting_for_another_plot(river_cache, monkeypatch, rescale):
    from contextlib import contextmanager

    from openbench.runner import cache

    feature, target, downloader = river_cache
    if rescale:
        scaled = feature.with_scale("50m")
        assert scaled.scale == "50m" and feature.scale == "10m"
        assert scaled.kwargs == feature.kwargs
        feature = scaled
        target = target.with_name("ne_50m_rivers_lake_centerlines.shp")
    locks = []

    @contextmanager
    def wait_for_writer(path):
        locks.append(path)
        _write_test_river(target)
        yield

    monkeypatch.setattr(cache, "_file_lock", wait_for_writer)
    monkeypatch.setattr(downloader, "acquire_resource", lambda *_: pytest.fail("redundant download"))
    assert len(list(feature.geometries())) == 1
    assert locks == [target.with_suffix(".shp.lock")]


def test_failed_download_does_not_publish_partial_layer(river_cache, monkeypatch):
    feature, target, downloader = river_cache

    def interrupted(path, params):
        path.write_bytes(b"interrupted")
        raise OSError("lost connection")

    monkeypatch.setattr(downloader, "acquire_resource", interrupted)
    with pytest.raises(OSError, match="lost connection"):
        list(feature.geometries())
    assert not target.exists()


def test_preinstalled_river_layer_needs_no_writable_cache(river_cache, monkeypatch):
    import cartopy

    from openbench.runner import cache

    feature, target, downloader = river_cache
    shared = cartopy.config["pre_existing_data_dir"] / target.relative_to(cartopy.config["data_dir"])
    shared.parent.mkdir(parents=True)
    _write_test_river(shared)
    monkeypatch.setattr(cache, "_file_lock", lambda *_: pytest.fail("unexpected lock"))
    monkeypatch.setattr(downloader, "acquire_resource", lambda *_: pytest.fail("unexpected download"))
    assert len(list(feature.geometries())) == 1
    assert not target.exists()


@pytest.mark.parametrize(("coastline", "lake_zorder"), [("50m", None), ("110m", 9)])
def test_map_layers_keep_renderer_styles_and_defer_load(coastline, lake_zorder):
    from openbench.visualization._geo_axes import add_map_features
    from openbench.visualization._natural_earth import MapFeature

    axis = _Axis()
    add_map_features(axis, {"show_rivers": False}, coastline=coastline, lake_zorder=lake_zorder)
    assert all(isinstance(feature, MapFeature) for feature, _ in axis.calls)
    assert [f.name for f, _ in axis.calls] == ["land", "coastline", "lakes"]
    assert axis.calls[1][0].scale == coastline
    assert axis.calls[2][1].get("zorder") == lake_zorder
