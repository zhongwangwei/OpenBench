"""Windows paths must round-trip even when the default text codec is GBK."""

import builtins
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openbench.cli import init_cmd
from openbench.cli.sim import _rebase_station_fulllist_sim_dirs
from openbench.config.loader import ConfigError, collect_include_files, load_config
from openbench.config.user_settings import load_user_settings, remember_reference_root, save_user_settings
from openbench.util._nc_paths import netcdf_write_path


@pytest.fixture
def project_dir(tmp_path, monkeypatch):
    directory = tmp_path / "中文 目录"
    directory.mkdir()

    def localized(original):
        def open_text(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
            if "b" not in mode and isinstance(file, (str, os.PathLike)) and directory in Path(file).parents:
                if encoding in (None, "locale"):
                    encoding = "cp936"
            return original(file, mode, buffering, encoding, *args, **kwargs)

        return open_text

    # Python 3.10's Path.open delegates to a cached filesystem accessor
    # instead of io.open, so simulate the same locale at both boundaries.
    for module in (builtins, io, Path):
        monkeypatch.setattr(module, "open", localized(module.open))
    return directory


def test_init_config_and_includes_keep_chinese_paths(project_dir):
    main = project_dir / "评估.yaml"
    ref = project_dir / "参考.yaml"
    sim = project_dir / "模拟" / "方案.yaml"
    init_cmd._atomic_text_write(
        main,
        "project: {name: 测试, output_dir: './项目 输出', years: [2000, 2001]}\n"
        "evaluation: {variables: [Sensible_Heat]}\n"
        "reference: !include 参考.yaml\nsimulation: !include 模拟/*.yaml\n",
    )
    ref.write_text("Sensible_Heat: FLUXNET_PLUMBER2\n", encoding="utf-8-sig")
    init_cmd._atomic_text_write(sim, "方案: {model: CoLM2024, root_dir: 'E:/工作区/模拟数据'}\n")
    config = load_config(main)
    assert Path(config.project.output_dir) == Path("./项目 输出")
    assert Path(config.simulation["方案"].root_dir) == Path("E:/工作区/模拟数据")
    assert collect_include_files(main) == [ref.resolve(), sim.resolve()]


@pytest.mark.parametrize("read", [load_config, collect_include_files])
def test_bad_encoding_reports_the_config_path(project_dir, read):
    path = project_dir / "项目.yaml"
    path.write_bytes(b"\xff")
    with pytest.raises(ConfigError, match="项目.yaml.*(?i:utf-8)"):
        read(path)


def test_settings_keep_user_supplied_utf8(project_dir):
    path = project_dir / "settings.yaml"
    path.write_text("reference_root: E:/科研数据/模型输出\n", encoding="utf-8")
    settings = load_user_settings(project_dir)
    assert settings == {"reference_root": "E:/科研数据/模型输出"}
    save_user_settings(settings, project_dir)
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == settings


def test_updating_legacy_settings_preserves_other_keys(project_dir):
    path = project_dir / "settings.yaml"
    path.write_text("reference_root: D:/科研数据\ngui_language: zh_CN\n", encoding="cp936")
    assert load_user_settings(project_dir)["reference_root"] == "D:/科研数据"
    remember_reference_root(project_dir / "新目录", project_dir)
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert settings["gui_language"] == "zh_CN"
    assert settings["reference_root"] == str((project_dir / "新目录").resolve())


@pytest.mark.parametrize("raw", [b"\xff", b"key: [", b"[]", b"\xef\xbb\xbfkey: \xd6\xd0"])
def test_unreadable_settings_are_never_replaced(project_dir, raw):
    path = project_dir / "settings.yaml"
    path.write_bytes(raw)
    with pytest.raises(OSError, match="settings.yaml"):
        remember_reference_root(project_dir, project_dir)
    with pytest.raises(OSError, match="settings.yaml"):
        save_user_settings({"gui_language": "en"}, project_dir)
    assert path.read_bytes() == raw


@pytest.mark.parametrize("encoding", ["cp936", "utf-8-sig"])
@pytest.mark.parametrize(
    ("extension", "contents"),
    [
        ("yaml", "general: {basename: 中文, basedir: D:/数据}"),
        ("json", '{"general": {"basename": "中文", "basedir": "D:/数据"}}'),
        ("nml", "&general\n basename='中文', basedir='D:/数据'\n/\n"),
    ],
)
def test_migrate_reads_old_local_encoding_and_utf8_bom(project_dir, encoding, extension, contents):
    from openbench.config.migration import _read_old_config

    path = project_dir / f"旧配置.{extension}"
    path.write_text(contents, encoding=encoding)
    parsed = _read_old_config(path)
    assert parsed["general"]["basename"] == "中文"
    assert parsed["general"]["basedir"] == "D:/数据"


def test_rebase_preserves_utf8_station_paths_and_ids(project_dir):
    from openbench.util.station_ids import read_station_csv

    source = project_dir / "临时"
    target = project_dir / "输出"
    csv = project_dir / "站点.csv"
    csv.write_text(f"ID,sim_dir\n0001,{source / '观测站.nc'}\n", encoding="utf-8-sig")
    _rebase_station_fulllist_sim_dirs(csv, source.resolve(), target)
    assert read_station_csv(csv).to_dict("records") == [{"ID": "0001", "sim_dir": str(target / "观测站.nc")}]


def test_long_windows_path_with_spaces_round_trips():
    path = "D:\\中文数据\\" + "目录" * 35 + "\\OpenBench Results\\参考"
    assert yaml.safe_load(init_cmd._yaml_inline(path)) == path


@pytest.mark.parametrize("quote", ['"', "'"])
def test_pasted_quoted_directories(project_dir, monkeypatch, quote):
    pasted = f"{quote}{project_dir}{quote}"
    monkeypatch.setattr(init_cmd, "_wizard_prompt", lambda *args, **kwargs: pasted)
    assert init_cmd._resolve_reference_root() == project_dir
    assert init_cmd._parse_simulation_roots(pasted) == [str(project_dir)]
    second = project_dir / "模拟, 第二套"
    second.mkdir()
    assert init_cmd._parse_simulation_roots(f"{pasted}, {quote}{second}{quote}") == [str(project_dir), str(second)]
    assert init_cmd._expand_project_output_dir(pasted) == str(project_dir)


@pytest.mark.parametrize("root", [r"D:\模拟 数据", r"D:\数据&试验", r"D:\数据(测试)"])
def test_windows_station_command_and_pasted_csv(project_dir, monkeypatch, capsys, root):
    csv = project_dir / "站点 列表.csv"
    csv.touch()
    case = SimpleNamespace(fulllist=None, label="方案", root_dir=root, model="CoLM2024")
    monkeypatch.setattr(init_cmd, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(init_cmd, "_wizard_prompt", lambda *args, **kwargs: f'"{csv}"')
    assert init_cmd._station_list_for_init(case, project_dir / "项目.yaml") == csv.resolve()
    assert f'openbench sim scan "{root}" --model CoLM2024' in capsys.readouterr().out


def test_reference_registration_keeps_utf8_paths(project_dir, monkeypatch):
    import netCDF4
    from click.testing import CliRunner

    from openbench.cli.main import cli
    from openbench.data.registry import scanner
    from openbench.data.registry.manager import RegistryManager

    root = project_dir / "参考 数据"
    dataset = root / "Grid/LowRes/Heat/Sensible_Heat/站点插值"
    dataset.mkdir(parents=True)
    with netcdf_write_path(dataset / "通量_2001.nc") as temp, netCDF4.Dataset(str(temp), "w") as ds:
        for name in ("lat", "lon"):
            ds.createDimension(name, 2)
            ds.createVariable(name, "f4", (name,))[:] = [1.0, 1.5]
        ds.createVariable("H", "f4", ("lat", "lon")).units = "W m-2"

    monkeypatch.setenv("OPENBENCH_HOME", str(project_dir))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    result = CliRunner().invoke(cli, ["ref", "scan", str(root), "--rescan", "--auto"])
    assert result.exit_code == 0, (result.output, result.exception)
    ref = RegistryManager().get_reference("站点插值_LowRes")
    assert ref is not None
    assert (Path(ref.root_dir) / ref.variables["Sensible_Heat"].sub_dir).resolve() == dataset.resolve()
