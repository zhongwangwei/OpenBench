"""Keep input discovery scoped to one task plan and serialize cold cache access."""

import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from openbench.runner import cache, hashing, local


def test_read_once_under_lock_and_refresh_after_external_replace(tmp_path, monkeypatch):
    (tmp_path / ".openbench_cache.json").write_text('{"x": "first"}', encoding="utf8")
    reads = []
    locked = False
    lock, load = cache._file_lock, cache.EvaluationCache._load

    @contextmanager
    def tracked_lock(path):
        nonlocal locked
        with lock(path):
            locked = True
            try:
                yield
            finally:
                locked = False

    def tracked_load(self):
        reads.append(locked)
        return load(self)

    monkeypatch.setattr(cache, "_file_lock", tracked_lock)
    monkeypatch.setattr(cache.EvaluationCache, "_load", tracked_load)
    first = cache.EvaluationCache(tmp_path)
    assert first.is_cached("x", "first")
    assert reads == [True]
    cache.EvaluationCache(tmp_path).mark_done("x", "other")
    assert first.is_cached("x", "other")
    assert all(reads)


def test_cold_filesystem_cache_shares_one_key(tmp_path, monkeypatch):
    from openbench.data import cache as disk

    monkeypatch.setattr(disk, "_HAS_DISKCACHE", False)
    lock, random_bytes = cache._file_lock, disk.secrets.token_bytes
    all_ready = threading.Event()
    barrier = threading.Barrier(5, action=all_ready.set)
    generated = []

    @contextmanager
    def synchronized_lock(path):
        # All constructors must reach the key lock before the first one can generate a key.
        assert path == tmp_path / ".cache_hmac_key.lock"
        barrier.wait(timeout=10)
        with lock(path):
            yield

    def track_generation(count):
        assert all_ready.is_set()
        generated.append(count)
        return random_bytes(count)

    monkeypatch.setattr(cache, "_file_lock", synchronized_lock)
    monkeypatch.setattr(disk.secrets, "token_bytes", track_generation)
    with ThreadPoolExecutor(max_workers=5) as executor:
        caches = list(executor.map(disk.FileSystemCache, [str(tmp_path)] * 5))
    key_file = tmp_path / ".cache_hmac_key"
    assert generated == [32]
    assert all(c._hmac_key == key_file.read_bytes() for c in caches)
    if os.name == "posix":
        assert key_file.stat().st_mode & 0o777 == 0o600
    assert caches[0].set("test", "shared")
    assert caches[-1].get("test") == "shared"


def test_one_inventory_per_task_plan_preserves_filters_and_refreshes(tmp_path, monkeypatch):
    root = tmp_path / "data"
    nested = root / "2001"
    nested.mkdir(parents=True)
    q = nested / "run[1]_Q_01.NC4"
    h = root / "heat.nc"
    for p in [q, h, root / "other.txt"]:
        p.write_bytes(b"first")
    sections = [
        {"A_dir": str(root), "A_varname": name, "A_prefix": "run[1]_" if name == "Q" else ""}
        for name in ("Q", "heat", "Tair", "snow")
    ]
    listed, sampled = Counter(), Counter()
    scandir, digest = os.scandir, hashing.file_sample_sha256

    def enumerate_dir(path):
        if isinstance(path, (str, Path)):
            listed[Path(path)] += 1
        return scandir(path)

    def sample(path):
        sampled[path] += 1
        return digest(path)

    monkeypatch.setattr(os, "scandir", enumerate_dir)
    monkeypatch.setattr(hashing, "file_sample_sha256", sample)
    monkeypatch.setattr(local, "_task_hash_payload", lambda input_file_signature_fn: input_file_signature_fn)
    monkeypatch.setattr(
        local._runner_task_planning,
        "build_evaluation_tasks",
        lambda task_hash_payload_fn, **kw: [task_hash_payload_fn()(s, "A") for s in sections],
    )

    def plan():
        return local._build_evaluation_tasks(
            cfg=None,
            bindings=None,
            output_dir=tmp_path,
            metric_vars=[],
            score_vars=[],
            comparison_vars=[],
            statistic_vars=[],
            use_cache=True,
            only_drawing=False,
        )

    first = plan()
    assert [[Path(f["path"]).name for f in item["files"]] for item in first] == [
        [q.name],
        [h.name],
        [q.name, h.name],
        [q.name, h.name],
    ]
    assert listed[root] == listed[nested] == 1
    assert sampled == {q: 1, h: 1}
    old = q.stat()
    q.write_bytes(b"other")
    os.utime(q, ns=(old.st_atime_ns, old.st_mtime_ns))
    (nested / "snow.NC").write_bytes(b"new")
    second = plan()
    assert first[0]["files"][0]["sample_sha256"] != second[0]["files"][0]["sample_sha256"]
    assert second[1] == first[1]
    assert [Path(f["path"]).name for f in second[3]["files"]] == ["snow.NC"]


def test_explicit_subdirectory_prefix_can_resolve_linked_inputs(tmp_path):
    root, linked = tmp_path / "root", tmp_path / "external"
    root.mkdir()
    linked.mkdir()
    try:
        (root / "series").symlink_to(linked, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlink unavailable")
    (root / "unrelated.nc").touch()
    file = linked / "my.nc"
    file.touch()
    signed = hashing.input_file_signature({"X_dir": str(root), "X_prefix": "series/"}, "X")
    assert [f["path"] for f in signed["files"]] == [str(file.resolve())]


def test_native_channel_signature_tracks_only_selected_domain(tmp_path):
    folder = tmp_path / "history"
    folder.mkdir()
    chosen = folder / "201202290000.CHRTOUT_DOMAIN1"
    chosen.write_bytes(b"first")
    for name in ("201202290000.CHRTOUT_DOMAIN10", "201202290000.CHRTOUT_DOMAIN2", "other.nc", "outflw2012.bin"):
        (folder / name).touch()
    section = {"X_dir": str(tmp_path), "X_varname": "streamflow", "X_suffix": ".CHRTOUT_DOMAIN1"}
    first = hashing.input_file_signature(section, "X")
    assert [f["path"] for f in first["files"]] == [str(chosen.resolve())]
    section["X_prefix"] = "history/"
    assert hashing.input_file_signature(section, "X") == first
    chosen.write_bytes(b"other")
    assert hashing.input_file_signature(section, "X") != first
    chosen.unlink()
    assert not hashing.input_file_signature(section, "X")["files"]
    with_extension = folder / "201202290000.CHRTOUT_DOMAIN1.nc"
    with_extension.touch()
    assert hashing.input_file_signature(section, "X")["files"][0]["path"] == str(with_extension.resolve())


def test_netcdf_inventory_preserves_mixed_case_extensions(tmp_path):
    names = ["a.Nc", "b.nC4", "c.NC4", "d.nc"]
    for name in [*names, "outflw2012.bin"]:
        (tmp_path / name).touch()
    assert sorted(p.name for p in hashing.InputSnapshot().netcdf_files(tmp_path)) == names


def test_grid_snapshot_skips_distant_years_but_keeps_boundary_and_uncertain_inputs(tmp_path, monkeypatch):
    names = [
        "Rn_199001.nc",
        "Rn_200312.nc",
        "Rn_200406.nc",
        "Rn_200501.nc",
        "Rn_2010.nc",
        "Rn_zenodo_1996.nc",
        "Rn_zenodo_2004.nc",
        "Rn_1990-2010.nc",
    ]
    for name in names:
        (tmp_path / name).write_bytes(b"data")
    section = dict(
        X_dir=str(tmp_path), X_prefix="Rn_", X_data_type="grid", X_data_groupby="Month", X_prefix_fallback=["_zenodo_"]
    )
    seen = []
    monkeypatch.setattr(hashing, "file_sample_sha256", lambda p: seen.append(p.name))
    snap = hashing.InputSnapshot(years=(2004, 2004))
    actual = hashing.input_file_signature(section, "X", snapshot=snap)
    expected = {"Rn_200312.nc", "Rn_200406.nc", "Rn_200501.nc", "Rn_zenodo_2004.nc", "Rn_1990-2010.nc"}
    assert set(seen) == expected
    assert {Path(x["path"]).name for x in actual["files"]} == expected
    for override in (dict(X_data_groupby="Single"), dict(X_data_type="stn"), dict(X_compute="ds['Rn'] * 2")):
        unbounded = hashing.input_file_signature({**section, **override}, "X", snapshot=snap)
        assert len(unbounded["files"]) == len(names)


@pytest.mark.parametrize("layout", ["ambiguous_date", "linked_year", "variable_decoy", "alternate_prefix"])
def test_grid_signature_tracks_files_selected_by_preprocessing(tmp_path, layout):
    from openbench.data.file_lookup import select_data_files

    root = tmp_path / "sim"
    root.mkdir()
    fallback = []
    field = root / "et_200101.nc"
    if layout == "ambiguous_date":
        fallback = ["_20"]
        field = root / "et_20200101.nc"
    elif layout == "linked_year":
        target = tmp_path / "data"
        target.mkdir()
        try:
            (root / "2001").symlink_to(target, target_is_directory=True)
            (target / "back").symlink_to(root, target_is_directory=True)
        except OSError:
            pytest.skip("Directory symlink unavailable")
        field = target / field.name
    else:
        (root / "et_2001_E_others.nc").touch()
        if layout == "alternate_prefix":
            fallback = ["-v2_"]
            field = root / "et-v2_200101.nc"
    field.write_bytes(b"first")
    chosen, _ = select_data_files(
        str(root), "et_", "", 2001, prefix_fallback=fallback, data_groupby="Month", candidate_varnames=["E"]
    )
    assert [Path(name).resolve() for name in chosen] == [field.resolve()]
    section = dict(
        X_dir=str(root),
        X_prefix="et_",
        X_prefix_fallback=fallback,
        X_varname="E",
        X_data_type="grid",
        X_data_groupby="Month",
    )

    def signature():
        return hashing.input_file_signature(section, "X", snapshot=hashing.InputSnapshot(years=(2001, 2001)))

    before = signature()
    field.write_bytes(b"other")
    assert signature() != before
    assert str(field.resolve()) in {f["path"] for f in before["files"]}


@pytest.mark.parametrize("filename", ["et.nc", "et-v2.nc4"])
def test_single_signature_uses_exact_file_despite_variable_named_backup(tmp_path, filename):
    field = tmp_path / filename
    backup = tmp_path / "et_E_backup.nc"
    field.write_bytes(b"first")
    backup.touch()
    section = dict(
        X_dir=str(tmp_path),
        X_prefix="et",
        X_prefix_fallback=["-v2"],
        X_data_type="grid",
        X_data_groupby="Single",
        X_varname="E",
    )
    before = hashing.input_file_signature(section, "X")
    backup.write_bytes(b"unrelated")
    assert hashing.input_file_signature(section, "X") == before
    field.write_bytes(b"other")
    assert hashing.input_file_signature(section, "X") != before


@pytest.mark.parametrize("group,filename", [("Year", "et_2001.nc"), ("Year", "raw_2001.nc"), ("Single", "raw.nc")])
def test_compute_signature_tracks_named_and_independently_named_inputs(tmp_path, group, filename):
    from openbench.data.file_lookup import select_data_files

    field = tmp_path / filename
    field.write_bytes(b"first")
    (tmp_path / "et_2001_E_old.nc").touch()
    section = dict(X_dir=str(tmp_path), X_prefix="et_", X_data_type="grid", X_data_groupby=group, X_varname="E")
    selected, _ = select_data_files(
        str(tmp_path),
        "et_",
        "",
        None if group == "Single" else 2001,
        data_groupby=group,
        candidate_varnames=["E", "raw"],
        dependencies=["raw"],
        read_names=lambda path: frozenset(["raw"]) if Path(path) == field else frozenset(),
    )
    assert [Path(p) for p in selected] == [field]

    def signature():
        snapshot = hashing.InputSnapshot(years=(2001, 2001))
        # A non-computed item in the same task plan must not narrow this selection.
        hashing.input_file_signature(section, "X", snapshot=snapshot)
        return hashing.input_file_signature({**section, "X_compute": "ds['raw'] * 2"}, "X", snapshot=snapshot)

    before = signature()
    field.write_bytes(b"other")
    assert signature() != before


def test_compute_dependency_candidates_include_neighbour_years_only(tmp_path):
    for year in range(1999, 2004):
        (tmp_path / f"raw_{year}.nc").touch()
    section = dict(X_dir=str(tmp_path), X_prefix="et_", X_data_type="grid", X_data_groupby="Year", X_compute="ds.raw")
    snapshot = hashing.InputSnapshot(years=(2001, 2001))
    result = hashing.input_file_signature(section, "X", snapshot=snapshot)
    assert {Path(entry["path"]).name for entry in result["files"]} == {"raw_2000.nc", "raw_2001.nc", "raw_2002.nc"}
