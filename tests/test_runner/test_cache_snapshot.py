"""Keep input discovery scoped to one task plan and serialize cold cache access."""

import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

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
    import pytest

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
