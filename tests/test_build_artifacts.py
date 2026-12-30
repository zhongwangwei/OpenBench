"""Build-artifact contents test.

Guards against accidentally shipping runtime scratch files
(`.bak`, `.lock`, `.tmp`, `.nc`, `__pycache__`, output/cache trees, …)
inside the wheel or sdist tarball. Earlier alpha builds shipped a
4 GB `output/` tree (sdist 13 GB) and stale `reference_catalog.yaml.bak`
+ `.lock` files; this test catches both classes of regression.

The test is opt-in: it requires a `dist/` directory containing exactly
one `*.whl` and one `*.tar.gz`. Set OPENBENCH_DIST_DIR to select fresh builds
outside the checkout; explicitly requested missing artifacts fail rather than
skip. CI builds wheel+sdist before running these same checks.
"""

from __future__ import annotations

import os
import re
import subprocess
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

# Forbidden patterns (regex matched against each archive member name).
# `.bak`/`.lock`/`.tmp`: registry runtime scratch
# `.nc`/`.nc4`: NetCDF datasets that shouldn't ship — EXCEPT the bundled
#   classification masks under openbench/dataset/ (see _ALLOWED_NC below).
# `__pycache__`/`.pyc`: compiled bytecode
# `output/` and `cache/` under data/custom: per-run scratch trees
_FORBIDDEN = [
    re.compile(r"\.bak$"),
    re.compile(r"\.lock$"),
    re.compile(r"\.tmp$"),
    re.compile(r"\.nc4?$", re.IGNORECASE),
    re.compile(r"__pycache__"),
    re.compile(r"\.pyc$"),
    re.compile(r"\.DS_Store$"),
    re.compile(r"data/custom/output(/|$)"),
    re.compile(r"data/custom/cache(/|$)"),
    re.compile(r"data/custom/[^/]+_filter[.]py$"),
]

# The archive-specific prefix is checked too: a copy under tests/ or scratch/
# is not a package resource, even when it has the same classification filename.
_MASK_MEMBER = r"openbench/dataset/(IGBP|PFT|Climate_zone)\.nc"

# The dataset masks that MUST ship in the wheel (positive guard).
_REQUIRED_DATASET_MASKS = {
    "openbench/dataset/IGBP.nc",
    "openbench/dataset/PFT.nc",
    "openbench/dataset/Climate_zone.nc",
}


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _find_exactly_one(pattern: str) -> Path:
    explicit_dir = os.environ.get("OPENBENCH_DIST_DIR")
    directory = Path(explicit_dir) if explicit_dir is not None else _project_root() / "dist"
    candidates = sorted(directory.glob(pattern))
    if not candidates and explicit_dir is None:
        pytest.skip(f"no {pattern} under dist/ — run `python -m build` first")
    assert len(candidates) == 1, f"expected exactly one {pattern} artifact under {directory}; found: {candidates}"
    return candidates[0]


def test_artifact_directory_can_be_selected_explicitly(tmp_path, monkeypatch):
    wheel = tmp_path / "colm_openbench-3.0.0-py3-none-any.whl"
    wheel.touch()
    monkeypatch.setenv("OPENBENCH_DIST_DIR", str(tmp_path))
    assert _find_exactly_one("colm_openbench-*.whl") == wheel


def test_explicit_artifact_directory_cannot_skip_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_DIST_DIR", str(tmp_path))
    with pytest.raises(AssertionError, match="exactly one"):
        _find_exactly_one("colm_openbench-*.whl")


@pytest.mark.parametrize(
    "member",
    [
        "openbench/data/custom/Example_filter.py",
        "openbench/dataset/unexpected.nc",
        "openbench/dataset/unexpected.NC4",
        "openbench/data/registry/catalog.yaml.bak",
    ],
)
def test_archive_guard_rejects_unapproved_data_and_scratch_files(member):
    assert _violations([member, "openbench/dataset/IGBP.nc"]) == [member]


@pytest.mark.parametrize(
    "member",
    [
        "tests/openbench/dataset/IGBP.nc",
        "scratch/openbench/dataset/PFT.nc",
        "colm_openbench-3.0.0b15/tests/openbench/dataset/IGBP.nc",
        "colm_openbench-3.0.0b15/src/openbench/dataset/IGBP.nc",
    ],
)
def test_wheel_rejects_masks_outside_exact_package_location(member):
    assert _violations([member]) == [member]


def test_sdist_only_allows_masks_under_its_package_source_tree():
    allowed = "colm_openbench-3.0.0b15/src/openbench/dataset/IGBP.nc"
    forbidden = [
        "colm_openbench-3.0.0b15/tests/openbench/dataset/IGBP.nc",
        "colm_openbench-3.0.0b15/scratch/openbench/dataset/PFT.nc",
        "openbench/dataset/IGBP.nc",
    ]
    assert _violations([allowed, *forbidden], sdist=True) == forbidden


def _wheel_members() -> list[str]:
    with zipfile.ZipFile(_find_exactly_one("colm_openbench-*.whl")) as zf:
        return zf.namelist()


def _sdist_path() -> Path:
    return _find_exactly_one("colm_openbench-*.tar.gz")


def _read_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    stream = archive.extractfile(member)
    assert stream is not None, member.name
    with stream:
        return stream.read()


def _sdist_members() -> list[str]:
    with tarfile.open(_sdist_path(), "r:gz") as tf:
        return tf.getnames()


def _package_members(archive_members) -> set[str]:
    members = archive_members()
    if archive_members is _wheel_members:
        return set(members)
    # Only strip the sdist's <distribution>/src/ prefix, not arbitrary folders.
    parts = (member.split("/", 2) for member in members)
    return {part[2] for part in parts if len(part) == 3 and part[1] == "src"}


def _violations(members: list[str], *, sdist: bool = False) -> list[str]:
    prefix = r"colm_openbench-[^/]+/src/" if sdist else ""
    allowed = re.compile(prefix + _MASK_MEMBER)
    return [m for m in members if any(p.search(m) for p in _FORBIDDEN) and not allowed.fullmatch(m)]


def _package_resource_files() -> list[Path]:
    package_root = _project_root() / "src" / "openbench"
    return [
        path
        for path in package_root.rglob("*")
        if path.is_file()
        and path.suffix not in {".py", ".pyc", ".pyo"}
        and not any(part == "__pycache__" for part in path.parts)
        and path.name != ".DS_Store"
    ]


def test_wheel_has_no_forbidden_files() -> None:
    bad = _violations(_wheel_members())
    assert not bad, (
        "Wheel contains forbidden runtime artifacts (update pyproject.toml "
        "[tool.hatch.build.targets.wheel].exclude):\n  " + "\n  ".join(bad[:50])
    )


def test_sdist_has_no_forbidden_files() -> None:
    bad = _violations(_sdist_members(), sdist=True)
    assert not bad, (
        "Sdist contains forbidden runtime artifacts (update pyproject.toml "
        "[tool.hatch.build.targets.sdist].exclude):\n  " + "\n  ".join(bad[:50])
    )


def test_sdist_readme_relative_links_resolve() -> None:
    """Local README links must be usable after unpacking the source release."""
    with tarfile.open(_sdist_path(), "r:gz") as archive:
        files = {member.name.split("/", 1)[1]: member for member in archive if member.isfile()}
        readme = _read_member(archive, files["README.md"]).decode("utf-8")

    links = (urlsplit(link) for link in re.findall(r"\]\(([^)\s]+)\)", readme))
    relative = {unquote(link.path) for link in links if link.path and not link.scheme and not link.netloc}
    assert relative <= files.keys(), f"Broken README links in source release: {relative - files.keys()}"


def test_sdist_contains_only_release_inputs() -> None:
    root_files = {"README.md", "LICENSE", "pyproject.toml", "CHANGELOG.md", "PKG-INFO", ".gitignore"}
    manual = _project_root() / "docs" / "manual"
    release_inputs = {
        "scripts/benchmark_openbench.py",
        "scripts/build_zenodo_manifest.py",
        "scripts/plot_diff_kde.py",
        "docs/hydrology_extreme_metrics.md",
        "docs/manual/colm-resopsus.yaml",
        "docs/manual/station-references.md",
        "docs/manual/unstructured-validation.md",
        "docs/manual/wrf-hydro-usgs-pr.yaml",
        "docs/manual/gpcpv32-zenodo.yaml",
        "docs/manual/gcp-models-zenodo.md",
        "docs/manual/zenodo/era5-land.md",
        *(path.relative_to(_project_root()).as_posix() for path in (manual / "zenodo").glob("*.yaml")),
    }
    paths = {member.split("/", 1)[1] for member in _sdist_members()}
    assert release_inputs <= paths, f"Missing release inputs: {release_inputs - paths}"
    unexpected = sorted(
        path for path in paths - root_files - release_inputs if not path.startswith(("src/openbench/", "tests/"))
    )
    assert not unexpected, f"Sdist contains files outside the release inputs: {unexpected}"


@pytest.mark.parametrize("archive_members", [_wheel_members, _sdist_members], ids=["wheel", "sdist"])
def test_archives_contain_required_data_files(archive_members) -> None:
    """Sanity: the registry YAML files MUST ship in the wheel."""
    required = {
        "openbench/config/zenodo_catalog.yaml",
        "openbench/data/registry/reference_catalog.yaml",
        "openbench/data/registry/reference_profiles.yaml",
        "openbench/data/registry/model_catalog.yaml",
        "openbench/data/registry/bundled_history.json",
    }
    missing = required - _package_members(archive_members)
    assert not missing, f"Archive missing required files: {missing}"


@pytest.mark.parametrize("archive_members", [_wheel_members, _sdist_members], ids=["wheel", "sdist"])
def test_archives_contain_bundled_classification_masks(archive_members) -> None:
    """The IGBP/PFT/Köppen masks MUST ship so *_groupby works out of the box."""
    missing = _REQUIRED_DATASET_MASKS - _package_members(archive_members)
    assert not missing, f"Archive missing bundled classification masks: {missing}"


def _matches_checkout(path: Path, data: bytes) -> bool:
    expected = path.read_bytes()
    if data == expected:
        return True
    # Allow Git's Windows line endings only for text, never for binary resources.
    if path.suffix not in {".py", ".md", ".yaml", ".yml", ".json", ".csv", ".txt", ".toml", ".qss", ".svg", ".rgb"}:
        return False
    return data.replace(b"\r\n", b"\n") == expected.replace(b"\r\n", b"\n")


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_archive_package_files_match_checkout(kind) -> None:
    """An old release can have the right filenames but stale code or data."""
    src = _project_root() / "src"
    expected = {p.relative_to(src).as_posix() for p in (src / "openbench").rglob("*.py") if p.is_file()}
    expected.difference_update(_violations(list(expected)))
    expected.update(path.relative_to(src).as_posix() for path in _package_resource_files())

    if kind == "wheel":
        with zipfile.ZipFile(_find_exactly_one("colm_openbench-*.whl")) as wheel:
            shipped = {
                name: wheel.read(name) if name in expected else b""
                for name in wheel.namelist()
                if name.startswith("openbench/") and not name.endswith("/")
            }
    else:
        shipped = {}
        with tarfile.open(_sdist_path(), "r:gz") as sdist:
            for member in sdist:
                path = member.name.partition("/")[2]
                if member.isfile() and path.startswith("src/openbench/"):
                    name = path.removeprefix("src/")
                    shipped[name] = _read_member(sdist, member) if name in expected else b""

    assert shipped.keys() == expected, f"Package files differ in {kind}: {sorted(expected ^ shipped.keys())}"
    stale = sorted(name for name, data in shipped.items() if not _matches_checkout(src / name, data))
    assert not stale, f"Stale package files in {kind}, rebuild the archives:\n  " + "\n  ".join(stale)


def test_wheel_description_matches_readme() -> None:
    with zipfile.ZipFile(_find_exactly_one("colm_openbench-*.whl")) as wheel:
        (name,) = [path for path in wheel.namelist() if path.endswith(".dist-info/METADATA")]
        description = BytesParser().parsebytes(wheel.read(name)).get_payload(decode=True)
    assert isinstance(description, bytes)
    assert _matches_checkout(_project_root() / "README.md", description), "Stale wheel description, rebuild the wheel"


def test_sdist_documentation_and_tests_match_checkout() -> None:
    root = _project_root()
    expected = {"README.md", "CHANGELOG.md", "pyproject.toml"}
    expected.update(path.relative_to(root).as_posix() for path in (root / "tests").rglob("*.py") if path.is_file())
    shipped = {}
    with tarfile.open(_sdist_path(), "r:gz") as archive:
        for member in archive:
            name = member.name.partition("/")[2]
            if member.isfile() and (name in expected or (name.startswith("tests/") and name.endswith(".py"))):
                shipped[name] = _read_member(archive, member)
    assert shipped.keys() == expected, f"Source release files differ: {sorted(expected ^ shipped.keys())}"
    stale = sorted(name for name, data in shipped.items() if not _matches_checkout(root / name, data))
    assert not stale, "Stale sdist files, rebuild the archives:\n  " + "\n  ".join(stale)


def test_no_generated_artifacts_are_tracked_under_package_or_tests() -> None:
    """Ignored generated files may exist locally, but must never be tracked."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "-i", "--exclude-standard", "src", "tests"],
        cwd=_project_root(),
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        pytest.skip(f"git tracked-ignore check unavailable: {result.stderr.strip()}")
    tracked_ignored = [line for line in result.stdout.splitlines() if line.strip()]
    assert not tracked_ignored, "Generated/ignored files are tracked:\n  " + "\n  ".join(tracked_ignored[:50])


@pytest.mark.parametrize("name", ["ci.yml", "publish.yml"])
def test_workflows_use_shared_artifact_gate(name) -> None:
    """Repository CI/release must run the shared gate after building archives."""
    path = _project_root() / ".github/workflows" / name
    if not path.exists() and (_project_root() / "PKG-INFO").is_file():
        pytest.skip("CI workflow wiring is checked in the repository, not the sdist")
    workflow = path.read_text(encoding="utf-8")
    build_at = workflow.index("python -m build")
    gate_at = workflow.index("python -m pytest tests/test_build_artifacts.py -q")
    assert build_at < gate_at
    assert "OPENBENCH_DIST_DIR: dist" in workflow
    assert "import tarfile" not in workflow  # The archive rules have one owner.
    if name == "publish.yml":
        digest_at = workflow.index("OPENBENCH_CONDA_SDIST")
        release_tests = workflow.index("python -m pytest tests/test_release_metadata.py -q")
        assert gate_at < digest_at < release_tests < workflow.index("uses: actions/upload-artifact")
