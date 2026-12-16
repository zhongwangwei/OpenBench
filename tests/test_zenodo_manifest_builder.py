import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_zenodo_manifest.py"


def _split(tmp_path, sizes, parts=None):
    years = {
        str(year): {"filename": f"rain_{year}.nc", "size": size, "sha256": "a" * 64} for year, size in sizes.items()
    }
    for year, entries in (parts or {}).items():
        years[str(year)]["parts"] = entries
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps({"years": years}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "Test_Data", "Precipitation", "--from-yaml", str(source), "--split"],
        capture_output=True,
        text=True,
        check=False,
    )
    return years, result


@pytest.mark.parametrize(
    ("sizes", "counts"),
    [
        ({2000: 30_000_000_000, 2001: 10_000_000_000, 2002: 20_000_000_000}, [2, 1]),
        ({2000: 25_000_000_000, 2001: 25_000_000_000}, [1, 1]),
        ({year: 1 for year in range(1900, 2000)}, [99, 1]),
    ],
)
def test_split_annual_release_respects_record_limits(tmp_path, sizes, counts):
    years, result = _split(tmp_path, sizes)
    assert result.returncode == 0, result.stderr
    records = json.loads(result.stdout)
    assert [len(record["years"]) for record in records] == counts
    assert {year: entry for record in records for year, entry in record["years"].items()} == years
    for record in records:
        assert (record["dataset"], record["variable"]) == ("Test_Data", "Precipitation")
        first, last = min(record["years"]), max(record["years"])
        assert list(record["years"]) == [str(year) for year in range(int(first), int(last) + 1)]
        manifest_size = len(json.dumps(record, indent=2, sort_keys=True).encode()) + 1
        assert sum(entry["size"] for entry in record["years"].values()) + manifest_size <= 50_000_000_000


def test_split_annual_release_counts_parts_as_separate_zenodo_objects(tmp_path):
    parts = [{"size": 1, "sha256": "b" * 64}] * 51
    years, result = _split(tmp_path, {2000: 51, 2001: 51}, {2000: parts, 2001: parts})

    assert result.returncode == 0, result.stderr
    assert [record["years"] for record in json.loads(result.stdout)] == [
        {"2000": years["2000"]},
        {"2001": years["2001"]},
    ]


@pytest.mark.parametrize(
    ("sizes", "error"),
    [
        ({2000: 1, 2002: 1}, "requires consecutive years"),
        ({2000: 50_000_000_000}, "exceed the default Zenodo record capacity"),
    ],
)
def test_split_annual_release_rejects_incomplete_or_oversize_input(tmp_path, sizes, error):
    _, result = _split(tmp_path, sizes)
    assert result.returncode == 2
    assert error in result.stderr
    assert not result.stdout


def _build(*args):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "Test_Data", *args], capture_output=True, text=True, check=False
    )


def test_build_adds_and_replaces_years_deterministically(tmp_path):
    from hashlib import sha256

    source = tmp_path / "original.yaml"
    old = {str(y): {"filename": f"a_{y}.nc", "size": 1, "sha256": "a" * 64} for y in (2000, 2001)}
    source.write_text(json.dumps({"record_id": 12, "years": old}))
    assignments = []
    for year in (2001, 2002):
        path = tmp_path / f"new_{year}.nc"
        path.write_bytes(str(year).encode())
        assignments.append(f"--year={year}={path}")
    args = ("Sensible_Heat_Flux", "--from-yaml", source)
    built = _build(*args, *assignments)
    assert built.returncode == 0, built.stderr
    assert built.stdout == _build(*args, *reversed(assignments)).stdout
    result = json.loads(built.stdout)
    assert result["variable"] == "Sensible_Heat"
    assert result["years"]["2000"] == old["2000"]
    for year in ("2001", "2002"):
        assert result["years"][year] == {
            "filename": f"new_{year}.nc",
            "size": 4,
            "sha256": sha256(year.encode()).hexdigest(),
        }
    repeated = _build(*args, assignments[0], assignments[0])
    assert repeated.returncode == 2 and "more than once" in repeated.stderr


def test_shared_variable_builder_requires_a_single_record(tmp_path):
    inputs = []
    expected = {}
    for name in ("Sensible_Heat", "Latent_Heat"):
        source = tmp_path / f"{name}.yaml"
        expected[name] = {"2000": {"filename": f"{name}_2000.nc", "size": 12, "sha256": "a" * 64}}
        source.write_text(json.dumps({"record_id": 1, "years": expected[name]}))
        inputs.append(f"--variable-yaml={name}={source}")
    built = _build(*inputs)
    assert built.returncode == 0, built.stderr
    assert json.loads(built.stdout) == {"dataset": "Test_Data", "variables": expected}
    source.write_text(json.dumps({"record_id": 2, "years": expected["Latent_Heat"]}))
    conflicting = _build(*inputs)
    assert conflicting.returncode == 2 and "same Zenodo record" in conflicting.stderr
    assert not conflicting.stdout
