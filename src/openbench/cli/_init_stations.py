"""Prepare only the station cases accepted in the configuration wizard."""

from __future__ import annotations

import json
from contextlib import nullcontext
from hashlib import sha256
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from openbench.cli._scan_outputs import (
    UnmanagedStationDirectory,
    _is_link,
    _path_key,
    mark_station_directory,
    publish_artifact,
    validate_destinations,
)

_INPUTS = ".openbench-init-inputs.json"


def _source_digest(result) -> str:
    """Track station membership, file changes and coordinate/year tables without opening NetCDF."""
    from openbench.data.coordinates import list_nc_directory
    from openbench.data.sim_scanner import _file_stamp, _is_excluded, case_time_position
    from openbench.data.station_scanner import _iter_station_child_dirs, station_metadata_paths

    digest = sha256()

    def record(value):
        digest.update(ascii(value).encode("ascii") + b"\n")

    def excluded(path):
        return _is_excluded(path, result._exclude)

    def files_in(directory):
        _, names = list_nc_directory(directory)
        for name in names:
            path = directory / name
            record((str(path), _file_stamp(path)))
        return bool(names)

    record(sorted(result._exclude))
    for case in result.cases:
        root = case.root_dir
        record((case.label, str(root), case.station_layout, case_time_position(case), case.tim_res))
        if not files_in(root):
            for child in _iter_station_child_dirs(root, excluded):
                history = child / "history"
                if history.is_dir():
                    if not excluded(history):
                        files_in(history)
                else:
                    files_in(child)
        for table in station_metadata_paths(root):
            if table.is_file():
                record((str(table), _file_stamp(table)))
    return digest.hexdigest()


def _read_record(target):
    try:
        saved = json.loads((target / _INPUTS).read_bytes())
    except (ValueError, OSError, RecursionError):
        return {}
    return saved if isinstance(saved, dict) else {}


class InitStationLists:
    """Keep prepared files private until the wizard writes the matching YAML."""

    def __init__(self, output):
        self.output = Path(output)
        self.temp: TemporaryDirectory | None = None
        self.result = None

    def close(self):
        self.result = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None

    def _destination(self):
        from openbench.config.user_settings import get_user_config_dir

        # When init runs inside a simulation tree, even a numbered sibling
        # of the YAML could be mistaken for station inputs on the next scan.
        roots = {_path_key(root) for root in self.inputs}
        folder = self.output.parent
        folder_key = _path_key(folder)
        if any(folder_key.is_relative_to(root) for root in roots):
            folder = get_user_config_dir().absolute() / "station_lists"
            folder_key = _path_key(folder)
            if any(folder_key.is_relative_to(root) for root in roots):
                raise click.ClickException(
                    "Both the YAML and the OpenBench station list folder are inside simulation inputs. "
                    "Use --output to write the YAML outside the simulation directories or use --manual-station-lists."
                )
            click.echo(f"  Keeping generated station lists outside simulation inputs in {folder}")

        # A previous sim scan, an edited CSV and another YAML with the same
        # stem all belong to the user. Never replace or adopt those files.
        base = f"{self.output.stem}_sim_station_lists"
        for i in count(1):
            target = folder / (base if i == 1 else f"{base}_{i}")
            if _is_link(target) or (target.exists() and not target.is_dir()):
                continue
            target_key = _path_key(target)
            if any(root.is_relative_to(target_key) for root in roots):
                continue
            try:
                validate_destinations(self.output, None, target, self.inputs)
            except UnmanagedStationDirectory:
                continue
            saved = _read_record(target)
            if not target.exists() or not any(target.iterdir()) or saved.get("owner") == self.owner:
                return target, saved

    def publish(self):
        if self.result is None:
            return nullcontext()
        # The user may have spent several minutes in the remaining wizard steps.
        if _source_digest(self.result) != self.signature:
            raise click.ClickException("Station inputs changed during setup. Please run init again.")
        validate_destinations(self.output, None, self.target, self.inputs)
        if _read_record(self.target) != self.previous:
            raise click.ClickException("Station lists changed during setup. Please run init again.")
        if self.temp is None:
            return nullcontext()
        return publish_artifact(Path(self.temp.name), self.target)

    def prepare(self, result, inputs):
        from openbench.cli.sim import _rebase_station_artifacts, _show_scan_details, _with_scan_progress
        from openbench.data._station_header import StationIndex
        from openbench.data.sim_scanner import materialize_station_cases, station_case_labels

        self.result = result
        self.inputs = inputs
        self.owner = str(self.output.resolve())
        self.target, self.previous = self._destination()
        self.signature = _source_digest(result)
        years = self.previous.get("years")
        if (
            self.previous.get("signature") == self.signature
            and isinstance(years, dict)
            and all(case.label in years for case in result.cases)
        ):
            for case, label in station_case_labels(result.cases):
                case.fulllist = self.target / label / f"{label}_stations.csv"
                case.years = years[case.label]
                click.echo(f"  Reusing station CSV for {case.label}: {case.fulllist}")
            return

        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.temp = TemporaryDirectory(prefix=".ob-init-", dir=self.target.parent)
        staged = Path(self.temp.name)
        for case in result.cases:
            result._station_indexes[case.root_dir] = StationIndex(case.root_dir)
            click.echo(f"  Preparing station CSV for {case.label}...")
        _with_scan_progress(materialize_station_cases, result, staged, allow_partial=False)
        for case in result.cases:
            if case.station_dropped_sites or not case.station_count or not case.fulllist:
                if getattr(case, "damaged_files", None):
                    _show_scan_details({"damaged_files": case.damaged_files})
                dropped = ", ".join(case.station_dropped_sites[:5]) or "no valid stations"
                raise click.ClickException(
                    f"Incomplete station list for {case.label}: {dropped}. "
                    "Check the station inputs or inspect them with openbench sim scan."
                )
        _rebase_station_artifacts(result, staged, self.target)
        saved = {
            "owner": self.owner,
            "signature": self.signature,
            "years": {case.label: case.years for case in result.cases},
        }
        (staged / _INPUTS).write_text(json.dumps(saved), encoding="utf-8")
        mark_station_directory(staged)
        for case in result.cases:
            click.echo(f"  Station CSV for {case.label} ({case.station_count} stations): {case.fulllist}")
