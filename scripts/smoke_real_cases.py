#!/usr/bin/env python3
"""Reusable, host-agnostic smoke validation against real simulation directories.

Usage:
    OPENBENCH_HOME=/tmp/ob-home python scripts/smoke_real_cases.py \
        --sim-root /path/to/OpenBench/Simulation \
        --only ecmwf,cresm,cwrf,wrf,icon
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import xarray as xr

import openbench.core.comparison  # noqa: F401  # registers make_scenarios_comparison_Lead_Time_Skill
from openbench.config.adapter import build_fig_nml
from openbench.config.schema import ProjectConfig, SimulationEntry
from openbench.core._comparison_lead_time import LeadTimeSkillComparisonMixin, parse_lead_label
from openbench.core.evaluation import Evaluation_grid
from openbench.data.forecast import discover_forecast_runs, prepare_entry
from openbench.data.sim_scanner import scan_simulation_roots
from openbench.util.netcdf import netcdf_backend, write_netcdf_atomic

ALL_SUITES = ("ecmwf", "cresm", "cwrf", "wrf", "icon", "mpas", "cama", "wrf-hydro")


def _find_subdir(root: Path, *candidates: str) -> Path | None:
    for name in candidates:
        cand = root / name
        if cand.is_dir():
            return cand
    return None


def _run_scan(path: Path, label: str) -> list:
    result = scan_simulation_roots([str(path)])
    cases = getattr(result, "cases", result)
    print(f"  [{label}] scan discovered {len(cases)} case(s) under {path}")
    return list(cases)


def _smoke_ecmwf(sim_root: Path, work_dir: Path) -> None:
    ecmwf_root = _find_subdir(sim_root, "ECMWF")
    if ecmwf_root is None:
        raise FileNotFoundError(f"ECMWF directory not found under {sim_root}")
    _run_scan(ecmwf_root, "ecmwf")

    project = ProjectConfig(
        name="smoke_ecmwf",
        output_dir=str(work_dir / "ecmwf_out"),
        years=[2000, 2030],
        lat_range=[-90.0, 90.0],
        lon_range=[-180.0, 180.0],
        tim_res="Day",
        grid_res=1.0,
        min_year_threshold=0,
    )
    out_dir = Path(project.output_dir) / project.name
    out_dir.mkdir(parents=True, exist_ok=True)

    lead_sources: list[str] = []
    obs_da: xr.DataArray | None = None
    for model_name, subdir_name in (("IFS", "IFS"), ("AIFS", "AIFS")):
        model_dir = _find_subdir(ecmwf_root, subdir_name)
        if model_dir is None:
            continue
        try:
            layout, runs = discover_forecast_runs(model_dir, {"layout": "file_per_init_step"})
        except Exception:
            try:
                layout, runs = discover_forecast_runs(model_dir, {"layout": "file_per_init"})
            except Exception:
                continue
        if not runs:
            continue
        for lead_start, lead_end in ((0, 24), (24, 48)):
            label = f"{model_name}_{lead_start}h_{lead_end}h"
            entry = SimulationEntry(
                model=model_name,
                root_dir=str(model_dir),
                forecast={"layout": layout, "lead_window": [lead_start, lead_end]},
            )
            try:
                prepared = prepare_entry(
                    entry,
                    project,
                    ["Precipitation"],
                    label=label,
                    mode="run",
                )
            except Exception as exc:
                print(f"  [ecmwf] skip {label}: {exc}")
                continue
            nc_files = sorted(Path(prepared.root_dir).glob("*.nc"))
            if not nc_files:
                continue
            with xr.open_dataset(nc_files[0], engine=netcdf_backend()) as ds:
                da = ds[next(iter(ds.data_vars))].load()
            finite = int(np.isfinite(da.values).sum())
            print(f"  [ecmwf] {label}: shape={da.shape} finite={finite}")
            if finite == 0:
                raise AssertionError(f"{label} produced no finite values")
            if obs_da is None:
                obs_da = da.copy()
            item = "Precipitation"
            ref_path = out_dir / "data" / f"{item}_ref_SmokeRef_{item}.nc"
            sim_path = out_dir / "data" / f"{item}_sim_{label}_{item}.nc"
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            write_netcdf_atomic(obs_da.to_dataset(name=item), ref_path)
            write_netcdf_atomic(da.to_dataset(name=item), sim_path)
            info = {
                "item": item,
                "ref_source": "SmokeRef",
                "sim_source": label,
                "ref_varname": item,
                "sim_varname": item,
                "casedir": str(out_dir),
                "metrics": ["RMSE", "bias"],
                "scores": [],
                "num_cores": 1,
                "only_drawing": False,
                "compare_tim_res": "Day",
                "compare_grid_res": project.grid_res,
                "min_lon": project.lon_range[0],
                "max_lon": project.lon_range[1],
                "min_lat": project.lat_range[0],
                "max_lat": project.lat_range[1],
                "syear": int(da["time"].dt.year.min()),
                "eyear": int(da["time"].dt.year.max()),
                "min_year": 0,
            }
            ev = Evaluation_grid(info, build_fig_nml())
            ev.make_Evaluation()
            lead_sources.append(label)

    if lead_sources:
        assert all(parse_lead_label(s) is not None for s in lead_sources)

        class _Harness(LeadTimeSkillComparisonMixin):
            weight = "area"

        item = "Precipitation"
        sim_nml = {
            "general": {f"{item}_sim_source": lead_sources},
            item: {f"{s}_data_type": "grid" for s in lead_sources},
        }
        ref_nml = {
            "general": {f"{item}_ref_source": "SmokeRef"},
            item: {"SmokeRef_data_type": "grid", "SmokeRef_varname": item},
        }
        _Harness().scenarios_Lead_Time_Skill_comparison(
            str(out_dir),
            sim_nml,
            ref_nml,
            [item],
            [],
            ["RMSE", "bias"],
            {"saving_format": "png", "dpi": 100},
        )
        csv_path = out_dir / "comparisons" / "Lead_Time_Skill" / f"Lead_Time_Skill_{item}_SmokeRef.csv"
        if not csv_path.is_file():
            raise AssertionError(f"Expected Lead_Time_Skill CSV at {csv_path}")
        print(f"  [ecmwf] Lead_Time_Skill generated: {csv_path.name}")

    ens_dir = _find_subdir(ecmwf_root, "AIFS-ENS", "aifs-ens", "AIFS_ENS")
    if ens_dir is not None:
        try:
            layout, runs = discover_forecast_runs(ens_dir, {"layout": "file_per_init_step"})
        except Exception:
            layout, runs = discover_forecast_runs(ens_dir, {"layout": "file_per_init"})
        if not runs:
            raise AssertionError(f"No ensemble forecast runs found under {ens_dir}")
        entry = SimulationEntry(
            model="AIFS",
            root_dir=str(ens_dir),
            forecast={"layout": layout, "lead_hours": 24, "member": "all"},
        )
        prepared = prepare_entry(entry, project, ["Precipitation"], label="AIFS_ENS_24h", mode="run")
        nc_files = sorted(Path(prepared.root_dir).glob("*.nc"))
        if not nc_files:
            raise AssertionError("AIFS-ENS produced no cached NetCDF files")
        with xr.open_dataset(nc_files[0], engine=netcdf_backend()) as ds:
            ens_da = ds[next(iter(ds.data_vars))].load()
        if "member" not in ens_da.dims:
            raise AssertionError(f"Expected 'member' dim in AIFS-ENS output, got {ens_da.dims}")
        # Use member 0 as synthetic verifying truth so ensemble mean has nonzero RMSE for Spread_Skill_Ratio.
        obs_ens = ens_da.isel(member=0, drop=True)
        item = "Precipitation"
        ref_path = out_dir / "data" / f"{item}_ref_EnsObs_{item}.nc"
        sim_path = out_dir / "data" / f"{item}_sim_AIFS_ENS_{item}.nc"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        write_netcdf_atomic(obs_ens.to_dataset(name=item), ref_path)
        write_netcdf_atomic(ens_da.to_dataset(name=item), sim_path)
        ens_metrics = ["CRPS", "Spread_Skill_Ratio", "Brier_Score", "RMSE"] + (
            ["BSS"] if int(ens_da.sizes.get("time", 0)) >= 2 else []
        )
        info = {
            "item": item,
            "ref_source": "EnsObs",
            "sim_source": "AIFS_ENS",
            "ref_varname": item,
            "sim_varname": item,
            "casedir": str(out_dir),
            "metrics": ens_metrics,
            "scores": [],
            "forecast_threshold": 0.1,
            "num_cores": 1,
            "only_drawing": False,
            "compare_tim_res": "Day",
            "compare_grid_res": project.grid_res,
            "min_lon": project.lon_range[0],
            "max_lon": project.lon_range[1],
            "min_lat": project.lat_range[0],
            "max_lat": project.lat_range[1],
            "syear": int(ens_da["time"].dt.year.min()),
            "eyear": int(ens_da["time"].dt.year.max()),
            "min_year": 0,
        }
        ev = Evaluation_grid(info, build_fig_nml())
        ev.make_Evaluation()
        for metric in ens_metrics:
            mpath = out_dir / "metrics" / f"{item}_ref_EnsObs_sim_AIFS_ENS_{metric}.nc"
            if not mpath.is_file():
                raise AssertionError(f"Missing ensemble metric output {mpath}")
        print(
            f"  [ecmwf] AIFS-ENS probabilistic metrics OK "
            f"(shape={ens_da.shape}, members={ens_da.sizes['member']}, metrics={ens_metrics})"
        )


def _smoke_cresm(sim_root: Path, work_dir: Path) -> None:
    cresm_root = _find_subdir(sim_root, "CAM6_CRESM_Guizhou")
    if cresm_root is None:
        raise FileNotFoundError(f"CAM6_CRESM_Guizhou not found under {sim_root}")
    _run_scan(cresm_root, "cresm")
    candidates = [cresm_root] + sorted(p for p in cresm_root.iterdir() if p.is_dir())
    found = None
    for cand in candidates:
        try:
            _, runs = discover_forecast_runs(cand, {"layout": "dir_per_init"})
            if runs:
                found = (cand, runs)
                break
        except ValueError:
            continue
    if found is None:
        raise AssertionError(f"No dir_per_init forecast runs found under {cresm_root}")
    print(f"  [cresm] discovered {len(found[1])} dir_per_init run(s) under {found[0].name}")


def _smoke_scan_only(sim_root: Path, label: str, *candidates: str) -> None:
    folder = _find_subdir(sim_root, *candidates)
    if folder is None:
        raise FileNotFoundError(f"{label} directory not found under {sim_root} (tried {candidates})")
    cases = _run_scan(folder, label)
    if not cases:
        raise AssertionError(f"No cases discovered under {folder}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test OpenBench against real simulation roots.")
    parser.add_argument("--sim-root", required=True, help="Root directory containing simulation folders.")
    parser.add_argument(
        "--only",
        default=",".join(ALL_SUITES),
        help=f"Comma-separated subset of suites to run (choices: {','.join(ALL_SUITES)}).",
    )
    parser.add_argument("--output-dir", default=None, help="Optional scratch output directory.")
    args = parser.parse_args(argv)

    sim_root = Path(args.sim_root).expanduser()
    if not sim_root.is_dir():
        print(f"ERROR: --sim-root does not exist: {sim_root}", file=sys.stderr)
        return 2

    requested = [item.strip().lower() for item in args.only.split(",") if item.strip()]
    unknown = [item for item in requested if item not in ALL_SUITES]
    if unknown:
        print(f"ERROR: unknown suite(s): {unknown}; valid: {list(ALL_SUITES)}", file=sys.stderr)
        return 2

    created_tmp = False
    if args.output_dir:
        work_dir = Path(args.output_dir).expanduser()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="openbench-smoke-"))
        created_tmp = True

    os.environ.setdefault("OPENBENCH_HOME", str(work_dir / "openbench_home"))
    os.environ.setdefault("MPLBACKEND", "Agg")

    failures: list[tuple[str, str]] = []
    runners = {
        "ecmwf": lambda: _smoke_ecmwf(sim_root, work_dir),
        "cresm": lambda: _smoke_cresm(sim_root, work_dir),
        "cwrf": lambda: _smoke_scan_only(sim_root, "cwrf", "CWRF"),
        "wrf": lambda: _smoke_scan_only(sim_root, "wrf", "WRF"),
        "icon": lambda: _smoke_scan_only(sim_root, "icon", "ICON"),
        "mpas": lambda: _smoke_scan_only(sim_root, "mpas", "MPAS"),
        "cama": lambda: _smoke_scan_only(sim_root, "cama", "CaMa-Flood", "CaMa"),
        "wrf-hydro": lambda: _smoke_scan_only(sim_root, "wrf-hydro", "WRF-Hydro", "WRFHydro"),
    }

    try:
        for name in requested:
            print(f"=== Smoke suite: {name} ===")
            try:
                runners[name]()
                print(f"PASS: {name}")
            except Exception as exc:
                failures.append((name, str(exc)))
                print(f"FAIL: {name}: {exc}", file=sys.stderr)
                traceback.print_exc()
    finally:
        if created_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)

    print(f"=== Summary: {len(requested) - len(failures)}/{len(requested)} passed ===")
    if failures:
        for name, msg in failures:
            print(f"  FAIL {name}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
