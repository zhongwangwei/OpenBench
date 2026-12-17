"""Component availability for the Overall Score, separate from score outputs."""

import json
import logging
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

from openbench.util.netcdf import write_file_atomic, write_netcdf_atomic

NAMES = ("nBiasScore", "nRMSEScore", "nPhaseScore", "nIavScore", "nSpatialScore")
WEIGHTS = (1, 2, 1, 1, 1)


@contextmanager
def optional_diagnostics(evaluator):
    """Keep failures in auxiliary data or output separate from the primary score."""
    try:
        yield
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        logging.warning("Could not produce Overall_Score diagnostics for %s: %s", evaluator.item, exc)


def prepare_diagnostics(components, overall, paired):
    """Materialize scores and compact masks together, sharing one Dask graph."""
    overall, paired, *fields = xr.broadcast(*xr.align(overall, paired, *components, join="exact"))
    masks = {name + "_valid_mask": np.isfinite(field).astype("int8") for name, field in zip(NAMES, fields, strict=True)}
    return xr.Dataset({**masks, "Overall_Score": overall, "paired_data_mask": paired.astype("int8")}).load()


def _publish(target, dataset, summary, stations, overall):
    """Publish a complete pair of artifacts without replacing a prior evaluation."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".pending-") as folder:
        stage = Path(folder)
        if stations is None:
            write_netcdf_atomic(dataset, stage / "component_validity.nc")
        else:
            frame = dataset.to_dataframe().reset_index(drop=True)
            frame.insert(0, "ID", np.asarray(stations))
            frame["Overall_Score"] = overall.values
            write_file_atomic(
                stage / "component_validity.csv", lambda path: frame.to_csv(path, index=False), suffix=".tmp.csv"
            )
        write_file_atomic(
            stage / "summary.json",
            lambda path: path.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
            suffix=".tmp.json",
        )
        for run in count():
            candidate = target.with_name(f"{target.name}__run_{run}") if run else target
            if candidate.exists():
                continue
            try:
                return stage.rename(candidate)
            except OSError:
                if not candidate.exists():
                    raise


def write_diagnostics(evaluator, data, *, stations=None, vkey=""):
    """Summarize masks in memory and publish after the primary score has been saved."""
    overall = data.Overall_Score
    dataset = data.drop_vars("Overall_Score")
    valid = [dataset[name + "_valid_mask"] for name in NAMES]
    counts = sum(valid)
    dataset["valid_component_count"] = counts
    dataset["valid_weight_sum"] = sum(mask * weight for mask, weight in zip(valid, WEIGHTS))
    dataset["all_five_valid_mask"] = (counts == len(NAMES)).astype("int8")
    for name in dataset:
        dataset[name].attrs = {"units": "1", "long_name": name}
        if name.endswith("mask"):
            dataset[name].attrs.update(
                flag_values=np.array([-1, 0, 1], dtype="int8"),
                flag_meanings="outside_domain invalid valid",
                comment="All supplied coordinates are in-domain; -1 reserved for explicit domain exclusion.",
            )
    dataset.valid_component_count.attrs.update(valid_min=0, valid_max=len(NAMES))
    dataset.valid_weight_sum.attrs.update(valid_min=0, valid_max=sum(WEIGHTS), comment="Component weights 1,2,1,1,1")

    total = counts.size
    histogram = np.bincount(counts.values.ravel(), minlength=len(NAMES) + 1)
    finite = np.isfinite(overall.values)
    spatial = valid[-1].values
    valid_counts = {name: int(np.count_nonzero(mask.values)) for name, mask in zip(NAMES, valid)}
    summary = {
        "item": evaluator.item,
        "reference": evaluator.ref_source,
        "simulation": evaluator.sim_source,
        "total_locations": total,
        "paired_data_locations": int(dataset.paired_data_mask.sum()),
        "domain_definition": "All supplied evaluation coordinates, including unpaired locations.",
        "fraction_denominator": "total_locations",
        "valid_component_counts": {
            str(k): {"count": int(n), "fraction": int(n) / total if total else 0.0} for k, n in enumerate(histogram)
        },
        "components": {name: {"valid": n, "missing": total - n} for name, n in valid_counts.items()},
        "spatial_only": int(np.count_nonzero(spatial & (counts.values == 1))),
        "any_nonspatial": int(np.count_nonzero(counts.values > spatial)),
        "finite_overall": int(finite.sum()),
        "finite_overall_incomplete": int(np.count_nonzero(finite & (counts.values < len(NAMES)))),
    }
    label = f"{evaluator.item}__ref__{evaluator.ref_source}__sim__{evaluator.sim_source}{vkey}"
    if "/" in label or "\\" in label:
        raise ValueError("Diagnostic task labels must be single path components")
    target = _publish(
        Path(evaluator.casedir) / "diagnostics" / "overall_score" / label, dataset, summary, stations, overall
    )
    logging.info("Overall_Score diagnostics for %s locations saved in %s", total, target)
    if summary["finite_overall_incomplete"]:
        logging.warning(
            "%d Overall_Score values use renormalized weights because some components are missing. See %s",
            summary["finite_overall_incomplete"],
            target,
        )
    return summary
