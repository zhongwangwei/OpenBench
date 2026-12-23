"""Common station and time support for a single comparison phase."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import logging

import numpy as np
import pandas as pd

from openbench.data.coordinates import valid_station_location
from openbench.data.station_missing import StationDataUnavailable
from openbench.data.time_utils import normalize_station_time, station_gap_index

# Frames are read by the driver. Workers get only the changed time selections on the handler.
_CURRENT: ContextVar[_CommonStations | None] = ContextVar("comparison_stations", default=None)


class _CommonClockError(ValueError):
    """Raised when a station's normalized timestamps are duplicated or invalid."""


def comparison_frame(root, item, ref, sim):
    current = _CURRENT.get()
    if current is not None and current.root == Path(root):
        if (item, ref) in current.errors:
            raise current.errors[(item, ref)]
        return current.frames.get((item, ref, sim))
    return None


def cached_pair(root, key):
    current = _CURRENT.get()
    if current is not None and current.root == Path(root):
        return current.pairs.get(key)
    return None


def ensure_redraw_pair(root, item, ref, sim, station_id):
    current = _CURRENT.get()
    if current is not None and current.root == Path(root):
        current.ensure_redraw_station(item, ref, station_id)


def ensure_redraw_group(root, item, ref):
    current = _CURRENT.get()
    if current is not None and current.root == Path(root):
        current.ensure_redraw_group(item, ref)


def is_resolving_redraw(root, item, ref, station_id) -> bool:
    current = _CURRENT.get()
    return bool(
        current is not None and current.root == Path(root) and (item, ref, station_id) in current._resolving_redraw
    )


def select_common(pair, selection, freq):
    if selection is None:
        return pair
    normalize, packed, target = selection
    if normalize:
        pair = tuple(normalize_station_time(x, freq) for x in pair)
    if packed is not None:
        keep = np.unpackbits(packed, count=pair[0].sizes["time"]).astype(bool)
        # Retain interior gaps so lagged metrics never bridge a missing period.
        valid = np.flatnonzero(keep)
        window = slice(valid[0], valid[-1] + 1)
        pair = tuple(x.isel(time=window).where(keep[window]) for x in pair)
    if target is not None:
        pair = tuple(x.reindex(time=target) for x in pair)
    return pair


def _common_pairs(pairs, freq):
    """Intersect finite samples by timestamp, preserving the original station file names."""
    clocks = [s.indexes["time"] for s, o in pairs]
    normalize = any(not clocks[0].equals(clock) for clock in clocks[1:])
    if normalize:
        clocks = [normalize_station_time(s, freq).indexes["time"] for s, o in pairs]
    shared = None
    for (s, o), clock in zip(pairs, clocks, strict=True):
        if s.dims != ("time",) or o.dims != ("time",) or not clock.is_unique or clock.hasnans:
            raise _CommonClockError("Common station comparisons require one value per time period")
        valid = clock[np.isfinite(s.values) & np.isfinite(o.values)]
        shared = valid if shared is None else shared.intersection(valid, sort=False)
    if shared is None or shared.empty:
        return []
    target = None
    if any(not clocks[0].equals(clock) for clock in clocks[1:]):
        target = clocks[0]
        for clock in clocks[1:]:
            target = target.union(clock)
        target = target[(target >= shared[0]) & (target <= shared[-1])]
    expanded = station_gap_index(clocks[0] if target is None else target, freq)
    if expanded is not None:
        target = expanded[(expanded >= shared[0]) & (expanded <= shared[-1])]
    result = []
    for pair, clock in zip(pairs, clocks, strict=True):
        packed = None if len(clock) == len(shared) else np.packbits(clock.isin(shared))
        # A different year range normally needs only the packed mask, not a full index per worker.
        missing = target if target is not None and not target.isin(clock).all() else None
        selection = (normalize, packed, missing) if normalize or packed is not None or missing is not None else None
        result.append((select_common(pair, selection, freq), selection))
    return result


def _same_site(rows):
    """For a gridded reference, independent station networks must agree on location."""
    first = None
    for row in rows:
        for source in ("sim", "ref"):
            try:
                lat, lon = float(row.get(source + "_lat")), float(row.get(source + "_lon"))
            except (TypeError, ValueError, OverflowError):
                continue
            if valid_station_location(lon, lat):
                break
        else:
            return False
        if first is None:
            first = lat, lon
        elif abs(lat - first[0]) > 1e-5 or abs((lon - first[1] + 180) % 360 - 180) > 1e-5:
            return False
    return first is not None


class _CommonStations:
    def __init__(self, root):
        self.root = Path(root)
        self.frames = {}
        self.errors = {}
        self.selections = {}
        self.pairs = {}
        self.redraw_groups = {}
        self.verified_redraw: set[tuple] = set()
        self._prepared_redraw_groups: set[tuple] = set()
        self._resolving_redraw: set[tuple] = set()
        self.remaining = 32 * 1024**2

    def ensure_redraw_group(self, item, ref):
        entry = self.redraw_groups.get((item, ref))
        if entry is None or (item, ref) in self._prepared_redraw_groups:
            return
        _handler, _context, sources, saved_frames, _ref_var = entry
        ids = saved_frames[sources[0]].index
        for frame in saved_frames.values():
            ids = ids.intersection(frame.index, sort=False)
        for station_id in ids:
            self.ensure_redraw_station(item, ref, station_id)
        self._prepared_redraw_groups.add((item, ref))

    def ensure_redraw_station(self, item, ref, station_id):
        from openbench.core._comparison_helpers import _load_station_pair

        entry = self.redraw_groups.get((item, ref))
        if entry is None:
            return
        group_key = (item, ref, station_id)
        if group_key in self.verified_redraw or group_key in self._resolving_redraw:
            return
        handler, context, sources, saved_frames, ref_var = entry
        if any(station_id not in saved_frames[sim].index for sim in sources):
            return
        sn, rn = context.namelists.simulation, context.namelists.reference
        records = [saved_frames[sim].loc[station_id] for sim in sources]
        self._resolving_redraw.add(group_key)
        try:
            pairs = [
                _load_station_pair(
                    handler,
                    self.root,
                    item,
                    ref,
                    sim,
                    row,
                    ref_var,
                    sn[item].get(sim + "_varname") or item,
                    ref_nml=rn,
                    sim_nml=sn,
                )
                for sim, row in zip(sources, records, strict=True)
            ]
            matched = _common_pairs(pairs, handler.compare_tim_res)
            if not matched:
                raise ValueError(
                    f"Common time window could not be reconstructed for {item}/{ref}/{station_id} "
                    "during redraw. Run --comparison-only first."
                )
            for sim, row, (pair, _selection) in zip(sources, records, matched, strict=True):
                actual_count = int(np.isfinite(pair[0].values).sum())
                actual_start = str(pair[0].indexes["time"][0])
                actual_end = str(pair[0].indexes["time"][-1])
                if "common_time_count" in row and pd.notna(row["common_time_count"]):
                    if actual_count != int(row["common_time_count"]):
                        raise ValueError(
                            f"Common time window changed for {item}/{ref}/{sim}/{station_id} "
                            "during redraw; run --comparison-only first."
                        )
                if "common_start" in row and pd.notna(row["common_start"]):
                    if actual_start != str(row["common_start"]):
                        raise ValueError(
                            f"Common time window changed for {item}/{ref}/{sim}/{station_id} "
                            "during redraw; run --comparison-only first."
                        )
                if "common_end" in row and pd.notna(row["common_end"]):
                    if actual_end != str(row["common_end"]):
                        raise ValueError(
                            f"Common time window changed for {item}/{ref}/{sim}/{station_id} "
                            "during redraw; run --comparison-only first."
                        )
            for sim, (pair, selection) in zip(sources, matched, strict=True):
                key = (item, ref, sim, station_id)
                if selection is not None:
                    self.selections[key] = selection
                size = sum(x.nbytes + x.time.nbytes for x in pair) + 8192
                if size <= self.remaining:
                    self.pairs[key] = pair
                    self.remaining -= size
            self.verified_redraw.add(group_key)
        finally:
            self._resolving_redraw.discard(group_key)

    def prepare(self, handler, context, item, ref, sources, *, redraw):
        from openbench.core._comparison_helpers import _load_station_pair, _station_evaluation_frame, _write_csv_atomic
        from openbench.core.evaluation import Evaluation_stn

        from openbench.util.station_ids import read_station_csv

        sn, rn = context.namelists.simulation, context.namelists.reference
        folder = self.root / "comparisons" / "Common_Stations"
        outputs = {sim: folder / f"{item}_stn_{ref}_{sim}_evaluations.csv" for sim in sources}
        group = json.dumps(sorted(sources))
        freq = handler.compare_tim_res
        ref_var = rn[item].get(ref + "_varname") or item
        if redraw:
            saved_frames = {}
            for sim, path in outputs.items():
                if not path.exists():
                    raise ValueError(f"Missing common station comparison {path}. Run --comparison-only first.")
                saved = read_station_csv(path, extra_id_columns=("qresv_in_native_id",))
                if "common_models" not in saved or not saved.common_models.eq(group).all():
                    raise ValueError(f"Changed station group for {item}/{ref}. Run --comparison-only first.")
                if (
                    saved.ID.isna().any()
                    or saved.ID.astype(str).str.strip().eq("").any()
                    or saved.ID.duplicated().any()
                ):
                    raise ValueError(f"{item}/{ref}/{sim}: missing or duplicate station IDs")
                self.frames[item, ref, sim] = saved
                saved_frames[sim] = saved.set_index("ID", drop=False)
            self.redraw_groups[(item, ref)] = (handler, context, tuple(sources), saved_frames, ref_var)
            return
        frames = {}
        for sim in sources:
            frame = _station_evaluation_frame(self.root, item, ref, sim)
            if frame.ID.isna().any() or frame.ID.astype(str).str.strip().eq("").any() or frame.ID.duplicated().any():
                raise ValueError(f"{item}/{ref}/{sim}: missing or duplicate station IDs")
            if "status" in frame:
                frame = frame.loc[frame.status != "unavailable"]
            frames[sim] = frame.set_index("ID", drop=False)
        ids = frames[sources[0]].index
        for frame in frames.values():
            ids = ids.intersection(frame.index, sort=False)
        evaluators = {}
        rows: dict[str, list[dict]] = {sim: [] for sim in sources}
        clock_errors: list[str] = []
        network = bool(set(context.score_vars) & {"Overall_Score", "nSpatialScore"})
        for station_id in ids:
            records = [frames[sim].loc[station_id] for sim in sources]
            if rn[item][ref + "_data_type"] != "stn" and not _same_site(records):
                continue
            try:
                pairs = [
                    _load_station_pair(
                        handler,
                        self.root,
                        item,
                        ref,
                        sim,
                        row,
                        ref_var,
                        sn[item].get(sim + "_varname") or item,
                        ref_nml=rn,
                        sim_nml=sn,
                    )
                    for sim, row in zip(sources, records, strict=True)
                ]
                matched = _common_pairs(pairs, freq)
            except StationDataUnavailable:
                continue
            except _CommonClockError as exc:
                clock_errors.append(f"{station_id}: {exc}")
                logging.warning("Skipping station %s in %s/%s common comparison: %s", station_id, item, ref, exc)
                continue
            if not matched:
                continue
            for sim, row, (pair, selection) in zip(sources, records, matched, strict=True):
                key = (item, ref, sim, station_id)
                if selection is not None:
                    self.selections[key] = selection
                # Reuse loaded series in serial comparisons without retaining an unbounded network.
                size = sum(x.nbytes + x.time.nbytes for x in pair) + 8192
                if size <= self.remaining:
                    self.pairs[key] = pair
                    self.remaining -= size
                values = row.to_dict()
                values["common_models"] = group
                values["common_time_count"] = int(np.isfinite(pair[0].values).sum())
                values["common_start"] = str(pair[0].indexes["time"][0])
                values["common_end"] = str(pair[0].indexes["time"][-1])
                if network or selection is not None:
                    if sim not in evaluators:
                        info = dict(context.namelists.main["general"])
                        info.update(
                            casedir=str(self.root),
                            item=item,
                            ref_source=ref,
                            sim_source=sim,
                            ref_varname=ref_var,
                            sim_varname=sn[item].get(sim + "_varname") or item,
                            metrics=context.metric_vars,
                            scores=context.score_vars,
                            station_plots=False,
                            compare_tim_res=freq,
                        )
                        evaluators[sim] = Evaluation_stn(info, {})
                    values.update(evaluators[sim]._station_pair_metrics(*pair, station_id))
                rows[sim].append(values)
        count = len(rows[sources[0]])
        if not count:
            detail = f" (skipped stations due to clock errors: {clock_errors[0]})" if clock_errors else ""
            raise ValueError(
                f"{item}/{ref}: no common stations with shared finite time steps across {', '.join(sources)}{detail}"
            )
        logging.info("%s/%s: comparing %d common stations across %s", item, ref, count, ", ".join(sources))
        folder.mkdir(parents=True, exist_ok=True)
        for sim in sources:
            result = pd.DataFrame(rows[sim])
            if sim in evaluators:
                evaluators[sim]._finish_station_scores(result)
            self.frames[item, ref, sim] = result
            _write_csv_atomic(result, str(outputs[sim]), index=False)


@contextmanager
def common_station_comparisons(handler, context, root, items, *, redraw=False, errors=None, comparison_vars=None):
    from openbench.core._comparison_helpers import _comparison_sim_groups
    from openbench.core._comparison_lead_time import FORECAST_COMPARISON_ITEMS

    if comparison_vars is not None and set(comparison_vars) <= FORECAST_COMPARISON_ITEMS:
        yield
        return

    sn, rn = context.namelists.simulation, context.namelists.reference
    state = _CommonStations(root)
    for item in items:
        sims = sn.get("general", {}).get(item + "_sim_source", [])
        if isinstance(sims, str) or len(sims) < 2:
            continue
        refs = rn.get("general", {}).get(item + "_ref_source", [])
        for ref in [refs] if isinstance(refs, str) else refs:
            sources = _comparison_sim_groups(item, sims, ref, sn, rn).get("stn", [])
            if len(sources) > 1:
                try:
                    state.prepare(handler, context, item, ref, sources, redraw=redraw)
                except ValueError as exc:
                    from openbench.core._comparison_lead_time import parse_lead_label

                    parsed_leads = [parse_lead_label(s) for s in sources]
                    if (
                        not isinstance(exc, _CommonClockError)
                        and "no common stations with shared finite time steps" in str(exc)
                        and all(info is not None for info in parsed_leads)
                        and len({info[1] for info in parsed_leads}) > 1
                    ):
                        logging.warning(
                            "Disjoint forecast lead windows for %s/%s (%s); skipping common-station intersection "
                            "and using per-lead station frames",
                            item,
                            ref,
                            ", ".join(sources),
                        )
                        continue
                    state.errors[(item, ref)] = exc
                    if errors is None:
                        raise
                    errors.append((item, ref, exc))
                    logging.exception("Common station comparison preparation failed for %s/%s", item, ref)
                except Exception as exc:
                    state.errors[(item, ref)] = exc
                    if errors is None:
                        raise
                    errors.append((item, ref, exc))
                    logging.exception("Common station comparison preparation failed for %s/%s", item, ref)
    if state.frames:
        handler._common_station_selections = state.selections
        handler._common_station_verified = state.verified_redraw
        handler._common_station_redraw_groups = set(state.redraw_groups)
    token = _CURRENT.set(state)
    try:
        yield
    finally:
        _CURRENT.reset(token)
        if state.frames:
            for attr in (
                "_common_station_selections",
                "_common_station_verified",
                "_common_station_redraw_groups",
            ):
                if hasattr(handler, attr):
                    delattr(handler, attr)
