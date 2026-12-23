"""Dataclasses for registry descriptors (reference datasets and model profiles)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Union

from openbench.util.names import get_mapping_key_case_insensitive


def _optional_time_position(value: str | None) -> str | None:
    from openbench.data.time_position import TIME_POSITIONS

    if value is None:
        return None
    position = str(value).strip().lower()
    if position not in TIME_POSITIONS:
        raise ValueError(f"Invalid time_position {value!r}, expected one of {', '.join(TIME_POSITIONS)}")
    return position


@dataclass
class FallbackVar:
    """A fallback variable with its own unit and conversion expression."""

    varname: str
    varunit: str = ""
    convert: str = ""  # Python expression, e.g., "value * 12.011"

    def to_dict(self) -> dict:
        d: dict = {"varname": self.varname}
        if self.varunit:
            d["varunit"] = self.varunit
        if self.convert:
            d["convert"] = self.convert
        return d


@dataclass
class VariableMapping:
    """How a variable is stored in a dataset or model output.

    Primary variable: varname + varunit.
    Optional fallbacks: list of FallbackVar, tried in order when primary is missing.
    Each fallback has its own unit and a conversion expression to convert
    to the primary unit.

    Example in YAML:
        Gross_Primary_Productivity:
          varname: f_gpp
          varunit: "g m-2 s-1"
          fallbacks:
            - varname: f_assim
              varunit: "mol m-2 s-1"
              convert: "value * 12.011"
    """

    varname: Union[str, list[str]]  # str for primary, list[str] for legacy fallback format
    varunit: str
    prefix: str = ""
    suffix: str = ""
    sub_dir: Optional[str] = None
    fulllist: Optional[str] = None
    max_uparea: Optional[float] = None
    min_uparea: Optional[float] = None
    fallbacks: Optional[list[FallbackVar]] = None  # Fallback variables with unit conversion
    compute: Optional[str] = None  # Python expression to compute variable from dataset
    accumulated: Optional[str] = None  # "year", "day", or "run": values are running totals to difference per step
    prefix_fallback: Optional[list[str]] = None  # Alternative file prefix suffixes, e.g., ["_cama_", "_unitcat_"]
    years: Optional[list[int]] = None  # Reference-only coverage; defaults to dataset years.
    grid_res: Optional[float] = None  # Reference-only spacing when a dataset has mixed grids.

    vertical_datum: Optional[dict] = None
    time_position: Optional[str] = None
    stream: Optional[str] = None
    tim_res: Optional[str] = None
    data_groupby: Optional[str] = None
    pressure_level: Optional[float] = None
    filter_by_keys: Optional[dict] = None

    def __post_init__(self):
        self.time_position = _optional_time_position(self.time_position)
        if self.tim_res is not None or self.data_groupby is not None:
            layout = _model_streams(
                {"variable": {"tim_res": self.tim_res, "data_groupby": self.data_groupby}}, "model"
            )["variable"]
            self.tim_res = layout.get("tim_res")
        if self.grid_res is not None:
            self.grid_res = float(self.grid_res)
            if not 0 < self.grid_res <= 180:
                raise ValueError(f"Invalid reference variable grid_res: {self.grid_res}")
        if self.vertical_datum is None:
            return
        from openbench.data.vertical_datum import normalize_vertical_datum_spec

        self.vertical_datum = normalize_vertical_datum_spec(self.vertical_datum)

    def to_dict(self) -> dict:
        d: dict = {"varname": self.varname, "varunit": self.varunit}
        for key in ("stream", "tim_res", "data_groupby"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        if self.time_position:
            d["time_position"] = self.time_position
        if self.vertical_datum is not None:
            d["vertical_datum"] = dict(self.vertical_datum)
        if self.prefix:
            d["prefix"] = self.prefix
        if self.suffix:
            d["suffix"] = self.suffix
        if self.sub_dir:
            d["sub_dir"] = self.sub_dir
        if self.fulllist:
            d["fulllist"] = self.fulllist
        if self.max_uparea is not None:
            d["max_uparea"] = self.max_uparea
        if self.min_uparea is not None:
            d["min_uparea"] = self.min_uparea
        if self.fallbacks:
            d["fallbacks"] = [fb.to_dict() for fb in self.fallbacks]
        if self.compute:
            d["compute"] = self.compute
        if self.accumulated:
            d["accumulated"] = self.accumulated
        if self.prefix_fallback:
            d["prefix_fallback"] = self.prefix_fallback
        if self.years is not None:
            d["years"] = self.years
        if self.grid_res is not None:
            d["grid_res"] = self.grid_res
        if self.pressure_level is not None:
            d["pressure_level"] = self.pressure_level
        if self.filter_by_keys is not None:
            d["filter_by_keys"] = dict(self.filter_by_keys)
        return d


@dataclass
class StationMatchingConfig:
    """Configuration for the built-in station matching engine.

    Stored in reference_catalog.yaml under ``station_matching:``. The minimum
    upstream area and the CaMA allocation error limit are not configurable
    here; see ``MIN_UPAREA_BY_RESOLUTION`` and ``MAX_CAMA_ALLOC_ERR`` in
    ``openbench.data.station_matcher``.

    Attributes:
        method: Matching algorithm — ``cama_allocation`` or ``direct``
        dataset_file: NC file name in the dataset root directory
        station_id_var: Variable name for station IDs
        lon_var: Variable name for station longitudes
        lat_var: Variable name for station latitudes
        area_var: Variable name for upstream areas (empty string if none)
        discharge_var: Variable name for discharge/streamflow data
        time_var: Variable name for time coordinate
        max_uparea: Maximum upstream area (km²)
        time_format: Special time format (e.g. ``YYYYMM``) or None
    """

    method: str = "cama_allocation"
    dataset_file: str = ""
    station_id_var: str = "station"
    lon_var: str = "lon"
    lat_var: str = "lat"
    area_var: str = "area"
    discharge_var: str = "discharge"
    time_var: str = "time"
    max_uparea: float = float("inf")
    time_format: Optional[str] = None


@dataclass
class ReferenceDataset:
    """Descriptor for a reference dataset in the registry."""

    name: str
    description: str
    category: str  # Water, Carbon, Energy, Meteorology, Crop, Urban, Lake
    data_type: str  # grid, stn
    tim_res: str
    data_groupby: str
    timezone: int | float
    years: list[int]  # [start, end]
    variables: dict[str, VariableMapping]
    grid_res: Optional[float] = None
    fulllist: Optional[str] = None
    root_dir: Optional[str] = None  # Set when data is downloaded/located
    station_matching: Optional[StationMatchingConfig] = None
    _provenance: Optional[dict] = None  # field → source ("profile"/"scan"/"default"/"nc"/"existing")
    _corrected_wse_from: Optional[str] = None  # Generated reference, never a persisted catalog setting.
    time_position: Optional[str] = None

    def __post_init__(self):
        self.time_position = _optional_time_position(self.time_position)

    def to_dict(self) -> dict:
        d: dict = {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "data_type": self.data_type,
            "tim_res": self.tim_res,
            "data_groupby": self.data_groupby,
            "timezone": self.timezone,
        }
        if self.time_position:
            d["time_position"] = self.time_position
        if self.root_dir:
            d["root_dir"] = self.root_dir
        if self.years:
            d["years"] = self.years
        if self.grid_res is not None:
            d["grid_res"] = self.grid_res
        if self.fulllist:
            d["fulllist"] = self.fulllist
        if self.station_matching is not None:
            d["station_matching"] = asdict(self.station_matching)
        if self._provenance:
            d["_provenance"] = self._provenance
        d["variables"] = {name: vm.to_dict() for name, vm in self.variables.items()}
        return d


def reference_years(reference: ReferenceDataset, mapping: VariableMapping | None = None) -> list[int] | None:
    """Return binding coverage, falling back to the dataset when unspecified."""
    return getattr(mapping, "years", None) or getattr(reference, "years", None)


def reference_grid_res(reference: ReferenceDataset, mapping: VariableMapping | None = None) -> float | None:
    """Return binding grid spacing, falling back to the dataset grid."""
    return getattr(mapping, "grid_res", None) or getattr(reference, "grid_res", None)


def _model_streams(raw, label):
    from openbench.config.loader import ConfigError, _validated_streams

    try:
        return _validated_streams(raw, label)
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc


@dataclass
class ModelProfile:
    """Descriptor for a simulation model's variable mappings.

    time_offset: per-resolution time shift applied to timestamps.
        Example: {"Month": "-15 days", "Day": "-1 days"}
        Supports: "N days", "N months", "N hours"
    """

    name: str
    description: str
    data_type: str = "grid"
    grid_res: Optional[float] = None
    tim_res: str = "Month"
    variables: dict[str, VariableMapping] = field(default_factory=dict)
    time_offset: Optional[dict[str, str]] = None  # {"Month": "-15 days", "Day": "0"}
    time_position: Optional[str] = None
    streams: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.time_position = _optional_time_position(self.time_position)
        if self.streams != {}:
            self.streams = _model_streams(self.streams, f"{self.name}.streams")
        for name, mapping in self.variables.items():
            if mapping.stream is None:
                continue
            if (
                not isinstance(mapping.stream, str)
                or get_mapping_key_case_insensitive(self.streams, mapping.stream) is None
            ):
                raise ValueError(f"{self.name}.{name} references unknown stream {mapping.stream!r}")

    def to_dict(self) -> dict:
        d: dict = {
            "name": self.name,
            "description": self.description,
            "data_type": self.data_type,
        }
        if self.grid_res is not None:
            d["grid_res"] = self.grid_res
        if self.tim_res:
            d["tim_res"] = self.tim_res
        d["variables"] = {name: vm.to_dict() for name, vm in self.variables.items()}
        if self.time_position:
            d["time_position"] = self.time_position
        if self.streams:
            d["streams"] = {name: dict(fields) for name, fields in self.streams.items()}
        if self.time_offset:
            d["time_offset"] = self.time_offset
        return d
