"""OpenBench configuration schema defined as dataclasses.

Each section of openbench.yaml maps to a dataclass with typed fields
and sensible defaults. The top-level OpenBenchConfig holds everything.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional, TypedDict

DEFAULT_NUM_CORES = 6


def is_simple_project_name(name: object) -> bool:
    """Accept a portable directory component, preserving the original Unicode spelling."""
    if name is None:
        return False
    text = str(name)
    if not text or text.endswith("."):
        return False
    # Windows reserves device names even before an extension on any drive.
    if re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]", text.partition(".")[0].upper()):
        return False
    # Combining marks are needed for decomposed accents and many non-Latin scripts.
    return all(ch.isalnum() or ch in "_.-" or unicodedata.category(ch).startswith("M") for ch in text)


@dataclass
class DaskConfig:
    """Optional dask.distributed runtime configuration."""

    enabled: bool = False
    scheduler: Optional[str] = None
    n_workers: Optional[int] = None
    threads_per_worker: int = 1
    processes: bool = True
    memory_limit: str = "auto"
    dashboard_address: Optional[str] = None
    local_directory: Optional[str] = None


@dataclass
class IOConfig:
    """Optional high-volume IO performance configuration."""

    netcdf_compression: bool = False
    netcdf_compression_level: int = 1
    mfdataset_batch_size: Optional[int] = None  # None means auto planner; 0 disables batching
    mfdataset_auto_batch_min_files: Optional[int] = None
    mfdataset_auto_batch_min_size_mb: Optional[int] = None
    mfdataset_auto_batch_min_size: Optional[int] = None
    mfdataset_auto_batch_max_size: Optional[int] = None
    mfdataset_auto_batch_memory_fraction: Optional[float] = None


@dataclass
class ProjectConfig:
    """Project identification, evaluation parameters, and runtime options."""

    # --- Identification ---
    name: str  # Project name; output subdirectory uses it
    output_dir: str  # Output root directory (relative to cwd or absolute)
    years: list[int]  # [start_year, end_year], inclusive — exactly 2 ints
    date_range: Optional[list[str]] = None  # Optional [start_date, end_date] ISO bounds within years

    # --- Spatial-temporal bounds ---
    min_year_threshold: int = 0  # Per-station filter: drop stations whose valid span < N years (0 disables filtering)
    lat_range: list[float] = field(default_factory=lambda: [-90.0, 90.0])  # Spatial bounds, default global
    lon_range: list[float] = field(default_factory=lambda: [-180.0, 180.0])  # Spatial bounds, default global
    basin_mask: Optional[str] = None  # Optional NetCDF footprint used to mask station and grid-grid evaluations

    # --- Target resolution (used in ALL phases: evaluation, comparison, statistics) ---
    tim_res: Optional[str] = None  # Target time resolution: Month | Day | Hour | Year (also "3hr" etc.)
    grid_res: Optional[float] = None  # Target spatial resolution in degrees (e.g., 0.5, 0.25)
    timezone: Optional[float] = None  # Timezone offset in hours (only matters for hourly/daily eval)
    weight: Optional[str] = None  # Spatial weighting: area | mass | none (omitted → adapter substitutes "area")

    # --- Runtime ---
    num_cores: Optional[int] = None  # Parallel workers (None/0 selects automatic sizing)
    time_alignment: str = "intersection"  # intersection | per_pair | strict
    # openbench_conservative | cdo_remapcon | xesmf_conservative | basic_interpolation
    regrid_backend: str = "openbench_conservative"
    unified_mask: bool = True  # Cumulative NaN mask across sims (cross-sim fairness)
    generate_report: bool = True  # Generate HTML summary report
    station_plots: bool = True  # Per-station time-series figures; turn off for large station sets

    # --- Groupby analysis ---
    IGBP_groupby: bool = False  # Per-IGBP-class aggregation (loads dataset/IGBP.nc)
    PFT_groupby: bool = False  # Per-PFT-class aggregation (loads dataset/PFT.nc)
    climate_zone_groupby: bool = False  # Per-Köppen-zone aggregation

    # --- Advanced ---
    debug_mode: bool = False  # Diagnostic prints in DatasetProcessing (not a global log level)
    only_drawing: bool = False  # Skip evaluation, only re-render plots from existing outputs
    force: bool = False  # Bypass incremental cache, full re-evaluation
    strict_reference: bool = False  # Treat LOW-provenance refs as errors instead of warnings
    dask: DaskConfig = field(default_factory=DaskConfig)  # Optional dask.distributed runtime options
    io: IOConfig = field(default_factory=IOConfig)  # Optional high-volume IO performance options
    streamflow_max_hii: Optional[float] = None  # Maximum per-station Human Impact Index for Streamflow
    forecast_threshold: Optional[float | list[float]] = None  # Exceedance threshold(s) for POD/FAR/CSI/ETS/HSS/FBI/FSS
    fss_window: Optional[int | list[int]] = None  # Odd spatial neighborhood window(s) (grid cells) for FSS
    standalone_report: bool = False  # Also embed figures into a single HTML file
    cama_allocation_mode: str = "multi"  # multi | single for river gauges


def evaluation_years(project: ProjectConfig) -> list[int]:
    """Return the calendar years touched by the evaluation, keeping the configured span intact."""
    if not getattr(project, "date_range", None):
        return project.years
    from openbench.data._processing_transforms import effective_date_bounds

    start, end = effective_date_bounds(*project.years, project.date_range)
    if start is None or end is None:
        raise ValueError("project.date_range does not overlap project.years")
    return [start.year, end.year]


@dataclass
class EvaluationConfig:
    """Which variables to evaluate."""

    variables: list[str]  # Variable names to evaluate (must be non-empty)
    climatology: Optional[dict[str, str]] = None  # Optional variable -> climatology NetCDF path for WMO ACC


@dataclass
class SimulationEntry:
    """A single simulation model entry.

    When 'model' matches a known model profile, variable mappings are
    resolved from the registry. Fields here override the profile.
    """

    model: str  # Model profile name (e.g., CoLM); resolves variable mappings
    root_dir: str  # Model output root directory
    data_type: Optional[str] = None  # grid | stn (overrides profile)
    grid_res: Optional[float] = None  # Spatial resolution; overrides profile
    tim_res: Optional[str] = None  # Time resolution; overrides profile
    data_groupby: Optional[str] = None  # Year | Month | Day | single — file split granularity
    prefix: Optional[str] = None  # File name prefix (e.g., "Case01_hist_")
    suffix: Optional[str] = None  # File name suffix
    fulllist: Optional[str] = None  # Station list CSV path (optional for stn sim; auto-scan may populate)
    variables: Optional[dict[str, dict[str, Any]]] = None  # Per-variable overrides (varname, units, ...)
    streams: Optional[dict[str, dict[str, Any]]] = None  # Shared file layouts expanded into variables at load time
    mpas: dict[str, Any] | None = None
    forecast: dict[str, Any] | None = None
    time_position: Optional[str] = None  # None inherits profile, explicit auto resets it
    mesh_file: str | None = None  # External fixed cell geometry relative to root_dir


@dataclass(frozen=True)
class ZenodoFile:
    """One NetCDF input and any separate objects needed to assemble it."""

    record_id: int
    filename: str
    size: int
    sha256: str
    parts: tuple[ZenodoFile, ...] = ()
    archive: ZenodoFile | None = None


class ZenodoConceptOptions(TypedDict, total=False):
    concept_doi: str
    concept_dois: list[str]
    manifest_dataset: str
    grid_res: float
    annual_cache: bool
    annual_prefix: str
    last_month: str


@dataclass(frozen=True)
class ZenodoConcepts:
    """Stable Zenodo DOIs per logical variable for a resolved dataset."""

    variables: dict[str, ZenodoConceptOptions]
    fallback: bool = False


@dataclass(frozen=True)
class ZenodoVersion:
    """The published record and files selected for one invocation."""

    concept_doi: str
    record_id: int
    doi: str
    years: dict[int, ZenodoFile] = field(default_factory=dict)
    file: ZenodoFile | None = None
    coverage: tuple[int, int] | None = None
    manifest_dataset: str | None = None
    _pending_files: tuple[str, ...] = field(default=(), repr=False)
    shared_coverage: dict[str, tuple[int, int]] = field(default_factory=dict, repr=False)

    @property
    def dois(self) -> tuple[str, ...]:
        return (self.doi,)


@dataclass(frozen=True)
class ZenodoAnnualSeries:
    """Annual files combined from several published records."""

    parts: tuple[ZenodoVersion, ...]
    years: dict[int, ZenodoFile]
    manifest_dataset: str | None = None
    _pending_files: tuple[str, ...] = field(default=(), repr=False)
    file: ClassVar[None] = None
    coverage: ClassVar[None] = None

    @property
    def dois(self) -> tuple[str, ...]:
        return tuple(part.doi for part in self.parts)


@dataclass
class ReferenceConfig:
    """Reference data configuration.

    Holds both the data_root directory and variable→source mappings.
    Each variable can map to a single source or a list of sources;
    when multiple sources are given, they are evaluated independently
    (sim × ref Cartesian product, matching v2.x behavior).
    """

    data_root: Optional[str] = None  # Root directory for reference datasets
    # Variable -> source name (str) or list (multi-ref).
    sources: dict[str, "str | list[str]"] = field(default_factory=dict)
    # Optional per-source overrides, keyed by source name.
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    zenodo: dict[str, ZenodoFile | dict[int, ZenodoFile] | ZenodoConcepts] = field(default_factory=dict)
    _zenodo_versions: dict[str, dict[str, ZenodoVersion | ZenodoAnnualSeries]] | None = field(default=None, repr=False)


@dataclass
class ComparisonConfig:
    """Multi-model comparison settings."""

    enabled: bool = False  # Enable cross-simulation comparison phase
    items: Optional[list[str]] = None  # Figure types; omitted → ["Taylor_Diagram", "HeatMap"] (NOT all 14)


@dataclass
class StatisticsConfig:
    """Statistical analysis settings."""

    enabled: bool = False  # Enable independent statistical analysis phase
    items: Optional[list[str]] = None  # Method names; omitted → empty (enabled has no effect without items)


@dataclass
class OpenBenchConfig:
    """Top-level configuration container.

    Maps directly to openbench.yaml structure.
    """

    project: ProjectConfig  # Project metadata + runtime options
    evaluation: EvaluationConfig  # Variables list
    reference: ReferenceConfig  # Reference data mapping
    simulation: dict[str, SimulationEntry]  # Simulation entries (label → entry)

    metrics: Optional[list[str]] = None  # Metric names; omitted → ["bias", "RMSE", "correlation"]
    scores: Optional[list[str]] = None  # Score names; omitted → ["Overall_Score"]
    comparison: ComparisonConfig = field(default_factory=ComparisonConfig)  # Comparison phase config
    statistics: StatisticsConfig = field(default_factory=StatisticsConfig)  # Statistics phase config
