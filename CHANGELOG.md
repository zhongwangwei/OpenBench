# Changelog

## [Unreleased]

### Added
- Enable automatic downloads for ResOpsUS daily inflow, outflow and
  storage. The three selections share one file and retain their own date ranges.
- SnowWE 0.2.0 daily station data support local full and public distribution
  files. On a new installation OpenBench verifies the Zenodo ZIP and the
  selected NetCDF inside it before installing the public subset.

## [3.5.0] - 2026-12-30

### Added
- Local SMAP L4 V8 references at 0.1° and 0.25° support 25 evaluation
  variables, including five derived quantities. V7 remains separate.
- Local ResOpsUS inflow, outflow and storage share one daily NetCDF.
  Each variable uses its own observation window. Preflight validates
  simulation IDs even when a station reference is pending download.
- Urban-PLUMBER v1 station references at half-hourly, hourly and daily
  resolution. A shared Zenodo record serves one NetCDF per selected frequency.
  Existing projects can still select the original UrbanFlux files by name.
- Automatic Zenodo downloads for FLUXNET_PLUMBER2, PLUMBER2S, USGS_PR_Hourly
  and Transpiration_GLEAM_hybird. The historical transpiration reference
  carries a warning about area normalization, units and day boundaries.
- FLUXNET_PLUMBER2 and its PLUMBER2S subset use one hourly NetCDF per source
  for eight evaluation variables, with station IDs and coordinates in the file.
- Streamflow Lite daily and monthly station references support local discovery,
  CaMa-Flood station matching and on-demand Zenodo downloads alongside the full series.
  Lite revision 2 also supports the existing optional **streamflow_max_hii** filter.
- **openbench check --zenodo-updates** compares automatic download receipts
  with current Zenodo manifests and reports revised inputs without replacing files.
- `openbench ref audit --fixed-mask` reports changes in valid grid cell
  positions across files for products with fixed spatial coverage.

### Changed
- Retired 17 standalone streamflow entries from the bundled catalog and scanner.
  Select a consolidated OpenBench series, Lite or USGS_PR_Hourly, or register
  your own source to retain the original station selection.
- Use exact filenames for 11 older merged station sources and lake IDs for
  lake observations. Station scans distinguish tower methane from the wetland
  product and skip known archive files when a current source is present.
- Limit daily FLUX to its ten available fields and omit the empty half-hourly
  UrbanFlux snowfall field. Hourly and daily snowfall remain available.
- The `basic_interpolation` backend now uses `regrid.linear`. It wraps
  global longitude grids at the seam and uses the outer latitude band's
  mean at each covered pole. Results there can differ from 3.4.2.

### Performance
- Regional NetCDF reads avoid Dask overhead on small files when the
  requested area touches every spatial tile. Small clipped fields are
  read once before resampling. Large fields remain lazy even when
  compression or integer packing makes the file small.

### Fixed
- Global rectangular grids such as CLM5 now use their native grid spacing
  when extracting stations, avoiding dropped sites near longitude cell edges.
- Accumulated precipitation now treats negative roundoff up to 1e-10 mm
  as zero. Larger drops and missing observations remain missing.
- Conservative regridding uses double precision during aggregation to reduce
  platform-dependent differences in small temperature biases.
- HTML reports include land-cover and climate-zone tables with sample counts.
- Station checks flag merged files that lack both a station list and a
  supported way to identify individual stations.
- xESMF now leaves cells outside the source grid missing and preserves
  real zeros and partial coverage. Existing weights and processed grids
  are refreshed automatically.
- Threaded NetCDF reads and writes share a process-wide lock, including
  lazy reads, metadata access and file closure with older versions of
  xarray. External xarray readers can opt in with `engine=netcdf_backend()`
  from `openbench.util.netcdf`.
- The local GUI can start without Paramiko or cryptography. SSH connections
  still require the remote dependencies.
- Distinct forecast thresholds retain separate NetCDF files even when
  they round to the same six significant digits. Grid maps and redraws
  show the saved threshold and FSS window for each combination.
- Forecast plots honour configured styles and use defaults for blank YAML
  options. Irregular lead times keep their true spacing, with labels shown
  where they fit. Rank ticks, multi-model legends and boundary markers
  remain legible.
- Automatic map colour bars sit outside the data. Threshold titles use
  formatted units. ETS and spread–skill ratio maps use revised colour
  ranges and 20 filled contour bands with five labelled ticks.
- Interpolated POD, FAR, CSI, FSS, Brier Score and Forecast Score maps
  now use 20 colour bands and five labelled ticks. Redrawing a saved
  threshold or window preserves the configured colour limits.
- CoLM CaMa streams retain their end labels across years. Split files
  with overlapping timestamps or CF intervals centred across New Year
  retain the correct samples and cumulative predecessors.
- Station processing preserves numeric time bounds and uses the original
  clock for daily resets on text timestamps. Filling a gap preserves the
  last partial month or year in a date range.
- MPAS uses complete project-clock intervals across years, checks river
  files on the source clock and rejects empty output windows. Ordinary
  station files can still fall back to the regular reader. CaMa-Flood
  honours the declared calendar even for epochs before 1582.
- Forecast comparisons and ACC prefer geographic coordinates over x/y,
  WRF indices and projected axes. ACC rejects curvilinear and unstructured
  climatologies that need regridding.
  Forecast comparisons check the aligned data even without metric files.
- Preflight checks account for neighbouring months and CaMa-Flood files
  across time zones. Intersection mode respects reference coverage.
- Rescanning preserves single-file names, annual cache fallbacks and
  shared SMAP bindings. Recreated references retain explicit paths.
  Offline update checks skip local files without download receipts.
- Grid audits accept mixed-case grid types and report unsupported
  calendars. Categorical regridding uses actual latitude cell edges.
  Hellinger plots use the same colour limits for the image and its ticks.
- Switching to a login key updates saved credentials after a successful
  connection. Returning from a compute node restores the login CPU limit.
  Abandoned SSH handshakes close their connections.
- End-labelled intervals retain their timing across midnight and file
  boundaries, including five-hour steps and off-hour sampling schedules.
  A shortened first CF interval no longer hides later samples.
- Strict daily checks require only the observations or interval midpoints
  inside the requested window and keep partial days after aggregation.
- Regional reads retain the neighbouring source cells needed for coarse
  grids, date-line interpolation, conservative remapping and polar means.
  Cropping a 0–360° grid to a western region now respects both longitude limits.
- Changes to gridded inputs invalidate cached results even when a year
  directory is a symlink, a fallback prefix changes the parsed date or
  the filename omits the variable name. This also covers single files
  alongside backups and computed variables with differently named input files.
- Hourly interval values use their actual midpoints on the project clock
  for date selection, including split files and non-integral time shifts.
  Equivalent start, centre, end and CF bounds now give the same daily means.
- Regional grids crossing the date line retain their true footprint during
  interpolation, conservative remapping, area calculations and classification.
- Point interpolation bridges a single missing longitude column on an
  otherwise regular global grid with at least 99% of its columns present.
  Conservative remapping and classification keep the gap uncovered.
- Remote profiles restore the saved CPU count and Conda environment.
  Switching profiles also clears a Python path left by the previous host.
- A null remote CPU count falls back to the default without losing the
  working directory. Remote runs respect the detected host or node limit
  while retaining the preferred CPU count for other targets.
- The runtime page restores saved settings before autosave starts.
  Edits made during a failed SSH connection check survive a restart.
- Release checks now detect outdated package resources in wheels and
  source archives, plus stale README, changelog and tests in source archives.
- Statistics remap curvilinear fields directly to the project grid.
  Mixed-grid analyses keep matching cells across backends, including
  near zero latitude or longitude. Sums preserve all-missing cells.
  Grid and statistics regridding preserve individual array names.
- SSH operations report connection failures when opening sessions,
  sending commands, reading output or receiving exit status. A failed
  reconnect cannot redirect compute-node commands to the login host.
- Remote settings respect explicit jump and authentication choices.
  Changing targets during a connection check no longer switches storage
  to the login host. Failed connections clear stale targets and CPU counts.
- Statistics preflight rejects the `Basic` plot template as an analysis
  and lists the five supported alternatives. Hellinger distance and basic
  statistics plots replace the input `.nc` extension with the image extension.
- Categorical regridding preserves cell locations for descending axes,
  accepts label lists and supports single-axis and single-cell inputs.
  Cells outside regional coverage stay missing across the longitude seam.
- Linear, nearest, cubic and conservative regridding accept a target with
  only latitude or longitude and preserve the other axis in its original order.
- Direct SSH connections can use the SSH agent and default keys when
  no credentials are supplied. The remote settings panel exposes this
  option separately from password and explicit key authentication.
- Parallel coordinate comparisons accept NumPy model names and validate
  the requested pair before drawing. Rescaled map features retain the
  download lock and cache checks for the new resolution.

## [3.4.3] - 2026-12-26

### Added
- Optional `openbench ref audit` checks stored grid values, coordinates, units,
  and time gaps offline and can save findings to a new JSON Lines report.
- Separate daytime and nighttime MODIS urban temperature choices sharing one
  download. Reference scans distinguish local monthly LAI, both monthly
  FLUXCOM-X-BASE grids through 2021, and the 1982–1983 LGS-Reco series.
- Automatic download of `MODIS_MOD10CM_LowRes` monthly snow cover for 2001–2024.
  The 0.25° product excludes native status codes before area averaging and leaves
  five missing months as NaN. Move any older local copy outside the reference
  directory before requesting the new file; OpenBench preserves local inputs.

### Changed
- `GIEMS_MC` and `GIEMS_MC_LowRes` now resolve to `GIEMS-MC_v1.1_LowRes` by default.
  Recompute inundation area and fraction for comparisons with previous runs.
  The new totals exclude rice and additional peatlands.

### Fixed
- On Windows, unified masks keep time intersection reads in the writing
  process so Dask can finish without blocking reference file replacement.
  Registry writers lock the first byte of a binary lock file.
- Concurrent map plots share a single Natural Earth download per layer
  and resolution. Interrupted downloads are repaired before rendering.
- Parallel coordinate plots accept NumPy model lists and honor custom
  highlight markers. Fortran namelist migration preserves nested variable
  settings and mixed-case simulation names when writing YAML.
- Strict checks for multi-year `Single` files use the requested years after
  time zone and interval-label adjustments. Extra years outside the project
  no longer cause valid grid or statistics inputs to fail.
- Annual accumulations use the preceding December total when a time zone
  shift moves the last source interval into January. A missing first
  interval after the annual reset no longer inflates the following step.
- Station and grid processing agree on partial daily and hourly bins.
  Fixed-day and weekly cadences no longer trigger spurious upsampling errors.
  Strict checks preserve multi-hour bin origins and detect irregular samples.
  Yearly running totals retain the predecessor needed at a window boundary.
- Monthly selection respects native calendar month ends. CoLM routing
  output can recover December from a January label and WRF selections
  retain timestamped files spanning the start of the requested window.
  Partial Gregorian leap years retain February 29 in CaMa-Flood.
  MPAS river checks reject windows crossing a natural target boundary.
- Forecast readers retain the final accumulated interval across time aliases
  and validate explicit valid times against lead times. Comparison checks
  and execution agree on singleton dimensions and ensemble requirements.
- ACC aligns climatology by geographic coordinates and checks the month
  labels. Constant signals no longer incur a spurious phase penalty.
  Statistical calculations preserve frequency multipliers and handle
  NetCDF encodings and single-field datasets. Fixed distance color scales,
  two-way ANOVA plots, constant or empty slices and variable labels.
- Reference edits preserve the selected resolution, cleared fields and
  portable paths. Rescans check full filename patterns. Offline grid audits
  use available scalar dates, flag malformed ranges and disordered time
  axes, and leave no empty report for a selection without fields.
- Project validation, input checks and download plans account for explicit
  month boundaries, variable time zones and adjacent source years.
  Input signatures use the evaluation span plus its neighboring files.
- Shifted grids retain the first local interval when the previous year's file
  holds its midnight end label. Neighboring file reads respect the project
  window and native calendar, including 360-day years. Running totals use
  the previous file's final reading when the first selected increment
  needs it, even after a time zone shift. Daily resets use the configured
  interval when only one reading is available.
- Daily point measurements detected automatically use the project time
  zone, including stations that fall back to the standard item name.
  Grid and MPAS river readers keep December's last interval when a small
  positive offset leaves its January end label in the following file.
  Quick MPAS checks also reject missing requested years.
- Station and grid comparisons retain weekly, multi-month and annual
  aggregates whose labels fall outside the selected sample window.
- Station and grid comparisons now use the same samples for partial months
  and continuous multi-day windows across New Year. Daily running totals
  reset on the original clock. Station fallback variables retain their
  point-measurement metadata during scanning and preprocessing.
- Hourly inputs honor source and project UTC offsets before grouping, including
  fractional offsets and records in neighboring files. Strict coverage checks
  accept complete centered series. MPAS caches respect the selected window
  and report actual bounds for partial monthly means.
- CaMa-Flood decodes no-leap epochs across leap days and checks native
  interval spacing independently of the epoch. Grid and station readers
  accept the same partial-year files for a selected date range.
- CAM6 interval means retain their clock metadata. CoLM recognizes a leading
  `hist_cama_` and shifts right edges by the native interval. Distinct
  variable corrections take precedence over inferred positions.
- Rolling forecasts check dates against initialization and lead metadata.
  Integer indexes no longer mask dates. Accumulated increments use their
  interval midpoint for window selection and daily comparison.
- CaMa-Flood and grid preprocessing now read only the years selected by
  `project.date_range`, even when `project.years` spans more years. An explicit
  end at January 1 00:00 UTC excludes the new year. A date-only end includes
  that day. Empty years are skipped before resampling or remapping, and an
  entirely empty window reports the requested dates.
- Station and subdaily grid inputs are clipped before aggregation so partial
  months use only the requested samples. For multi-day files, the last reading
  before the window is retained to calculate the first increment of a running
  total. Strict alignment still detects gaps within the window.
- Statistics `remap_cdo` and `remap_xesmf` preserve DataArrays and all Dataset
  fields during type conversion. CDO now receives missing latitude and longitude
  metadata, respects `REMAP_AREA_MIN`, and logs a concise diagnostic on fallback.
- Release checks compare the Python sources in both the wheel and the source
  archive with the checkout to catch stale builds.
- **Forecast verification & comparison integrity**:
  - Broadcast `s_det` and `o` in `_contingency` so extra non-ensemble dimensions (e.g., length-1 `height`) no longer misalign counts or degrade `Performance_Diagram` / `Threshold_Skill` scores.
  - Broadcast `prob`, `obs`, and `valid` in `_prob_and_obs` so extra non-ensemble dimensions do not raise `IndexError` in `ROC_Curve` / `Reliability_Diagram`.
  - Check preprocessed grid input files and validate requested variable names via `select_data_array` in `runner/preflight.py` whenever any of the six forecast-verification comparisons is enabled (skipping station-involved tasks via `task_output_data_types` and skipping `data/*.nc` requirements in `only_drawing` mode so mixed grid/station runs and CSV-only redraws work cleanly).
  - Isolate `_load_pair` failures in all six forecast-verification comparisons and raise `RuntimeError` before `_emit` so unreadable, missing-variable, or zero-paired-finite-sample inputs never silently succeed or overwrite valid prior CSVs.
  - Lazy-import `openbench.core.comparison` inside `_comparison_callable` so standalone callers work regardless of import order.
  - Remove stale CSV and figure outputs via literal directory iteration (never `glob.glob`, avoiding `[...]` character-class bugs and preserving neighbor files like `.v2.csv`, `.notes.txt`, and `_thrAlt.csv`); restrict single-figure comparisons (`Performance_Diagram`, `Threshold_Skill`, `Rank_Histogram`) to exact `{stem}.{ext}` names, restrict multi-threshold comparisons to threshold regex patterns, protect emitted outputs across reference sources in the same item, and remove unkept stale figures after rendering (including when a new unplottable CSV returns `[]`).
  - Share `_align_forecast_pair` (dimension-first alias normalization handling scalar metadata coords like `time` alongside `valid_time`, `forecast_reference_time + step` derivation using `_UNIT_MAP` lead units without positional `time` indices masking `init + step`, physical `lat`/`lon` checks across curvilinear/unstructured grids, explicit `ValueError` on mixed datetime/numeric time axes, raw numeric `time` precision preservation, and ULP-aware `float32`/`float64` coordinate snapping) between `_comparison_forecast._load_pair` and `runner/preflight.py`, reject empty overlaps, squeeze length-1 extra simulation dims in `Rank_Histogram`, and treat zero paired finite samples in `ROC_Curve` as a load error (preserving prior CSVs) rather than a degenerate single-class skip.
  - Skip `pair_ref` requirements in `expected_output_paths` when `only_drawing` is enabled so `per_pair` + `unified_mask` redraws work from existing CSVs without the `data/` directory.
  - Reject corrupt non-numeric and non-finite (`±inf`) cells (allowing only standard missing tokens) in `Fig_Forecast_Verification._read_verification_csv` with file/column/row diagnostics instead of silently coercing them to `NaN`.
  - Preserve `Model` and `Threshold_Tag` as raw strings when reading forecast-verification CSVs in `Fig_Forecast_Verification.py` so labels like `"01"` and `"1"` are not merged into one curve.
  - Catch `ValueError` during `Rank_Histogram` transpose in `only_drawing` and log `"incompatible dimensions"` instead of misreporting missing/degenerate samples.
- **Date pruning, statistics, and WMO ACC**:
  - Pass `data_groupby` to `filter_files_by_date_range` from both `cli/check.py` and `_processing_selection.py` so day-labelled monthly/yearly files (e.g., `q_20120101.nc`) are pruned by their full month/year coverage instead of a single day, and count all non-version date tokens via `_iter_date_tokens` so mixed day+month filenames (e.g., `q_20120101_201208.nc`) are never misclassified as single-day files.
  - Sort `time` ascending when present, validate global `TimeSeriesSplit(n_splits=n_splits)` feasibility up front (raising `ValueError` for infeasible splits like 5 samples with 5 folds), apply the per-cell joint finite mask across `Y` and all predictors **before** standardizing in `stat_partial_least_squares_regression` (without capping `max_components` by unmasked training size), fit standardization strictly inside each CV training fold via `PLSRegression(scale=True)`, and compute rescaled `anomaly` coefficients from full valid-sample stds.
  - Normalize climatology longitudes modulo 360 in `float64`, sort and deduplicate seam longitudes (`0°`/`360°`) including trailing wrap endpoints, use ULP- and spacing-aware tolerances for `float32`/`float64` coordinate equivalence (including `±360°` round trips), preserve per-point exact matches on both `lat` and `lon` during partial interpolation so adjacent `NaN`s never bleed onto valid cells, and tighten global periodicity detection so half-globe grids (e.g., `[0, 90, 180]`) stay regional.
- **Registry compatibility**:
  - Retain a migration-only legacy `GIEMS_MC_LowRes` base entry in `registry/manager.py` (used by `_merge_reference_catalog`, `_merge_reference_dir`, `save_reference`, and `overlay_audit.py`) so older sparse user overlays load, edit, and save cleanly without breaking the entire registry.
  - Distinguish exact registration/write lookups (`resolve_retired_alias=False` in `cli/_register.py`) and explicit deletion tombstones (`_deleted_references` in `manager.py`) from retired `GIEMS_MC` read aliases so registering `GIEMS_MC_LowRes` never rewrites `GIEMS-MC_v1.1_LowRes` and deleting it survives restart without redirecting to `v1.1`.
  - Check exact names and resolution variants before applying retired `GIEMS_MC` aliases in `reference_lookup_key` so explicit user registrations of `GIEMS_MC_LowRes` win locally and remotely even when queried by base name `GIEMS_MC`.
  - Track automatically inferred grid filename patterns in `_provenance.scanned_patterns` for both `file_glob` (e.g., `MODIS_LST_Night` layout switches) and custom/empty-prefix grid directories so rescans follow renamed files while preserving manual edits, and validate `require_variable` across up to three sampled files (first, middle, and last).
- **Offline grid audit (`grid_audit` / `openbench ref audit`)**:
  - Detect bare NetCDF `valid_time` coordinates without a CF `coordinates` attribute, report `all_zero_times` only for fully populated zero slices, handle undated 2-D grids in yearly files using the file year with a warning, and scope cadence gap checks to registered `cadence_years`.
- **Path expansion, CLI wizards, and `cftime` / colorbars**:
  - Centralize `OPENBENCH_REF_ROOT` handling in `user_settings.expand_path_with_ref_root` across `manager.py`, `adapter.py`, `cli/run.py`, and `cli/check.py` (including Windows `%VAR%` and `%OPENBENCH_REF_ROOT%` token expansion) so relative `OPENBENCH_REF_ROOT` values resolve cleanly to absolute paths and empty `OPENBENCH_REF_ROOT=""` falls back to the persisted reference root (or preserves the placeholder unexpanded) without leaving `$OPENBENCH_REF_ROOT_EXTRA` altered.
  - Resolve `path` and `Station` ancestor directories before checking `is_relative_to` in `new_reference(..., profile=True)` so relative paths escaping outside `OPENBENCH_REF_ROOT` store absolute paths rather than dangling templates, and match canonical `Station` hierarchy when `ref_root` is unconfigured.
  - Track the resolved YAML file path (`_source_path`) in `choose_project` so switching between two files with identical name/output/variables clears prior `variables`, `mode`, and `cores` selections.
  - Use extracted `init_cf` (even without a separate `time` coordinate) when checking padded non-Gregorian `cftime` `file_per_init` runs in `forecast.py`.
  - Compute precision from tick step size, enforce strict `vmin <= tick <= vmax` bounds without tolerance overshoot or out-of-range fallback rounding, and swap inverted `vmin > vmax` bounds across `Fig_ANOVA`, `Fig_Hellinger_Distance`, `Fig_Partial_Least_Squares_Regression`, and `Fig_Three_Cornered_Hat`.

## [3.4.2] - 2026-12-25

### Fixed
- **Forecast verification & metrics**:
  - Scan exact sorted unique positive finite ensemble probabilities in `ROC_Curve` (fixing wrong AUC when ensemble members are partially missing) and remove the synthetic `1.01` pseudo-threshold row from CSV exports (while `Fig_Forecast_Verification` ensures curves visually span `(0, 0)` to `(1, 1)`).
  - Skip provably degenerate `ROC_Curve` and all-partial-missing `Rank_Histogram` cases in `only_drawing` with a warning instead of raising `FileNotFoundError` (including `per_pair` mode via `_ref_data_path`), inspect the selected `DataArray` (not the full `Dataset`) when checking whether a simulation carries an ensemble dimension, and catch missing-variable read errors cleanly.
  - Broadcast `s_det` and `o` before computing `_fss_scale_integral` (restoring static/extra-dimension support) and move the zero-size grid guard before `reshape`.
  - Disambiguate colliding threshold tags/labels with `.17g` formatting and collision suffixes in `Fig_Forecast_Verification`.
  - Bound memory in vectorized `_crps_block` via batching and lazy dtype conversion, fix `m_max == 0` broadcast shape, and restore original input dimension order in `metrics.FSS`.
- **Duplicate timestamp coalescing & compatibility**:
  - Require finite candidate values (`np.isfinite(cand) & ~np.isfinite(work)`) across aligned and sparse Dask float paths in `coalesce_duplicate_times`, eliminate the >16-segment `combine_first` fallback for floats so results stay identical to eager execution regardless of duplicate count, and replace `pd.factorize` with a single-pass `groupby` index map so `NaT` duplicate groups preserve first-occurrence order on pandas `<1.5` through `3.x`.
- **Monthly date bounds & time resolution**:
  - Share `monthly_date_bounds` between `select_timerange` and `check.data_file_findings` so half-open midnight upper bounds clip monthly gap checks identically to runtime preprocessing.
  - Accept and normalize arbitrary `Nhour` cadences (e.g., `12Hour`, `48Hour`) in `config/loader.py` and `cli/_options.py`.
- **CLI guided wizards & GRIB/cftime forecasts**:
  - Preserve `variables`, `mode`, and `cores` in `choose_project` when stepping `back` (clearing stale selections only if a different YAML is chosen).
  - Enable `preview_cache.read_only` and `suspend_sync()` for guided `openbench run` dry-runs.
  - Avoid mutating `project_defaults` in `openbench init` before year validation succeeds.
  - Normalize `root` and `nc_dir` lexically with `os.path.abspath` inside `_derive_case_label` (without following inner symlinks or touching remote `PurePosixPath` instances) so relative `history`, `./history`, `../history`, and symlinked inner folders derive their real parent case label.
  - Squeeze length-1 `step` dimensions in `file_per_init_step`, add init metadata coords to `_FORECAST_META_COORDS`, preserve `step` units on padded scalar-step coordinates, and preserve non-Gregorian `cftime` calendars and accumulation-day buckets across `file_per_init`, `file_per_init_step`, 0-D scalar `time`, and `step`-dim forecast layouts (including cfgrib init-time-labelled files and padded runs).
  - Preserve existing variable mappings when stepping `back` in `new_reference` (clearing stale mappings if a different root is chosen), enforce canonical variable deduplication across new registrations, fallbacks, and updates/merges in `ref register`, save portable `${OPENBENCH_REF_ROOT}/Station/...` (or absolute) `fulllist` paths in guided `ref register-profile` (fixing both standard and composite station layouts), and forbid blank first variable entries (with an empty-profile guard) in `grid_dataset_choice`.
- **Tests**: Guard the three GUI helper tests in `test_registry_reference_regressions.py` with `pytest.importorskip("PySide6")` so headless non-GUI environments skip cleanly.

## [3.4.1] - 2026-12-25

### Performance
- Replace `xarray.rolling` loops in `FSS_Scale` (`_fss_scale_integral`) and unchunked-space `metrics.FSS` (`_fss_box_mean_2d`) with batched 2D prefix sums (integral images), preserving numerical equivalence (`atol ≤ 2e-14`) while speeding up 11-window `FSS_Scale` on `30×180×360` by ~66–89× (with spatial-chunked Dask fallback to `rolling`).
- Vectorize `metrics.CRPS` (`_crps_block`) along the ensemble axis instead of pixel-wise `apply_ufunc(..., vectorize=True)`, preserving Dask parallelism and exact partial-NaN handling (~53× faster on `30×60×120×10`).
- Localize `coalesce_duplicate_times` updates to duplicated timestamps only (fast NumPy in-place masking for eager floats and aligned/sparse Dask paths that preserve laziness instead of full-axis `combine_first` + `reindex`).
- Deduplicate `np.isfinite` passes in `Rank_Histogram` partial-missing member diagnostics.
- Cache per-reference `flux_weights` in `Lead_Time_Skill` when `weight: mass` so each reference file is opened once per `ref_source` across all lead windows, metrics, and scores.

### Fixed
- Coalesce finite values across duplicate timestamps in `make_time_integrity` and `check_time` (`coalesce_duplicate_times`), fixing CDS v2 ERA5 monthly split-timestamp (`00:00` instant + `06:00` accumulation) files where accumulated variables became all-NaN.
- Support multi-variable and `0..360` longitude-wrapping climatology files in `_load_climatology_for_acc` for WMO `ACC`.
- Register `False_Discovery_Rate` in `TWO_SOURCE_METHODS`, guard colorbar tick binning and degenerate ranges (`vmax <= vmin`) across four statistics plot modules (`Fig_Three_Cornered_Hat`, `Fig_Partial_Least_Squares_Regression`, `Fig_Hellinger_Distance`, `Fig_ANOVA`), and use mutually finite timestamp masks in `ANOVA` and `PLSR`.
- Support real ECMWF GRIB2 (`cfgrib`) forecast extraction with `step`/`lead_time`/`forecast_period`/`lead` dimensions, 0-D scalar `time`/`step` coordinates, auxiliary forecast coordinate cleanup prior to `valid_time` concatenation, and layout-detection fallback.
- Harden CLI guided wizards: resolve `..` simulation roots to their real directory names, validate `project.years` against `--date-range` in `openbench init` (with TTY re-prompts for invalid project name, output directory, year order, variable names, and reference choices), hide `(blank to skip/finish)` when a standard variable name is required in `ref register`, loop cleanly on `back` at `"Create this directory?"` in bare `ref scan`, and compute monotonic inverse-minute `_tim_res_rank` values across `Nhour`/`Nmonth` cadences.
- Fix Round 10 P2/P3 issues: allow layout-only inline overrides and skip variable-mapping validation in `--comparison-only`/`only_drawing` modes; transpose forecast comparison arrays to aligned dimension order; use available-member probabilities in `_prob_and_obs` (and warn when `Rank_Histogram` excludes partial-missing samples); fix exact decimal Reliability bin edges; skip degenerate `ROC_Curve` observations and all-NaN forecast verification plots; disambiguate colliding `Threshold_Tag`/`%g` labels; retain explicit `fss_window` values larger than the grid with a warning; warn and avoid empty directories for deterministic-only probabilistic plots; fix per-year monthly half-open midnight upper bounds in `select_timerange`; include `Lead_Time_Skill` and the six forecast verification plots in HTML reports and add `weight: mass` support to `_grid_metric_mean`; require missing forecast comparison CSVs in `only_drawing` unless provably station-only or deterministic-only; guard padded `cftime` `lead_window` + `accumulated: run` runs; and restore `date_range`-clipped monthly gap diagnostics in `check` while passing `date_range` to reference file checks.
- Eliminate `Pandas4Warning` deprecations under pandas 3.1+ (`evaluation.py`, `time_utils.py`, `_comparison_helpers.py`).

## [3.4.0] - 2026-12-24

### Added
- Add six forecast-verification comparison plots (`Performance_Diagram`, `Threshold_Skill`, `FSS_Scale`, `Reliability_Diagram`, `Rank_Histogram`, `ROC_Curve`) with pooled domain contingency/probabilistic statistics, `only_drawing` redraw support, a new GUI **Forecast** comparison category, and `openbench init` options (alongside `Lead_Time_Skill`).
- Register `Lead_Time_Skill` in `fignml/figlib.yaml` with `fignml/Lead_Time_Skill.yaml` so `comparison.items: [Lead_Time_Skill]` is accepted by `openbench check` and `openbench run`.

### Performance
- Prune filename-dated simulation files by `project.date_range` (with conservative ±1 day / ±1 month padding) in `check` and preprocessing. On `WRF-Hydro/NWM-PR`, `check --deep` dropped from 396 s to 62 s and `run` from 172 s to 27 s with identical metrics and scores.

### Fixed
- Ignore empty `varname: ''` profile placeholders in `sim scan`/`init` and report them clearly in `check`; probe requested streams first in quick scan; display reference sources one variable at a time in `openbench init` Step 3; and harden Windows smoke-test test-fixture home isolation.
- Guard the `time_bnds` membership check for single-step lazy `DataArray` inputs in `_is_monthly_dataset`, fixing single-timestep `CWRF` runs.
- Reject bare `Basic` as a comparison item (preventing runtime `KeyError: 'key'`), add `prepared_aliases` / `comparison_only` variable mapping for `forecast:` entries under `only_drawing` and `--comparison-only`, and collapse simulation-only dimensions (e.g. ensemble `member`) in `unified_mask` so reference files are not broadcast to `member` and CLI `CRPS` works with `member: "all"`.

## [3.3.2] - 2026-12-23

### Fixed
- Preserve `PYTHONUSERBASE` (`site.getuserbase()`), existing `CARTOPY_DATA_DIR`, and headless `MPLBACKEND=Agg` when `openbench smoke-test` isolates `HOME` to a temporary directory, fixing `No module named openbench` on `pip install --user` installs as well as Cartopy S3 download hangs and X11 authentication errors on headless/SSH servers.
- Always select the canonical first requested stream in `sim_scanner._build_netcdf_case` so Windows case-insensitive `list_nc_directory` ordering (`os.path.normcase`) does not leave a lower-resolution routing stream selected as the default grid resolution.

## [3.3.1] - 2026-12-23

### Fixed
- Skip incomplete or out-of-window `padded` non-Gregorian `cftime` forecast runs in `dir_per_init` / `file_per_init` before variable extraction and slicing (avoiding spurious `missing lead step` or `KeyError`).
- Treat half-open first-of-month midnight upper bounds (e.g. `["2001-06-01", "2001-09-01 00:00:00"]`) as ending in the prior month during monthly `select_timerange` expansion.
- Make `sim_scanner` stream ordering OS-independent by sorting paths with `(is_routing_prefix(p.name), p.as_posix())` so Windows case-insensitive `WindowsPath` ordering does not select lowercase routing streams (e.g. `outflw`) over uppercase land streams (e.g. `SENS`) as the default resolution.
- Improve Windows test portability (dot-separated WRF timestamps, newline-joined reference finding assertions, and `netcdf_write_path` staging for non-ASCII test fixtures).

## [3.3.0] - 2026-12-23

### Performance
- Cache curvilinear Delaunay interpolation weights in memory and on disk (`scratch/curvilinear_weights/`) and batch 2-D CSR matrix multiplication across all non-spatial dimensions in `convert_to_wgs84_scipy`.
- Expand only requested variables and their compute/fallback dependencies when reading unstructured CWRF-coupled `CoLM` (`elmindex`) history files via `expand_elmindex_to_wrf_grid`.
- Add a chunked Shapely 2.x vectorized fast path (`_overlaps_vectorized` with single-pixel bypass and `STRtree` intersection queries) plus single-pixel/vectorized overlap handling in `unstructured._overlaps` to accelerate initial conservative weight builds on large ICON/MPAS meshes.
- Parallel grid evaluations using fork share NetCDF scheduler dependencies and, with the Agg backend, the map renderer. This reduces simultaneous imports from network storage.
- Read only the requested field and its coordinates and time bounds from simple monthly grid files. Reuse the open dataset for automatic chunking when the layout is unambiguous and fits the memory budget.

### Removed
- Retire the bundled CH4_FluxnetANN, GEBA, HydroWeb, LAI_Yuan2011 and ResOpsUS filters. Select a registered station product or supply a user extension. The station reference guide lists available replacements.

### Added
- Support multi-threshold and multi-window forecast verification (`project.forecast_threshold` and `project.fss_window` accept scalar or list values, writing `_thr<v>` / `_w<n>` suffixed extras; fixed `FSS` to honor configured `fss_window`), add a GUI `ForecastConfigDialog` on the Simulation Data page, add GRIB2 `filter_by_keys` pass-through to `cfgrib`, and add pure NumPy CF HEALPix cell-center coordinate generation (`RING`/`NESTED`).
- Add combined `mpas:` + `forecast:` rolling-forecast preprocessing in `forecast.py` (with intra-init precipitation/runoff deaccumulation and conservative mesh remapping), dedicated `Lead_Time_Skill` comparison/plot (`comparison.py`, `only_drawing.py`, `Fig_Lead_Time_Skill.py`, GUI `page_comparisons.py`), ensemble probabilistic forecast evaluation (`forecast.member: "all"`, `CRPS`, `Spread_Skill_Ratio`, `Brier_Score`, `BSS`, mixed ensemble/deterministic `Evaluation_grid` dispatch), optional `[grib]` (`cfgrib`/`eccodes`) extra, `pressure_level` selection (`hPa`/`Pa`), `evaluation.climatology` for WMO `ACC`, a sequential `pandas` 2.x/3.x CI matrix job, and the host-agnostic `scripts/smoke_real_cases.py` smoke script.
- Support `CAM6_CRESM_Guizhou` hindcast outputs with a new `CAM6` built-in model profile (37 built-in profiles total), expanded `CWRF` variables (27 total) with leading zero `DT_DIAG_AVG == 0` initial-step filtering, CESM hindcast filename date splitting and `cam.h1` leading zero-width `time_bnds` handling for instantaneous fields, unstructured CWRF-coupled `CoLM` (`element`/`elmindex`) auto-discovery and grid reconstruction via `mesh_file`, and `forecast.sub_dir`/`forecast.file_glob`/`noleap` cftime support for multi-component `dir_per_init` hindcasts.
- Fix Round 8 review findings: bump `FORECAST_VERSION` to `"forecast-v2"` and include `openbench.data.forecast` source fingerprint in `_cache_digest`; mark ±1-day padded forecast runs so out-of-window incomplete Gregorian files (and MPAS padded runs) are skipped before opening/slicing; use exact calendar window bounds for `lead_window` `cftime` checks; expand monthly `select_timerange` `date_range` bounds to full calendar months to match `prepare_river` and `make_time_integrity`; and narrow the disjoint-lead `ValueError` guard in `common_station_comparisons`.
- Fix Round 6–7 review findings: preserve native `cftime`/`noleap` `valid_time` labels across leap days in all layouts (`dir_per_init`, `file_per_init`, `file_per_init_step`, `multi_init_dataset`), pad pre-open forecast window discovery ±1 day and filter by true-calendar `valid_ts`, and clamp `select_timerange` Feb 29 bounds on `noleap`; fix `accumulated: day` midnight-reset bucket detection (00:00 belongs to the prior day); anchor `>24h` cadences (e.g. `48Hour`) to `date_range` instead of Unix epoch parity; allow mixed `Lead_Time_Skill` + station comparisons to skip disjoint lead-window intersections; pass ensemble arrays when writing chunked `Brier_Score`/`BSS` extra thresholds; preserve `pressure_level`/`filter_by_keys` in `_build_reference`; align monthly point-labelled `mpas_river` inputs under mid-month `date_range` to full calendar months and clip overlapping history windows; and derive GUI `date_range`-only years in UTC.
- Fix Round 5 review findings: include `date_range`, `forecast_threshold`, and `fss_window` in task cache hashes; preserve exact hour cadences (`12Hour`, `48Hour`, etc.) in rolling-forecast inference; fix HEALPix `NESTED` equatorial longitude shift; anchor sub-year `MPAS` river outputs to Jan 1 with per-interval midpoints; emit extra `_thr*`/`_w*` files on chunked multi-worker evaluation; allow station `Lead_Time_Skill` to bypass empty common-station intersections; add native `cftime`/`noleap` forecast arithmetic; fix `MPAS` forecast `WindStencil` initialization and cumulative `lead_hours` step scaling; include `years`/`date_range`/`mesh_file` in forecast cache digests; align non-midnight `date_range` in `make_time_integrity`; preserve `pressure_level`/`filter_by_keys` in registry merges; normalize `latitude`/`longitude` in WMO `ACC` climatologies; narrow `MPAS` required years under `date_range` and clip mid-month `Month` windows; fix `CaMa-Flood` offset-0 start-labelled origins; preserve `evaluation.climatology`, `date_range`-only years, and `ForecastConfigDialog` extras/nested lists/exclusivity in the GUI; and tighten `select_pressure_level`, `loader`, and `overlay_audit` checks.
- Support ECMWF models with expanded `ERA5-Land` (28 variables) and new `ERA5`, `IFS`, `AIFS`, `GloFAS`, and `EC-Earth3` profiles (37 built-in profiles total including `CAM6`). Normalize CDS v2 NetCDF coordinates (`valid_time`, `expver`, scalar `number`) and 1D cell axes (`values`, `rgrid`), add `accumulated: day` for daily-reset hourly accumulations, and add step-aware flux unit conversions. Note that `AIFS` OpenData encodes `tp`/`sf`/`rowe` in `kg m**-2` (mm) while `IFS` uses `m`.
- Add model-agnostic rolling forecast preprocessing (`simulation.<name>.forecast`) supporting `dir_per_init`, `file_per_init`, `file_per_init_step`, and `multi_init_dataset` layouts, range/edge expansion (`lead_hours: {start, end, step}`, `lead_windows: {start, end, step[, width]}`, `lead_windows: {edges: [...]}`), intra-init deaccumulation, ensemble member reduction, duplicate `valid_time` protection, and hashed caching.
- Add optional `project.date_range` for sub-annual and short forecast runs, allow partial-year/short-forecast inputs in native `MPAS` and `CaMa-Flood` readers, and default `project.min_year_threshold` to `0` (disabled unless explicitly set).
- Add deterministic forecast verification metrics (`POD`, `FAR`, `CSI`, `ETS`, `HSS`, `FBI`, `Persistence_SS`, `FSS`, `ACC`), `Forecast_Score`, and optional `project.forecast_threshold` / `project.fss_window` settings with synchronized plotting scales, CLI preflight/init support, and GUI controls.
- Score compatible station series in bounded batches when station plots are disabled. Preserve per-station time windows, missing samples and the full network for spatial scores.
- Batch matched station observations into bounded NetCDF files. Preserve literal station IDs such as NA when reading CSV lists and reject missing IDs when selecting from a multi-station file.
- Select MPAS winds with mpas.wind_level or reconstruct them in Python using the original mesh coefficients.
- Reuse correlation and monthly statistics during station scoring and filter station map data by column.
- Report finite station pairs and paired years after scoring. Batch compatible station formulas and fallback conversions.
- Skip the intermediate annual NetCDF for eligible monthly and time-aggregated grids when the worker memory budget permits.
- Reuse quick NetCDF header previews across commands. Inspect or clear them with the cache wizard.
- Preview merged station fields and year coverage, reject ambiguous station IDs during registration and report paired station counts before scoring.
- Batch direct station reads by native time chunk and reuse station metadata across variables. Skip unnecessary longitude sorting and single-worker grid probes.
- Start OpenBench without arguments to select a task. Guided check and run share a project picker. Guided migration, model transfer, reference profiles, station list export, cache cleanup and registry maintenance preview changes before writing.
- Guide reference registration, reference scans, simulation scans and model registration when called without arguments. Preview sample fields and confirm new model mappings before saving.
- Accept quoted paths across CLI wizards, including directories copied from Windows File Explorer and station CSV filenames containing spaces.
- Read standard merged station references without an input CSV. Cache valid years per field and station at runtime, preserve explicit CSV selections and continue to support separate station files.
- Name station products after their NetCDF files and resolve old group names by variable. Prefer installed OpenBench methane, LAI and radiation products and consolidated ResOpsUS inflow, outflow and storage in new projects. Resolve station lists from the saved reference root.
- Score long station time series in double precision for independent and common-station evaluations.
- Read WRF-Hydro RouteLink gauge mappings directly and register USGS_PR_Hourly as a separate Puerto Rico streamflow reference for 2011–2012. Preserve the domain suffix when checking years in native CHRTOUT filenames.
- Use Todays_Earth_Global for both land and river outputs of JAXA's Today's Earth - Global. Continue to read TE, TE-Global and TE-routing model names.
- Flag paired CoLM reservoir inflow series that stay at zero despite positive observations. Keep the original data and scores.
- Configure station mappings in the setup wizard and GUI. Detect reservoir IDs separately from gridded fields in mixed routing files.
- Read large sets of channel snapshots in batches of 64 files and spill selected series to scratch when needed.
- Recognize WRF-Hydro CHRTOUT snapshots and read streamflow by native reach ID using a verified station mapping.
- Interpret MPAS-CoLM discharge times independently of atmospheric snapshots. Use CF bounds or CoLM history windows to weight discharge and include December intervals labelled in the next January file.
- Match consolidated station references to simulation NetCDF files using a shared ID field. Report how many stations match, preserve station labels and require verified GRanD IDs for ResOpsUS.
- Sample fixed mesh edge scalars at ordinary stations and grid points. Reject direct sampling of labelled normal velocities and arithmetic across mesh locations.
- Recognize native reach, edge and reservoir ID series during scanning. Read only the selected series and time metadata from mixed routing files before combining them.
- Read CWRF surface fields and diagnostic averages, including fixed Lambert grids that omit XLAT and XLONG. Detect CWRF separately from WRF in scan and setup.
- Match individual stations to explicit outlet cell centres, river reach IDs or lake IDs in NetCDF fields. Resolve positions separately in each file to handle reordered cells.
- Reduce complete subdaily grid files one calendar month at a time for daily and monthly comparisons. Carry running totals across month boundaries and keep the original time checks for irregular inputs.
- Choose grid remapping or native station sampling separately for each simulation and reference pair. Validate CaMa-Flood allocation grids during checks and runs, and invalidate cached results when station matching settings change.
- Use the same spatial geometry rules for scan previews, station sampling and grid processing. Keep paired station samples distinct from unstructured mesh cells.
- Check and run MPAS cases using the same stream selection. Streamflow-only cases can skip atmospheric snapshots.
- Share MPAS snapshot reads across grid and native station outputs and split large time aggregation arrays into smaller blocks.
- Respect fixed unstructured cell masks in station and grid sampling, preserve station cell IDs and compute local spacing on demand for sparse targets.
- Use an optional simulation mesh_file to conservatively remap fixed regional cell polygons, including ICON-D2, with cached overlap weights.
- Split cell areas across the date line and handle polar cells in the shared conservative remapper. Keep MPAS nearest-cell masks across the date line.
- Recognize fixed mesh nodes separately from cell centres, preserve node masks and IDs, and prevent direct arithmetic between node and cell fields.
- Build conservative weights one polygon at a time and allocate sparse matrix rows only for the final target grid.
- Read fixed ICON cell-centred NetCDF and WRF regional grids through the common simulation scanner. Match ordinary stations on the native grid and report the actual interpolation method for grid comparisons.
- Derive wind speed from both horizontal components and calculate hourly precipitation rates from consecutive run totals at the recorded output interval.
- Register model and reference timestamp conventions once and override them per run or variable. Resolve interval boundaries before clipping years, including end labels stored at the next midnight.
- Compare multiple simulations on the same stations and finite time periods for each variable and reference. Keep full independent evaluations and save the matched tables in comparisons/Common_Stations. Redrawing pre-existing multi-model station outputs with `project.only_drawing: true` requires running `--comparison-only` once to create comparisons/Common_Stations/.
- Choose among CoLM River & Lake Routing, CoLM-CaMa-Flood and standalone CaMa-Flood in the wizard, interactive scan and GUI. Unattended scans accept --routing-prefix. Existing CaMa configurations remain supported.
- Read standalone CaMa-Flood annual NetCDF and binary grids directly. Sample native cells at stations and align skipped leap days with NaN under the default time alignment.
- Detect dedicated CoLM River & Lake Routing and CaMa-Flood files in the wizard and GUI. Keep their grid and output frequency separate from the land history and exclude interpolated history copies from routing evaluations.
- Scan and evaluate regional MPAS and MPAS-CoLM output from hourly to monthly intervals. Use conservative remapping for gridded comparisons, native cells for stations and the UnitCat grid for river discharge.
- Offer to create a missing reference root in the setup wizard and interactive reference scans, including GUI scans.
- Show Zenodo connection URLs, file progress, retry delays and verified download paths in the terminal and GUI log.

### Fixed
- Fix `CoLM` `Surface_Soil_Moisture` `f_wliq_soisno` top-two-layer thickness divisor from `0.0626 m` to `0.0450918 m` (`dz1 + dz2 = 0.0175128 + 0.0275790 m`), matching the CoLM 10-layer soil grid and native `f_h2osoi`.
- Keep direct fields and derived variables inside the selected stream during checks and runs. Reuse nested file inventories across years and keep grid inputs chunked through the annual write.
- Resolve fallback fields and conversions separately for each file. Stop on failed calibrations and reject inconsistent time coverage in merged alternative fields.
- Apply the same interval and gap checks to station and grid running totals. Reject missing legacy station fields instead of choosing the first variable.
- Leave the custom directory for user extensions. Ignore unmodified legacy copies recorded by init while preserving edited filters.
- Require verified outlets for legacy GLB025 river gauges. Decode each year's monthly coordinates before combining files.
- Keep named-stream computations within the selected stream. Handle nonstandard calendar station labels, annual gaps and running totals across years.
- Track native WRF-Hydro domain files in the evaluation cache. Protect native channel and binary files from scan output overwrites.
- Preserve physical unit conversions when a scan selects a fallback field.
- Align running totals across file and year boundaries and respect explicit time intervals at year end.
- Keep common gaps in station comparisons and retain cached grid peers when recomputing a time intersection.
- Read legacy TE-Global JRA-55 land and routing fields at their documented cell centres. Use the 15′ CaMa-Flood assignments embedded in the streamflow reference NetCDF for TE-routing GLB025.
- Keep stations and grid points near a shared triangle vertex when six neighbouring centres surround the point. Respect explicit distance limits and masked cells. Refresh MPAS nearest-cell results when the selected cells change.
- Resolve inherited stream settings when selecting a field. Check MPAS cadence and file grouping against the selected stream and inspect shared snapshots once during deep checks.
- Use the selected years for native CaMa-Flood inputs in both preflight and evaluation. Identify half-cell offsets when checking station allocation grids.
- Reuse fixed grid coordinates during station extraction and avoid reading the last chunk twice for in-memory monthly aggregation of cumulative fields.
- Use the sampled grid's native spacing for station matching and reuse cell indices across batches on fixed grids. Reject invalid station and outlet coordinates before longitude normalization.
- Preserve interval bounds in MPAS output and native CaMa-Flood reads, including gaps on skipped leap days. Reuse station indices across matching yearly grids and reject changes in grid, cadence or native point availability before combining series.
- Ignore macOS metadata files during discovery and evaluation. Detect incomplete NetCDF transfers, missing months and overlapping CLM5 archives.
- Recognize TE land and routing grids separately and read yearly files with scaled monthly time coordinates.
- Keep instantaneous measurements on their own clock and preserve missing values when summing empty periods.
- List CoLM once and accept CoLM2024 as a legacy alias in the CLI, GUI and existing configurations. Restore 13 verified CoLM output mappings, including f_rsub for subsurface runoff and f_totsomc for soil carbon.
- Align station data to the centers of three-hour and six-hour comparison intervals.
- Accept mixed-case Gregorian calendar names and surrounding whitespace when decoding station month offsets and CDO absolute dates.

## [3.2.4] - 2026-12-17

### Fixed
- Write grid statistics with their own units across xarray versions. Keep physical units on bias and RMSE, and mark correlations, scores and validity masks as dimensionless.
- Keep variables measured in days or hours numeric throughout station preprocessing, grid extraction, evaluation and comparison. Rerun affected evaluations with --force. Accept singular, plural and case variants of the same spelled-out raw time unit.
- Handle empty station tables in Basic comparisons, exclude incomplete Target rows and accept missing Taylor diagram values. Preserve automatic CPU sizing when exporting legacy GUI configurations and when a station binding omits the filtered station list.
- Resolve a relative simulation station list from the case root in check, run, year selection and cache validation. A variable-specific list takes precedence. Ignore stale station lists for grid variables.
- Keep generated station lists outside simulation inputs even when running openbench init --sim-root . and choose a new directory if the name is taken.
- Use a consistent set of complete stations within each Taylor and SMPI summary. Mark incomplete rows in station CSVs and handle empty Target and SMPI inputs. Rerun comparisons to update existing summaries.
- Preserve literal Windows file paths with brackets, prefer temporary files on the same drive for Unicode paths and protect existing files if a lazy NetCDF write fails.
- Validate GUI project names before writing files or rendering previews. Report unreadable settings during remote scans.
- Warn about an unset OPENBENCH_REF_ROOT only when a selected reference still needs it after project overrides.

### Performance
- Limit automatic Streamflow station runs to four workers, with lower limits when available memory is scarce. Respect Linux cgroup memory limits and fall back to serial preprocessing when the worker pool is unavailable. Select Auto in the local GUI to use this policy with existing projects.
- Stream monthly station inputs through annual files in chunks, bound grid-to-station reads and release Streamflow preprocessing workers before evaluation. Reclaim closed station figures in batches.
- Keep linked HTML reports by default and reduce duplicate image copies. Set project.standalone_report to true or select Standalone HTML in the GUI to also embed figures in a separate file. Existing standalone files stay unchanged when this option is off.
- Reuse consolidated station matching within one evaluation when the source, selection and station files remain unchanged. Reduce automatic worker counts for small station sets.

## [3.2.3] - 2026-12-17

### Fixed
- Keep the persistence coefficient (cp) consistent whether evaluated alone or with other metrics and scores. If a previous simulation value was missing while its observation was valid, rerun affected station or grid evaluations with --force.
- Accept equivalent modern Gregorian dates and matching raw time offsets during checks and evaluation. Continue to reject conflicting calendars and gaps in required inputs.
- Read and write NetCDF files in Windows folders with Chinese names, including station files generated by init. Keep the original paths in configurations and station lists.
- Read legacy GUI definitions with UTF-8, a UTF-8 BOM or the system encoding. Report unreadable files before export and preserve existing settings.
- Protect reference profiles from scan outputs, reject invalid station coordinates and validate project names in the GUI preview.
- Serialize small lazy NetCDF reads with writes and sync output directories periodically during large batches.

## [3.2.2] - 2026-12-17

### Station setup
- Run openbench init, check and run without a separate simulation scan. After you select station cases, init generates the station CSVs, fills in fulllist and reuses unchanged lists on later runs.
- Use openbench init --manual-station-lists to supply your own CSVs. The wizard preserves edited lists and leaves the previous configuration intact if preparation fails.

### Performance
- Use the same quick preview for init and interactive simulation scans. Reuse station metadata and check the selected inputs before writing lists.
- Reduce repeated NetCDF reads during grid and station evaluation. Allow annual preprocessing to use more workers while limiting memory use during conservative remapping.

### Fixed
- Prevent mixed grid and station cases with matching names from reusing stale results. Rerun affected evaluations with this version to refresh the outputs.
- Check that inputs to derived variables cover compatible dates and calendars. Preserve numeric durations across yearly files.
- Recover station coordinates from matching tables, skip invalid extraction locations and avoid stalled multi-file merges after threaded processing.
- Improve handling of Windows paths and legacy text encodings. Avoid repeated xarray deprecation warnings during station evaluation.

## [3.2.1] - 2026-12-16

### Added
- Compare the 95th and 99th percentiles of streamflow with Q95_Bias and Q99_Bias. For daily or finer data, report flood peak timing error together with the fraction of observed events matched.
- Measure inundation overlap with Inundation_CSI. Gridded evaluations save a temporal map, spatial time series and summary.
- Save Overall_Score component availability and coverage in diagnostics/overall_score for grid cells and stations.

### Fixed
- Require at least one valid local component for Overall_Score. Locations with only a spatial score now return NaN. The standalone spatial score remains available.
- Apply streamflow and inundation metrics only to the corresponding variables during evaluation, cache checks, comparisons and plotting.
- Recognize Dam_Water_Storage in consolidated ResOpsUS station files and map CaMa storage to damsto. Check reservoir fields and flag conflicting storage units without rescaling values already in cubic metres.

## [3.2.0] - 2026-12-16

### Added
- Download missing grid references from published Zenodo records on demand. Preview file sizes before running, verify checksums and retain version information for offline runs and resumes.
- Preview reference and simulation paths in the CLI and GUI. Use fast filename and header checks by default, with openbench check --deep for a complete metadata check.
- Evaluate inundated and saturated wetland fraction, permanent water fraction and rice area fraction separately with GIEMS-MC.

### Fixed
- Prefer complete native years over overlapping annual caches and honor project coverage overrides.
- Keep variable-specific grid resolution when editing reference paths and report incomplete station preparation before accepting a selection.
- Handle back navigation during reference setup and recognize variable aliases in download previews.
- Check alternate simulation streams before reporting duplicate files or writing a shared resolution. Keep the quick scan limited to three sampled headers per case.
- Verify pinned local files on run and deep check. Detect inconsistent Zenodo coverage, conflicting download paths and excessive retry waits.
- Preserve the Zenodo selection across GUI scans and allow users to cancel metadata inspection before registration.
- Retain the date range of each variable sharing a Zenodo file, validate staged inputs before installation, and report newer whole-file releases without replacing local data.
- Base simulation defaults on selected streams, check sampled time intervals and exclude unrelated masks from computed-variable coverage.
- Detect mismatched time coverage across computed inputs before evaluating data split across files.
- Recover the correct Zenodo download when an interrupted transfer and a run manifest share a timestamp.

## [3.1.3] - 2026-12-03

### Added
- Evaluate reservoir inflow, outflow, and storage using the consolidated ResOpsUS file.
- Allow streamflow evaluations to filter stations by their human impact index (HII).

### Fixed
- Organize evaluation variables into the same six categories in CLI init and the GUI.
- Use one standard name per evaluation item while preserving older variable names
  and reference selections.
- Group lake and water-surface variables under Other. Preserve the reference
  dataset and datum settings when migrating older water surface elevation configs,
  require explicit corrected NetCDF fields, and keep older outputs discoverable.

## [3.1.2] - 2026-11-18

### Added
- Report metric and score configurations that cannot be evaluated during preflight,
  before starting a full run.
- Add optional kernel density plots for gridded differences and expose the
  comparison in the GUI.

### Fixed
- Convert regridded inundation-area densities back to totals using the covered
  portion of partial cells on overlap-normalized backends. Record the target
  coverage fraction and update the regridding algorithm version.
- Preserve support for aggregating finer reference data to monthly comparison
  frequency.
- Keep station bias color scales valid and spread visualization samples across
  the whole input instead of taking only its leading segment.

## [3.1.1] - 2026-10-31

### Fixed
- Regenerate the bundled registry history so the OpenBench station reference
  entries are covered by runtime validation and the registry history test.
- Preserve the station file encoding source path when loading merged NetCDF
  files directly, so fatal station compute errors still name the file.

### Packaging
- Rebuild the 3.1.1 sdist and wheel with the fixes above (3.1.0 artifacts on
  PyPI predate them).

## [3.1.0] - 2026-10-31

### Added
- Register the OpenBench station reference products delivered on 2026-10-31:
  lake area/level (ReaLSAT, G-REALM), FLUX and Urban-PLUMBER tower products,
  soil moisture (CEMADEN, ISMN, SONTE-China), SWE, groundwater (USGS) and the
  composite FLUX products, together with their station lists and mapping rules.
- Accept `source_station_id` as a station identifier in merged station files and
  prefer `station_id` when both are present, so source identifiers are preserved
  instead of being coerced to numbers.
- Make `Water_Surface_Elevation` selectable in the GUI and add opt-in station
  EGM2008-to-EGM96 correction using two external GeographicLib PGM grids.
  Only observations are corrected; model output is already EGM96 and units must be metres.
- Add CRU monthly frost-day counts, five explicit HOMTS point-depth temperatures,
  WAD2M grid-cell-area UpCH4 wetland contributions and four HSWUD v8 gross
  withdrawal sectors without inventing default model equivalences.
- Register the independent FLUXCOM RS+METEO ensemble median (six carbon/energy
  fields) and the already-processed ERA5-Land MidRes evapotranspiration product.
- Register SMAP L4 soil products for 2016–2024: 0.25° daily MidRes and 0.5°
  monthly LowRes surface/root-zone moisture and temperature. Root-zone
  temperature is explicitly a nominal-layer 0–1 m estimate, not a native
  NASA field. Both moisture fields and the root-zone temperature estimate are
  missing on 2016-06-13. First-layer soil temperature retains that day.
- CoLM2024 root-zone soil temperature uses the native `f_t_soisno` 15-position
  snow/soil profile to calculate a 0–1 m thickness-weighted mean, including
  the partial eighth soil layer. Nonstandard profile lengths fail closed.

### Fixed
- Select the requested stations before CF decoding so VLEN metadata is not padded
  across every station, and keep per-variable fulllists from overriding merged
  NetCDF paths during reference scanning.
- Skip profile-consumed directories while scanning station references so the same
  NetCDF products are not registered twice.
- Reject simulation `vertical_datum` overrides during YAML loading. Datum-enabled
  `only_drawing` refreshes station metrics and plots from existing NetCDFs through
  the normal correction path, without rewriting inputs or accumulating offsets.
  Normal station comparisons use that same correction. Datum-enabled comparison
  redraws, comparison-only runs and drawing-only reports fail early: run normal
  evaluation (without `--comparison-only`, with `only_drawing: false`) to regenerate
  comparison aggregates, or disable both comparison and report generation for
  station-only redraws.
- Declare Rn-Xu2022 HigRes as daily mean net radiation in W m-2; retain
  GloFlux native coordinates and carbon-flux signs during metadata normalization.
- Use the native 0.5° GPCC Full Data Monthly v2022 daily-rate product and its
  full 1891–2020 coverage instead of a mismatched 0.25° filename.
- Use the existing 0.1° daily GRFR product for the HigRes binding instead of 0.05°.
- Point CRU TS 4.08 precipitation to the processed 1901–2023 daily-rate
  product and ERA5-Land LowRes wind to its 0.5° monthly files. Wind is the
  monthly mean of daily-mean-vector magnitudes, not hourly scalar speed.
- Remove the retired `globsnow_v3-bk_MidRes` backup registration; retain both
  canonical `globsnow_v3` resolutions.
- Honor variable-specific reference coverage in registry roundtrips, runtime
  namelists, preflight and GUI defaults. ERA5-Land variables retain their actual
  individual periods rather than advertising the entire 1950–2022 dataset span.
- Restrict registered LGS_Reco coverage to 1985–2015, GIEMS v2 to 1992–2015,
  and FLUXCOM-X-BASE to 2001–2020. GIEMS file matching now treats the fixed
  `2020` product label separately from the scientific year at the filename end.
- Legacy SMAP L4 MidRes snow files use monthly file grouping with daily samples;
  ERA5-Land daily minimum temperature also accepts native `t2m` in kelvin.
- Preserve the GLEAM v4.2 raw-composite scan exclusion for installations that
  retain old originals alongside the standardized reference products.
- Merge the logical aliases `Transpiration`/`Canopy_Transpiration`,
  `Canopy_Interception`/`Canopy_Evaporation` and `Runoff`/`Total_Runoff` without renaming native NetCDF variables. Keep surface
  and subsurface runoff separate. CLM/ELM/E3SM total runoff uses native mm/s;
  GLDAS total runoff excludes the internal snowmelt flux. CLM canopy evaporation
  retains `QVEGE`; precipitation intercepted onto the canopy (`QINTR`) is not
  an evaporation flux.
- Update reference paths for merged transpiration folders and flattened
  ERA5-Land, GlobSnow, LGS_Reco, MSWEP, MSWX and Rn-Xu2022 directories. Rn-Xu2022 uses
  daily samples stored in monthly files, not monthly-mean samples.

## [3.0.9] - 2026-10-24

### Changed
- Faster temporal resampling of grid data: resampling to the comparison
  resolution no longer goes through flox, and files stored one time step per
  chunk (e.g. ERA5-Land, GLEAM) are read in larger time blocks. A year of
  0.25° daily data resampled to monthly took about 12 s and now takes about
  3 s; results differ only by float32 rounding.
- Conservative regridding weights a static land/ocean mask once instead of at
  every time step, which speeds up daily and hourly comparisons with identical
  results.
- Monthly and seasonal group-bys in the phase, IAV and seasonality scores, the
  wsNSE metric and statistics resampling use xarray's own reductions, 5–10x
  faster on gridded and multi-station data. Environments that still have flox
  installed bypass it as well.
- Land-cover and climate-zone most-common regridding is computed with numpy:
  identical class maps, 2–6x faster.
- Station extraction, preprocessing and evaluation, yearly scratch files and
  comparison plots no longer force a full garbage collection for every station,
  file or plot (about 20 ms each); garbage is still collected at stage
  boundaries. The bundled smoke evaluation runs about 35% faster with identical
  outputs.
- `openbench run` renders figures with Matplotlib's Agg backend instead of the
  platform's interactive one (macOS, Tk or Qt), so worker threads no longer
  create GUI canvases. An explicit `MPLBACKEND` is still honoured.
- Metrics and scores align and pairwise-mask inputs on every call so in-place
  data and coordinate changes are respected. This removes the identity-cache
  speedup and its accumulation of finalizers on long-lived inputs.
- Yearly preprocessing scratch files are written uncompressed even when the
  source file is compressed, and are deleted once their source is processed
  (they were kept before). Same-frequency comparisons (e.g. daily to daily)
  preprocess about twice as fast; while they exist the scratch files are about
  5x larger. Set `OPENBENCH_NETCDF_COMPRESSION=1` or
  `project.io.netcdf_compression: true` to compress them.
- Resampling to the comparison resolution only relabels the time axis when every
  period already holds exactly one time step (e.g. daily to daily), instead of
  averaging single values; results are identical and same-frequency regridding
  runs about 20% faster.

### Added
- Built-in GLEAM v4.3a (1980–2025) and v4.3b (2003–2025) reference families,
  with 0.25° daily MidRes and 0.5° monthly-mean LowRes descriptors, variable
  mappings and scanner profiles. Monthly means retain the original rate units.
  Existing GLEAM v4.2a entries remain supported; current examples use v4.3a.
- `project.station_plots` (default `true`; "Station Plots" in the GUI) can turn
  off the per-station time-series figures, which take most of the time of a
  large station evaluation. Metrics, scores and station maps are unchanged.

### Removed
- The unused `.regrid.least_common()` and `.regrid.stat()` accessors, which
  could only be implemented through flox.

### Packaging
- flox is no longer a dependency of the pip package or the Conda recipe; it is
  only listed in the `dev` extra so tests can check that it is bypassed.

### Fixed
- Conservative regridding no longer blends the polar rows of grids whose cells
  already reach ±90° with their zonal mean (up to a few percent at ±89.875° for
  0.25° data). Grids that stop short of the poles still have only the missing
  polar cap filled with the zonal mean. Interpolation backends are unchanged.
  Regridded outputs carry `openbench_regrid_algorithm_version`
  `2026-10-17.regrid-v3`.

## [3.0.8] - 2026-10-13

### Fixed
- CoLM2024 Streamflow keeps the period labels of native `f_discharge` and
  `v_discharge` output, while retaining the period-end offsets for CaMa `outflw`.
  Time-offset resolution uses the selected variable before the evaluation item.

## [3.0.7] - 2026-10-09

### Added
- `openbench registry diff` and the throttled startup notice identify overrides
  matching older bundled defaults without guessing their intent. Use
  `openbench registry reset ENTRY` (`--kind references|models` only when the
  name is both) to restore an entry explicitly: it shows the overrides it
  removes, backs up the overlay, and reports overrides kept in separate
  `~/.openbench/<kind>/*.yaml` files instead of claiming success. It finds
  entries that exist only in the overlay or in a per-file override, accepts
  built-in aliases such as `CoLM`, refuses a symlinked or read-only overlay,
  and lists only the overrides that actually change the effective entry.
  `diff` also reports an unreadable overlay, duplicate entries and entries no
  longer bundled. The GUI registry page shows the same hints (at most three,
  the rest in a tooltip), for remote servers too. Entries in separate
  `~/.openbench/<kind>/*.yaml` files are audited the same way in `diff`, the
  GUI hints and the startup notice (editing only such a file triggers a new
  check); `diff` no longer calls the overlay clean while one of them
  overrides a bundled entry, and points to the file, since prune and reset do
  not edit it.
- When a reference file name was not found and its prefix, suffix or sub_dir
  differs from the bundled catalog, `openbench check` says whether the value
  comes from `reference.overrides` in the config or from the `~/.openbench`
  overlay, and how to restore it.
- Rescanning checks preserved station-matching variable names against the
  dataset, warning about missing fields with available names while keeping
  user settings unchanged. A malformed block (not a mapping, or a file or
  variable name that is not text) is reported the same way and never stops
  the rescan of the other datasets.
- `openbench init` accepts comma-separated reference numbers or names for each
  variable. All selected references are checked and evaluated separately;
  single selections and `0` to skip remain supported.
- River sediment references OpenBench_Sediment_Daily,
  OpenBench_Sediment_Monthly and OpenBench_Sediment_Annual (SedRef v1.0.0,
  CC BY 4.0) with three evaluation items:
  `Discharge_For_Sediment` (river discharge at the sediment gauges, kept apart
  from `Streamflow`), `Suspended_Sediment_Concentration` (mg L-1) and
  `Suspended_Sediment_Load` (t d-1). They are matched to the river network
  like Streamflow: CaMa allocation, the fixed minimum upstream area per
  resolution, allocation error at most 0.2, and the `_dist` fallback. The data
  are not bundled; they go under
  `${OPENBENCH_REF_ROOT}/Station/Water/Sediment/<Daily|Monthly|Annual>`. The
  GUI lists the items in a new Sediment group.
- CoLM2024 maps the sediment items to Grid_RiverLake routing output:
  `f_discharge`, and the three size classes of CoLM's standard sediment
  parameters (`f_sedcon_1..3`, `f_sedout_1..3`) summed and multiplied by its
  default grain density of 2650 kg m-3. A run with another number of classes
  or another density needs its own `compute` expression.
- Compute expressions can sum numbered parts with
  `ds.sum_prefix('f_sedcon_', 3)`. Exactly parts 1..3 must be in the data
  computed: a missing part (for example one kept in another file) or a
  higher-numbered one stops the evaluation instead of giving a partial sum.
  File lookup and simulation scanning treat the parts as dependencies, like
  `ds['name']`.
- Unit conversions for sediment concentration (mg L-1, g m-3, kg m-3, g L-1)
  and load (t d-1, kg s-1, kg d-1, t yr-1).
- Thirty reference datasets for land-surface CH4 emission and the areas that
  emit it: FLUXNET-CH4 monthly tower fluxes (Methane), the 22 GCP-CH4
  wetland runs and their ensemble mean (Wetland_Methane_Emission,
  Wetland_Fraction), WAD2M and GIEMS-MC wetland fraction, Johnson et al.
  (2022) lake CH4 flux and lake fraction, MIRCA2000 rice area, GRPI rice CH4
  flux and GLWD v2.0 lake, wetland and rice fraction. The data are not
  bundled. Of the new items only Methane can be selected in the GUI so far.
- `KGEln`, the Kling-Gupta efficiency with log ratios of variability and
  mean, so that over- and underestimation by the same factor weigh the same.
- A Streamflow station dataset registered as `<name>_full.nc` falls back to
  its redistributable subset `<name>_dist.nc` in the same directory when the
  full file is absent, so the OpenBench_Streamflow references run from either
  file. `openbench init` accepts either file too.

### Changed
- `openbench init` checks station references with station rules and resolves
  nested grid directories consistently with preprocessing. Model edits preserve
  explicit disabled settings and case-insensitive variable deletions.
- Legacy catalogs in `~/.openbench` are compacted once without changing their
  effective settings. Values matching historical defaults remain as overrides:
  historical equality cannot prove that a setting was not intentionally chosen.
  A legacy seeded copy is reset only when its recorded hash proves it was never
  edited. Only commands that write the registry compact it (`gui`, `init`,
  `run`, `model register/import/rename/remove-var/delete`,
  `ref register/register-profile/scan/delete`, `sim scan`); help, `--dry-run`
  and every other command, including ones added later, leave the file
  untouched. A symlinked or read-only overlay (such as a shared team catalog)
  is never rewritten automatically; `OPENBENCH_NO_REGISTRY_CHECK` also
  disables compaction.
  Explicit fixed paths stay fixed when environment variables change. Rewritten
  files are backed up next to the original (`*.before-bundled-sync-<time>.bak`).
  `bundled_history.json` records past values; regenerate it with
  `python scripts/build_bundled_registry_history.py [--ref main]` after editing
  a bundled catalog. Regeneration only adds values and refuses shallow clones.
- Writes to the user reference and model catalogs keep only the fields that
  differ from the bundled entry, down to single fields inside a variable. A
  GUI save of a whole entry, a rescan or `openbench model register` no longer
  freezes unchanged inherited defaults in the user file. Explicit fixed paths
  and cleared paths are preserved.
- Station matching reads the evaluated item's `varname` from the dataset,
  falling back to `station_matching.discharge_var`, and writes the station
  files under that name, so one dataset can serve several items. The
  Streamflow references now give their dataset variable as `varname` (for
  example `Disch` for GRDC), which also names their output files
  (`Streamflow_ref_GRDC_Daily_Disch.nc`). A user catalog that still says
  `discharge` keeps working through the fallback, which only Streamflow has:
  a sediment item whose variable is missing from the dataset stops with an
  error instead of reading discharge in its place.
- The OpenBench_Streamflow_Monthly and OpenBench_Streamflow_Daily references
  now list years 1806-2026, and OpenBench_Streamflow_Hourly 1909-2026, the
  coverage of the 2026-10-06 release.
- OpenBench_Streamflow_Daily and OpenBench_Streamflow_Hourly read the upstream
  area from `upstream_area`, as OpenBench_Streamflow_Monthly does. A station
  dataset without its configured area variable now falls back to
  `upstream_area` or `area`, and warns when it has neither. It used to skip
  the minimum upstream area without a word.
- CH4 fluxes in kg CH4 m-2 s-1; g CH4 m-2 per second, day or year;
  mg CH4 m-2 d-1; and umol or nmol CH4 m-2 s-1 now convert to gC m-2 day-1.
  Before, they kept their declared unit. A bare nmol m-2 s-1 is read as a
  carbon flux, like umol m-2 s-1.
- Molar carbon fluxes (mol m-2 s-1 and the umol m-2 s-1 spellings) now use
  12.011 g mol-1 for carbon, as the CO2 and CH4 entries already did. Results
  in umol units, such as tower GPP, rise by 0.09 %.
- Streamflow station matching now drops gauges whose reported upstream area
  is too small for the river to be resolved at the simulation resolution:
  3000 km² at 15min, 500 km² at 06min, 350 km² at 05min, 150 km² at 03min and
  100 km² at 01min. The minimum can no longer be set in the catalog;
  `station_matching.min_uparea` is ignored with a warning. A gauge without a
  reported area passes this check but must still pass the others. Station
  matching, including the `direct` method, now fails with a clear error for
  other simulation resolutions.
- CaMA station matching (`cama_allocation`) now keeps only gauges whose
  allocation error `cama_alloc_err_<res>` is known and at most 0.2 in absolute
  value, compared at the precision it is stored in. Gauges with a missing
  (NaN) error used to pass and are now dropped, and an error of exactly 0.2
  stored as float32 is no longer dropped. The limit can no longer be set in
  the catalog; `station_matching.area_error_threshold` is ignored with a
  warning.

### Fixed
- Scores and metrics normalized by temporal spread return NaN for references
  constant in time, including repeated climatologies without interannual
  variability. Nonzero-denominator guards are retained when varying float32
  or float64 data have a spread that underflows to zero.
- Metric colour bars preserve sub-unit ranges, use tick spacing appropriate
  to arbitrarily small ranges, and keep distinct bounds for all-zero fields.
  Contour plots no longer fail on tiny positive or cross-zero metric ranges.
- Default station filtering recognizes normalized reference and simulation
  coordinates. Merged files accept n_stations and n_station dimensions, and
  station longitude coordinates are preserved instead of being treated as
  duplicate grid seam cells.
- Reference and root-relative paths expand environment variables and use
  consistent separators, including on Windows.
- Per-file (Month/Day) compute preflight rejects split mandatory inputs while
  preserving optional inputs and independent raw fallbacks; it reads the first
  and last selected file only, so a gap in between is still reported by
  preprocessing. File lookup uses only the effective compute expression when a
  model expression is overridden.
- Compute preflight follows runtime file selection even when a named file has
  unrelated variables. Branch checks allow complementary inputs with the same
  filename, and reuse directory inventories within each check. File headers
  are read only when they can change the selection (a prefix fallback or a
  compute expression), and an unreadable header is read once.
- Compute configuration errors propagate instead of silently reading an input
  as the result. A partially present numbered aggregate, extra parts or an
  invalid part count stops processing. When all parts are absent, an independent
  native result may be used, or an unavailable station is skipped. Attribute,
  indexing and `get()` reads receive the same input protection; a configured
  fallback cannot bypass it. Successful calculations do not receive conversions
  intended for the raw fallback. Inputs are found when an expression starts
  with whitespace or continues on an indented line after `;`, and a raw
  variable that is an input of the applicable compute is never the fallback,
  whatever made the compute fail. When an expression reads variables in a
  way that cannot be listed (`ds[key]`, `ds[['a']]`, `ds.data_vars[...]`),
  no raw variable is trusted as its fallback. Stations whose files already carry the
  standard item name use it, as gridded data do. A fatal station error names
  the station, and temp files left by stopped workers are removed. Task
  fingerprints include compute and file lookup changes, and `--resume` no
  longer reuses station files written by other preprocessing code.
- Model edits recognize logical variable aliases at every editing entry point
  and reject conflicting definitions before writing. GUI saves and CLI imports
  preserve removed variables, cleared compute/grid settings and complete or
  partial disabled time offsets. Metadata absent from the GUI remains intact;
  sparse overlays retain only changed time-offset fields. History displays the
  effective profile, and renaming an overlay explains that the bundled original
  returns while preserving the customization in the new profile. "New Model"
  and "New Dataset" in the GUI no longer save onto the entry shown before.
  `-f` after `-v` replaced a variable works again; saves and imports under the
  built-in alias `CoLM`/`colm` update CoLM2024; switching a profile back to
  grid restores the bundled resolution; `model show --history` marks an
  invalid backup instead of failing; a legacy list-form varname no longer
  repeats its fallback, and `-f` given twice for the same fallback is kept
  once. Saving under an alias that names another model's equivalent (for
  example `CaMaFlood`) writes that model's own profile rather than the
  aliased one; `model alias` refuses a name that is already a model. A new
  GUI entry or `model import` under a name that already exists (bundled or
  user) asks before replacing it, and the GUI keeps
  editing the resolution variant (such as `GRFR_LowRes`) that was opened.
  `model register` writes explicit nulls when it disables bundled
  time-offset fields, and `model rename` validates the merged profile.
  Removing a variable of a bundled reference dataset in the GUI, or replacing
  the dataset, now sticks: it used to come back after a restart. So does
  deleting a bundled reference or model that had user overrides. A save,
  delete or CLI edit that an entry in a separate `~/.openbench/<kind>/*.yaml`
  file would undo on load (those files are merged after the catalog) is
  refused with the file and fields named, instead of appearing saved until a
  restart; this includes deleting a variable or dataset that only such a file
  adds. Scans only warn.
- Catalog compaction preserves sequential overrides with duplicate case variants,
  meaningful descriptor names and existing file permissions. Classification no
  longer creates user directories; absent or read-only overlays do not generate
  repeated sync warnings. Tests use isolated home directories.
- `openbench check` and the reference check in `openbench init` look for the
  data files preprocessing will read, named from each source's prefix, suffix
  and data_groupby: the single file, or every required evaluation year.
  They used to accept any NetCDF file in the directory, so a wrong prefix
  passed and the run failed during preprocessing. Both now share the lookup
  code with preprocessing and name the expected file. A source with a
  `compute` expression only gets a warning. A gridded reference or simulation
  directory without any NetCDF file is an error (station references still only
  warn). Missing years are listed as ranges, once per directory. Reference overrides,
  strict alignment, station-pair coverage and nested year/month directories use
  the runtime rules. A shared directory inventory and filename index avoid
  repeating recursive scans for missing years; directory symlink cycles are
  excluded. Each reference directory is resolved once per check and "has
  NetCDF files" stops at the first file, so a check of 8 variables x 5
  simulations over 15k-file daily references takes about 1 s instead of 9 s.
  A single `prefix_fallback` string is one fallback, not one per character.
  `project.only_drawing` no longer checks raw reference files it does not
  read, and a `root_dir` starting with `~` is expanded for checks and runs.
  On Windows, where directory entries report no inode, the walk falls back to
  a full stat so nested data folders are not skipped as cycles.
  Preprocessing keeps the reference root when its files are stored per year
  instead of switching into the first year folder, which failed from the
  second year on; only folders named like plausible years that hold NetCDF
  files count. A `data_groupby: Single` file stored in a dated folder is
  still found there. Folders beside the year folders, such as another
  resolution, are not read, so years are never mixed from two branches, also
  for the files a `compute` expression reads its inputs from;
  `openbench check` warns about such folders. Without year folders, a year
  whose files come from several folders (such as `0p25/` and `0p5/`) is
  reported: an error when the same file names repeat, a warning otherwise.
  The files holding a compute expression's inputs are checked the same way,
  and years read through those inputs are no longer reported as missing. `openbench run --dry-run` runs
  the same data-file checks and fails when files are missing, as
  `openbench check` does.
- Overlay compaction keeps keys it does not merge (for example `notes`)
  instead of dropping them.
- A numbered aggregate whose parts appear under two names for one number
  (`x_1` and `x_01`) stops with an error instead of being counted twice. A
  configured fallback no longer skips a compute expression that cannot be
  parsed; the parse error is reported.
- Gridded data whose variable is derived by a `compute` expression no longer
  stop with "Missing configured-year scratch file(s)" for single-file data or
  a single core: the scratch files are written, read and removed under one
  name.
- CN05.1_MidRes Surface_Air_Temperature looked for `CN05.1_Tm__2021_daily_0P25.nc`;
  the prefix now includes the start year (`CN05.1_Tm_1961`). Its air
  temperature is declared in `degree_Celsius` instead of an empty unit, so
  it is converted to K like the simulation instead of being compared in °C,
  and its precipitation in `mm day-1`.
- The bundled model catalog no longer ships `InteractiveModel`, a profile a
  test had written into it.
- `openbench model register` and `model remove-var` on a user overlay that
  holds only some fields of a bundled profile start from the merged profile:
  `register` no longer resets `tim_res`/`data_type` to defaults and
  `remove-var` finds variables defined only in the bundled profile.
- Station evaluation no longer warns "time coordinates required
  normalization" for every station. Simulations extracted from a grid are
  stamped at the end of each period and station references in its middle;
  when both hold one value per comparison period they are aligned by period
  quietly. A series with several values in one period is now skipped as a
  data gap with that reason; it used to stop the evaluation with a pandas
  indexing error.
- Station time-series plots draw every station with the same line width and
  marker size. Both used to be divided by the length of the station's record,
  so a 1-year monthly record was drawn 12 points wide and a 10-year daily
  record almost invisibly. `obs_lineswidth`/`sim_lineswidth` and
  `obs_markersize`/`sim_markersize` in `plot_stn.yaml` are now plain sizes in
  points (1 and 4); older totals such as 144 and 432 are read as they were
  meant for a 144-step record. Markers are left out of records longer than
  `marker_max_points` (200) steps, where they hid the line.
- Station time-series plots keep a marker on a value whose neighbours are both
  missing. Records longer than `marker_max_points` are drawn without markers,
  so such a value formed no line segment and vanished; a record with a value
  every other day was not drawn at all. Lines still never cross missing values.
- Rescanning the reference root registers OpenBench_Streamflow_Daily from its
  `_dist.nc` file too, and OpenBench_Streamflow_Monthly with
  `discharge_var: discharge`. The scan profile said `streamflow`, so a
  rescanned monthly reference could not be matched.
- In station time-series plots the RMSE/R/KGESS line now sits on its own row
  above the plot, right-aligned, under the title. It was placed at a fixed 60 %
  of the width on the title's row, so a long station id or coordinate ran into
  it. The title shows the station id as it is (`01010000_USGS`, not
  `01010000_Usgs`), and no longer overlaps the "lat = …, lon = …,
  variable = …" title xarray adds for series with scalar coordinates.
- Metric maps no longer cut off negative APFB, dr and cp values. Like NSE and
  KGE they are now drawn on -1 to 1, with values beyond shown by the colour
  bar's end arrows. The MFM components keep their colour bar within 0 to 1.
- KGEln, APFB, br2, cp, dr and the three MFM components no longer log
  "Unknown metric unit" for every plot.
- A metric map whose values reach exactly one end of the colour bar and pass
  the other end now gets the arrow for the end that is passed. Before, it got
  no arrow, and with `show_method: interpolate` the areas beyond that end
  were left blank.
- A failed Streamflow station match (missing dataset, unsupported resolution,
  or no gauge passing the limits) now stops that evaluation with the original
  error. It used to be logged and the evaluation continued with the default
  filter, which could keep a previously loaded station list the matcher never
  checked.

## [3.0.6] - 2026-10-05

### Changed
- Reports now also write `reports/<name>_standalone.html`, a single file with
  every figure embedded, so the report keeps its figures when copied or sent.
  Embedded figures are downscaled to 1200 px wide and stored as JPEG when that
  is much smaller than PNG; `evaluation_report.html` still links the
  full-resolution files under `reports/figures/`.
- PDF reports are no longer generated. The `report` extra (xhtml2pdf) is now
  empty and kept only so `pip install colm-openbench[report]` still resolves.
- An evaluation pair now fails with a clear error when its reference and
  simulation units convert to different base units (for example `W m-2`
  against `mm day-1`), instead of computing metrics from incomparable values.
  Units the converter does not recognize are still compared as declared.
- Catalog and config variables accept `accumulated: year` or
  `accumulated: run` for running totals. `year` is for totals that restart on
  1 January, and `run` for totals counted from the start of the simulation.
  After the data are assembled per year, and before resampling or unit
  conversion, the totals are turned into the amount added in each time step.
  A step that cannot be recovered (a year that starts after January, the first
  step of a run, or a restart) is left missing.
- Preprocessing warns once per source when a file's `units` attribute names a
  different unit than the declared `varunit` (for example `mm.month-1` against
  `mm day-1`).

### Fixed
- Carbon stock spellings `kgC m-2`, `kg C m-2`, `gC m-2` and `g C m-2`
  now resolve to one base unit, avoiding false incompatible-unit errors.
- Target diagrams pool equally weighted station/cell errors using centred
  variance and the spread of station/cell biases. This preserves the RMSD
  identity without losing small centred errors when bias dominates.
- Since 3.0.0, every variable declared as `W m-2` or `w m-2` was converted to
  `mm day-1` as if it were evaporation, while `W/m2` and `watt/m2` stayed in
  W m-2. Sensible heat and radiation were therefore reported in mm day-1, and a
  CoLM simulation (`w m-2`) evaluated against the OpenBench_FLUX station
  references (`W/m2`) was about 29 times too small for latent heat, sensible
  heat, net radiation, ground heat and the radiation components. W m-2 now
  stays W m-2 in every spelling; evaporation and transpiration items declared
  in W m-2 are still converted to mm day-1, and figures are labelled with the
  unit the data were converted to (#211). Cached results from earlier versions
  are invalidated.
- Bundled registry units that did not match the data:
  - ERA5LAND precipitation (stored in m hr-1) was declared `mm`, and its
    runoff (daily totals in m) `mm`.
  - ERA5-Land model output (monthly means of daily totals) was declared `m`
    and `J m-2`. It now uses `m day-1` and `J m-2 day-1`. Evaporation, latent
    heat and sensible heat are negated, because ECMWF fluxes are positive
    downward.
  - GLDAS runoff, a 3-hour accumulation, was declared `kg m-2`.
  - WRF evapotranspiration, computed in mm day-1, was declared `mm`.
  - GRAiCE water storage change was declared `cm` instead of
    `cm of equivalent water thickness`.
  - Several spellings were not recognised, so the data passed through
    unconverted. These include `mm/s` (NoahMP5 runoff; CLM5, E3SM and ELM
    irrigation), `degrees Celsius` (CRU temperatures), `mm d-1` (MSWEP),
    `m of water equivalent`, `m3/m3`, `g C m-2 yr-1`, `kPa` and `Mg ha-1`.
  - JULES7 GPP and respiration are carbon fluxes (`kg c m-2 s-1`).
  - ecLand GPP, respiration and NEE are CO2 mass fluxes, positive downward.
    They now use the new `kg co2 m-2 s-1`, and respiration and NEE are
    negated.
  - NoahMP5:
    - `SnowDepth` is in m, not mm.
    - `EvapSoilSfcLiq` is in m s-1.
    - `NetEcoExchange` is in g CO2 m-2 s-1.
    - Latent heat used only the vegetated-ground flux and is now the total.
    - Transpiration pointed at ground evaporation.
    - Downward shortwave and longwave radiation were swapped.
  - TE snow water equivalent unit `kg m2-1` is now `kg m-2`.
  - VIC5 fluxes declared `mm step-1` are `mm day-1` for the catalog's daily
    output. The CLM5/ELM/E3SM snow cover fraction `FSNO_EFF` was declared
    `m s-1 wind` and is now `unitless`.
  - Removed entries whose values cannot be converted to what they are compared
    with:
    - CLM5/ELM/E3SM burned area (fraction per second).
    - NoahMP5 ecosystem respiration (`RespirationSoil` has no documented unit
      and may include root respiration).
    - CRU frost-day frequency and the HOMTS root-zone soil temperature (unit
      `TS`).
    - The HSWUD water use, UpCH4 wetland methane and ESA CCI burned area
      datasets.
  - BCC_AVIM snow depth pointed at the snow water equivalent `H2OSNO` and now
    uses `SNOWDP` in m.
  - VIC5 soil moisture pointed at `OUT_SOIL_MOIST_FRAC`, which VIC 5 does not
    write. Surface soil moisture now uses layer 0 of
    `OUT_SOIL_LIQ_FRAC + OUT_SOIL_ICE_FRAC`; root-zone soil moisture is left
    unmapped.
  - CoLM `f_sum_irrig` is a year-to-date total (`accumulated: year`, monthly
    amounts in `mm month-1`).
  - WRF precipitation is now `RAINNC + RAINC`. Both accumulate from the start
    of the run (`accumulated: run`, `mm hr-1`).
  - JULES7 `rflow` is a flow per unit grid-box area and is multiplied by the
    cell area to give m3 s-1.
  - CLM5/ELM/E3SM rice yield pointed at `GRAINC_TO_FOOD`, the grain carbon
    flux of all crops in a grid cell, and is no longer mapped.
  - TE water storage change, a volume difference of `STORGE` in m3, is no
    longer mapped.
- A `compute` expression written inline in a config's simulation variables
  was ignored. Only catalog expressions took effect, because the processor
  read `sim_compute`/`ref_compute` while the config passes the expression
  keyed by source name. Expressions from either place are now applied.
- `openbench smoke-test --run` reported Evapotranspiration against GLEAM 4.2a
  about 30 times too high: the bundled fixture stores monthly totals
  (`mm.month-1`) but the smoke catalog declared `mm day-1`, so no conversion
  was applied. The full GLEAM 4.2a reference set is stored in `mm day-1` and
  was not affected.
- Calendar-aware unit conversions (`mm month-1` → `mm day-1`,
  `mm day-1` → `mm year-1`) dropped the variable name of a DataArray, so the
  preprocessed file stored it as `__xarray_dataarray_variable__` and station
  evaluations against such a grid reference failed with
  `Variable '<name>' not found in ref dataset`. Bundled references declared in
  `mm month-1` include GGMSEUD and GIWUED (`Total_Irrigation_Amount`).

## [3.0.5] - 2026-09-30

Compatibility and fix release for xarray 2026.9 and station comparisons.

### Changed
- Map ticks and gridlines follow the plotted extent (global, regional or a
  user-set `min_lon`/`max_lon`/`min_lat`/`max_lat`) instead of fixed global
  intervals, through one shared helper used by all map figures (#210).
  Single-point or dateline-crossing extents (min >= max) still render,
  without ticks.

### Fixed
- Map figures failed with xarray 2026.9.0 when large grids were downsampled
  for plotting (`DataArrayCoarsen` reductions no longer accept `skipna`).
- The comparison phase converted `compare_tim_res` to invalid pandas aliases
  (`1DE`, `1HE`, `1WE`), so station comparisons could only align differently
  stamped sim/ref series through a growing list of special cases, and
  multi-step resolutions such as `3month` skipped that fallback entirely. It
  now uses valid pandas frequencies (`1D`, `6h`, `3ME`, `1YE`, `1W`), shared by
  normal and drawing-only runs, and station time alignment parses the step and
  unit.
- `conda/meta.yaml` now carries the checksum of the sdist published with the
  GitHub release.

## [3.0.4] - 2026-09-30

Interactive `openbench init` now asks for the evaluation settings it used to
fill in silently, and `openbench run --resume` continues long grid-to-station
runs without redoing station preprocessing.

### Added
- New wizard step "Domain, Resolution & Runtime": latitude/longitude range,
  target `tim_res` and `grid_res` (defaults inferred from the selected
  references and simulations), `time_alignment`, IGBP/PFT/climate-zone
  group-by, and `num_cores` (`auto` = all CPU cores). Answers are written to
  `project` as active values. When simulations disagree on `tim_res` or
  `grid_res`, a target is required (`none` would fail `openbench check`), and
  an unsupported inferred `tim_res` (e.g. `2-Day`) is not offered as the
  default.
- New wizard step "Metrics, Scores & Analyses": pick metrics, scores,
  comparison figures and statistics methods by number or name from numbered
  lists, with defaults marked `*`.
- `openbench init` asks to confirm scanned simulation cases before station
  lists are materialized; answering no returns to the simulation roots prompt.
- `openbench run --resume` reuses a task's station preprocessing when its
  completion marker matches the current inputs and configuration and every
  expected station artifact exists (a non-empty `.nc` or a `.skip.txt`
  data-gap marker). Metrics and scores are always recomputed; tasks that do
  not qualify are preprocessed normally, and the run manifest records which
  tasks were resumed. `--resume` cannot be combined with `--force`,
  `--comparison-only` or `project.only_drawing`.
- CaMa `Total_Runoff` is converted from a per-cell volume flux (`m3 s-1`) to
  `mm day-1` using the grid-cell area of the input grid. Catalog `compute`
  expressions may now use `np.sin` and `.diff()`.

### Changed
- Every init prompt explains the setting and shows its default; Enter keeps
  the default. Yes/no prompts read `[yes/no/back, Enter = …]`.
- `b` is accepted as `back` in all init prompts and in yes/no and numbered
  prompts of other wizards. Free-text data-name prompts (NetCDF variable
  names, units, globs) still require the full word `back`.
- Going back skips comparison/statistics item prompts for disabled phases.
- `--refresh-ref` help now states that init never rescans without it, and init
  prints a hint when the reference catalog was not rescanned.
- Faster grid preprocessing, conservative regridding and station-grid
  extraction. Station matching reads only candidate time windows, and
  `openbench check` scans simulation time coverage in parallel using
  `num_cores`.
- Preprocessing outputs (yearly scratch files and flat sim/ref NetCDF) follow
  `OPENBENCH_NETCDF_COMPRESSION` instead of always being written uncompressed.
- Stations without overlapping finite sim/ref values are no longer filtered
  when the station list is loaded; evaluation still skips them. The old filter
  was bypassed whenever any station had a `.skip.txt` marker and reopened
  every station file.

### Fixed
- Keep station IDs as text when reading station lists and station metadata,
  so IDs with leading zeros (e.g. `0000000009463`) are no longer turned into
  integers and lost. ID-like columns are recognised in any case (`ID`, `Id`,
  `site_id`, ...).
- Match station IDs regardless of zero padding (`0000000009463` == `9463`)
  when merging simulation and reference station lists, selecting stations
  from merged NetCDF files, and looking up sidecar metadata. HydroWeb also
  finds station files named by the unpadded ID.
- Grid evaluation found no overlapping timestamps when a monthly reference kept
  mid-month labels while a daily simulation was resampled to month-end. Data
  already at the target frequency is now resampled to the shared time labels.
- Station comparisons (Taylor and Target diagrams, SMPI, seasonal portraits,
  scenario correlation, ...) at daily, hourly or yearly `compare_tim_res`
  reported stations as having no overlapping time steps when sim and ref used
  different timestamp conventions (e.g. 00 UTC vs 12 UTC daily values). The
  comparison phase stores the resolution as `1DE`/`1HE`/`1YE`, which the
  timestamp normalization fallback did not recognise; monthly (`1ME`) was
  already handled in 3.0.3.
- Station IDs duplicated across sources get a filename-safe qualifier (the
  previous `::` separator is invalid in Windows filenames). Only duplicated
  IDs are qualified.
- Seasonal portrait plots: annual-cycle scores need all 12 months, so they are
  reported as N/A for three-month seasons with a warning, and the remaining
  outputs still render. Constant metric ranges no longer break the colorbar.
- Parallel-coordinate plots apply the 5–95% outlier trim only when a metric
  has more than two finite values.
- SWAMPS_v3.2 catalog entries: corrected root directories, unit `percent`,
  daily LowRes data and 1992–2020 MidRes years. A user catalog under
  `~/.openbench/references/` overrides the bundled one, so update the entry
  there too.

## [3.0.3] - 2026-09-18

Feature and reliability release for station-mode preprocessing and comparisons.

### Added
- Support a derived-variable fallback for station datasets when the configured
  variable is absent, and normalize `1ME`/`1MS` monthly station timestamps
  before alignment (#198).

### Fixed
- Run catalog compute (sign flips, unit conversions, PFT aggregation) on
  station-mode model output before falling back to the raw variable, matching
  the order grid preprocessing already uses.
- Read relabelled flat files by their catalog item name in the SMPI,
  Mann-Kendall reference, mass-weighted score and groupby readers, instead of
  the raw configured varname.
- Harden KDE and ridgeline plots against sparse and constant data; update
  streamflow dataset configuration and plot defaults.
- Only clip Parallel Coordinates metric quantiles when enough finite values
  are present, rather than counting NaNs toward the sample size (#199).

### Packaging
- Published GitHub release v3.0.3, PyPI 3.0.3 (uploaded manually with
  `twine`, since the `publish.yml` trusted-publishing workflow is not yet
  registered on PyPI for this repository) and updated the pending
  conda-forge recipe in
  [conda-forge/staged-recipes#34807](https://github.com/conda-forge/staged-recipes/pull/34807)
  to 3.0.3, dropping the Windows console-encoding patch the source no
  longer needs. conda-forge review/merge is still pending.

## [3.0.2] - 2026-09-14

Patch release for station evaluation and comparison reliability.

### Fixed
- Retain station comparison rows with unavailable values and explicit reasons,
  without excluding valid grid pairs in mixed grid/station configurations.
- Distinguish known station data gaps from processing failures; report partial
  evaluation success and do not cache it as a complete result.
- Align station timestamps before using configured-resolution normalization,
  preserving exact non-Gregorian calendar coordinates and singleton time axes.
- Include station results in Correlation, Basic, seasonal and tail-statistic
  comparisons and drawing-only runs; preserve undefined statistics as NA.
- Restrict Relative Score to configured compatible sources, retain undefined
  station results, and use signed z-score color scales rather than score bounds.
- Preserve per-statistic valid sample counts in group-by tables and figures.
- Resolve Diff Plot color-normalization conflicts and retain Matplotlib 3.4+
  Whisker Plot compatibility; honor station plot limits and neutral NA markers.
- Fall back directly from missing PLUMBER2 `Qle_cor` / `Qh_cor` to `Qle` / `Qh`,
  and accept the supported carbon-flux and temperature unit aliases.

### Packaging
- Advance the GitHub source and Conda recipe to 3.0.2. The source already includes
  the Windows console fix, so its old Conda backport patch is no longer needed.
- This GitHub update does not publish a package to PyPI or conda-forge.

## [3.0.1] - 2026-09-11

Patch release over 3.0.0 for release metadata and CLI output compatibility.

### Fixed
- Prevent Unicode output crashes in redirected CP1252 and other legacy-encoded
  CLI streams while preserving UTF-8 output on normal terminals.
- Backport the Windows-default `surrogateescape` correction into Conda builds
  of the immutable GitHub 3.0.1 source; the PyPI 3.0.1 release includes it directly.
- Correct distribution metadata and bundled third-party license coverage for
  vendored `cmaps` and NCL color-table resources.

### Packaging
- Keep Conda-forge availability documented as pending review in
  [conda-forge/staged-recipes#34807](https://github.com/conda-forge/staged-recipes/pull/34807);
  no conda-forge channel package has been published yet.

## [3.0.0] - 2026-09-11

First stable 3.0 release, including the main-branch fixes validated across Linux,
macOS and Windows on Python 3.10–3.12. The opt-in uncertainty-aware pipeline
remains on its separate development branch.

### Fixed
- Shared grid preprocessing no longer depends on which reference is evaluated
  first; per-pair masked references survive cache reuse and post-processing errors.
- Statistics respect preprocessed units, finite observations and coordinate
  alignment; ANOVA, PLSR and Three-Cornered Hat receive the correct source layout.
- Non-Gregorian monthly conversions, computed reference variables and mixed
  flat/resolution-specific reference directories retain their intended data.
- Remote configuration changes apply atomically without retaining another
  host's passwords; recursive deletes clear matching cached and pending files.

### Maintenance
- Remove obsolete processing scaffolding and consolidate calendar and saved
  credential handling without removing public compatibility entry points.
- Share wheel/sdist resource checks between CI and publishing, require explicitly
  selected artifacts to exist, and document fresh-build release verification.
- Remove redundant comments and duplicate test scaffolding while retaining
  meaningful scientific documentation and deterministic regression coverage.
- Align the Conda recipe with the stable PyPI version and verify its dependency,
  command-line and bundled-data installation contracts.

## [3.0.0b16] - 2026-08-31

Beta release over 3.0.0b15 for remote workflow reliability, expanded evaluation
methods, and complete output packaging.

### Added
- Evaluation-guide appendix metrics and methods, including deterministic,
  categorical, uncertainty, trend, and distribution diagnostics.
- Live remote CPU and memory monitoring tied to the active OpenBench process.

### Changed
- Index of Agreement is available through the metric workflow.
- Generated figures are published under the advertised top-level `figures/`
  directory while existing metric, comparison, and report paths remain valid.

### Fixed
- Remote installation, Conda environment creation, SSH host selection, output
  paths, project confirmation, and local/remote dataset discovery.
- Remote progress now waits for the real evaluation process across jump hosts
  instead of reporting premature success or completion.
- Legacy flat reference layouts, CLM multi-stream file prefixes, and simulation
  data scanning now preserve the files selected by the user.
- Appendix NetCDF execution, GUI/Qt CI stability, and repository formatting.

## [3.0.0b15] - 2026-08-26

Beta release over 3.0.0b14 for GUI/runtime reliability, truthful reporting,
station evaluation fixes, and preprocessing performance.

### Added
- Content-addressed xESMF weight caching to reuse identical regridding weights.
- GUI progress events and bounded report summaries for safer long-running local
  and remote evaluations.

### Changed
- Local Dask evaluation avoids distributed NetCDF/HDF5 worker writes and keeps
  scanned simulation case cards readable.
- Shared preprocessing, reference masking, MFM component work, and multi-model
  comparisons reuse expensive intermediate work where results are equivalent.

### Fixed
- GUI local and remote workflows now fail truthfully instead of silently falling
  back, stalling, or running on the wrong target.
- Reference and simulation scanning preserve requested datasets, station lists,
  paths, and inline metadata more reliably.
- Time alignment, finite-observation masks, singleton conservative regrids, and
  station missing-value handling no longer silently alter scientific results.
- Large NetCDF/CSV reports remain bounded and avoid fabricated or incomplete
  summaries.
- Windows path normalization, environment discovery, CPU quota handling, and CI
  formatting stability.
- Station evaluation process updates from PRs #167 and #170.

## [3.0.0b14] - 2026-08-22

Beta release over 3.0.0b13 for actionable GUI preflight diagnostics.

### Fixed
- GUI configuration-check failures now include the complete CLI check output,
  so validation details are not hidden by the final summary lines.

## [3.0.0b13] - 2026-08-22

Beta release over 3.0.0b12 for safer configuration, registration, and GUI
workflows.

### Added
- Chinese/English GUI switching with immediate page retranslation.
- Back navigation throughout interactive CLI setup and registration wizards.

### Changed
- GUI evaluations now run the same CLI preflight check before execution.
- Reference rescans distinguish new and registered datasets, default to new
  entries, and enrich only explicitly selected registered datasets.
- CLI registration accepts quoted whitespace-containing units in named
  `key=value` variable specifications and provides actionable shell guidance.

### Fixed
- CLI and GUI preflight reject evaluations whose configured years do not
  overlap the available data period.
- Reference rescans preserve manual catalog corrections and keep remote refresh
  work responsive and narrowly targeted.
- Multi-step CLI back navigation retains previously entered values across
  variables and empty intermediate steps.
- Cross-platform CI behavior for paths, generated artifacts, and GUI tests.

## [3.0.0b12] - 2026-08-18

Beta release over 3.0.0b11 for reliable generated station configuration.

### Fixed
- `openbench init` and `openbench sim scan` now write absolute station
  `fulllist` paths so generated YAML works from any current directory.

## [3.0.0b11] - 2026-08-13

Beta release over 3.0.0b10 for GUI dataset discovery, registry coverage, and
statistical evaluation correctness.

### Added
- Expanded Crop reference catalog coverage and CoLM2024 model metadata.
- Run-manifest and configuration-key validation for more reproducible runs.

### Changed
- GUI simulation scans retain per-case grid/station metadata and prepare station
  lists before local preview/export.
- SMPI remains available through its dedicated comparison workflow instead of
  the single-value metric selector.

### Fixed
- GUI navigation now persists edits, registered reference paths are no longer
  overwritten by scan roots, and simulation discovery follows the selected run.
- Reference station-list resolution, Streamflow catalog entries, units, and
  registry behavior were corrected.
- Mann-Kendall handles tied short series, categorical kappa rejects continuous
  inputs, and SMPI bootstrap intervals are consistent for NumPy and Dask data.

## [3.0.0b10] - 2026-07-18

Beta release over 3.0.0b9 for station-reference routing correctness.

### Changed
- Renamed the active configuration runtime module from `legacy_processors.py`
  to `runtime_info.py` to reflect that it remains on the main execution path.

### Fixed
- Non-Streamflow station references no longer enter the discharge/CaMA-specific
  `station_matching` engine.
- Reference scans remove stale non-Streamflow matching blocks and generate
  portable station-list catalogs instead.

## [3.0.0b9] - 2026-07-16

Beta release over 3.0.0b8 for registry coverage and CI stability.

### Changed
- Station fulllists generated by scans are stored under `OPENBENCH_HOME`,
  allowing shared reference roots to remain read-only.
- Expanded bundled model and reference metadata.

### Fixed
- Compute validation now accepts keyword arguments such as `isel(lake=0)`.
- Restored required station-matching metadata and removed incomplete generated
  station catalog entries.
- Simulation scanning retains the TE `Albedo` compatibility key.
- NetCDF evaluation writes no longer retain lazy references to closed source
  datasets.
- Ruff formatting for the FFT component metric.

## [3.0.0b8] - 2026-07-08

Patch release over 3.0.0b7 for model coverage, audit fixes, and CI stability.

### Added
- Bundled ECLand and LM4 model profiles and aliases.

### Fixed
- Station simulation scanning now loads merged NetCDF sources before writing the
  target file, avoiding platform-sensitive HDF5/netCDF CI hangs.
- Hardened audit fixes for compute sandboxing, remote uploads, registry locking,
  station lists, time decoding, station matching, and unit conversions.

## [3.0.0b7] - 2026-06-11

Patch release over 3.0.0b6 for GUI selection behavior.

### Fixed
- Multi-resolution reference selection now allows lower-frequency variants such
  as LowRes/Month instead of forcing the highest-frequency available variant.
- Simulation dataset scanning no longer auto-selects every model-profile
  variable or expands the user's Evaluation Variables selection in the preview.

## [3.0.0b6] - 2026-06-11

Patch release over 3.0.0b5 for GUI wizard flow alignment.

### Changed
- GUI setup now follows the CLI/config order: choose Evaluation Variables first,
  then configure reference datasets and simulation datasets for those variables.

## [3.0.0b5] - 2026-06-11

Patch release over 3.0.0b4 for GUI reference selection and remote SSH hardening.

### Fixed
- Multi-resolution reference selection no longer crashes when the dialog is
  populated from registry `ReferenceDataset` entries, which do not carry the
  scan-only `file_count` field.
- SSH output streaming falls back to short polling when `select.select()`
  rejects Paramiko-like channels on platforms such as Windows.

## [3.0.0b4] - 2026-06-11

Remote-workflow hardening release: the GUI's remote mode was reworked end to
end (responsive SSH layer + three review rounds over it).

### Fixed
- Conda activation on remote hosts uses the POSIX `.` command — the `source`
  bashism broke every conda-env remote flow on hosts whose `/bin/sh` is
  dash/ash (commands are wrapped in `sh -c` for csh/tcsh login shells)
- Remote paths starting with `~` (including the documented `~/OpenBench`
  default) now expand to `$HOME` everywhere a path reaches the remote shell:
  the evaluation run command, pip dependency step, conda create, the
  OpenBench install check, the sync engine, scanners, validators, NML/model
  editors and file browsers. Bare `shlex.quote` turned them into literal-`~`
  paths that no remote shell resolves
- Remote dataset scanning trusts the inspection results shipped from the
  remote host instead of coincidentally same-named local directories
  (wrong-machine inspection on shared mounts), and station fulllists are
  generated remotely for `stn` references
- A dropped SSH session is reported as "Connection Lost" instead of the
  misleading "Remote directory not found"
- The remote scan bootstrap `expanduser()`s the checkout path so a plain-git
  `~/OpenBench` install is importable even without the pip step

### Changed
- Every SSH call made from the GUI thread now routes through a responsive
  worker layer: the window keeps painting during connects, scans and
  installs; long installs stream output into Esc-guarded progress dialogs;
  scans and installs are cancellable mid-command
- Remote installs run `pip install -e` for dependencies (the old
  requirements.yml flow targeted a file that no longer exists)
- Browse start-path resolution and symlink-target classification each probe
  the remote host in a single compound round trip (was up to N serial
  round trips per click)
- The Runtime page's local git install/update streams through a worker
  thread with a stoppable subprocess (no more event-loop pumping)

## [3.0.0b3] - 2026-06-09

### Changed
- `pip install colm-openbench` is now fully featured by default: statistics
  (scikit-learn, statsmodels), plotting (seaborn), legacy migration (f90nml)
  and HTML reports ship in the base install. Only `[gui]` (PySide6), `[remote]`
  (paramiko) and `[report]` (xhtml2pdf — needs system cairo) remain optional;
  `[all]` = gui + remote + report.

### Added
- Reference datasets: `Rodai2025_NPP` (station NPP) and lake stations
  `G_REALM_LakeLevel`, `GLAST_LakeSurfaceWaterTemperature`, `ReaLSAT_LakeArea`
- 30-minute (half-hour) time-resolution detection

### Docs
- User's Guide (CN+EN): climatology added to the `tim_res` field table; a
  multi-model `simulation` example; `timezone` flagged as not-yet-implemented;
  default `io`/`dask` sub-blocks shown; detailed cases for unresolvable
  reference profiles and `sim scan` model inference

## [3.0.0b2] - 2026-06-09

Bug-fix and hardening release over 3.0.0b1 (deep code review + full cross-platform CI).

### Fixed
- Target diagram plotted total RMSE on the uRMSD axis; now passes centered CRMSD so
  points satisfy RMSD² = bias² + uRMSD² (with an invariant guard)
- `absolute_percent_bias` normalizes by `|Σo|` so a negative observed sum no longer yields a negative APB
- ANOVA default `analysis_type` corrected to `oneway` (was the non-accepted `one-way`)
- `br2` uses `|slope|` (Krause 2005), keeping it in `[0, r²]` for negative slopes
- SMPI grid path applies area weights and uses a consistent bootstrap dimension
- Taylor grid summary computes std/correlation/CRMSD over one pairwise finite mask
- NetCDF writes are serialized with a lock (netCDF4/HDF5 is not thread-safe) — fixes a segfault
- Registry catalog writes hold a cross-process lock; `delete_reference` writes a tombstone
- Config rejects non-mapping `project`/`evaluation`/`simulation` sections with a clean error
- Cross-platform path handling (POSIX paths in catalogs/configs; Windows file reads)

### Changed
- Version is a single source of truth (`__init__.__version__`, hatchling dynamic)
- The full test suite (84 files) now runs on CI across Linux/macOS/Windows

### Added
- 30-minute (half-hour) time-resolution detection
- Expanded reference dataset metadata; `CITATION.cff`

## [3.0.0b1] - 2026-06-07

First public beta of the 3.0 line. APIs and config schema may still change
before the 3.0.0 final release.

### Added
- Unified package structure (`src/openbench/`) merging OpenBench-wei and openbench-wizard
- Single YAML configuration file (`openbench.yaml`) replacing 4-6 file setup
- Data registry with 101 reference datasets (69 grid + 32 station)
- 22 model profiles (CoLM2024, CLM5, NoahMP5, ERA5-Land, …)
- Bundled IGBP / PFT / Köppen classification masks for group-by analysis
- CLI commands: `run`, `check`, `init`, `ref`, `sim`, `model`, `migrate`, `cache`, `gui`, `version`
- Interactive config generator (`openbench init`)
- Config migration tool (`openbench migrate`) for old JSON/NML formats
- `_defaults` merge support for simulation configs
- `!include` tag support in YAML configs
- Three time alignment strategies: intersection, per_pair, strict
- Config adapter bridging new and legacy evaluation engine formats
- SSH remote execution infrastructure (requires `openbench[remote]`)
- GUI wizard (requires `openbench[gui]`)
- Optional extras: `[gui]`, `[remote]`, `[report]`, `[all]`
- GitHub Actions CI (lint + test matrix)
- 70+ tests covering config, registry, metrics, scores, CLI

### Changed
- Build system: hatchling (was setuptools/manual)
- Config format: YAML only (JSON and Fortran NML deprecated)
- Package name: `colm-openbench` on PyPI
- Python requirement: >=3.10

### Migration
- Use `openbench migrate old-config.json -o openbench.yaml` to convert existing configs
- Evaluation results are numerically identical to v2.0
