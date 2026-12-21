# OpenBench

> Open Source Land Surface Model Benchmarking System

[![PyPI version](https://img.shields.io/pypi/v/colm-openbench)](https://pypi.org/project/colm-openbench/)
[![Python versions](https://img.shields.io/pypi/pyversions/colm-openbench)](https://pypi.org/project/colm-openbench/)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20third--party-green)](LICENSE)
[![User's Guide](https://img.shields.io/badge/docs-User's%20Guide%20(PDF)-blue)](https://github.com/CoLM-SYSU/OpenBench/blob/main/docs/manual/OpenBench_UsersGuide_EN.pdf)

OpenBench is a fully automated, cross-platform framework for benchmarking land
surface models (LSMs) against curated reference datasets. From a single YAML
config it preprocesses model output and references onto a common grid/time
window, computes a consistent metric and score suite, renders publication-ready
comparison figures, and assembles an HTML report — for any number of
variables, models, and references at once.

```bash
pip install colm-openbench
openbench smoke-test   # verify the installed package with bundled sample data
openbench init           # generate openbench.yaml interactively
openbench check openbench.yaml   # validate config + data availability
openbench run   openbench.yaml   # evaluate, plot, report
```

---

## Table of Contents

- [Why OpenBench](#why-openbench)
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [CLI Reference](#cli-reference)
- [Metrics & Scores](#metrics--scores)
- [Comparison & Visualization](#comparison--visualization)
- [Classification Group-By (IGBP / PFT / Köppen)](#classification-group-by-igbp--pft--köppen)
- [Reference Data Management](#reference-data-management)
- [Model Profiles](#model-profiles)
- [Output Structure](#output-structure)
- [Performance Tuning](#performance-tuning)
- [Migrating from Earlier Versions](#migrating-from-earlier-versions)
- [Requirements](#requirements)
- [Citation](#citation)
- [Links](#links)
- [License](#license)

---

## Why OpenBench

Evaluating an LSM normally means hand-wiring regridding, time alignment, masking,
metric code, and plotting for every model/reference pair — and redoing it when a
file changes. OpenBench turns that into one declarative config:

- **One config, many comparisons.** Variables × models × references are evaluated
  as a full cartesian product, each pair kept in its own output so nothing
  clobbers anything else.
- **Consistent science.** The same regridding, masking, weighting, and metric
  definitions apply to every pair, so cross-model comparisons are fair by
  construction (cumulative unified masking enforces identical spatial coverage
  across models).
- **Grid *and* station** references are both first-class.
- **Incremental & resumable.** Results are cached by a content fingerprint of the
  config, code, and input files; an interrupted run safely resumes without
  recomputing finished work or producing partial summaries.
- **Reproducible.** Resolved configs, content fingerprints, and resumable caches
  make runs auditable and repeatable.

## Key Features

- **Unified configuration** — a single `openbench.yaml` replaces the 4–6 file
  setup of earlier versions, with `_defaults` merging and `!include` splitting.
- **Reference data registry** — **191** built-in reference datasets
  (115 gridded and 76 station datasets). You can list, inspect, scan, and register data sources.
- **Model profiles** — **27** built-in profiles (CoLM2024, CLM5, ECLand, LM4, NoahMP5,
  JULES7, VIC5, ERA5-Land, GLDAS2, MATSIRO, CaMaFlood, WRF, …) supplying
  variable name mappings and unit conversions automatically.
- **Rich science suite** — 25+ point-wise metrics, 8 normalized skill scores, and
  17 statistical analysis modules.
- **Comparison & visualization** — Taylor, Target, Portrait, heat-map, parallel
  coordinates, KDE, ridgeline, and more — generated automatically.
- **Classification group-by** — per-class aggregation by IGBP land cover, PFT, or
  Köppen climate zone; the masks ship with the package, so it works out of the box.
- **CLI-first** — `run`, `check`, `init`, `ref`, `sim`, `model`, `migrate`,
  `cache`, `smoke-test`, `gui`.
- **GUI wizard** — interactive configuration and run management (optional `[gui]`).
- **Remote execution** — SSH-based job submission to HPC clusters (optional
  `[remote]`).
- **Migration tool** — convert existing JSON / Fortran NML configs to YAML.

## Installation

Recommended clean environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

The current release is **3.2.4**.

Install from PyPI:

```bash
# Default install — fully featured (CLI, statistics, plotting, HTML reports,
# legacy migration). Best for HPC/servers.
pip install colm-openbench

# Optional: graphical wizard, local resource monitor, and remote SSH controls
pip install "colm-openbench[gui]"

# Optional: remote SSH execution (paramiko)
pip install "colm-openbench[remote]"

# Optional: all of the above
pip install "colm-openbench[all]"
```

Upgrade an existing installation to the latest release:

```bash
python -m pip install --upgrade "colm-openbench==3.2.4"
openbench --version
openbench smoke-test
```

Using `uv`:

```bash
uv pip install "colm-openbench[all]"
```

### Conda / Mamba

OpenBench can be installed in an isolated Conda environment. A
`colm-openbench` package is not currently published on conda-forge, so do not use
`conda install -c conda-forge colm-openbench` yet. The conda-forge submission is
[under review](https://github.com/conda-forge/staged-recipes/pull/34807).
Until it is published, install the native scientific libraries from conda-forge
first, then the latest available OpenBench release from PyPI:

```bash
conda create -n openbench --override-channels -c conda-forge python=3.12 pip cartopy netcdf4 scipy pandas xarray matplotlib-base
conda activate openbench
python -m pip install --upgrade colm-openbench
python -m pip check
openbench --version
openbench smoke-test
```

For the graphical wizard and SSH controls, use
`python -m pip install --upgrade "colm-openbench[gui]"` in that environment.
Mamba can replace `conda create`. Install Conda dependencies before pip packages;
when changing the native stack later, recreate the environment instead of mixing
Conda updates into an existing pip installation. Avoid installing into `base`.

#### Build a native Conda package locally

The versioned recipe in `conda/meta.yaml` builds a `noarch: python` CLI package
from the checksummed PyPI source archive. This is a local build, not a claim of
conda-forge publication. Use an up-to-date checkout so the recipe includes any
post-release compatibility patches:

```bash
conda create -n openbench-build --override-channels -c conda-forge python=3.12 conda-build
conda run -n openbench-build conda build conda/ --python 3.12 --override-channels -c conda-forge --no-anaconda-upload --output-folder ./dist/conda
conda create -n openbench-conda --override-channels -c ./dist/conda -c conda-forge colm-openbench=3.2.4
conda run -n openbench-conda openbench smoke-test
```

The recipe installs dependencies through Conda rather than downloading them
inside pip, then checks imports, dependency consistency, the CLI and bundled
sample data. GUI/SSH extras remain optional, as with the PyPI install.

Install from a GitHub checkout for development or local testing:

```bash
git clone https://github.com/CoLM-SYSU/OpenBench.git
cd OpenBench
python -m pip install -e ".[dev]"
```

> The IGBP / PFT / Köppen classification masks needed for group-by analysis are
> bundled in the package (compressed, ~1.1 MB total) — no extra download.

Verify an installation before preparing your own data:

```bash
openbench smoke-test
```

This unpacks a bundled `Initial_test` fixture and runs `openbench check` against
the original grid and station cases: three variables, two simulation cases, and
their paired reference sources. Use `openbench smoke-test --run` for a full
evaluation smoke run; the full run may let Cartopy download Natural Earth map
assets on a clean machine.

## Quick Start

```bash
# 1. Generate a config interactively (variables, references, simulations,
#    domain & resolution, metrics/scores; Enter keeps each default, b goes back)
openbench init -o openbench.yaml

# 2. Check required years and sample local file headers
openbench check openbench.yaml

# 3. Run the evaluation (metrics + scores + comparison figures + report)
openbench run openbench.yaml

# Re-run after editing the config — only what changed is recomputed
openbench run openbench.yaml

# Force a full re-run, ignoring the incremental cache
openbench run openbench.yaml --force
```

In `openbench init`, select multiple reference datasets for a variable with
comma-separated numbers or names (for example, `1,2`). Each selected reference
is evaluated separately against each simulation. Enter keeps the default.
`0` alone skips the variable.

Save YAML configurations and station lists as UTF-8. On Windows, paths can
contain Chinese characters and spaces. For example, use
**'D:/科研数据/模拟 输出'** in YAML. The wizard also accepts paths copied
with double quotes from File Explorer. When a Windows NetCDF library needs
an ASCII path, OpenBench uses a short name or a temporary hard link. If
neither is available, it copies the input to temporary storage and logs
a warning. Keep enough free space in TEMP for these files.
When migrating older YAML, JSON or NML files, OpenBench tries UTF-8 first
and falls back to the system encoding for unmarked legacy files. It refuses
to overwrite a settings file it cannot read.

For **Reference**, choose the directory that contains `Grid` and/or `Station`.
For example, if the data are under `/data/Reference/Grid/LowRes`, choose
`/data/Reference`. The folder counts describe the directory layout. They
do not certify dataset completeness. The wizard checks filenames for the
selected years without opening reference NetCDF files. Large or nested
directories and computed variables may show **Unknown** until checked.
Use `--refresh-ref` only to explicitly rescan metadata and update the registry.

For **Simulation**, enter a parent of several cases, a single case or its
`history` directory. Separate paths with commas or leave the prompt empty
for manual entry. Choose cases by number or name. The quick scan uses file
names, up to three sample headers per case and up to nine latitude values
per sampled grid to estimate spacing from a one-dimensional coordinate.
It reads at most three time coordinates per sampled grid file to infer
the time interval, without loading model fields. An absent variable in a partial
sample is **Unknown**. If the sample cannot confirm the file layouts of
the selected variables, run openbench sim scan DIR --deep for a detailed inspection.

After you select station cases, **openbench init** prepares their station
CSVs and fills in **fulllist** in the YAML. The station workflow takes
three commands.

    openbench init -o openbench_station.yaml
    openbench check openbench_station.yaml
    openbench run openbench_station.yaml

The first setup reads station coordinates and dates and merges multi-file
sites when needed. Generated files go beside the YAML in
**openbench_station_sim_station_lists** for this example. Repeating init
with the same output and unchanged inputs reuses the generated lists.
If the YAML is inside a simulation input directory, init stores the lists
under **~/.openbench/station_lists/** to keep them out of future scans.
If the directory contains user edits or belongs to another config, init
chooses a separate numbered directory. To supply your own CSV, start
**openbench init --manual-station-lists** and give the full path to the file.
For a relative **fulllist** in a simulation entry or variable override,
OpenBench resolves the CSV from the simulation **root_dir**. For example,
with **root_dir: ./Simulation/CaseA** and **fulllist: stations.csv**,
check and run both read **./Simulation/CaseA/stations.csv**. Relative
station file paths inside the CSV start from the CSV directory.

If any station cannot be prepared, fix its inputs before retrying. To
explicitly accept a subset, use **openbench sim scan --allow-partial-stations**
and pass the resulting CSV through the manual option.

### Checking data before a run

By default, `openbench check openbench.yaml` checks file names for every
required evaluation year and samples NetCDF headers for variable names,
units and compute inputs. It uses dates in simulation filenames when
possible. A successful quick check can miss a problem in an unsampled file.
The report flags missing years and issues found in the sample. It does
not list every year skipped by header sampling.

Use `openbench check openbench.yaml --deep` to inspect all selected grid
headers and simulation time coordinates. For multi-file Year and Single
calculations, the deep check and evaluation compare the timestamps of
required inputs within the requested years. Files can split the same
dates differently. Static fields can be shared across all dates. The
quick check only compares the sampled time ranges. It warns if files
use incompatible calendars or mix decoded dates with raw time values.
Deep checks and evaluation reject those combinations before merging.
CF timestamps can use different units or origins when they describe
the same dates. Standard and proleptic Gregorian dates agree from
15 October 1582 onward. For raw numeric offsets, the units and offsets
must match. Calendar labels only apply to decoded dates. These checks
compare time coordinates and do not scan data values for missing samples.

Deep checks read pinned and OpenBench-managed Zenodo files to verify
SHA-256 checksums. Large files can take time to verify. Deep checks also
inspect the complete station list for corrected water surface elevation.
Missing required fields and unreadable grid files fail the deep check. Recognized unit
differences produce warnings. Both modes preview planned Zenodo files
and download sizes without downloading the data. To limit the check
to a specific variable, add `--variable Net_Radiation`.

The GUI shows availability for each reference and resolution, including
sources missing from the last scan. Yearly filename checks apply to grid
files. For stations, **Local** confirms a consolidated file exists without
checking its time coverage. Station directories and computed variables
can show **Unknown** until their inputs are checked.
For selected simulation cases without a station list, confirming **Prepare
station data** lets the GUI read and merge station files and write the
prepared files and station CSV under the output directory.

Changing the download setting leaves the reference list intact. Remote
sessions check filenames on the server. If the server lacks reference
preview support, the GUI displays **Unknown**.
For older simulation scanners, the GUI lists a bounded set of file names
and flags incomplete results. Confirm the model and station layout before
using this preview. No data variables are inspected in this mode.

Results land in `output/<project_name>/`; start with **reports/evaluation_report.html**.

## How It Works

```
config.yaml
   │
   ▼
┌─────────────┐   ┌──────────────┐   ┌───────────────┐   ┌────────────┐
│ Preprocess  │ → │  Evaluate    │ → │  Compare      │ → │  Report    │
│ regrid /    │   │  metrics &   │   │  cross-model  │   │  HTML      │
│ time-align /│   │  scores per  │   │  figures &    │   │            │
│ unified mask│   │  (var,sim,ref)│   │  statistics   │   │            │
└─────────────┘   └──────────────┘   └───────────────┘   └────────────┘
        every stage is incrementally cached and resumable
```

1. **Preprocess** — each model and reference is regridded to a common resolution,
   clipped to the shared time window, and (optionally) masked so all models share
   identical valid coverage.
2. **Evaluate** — for every `(variable, simulation, reference)` triple, OpenBench
   computes the configured metrics and scores (grid → per-cell NetCDF, station →
   per-station CSV).
3. **Compare** — when `comparison.enabled`, results across all pairs feed shared
   figures (Taylor, portrait, heat-map, …) and optional statistics.
4. **Report** — open **reports/evaluation_report.html** and keep the
   adjacent **figures** directory when sharing it. For a portable copy,
   set **standalone_report** to **true** in **project** or select
   **Standalone HTML** in the GUI. Embedding thousands of station plots
   may add significant time and disk usage. **generate_report: false**
   disables both HTML files without disabling metrics or comparison plots.
   An existing standalone file stays unchanged when the option is off.
   The two published figure folders may share files via hard links.
   Make a separate copy before editing a report image.

## Configuration

A minimal config:

```yaml
# openbench.yaml
project:
  name: my_run
  output_dir: ./output
  years: [2010, 2014]
  lat_range: [-90, 90]
  lon_range: [-180, 180]

evaluation:
  variables:
    - Evapotranspiration
    - Latent_Heat

reference:
  Evapotranspiration: ET_Xu_etal_2025_LowRes
  Latent_Heat: FLUXCOM

simulation:
  CoLM2024_test:
    model: CoLM2024            # matches a built-in profile → auto var mapping
    root_dir: /data/simulations/colm2024
```

A fuller config showing per-simulation overrides, metric/score subsets, and
comparison/statistics toggles:

```yaml
project:
  name: multi-model
  output_dir: ./output
  years: [2000, 2020]
  grid_res: 0.5
  num_cores: 16
  time_alignment: per_pair      # intersection | per_pair | strict
  unified_mask: true            # identical valid coverage across models
  weight: area                  # area (cos-lat) | mass | none

evaluation:
  variables: [Evapotranspiration, Gross_Primary_Productivity, Latent_Heat]

reference:
  Evapotranspiration: ET_Xu_etal_2025_LowRes
  Gross_Primary_Productivity: FLUXCOM-X-BASE_LowRes
  Latent_Heat: FLUXCOM

simulation:
  CoLM2024:
    model: CoLM2024
    root_dir: /data/CoLM2024
    variables:
      Gross_Primary_Productivity:
        varname: GPP            # override the profile's file/variable name
  CLM5:
    model: CLM5
    root_dir: /data/CLM5
    variables:
      Gross_Primary_Productivity:
        varname: FPSN

metrics: [bias, RMSE, correlation, KGE]
scores:  [nBiasScore, nRMSEScore, Overall_Score]

comparison:
  enabled: true

statistics:
  enabled: true
  items: [Z_Score, ANOVA]
```

### Key `project` options

| Option | Values / default | Meaning |
|---|---|---|
| `years` | `[start, end]` | Evaluation time window |
| `lat_range` / `lon_range` | `[min, max]` | Spatial domain |
| `streamflow_max_hii` | 0–10 / `null` (default) | Retain Streamflow stations whose human impact index is at or below this value |
| `grid_res` | float (degrees) | Common grid the data is regridded to |
| `num_cores` | int / `null` | Automatic sizing uses available CPUs and reduces worker counts for small station sets |
| `time_alignment` | `intersection` (default) / `per_pair` / `strict` | How model & reference time windows are matched |
| `regrid_backend` | `openbench_conservative` (default) / `cdo_remapcon` / `xesmf_conservative` / `basic_interpolation` | Regridding engine |
| `unified_mask` | `true` (default) | Cumulative NaN mask across sims for cross-model fairness |
| `weight` | `area` (default when omitted) / `mass` / `none` | Spatial aggregation weighting |
| `IGBP_groupby` / `PFT_groupby` / `climate_zone_groupby` | `false` | Per-class aggregation (see below) |
| `generate_report` | `true` | Generate an HTML report with links to full-resolution figures |
| **standalone_report** | **false** | Also save a single HTML file with embedded figures when reports are enabled |
| `station_plots` | `true` | One time-series figure per station; set `false` for large station sets |

The Streamflow HII limit requires a consolidated station NetCDF with numeric
`HII` on the station dimension. Stations with missing or invalid HII are
excluded when the limit is enabled. In the GUI, enable **Streamflow HII
maximum** under **General Settings → Spatial-Temporal Settings**.

With automatic parallelism, OpenBench allows roughly one worker per
16 stations, up to the available CPU count. **Streamflow station runs**
use at most four workers. With less than 8 GiB of available memory the
limit drops to two, and below 5 GiB it drops to one. On Linux, OpenBench
also checks the remaining cgroup memory allowance. When system memory is
unknown, it allows at most two workers. Peak memory still depends on data
size and layout. In the local GUI select **Auto** under CPU Cores,
or omit **num_cores** in YAML. A positive **num_cores** or **--cores**
setting overrides automatic sizing, subject to CPU availability.

Station Taylor diagrams use
only stations with finite simulation and reference standard deviations,
correlation and centered RMS difference for all four means. The station
CSV retains incomplete rows as **partial** or **unavailable**. For a
simulation named **sim**, the summary gives the diagram distance in
**sim_RMS** using the shared **Reference_std**. **sim_RMS_mean** is the
mean station distance and **sim_std_ref** is the reference standard
deviation averaged over that simulation's complete stations.
Station SMPI summaries use the same stations for the point estimate
and both confidence limits. All three values must be finite.

### Advanced config helpers

- `_defaults` block — merge shared settings into every `simulation` entry.
- `!include path/to/partial.yaml` — split large configs across files.
- Environment variables override YAML at runtime (handy for quick experiments) —
  see [Performance Tuning](#performance-tuning).

## CLI Reference

Run `openbench <command> --help` for full options on any command.

### Top-level commands

| Command | Description |
|---|---|
| `openbench run CONFIG` | Run evaluation, comparison, and report from a YAML config |
| `openbench check CONFIG [--deep]` | Validate required years and sample headers, or inspect all selected grid headers |
| `openbench smoke-test` | Validate the installed package with bundled `Initial_test` sample data |
| `openbench init` | Interactively generate an `openbench.yaml` |
| `openbench ref ...` | Manage the reference dataset registry (see below) |
| `openbench model ...` | Manage model profiles (see below) |
| `openbench sim scan DIR` | Discover simulation cases and generate configuration fragments |
| `openbench cache ...` | Inspect/clear runtime caches (see below) |
| `openbench migrate OLD` | Convert a JSON or Fortran NML config to YAML |
| `openbench gui` | Launch the GUI wizard (requires `[gui]` extra) |
| `openbench version` / `--version` | Print version |

The interactive **openbench sim scan DIR** starts with the same quick preview
as **init**, sampling up to three NetCDF headers per case. The preview may
miss variables. After confirmation, OpenBench checks all streams and asks
again if the case summary changes. Possible climatologies are checked before
asking how to interpret them. **--auto** goes straight to the write checks.
Use **--dry-run** for the preview alone or **--dry-run --deep** for detailed
discovery. Both skip station list creation and merging.

Project names follow the same rules in **init**, the GUI and YAML files.
Use letters, combining marks, numbers, underscores, hyphens and periods.
Avoid a trailing period and Windows device names such as **CON** or **NUL**.
These restrictions apply to project names. Input directories can contain
spaces and non-ASCII characters.

When writing a configuration, OpenBench checks each distinct grid stream.
For regular files with one time step per date, it compares the first, middle
and last samples of each stream for grid coordinates, spacing and agreement
with the dates in filenames or directory names. It also checks multi-step
files for time ranges that fall entirely outside their named period. A
conflict or an invalid CF clock stops the default write. A sampled
scan can miss anomalies in other files. Use **openbench check CONFIG --deep**
to inspect all selected grid headers before an evaluation. Coverage uses
decoded dates when available. Model time offsets respect the source calendar.
If evaluation requires a Gregorian date that cannot represent a source date
such as 30 February, OpenBench reports the conflict.

Discovery samples stations even when a site has multiple files. CSV export
checks the remaining files and merges multi-file sites when needed. Later
exports reuse verified file metadata from **~/.openbench/cache/sim-scan**,
including time coverage for sites without coordinates in the NetCDF file.
OpenBench reads station tables again on each export. A relocated table can
supply missing coordinates when a unique station ID and filename match.
Requested years are limited to measured coverage. A table older than its
source files cannot override their measured years. A filename or table
cannot repair a damaged CF time coordinate.
Out-of-range coordinates such as −9999 are treated as missing. If a site's
files disagree on its location, OpenBench reports the station and skips
its merge. By default this blocks writing an incomplete station list.
Merged files are reused only when the source filenames and file metadata
still match. Older merges without this information are rebuilt once.
Use **--deep** to bypass the station cache and inspect source files.
Model registration always uses detailed discovery. Interactive terminals
show progress on standard error.

When sampling a grid at stations, OpenBench checks the station coordinates
and falls back to the other source's coordinates if needed. If a row still
lacks a valid location, OpenBench skips that station and records the reason
in a **.skip.txt** file. A table missing an entire coordinate column on
both sides must be corrected before evaluation.

Choose a dedicated **--station-output** directory outside the simulation
input trees. OpenBench accepts a new directory, an empty one or an unchanged
directory created by this scanner. For older outputs or edited files, use a
new location. Keep **--output** and **--report** separate from each other,
the registry catalogs and their backups, and the station output directory.

Useful `run` flags: `--force` (ignore cache), `--resume` (reuse compatible
station preprocessing from the previous run and continue evaluation),
`--comparison-only` (re-run only comparisons on existing outputs), `--dry-run`,
`--cores N`, `--variable VAR` (repeatable), `--output-dir DIR`, `--dump-config`.

For long grid-to-station workflows, `--resume` is intended for failures that occur
after expensive preprocessing. Station preprocessing writes a completion marker
carrying a digest of its inputs/configuration once it finishes; `--resume` reuses
a task's station artifacts only when that marker matches the current run and
every expected station-side artifact exists (a non-empty `.nc` or an explicit
`.skip.txt` data-gap marker). Evaluation metrics/scores are recomputed, so a
failed evaluation is not treated as a cache hit. Otherwise OpenBench falls back to
normal preprocessing. Because this is an explicit recovery mode, preprocessing
source-code changes are not part of the compatibility check; use `--force`
instead when preprocessing code itself has changed in a way that should
invalidate existing station artifacts.

### `openbench ref` — reference registry

| Subcommand | Description |
|---|---|
| `ref list` | List all available reference datasets |
| `ref show NAME` | Show details of a dataset |
| `ref scan DIR` | Scan a directory and auto-register datasets you already have |
| `ref register NAME` | Register or update a reference dataset |
| `ref register-profile` | Register a reference profile (variable mappings) |
| `ref path NAME` | Print the local path for a dataset |
| `ref optimize` | Convert a dataset to Zarr for faster reads |
| `ref generate-station-list` | Auto-generate a station-list CSV from NetCDF files |
| `ref delete NAME` | Delete a user reference entry/overlay |
| `ref convert-old` | Convert an old-format reference YAML to v3 |

Use **openbench ref scan DIR --dry-run** to preview reference datasets without
registering them. Standard layouts with a resolution label usually need only
directory and file names. For grids without a resolution label or ambiguous
layouts, discovery may inspect up to three sample files per data directory.
Registration checks for changed local samples and prepares station lists
after the last selection. If a sample changed, scan again. Repair unreadable
station files or missing coordinates in a merged station file before registering.
If a dataset fails validation, the selected batch stays unregistered.
Use **--only PATTERN** to retry with a subset.
**ref scan DIR --rescan** updates automatic station lists when stations are
added or removed. OpenBench preserves custom paths and compares each managed
list with its saved SHA-256 digest before replacement. It keeps edited lists
and older lists of uncertain origin and displays a notice. To replace one,
move the old CSV aside and rescan. Numeric station IDs retain their values,
and text IDs retain leading zeros.
If a failed write cannot restore an existing station list, the error message
gives the location of the saved original.

### `openbench model` — model profiles

| Subcommand | Description |
|---|---|
| `model list` | List all available model profiles |
| `model show NAME` | Show variable mappings for a profile |
| `model status` | Show model registry status |
| `model register` / `rename` / `delete` | Manage user profiles |
| `model export` / `import` | Move a profile in/out as standalone YAML |
| `model alias` | List or create user model aliases |
| `model remove-var` | Remove a variable from a profile |
| `model validate` | Check a profile for completeness issues |
| `model path NAME` | Show whether a profile is bundled or user-defined |

### `openbench cache` — runtime caches

| Subcommand | Description |
|---|---|
| `cache status` | Show cache status (e.g. `--regrid` for the regrid-weight cache) |
| `cache clear` | Clear selected cache files |

## Metrics & Scores

OpenBench offers **25+ point-wise metrics** for each variable, simulation and
reference combination. The default metrics are bias, RMSE and correlation.
Use the top-level metrics list to select others.

| Metric | Range | Meaning |
|---|---|---|
| `bias`, `percent_bias` | (−∞, ∞) | Mean (relative) difference; 0 = unbiased |
| `RMSE` | [0, ∞) | Root-mean-square error |
| `ubRMSE` / `CRMSD` | [0, ∞) | Bias-removed (centered) RMSE |
| `mean_absolute_error` | [0, ∞) | Mean absolute difference |
| `correlation` | [−1, 1] | Pearson correlation |
| `correlation_R2` | [0, 1] | Explained-variance fraction |
| `NSE` | (−∞, 1] | Nash–Sutcliffe efficiency |
| `KGE`, `KGESS` | (−∞, 1] | Kling–Gupta efficiency / skill score |
| `index_agreement` | [0, 1] | Willmott index of agreement |
| `rv` | [0, ∞) | Variance ratio σ_sim / σ_obs |
| `kappa_coeff` | [−1, 1] | Compatibility Python API for integer-coded categorical agreement; not GUI/CLI-selectable |

`percent_bias` uses the standard signed sum of observations as its denominator.
Use it only when that aggregate is meaningfully non-zero; it is not robust for
sign-changing anomaly or flux series whose positive and negative values cancel.

For Streamflow, use Q95_Bias and Q99_Bias to compare high-flow percentiles.
Read PeakTimingError in days alongside PeakTimingMatchRate to see how many
observed peaks found a match. Peak timing requires daily or finer data.
Selecting both peak timing metrics shares the same event matching pass.
Likewise, rSpearman and KGEnp share the ranks of paired finite values
when selected together. Tied values receive their average rank.
For Inundation_Fraction, Inundation_CSI measures wet area overlap. Gridded
runs also save a spatial time series and summary. See the
[hydrology metric guide](docs/hydrology_extreme_metrics.md) for definitions,
thresholds and examples.

**8 normalized skill scores** rescale metrics onto a comparable 0–1 axis
(1 = best): `nBiasScore`, `nRMSEScore`, `nPhaseScore`, `nIavScore`,
`nSpatialScore`, `nSeasonalityScore`, `index_agreement`, and the combined
`Overall_Score` that drives portrait plots and rankings.

Overall_Score requires at least one finite local score from bias, RMSE, phase
or interannual variability. A spatial score alone leaves the overall result
as NaN, even when nSpatialScore is available separately. OpenBench gives RMSE
twice the weight of each other component and renormalizes the available weights.

When you request Overall_Score, look under diagnostics/overall_score/ in the
case directory for summary.json and per-location component validity masks
(NetCDF for grids, CSV for stations). Counts include unpaired locations.
Repeated runs keep earlier reports in separate directories. If writing a
report fails, OpenBench logs a warning and keeps the saved scores.

Beyond metrics/scores, the `statistics` block exposes **17 analysis modules**
(correlation, ANOVA, Mann–Kendall trend, three-cornered hat, Hellinger distance,
partial least squares, false discovery rate, …).
The classical three-cornered-hat implementation assumes mutually uncorrelated
source errors; OpenBench does not claim the correlated-error GTCH extension.

## Comparison & Visualization

When `comparison.enabled: true`, OpenBench renders cross-model figures
automatically (PNG, with the underlying data saved alongside):

- **Taylor diagram** & **Target diagram** — correlation/variance/CRMSD at a glance
- **Portrait plot** (seasonal) — model × variable score grid
- **Heat map** & **land-cover-based heat map**
- **Parallel coordinates**, **kernel density estimate**, **ridgeline**,
  **whisker** plots
- **Difference plots**, **relative score**, **radar map**
- **Single Model Performance Index (SMPI)**, **Mann–Kendall trend**,
  **three-cornered hat**, **functional response**, **PLSR**

## Classification Group-By (IGBP / PFT / Köppen)

OpenBench can aggregate scores per land-cover or climate class. Enable any of:

```yaml
project:
  IGBP_groupby: true          # MODIS/IGBP land cover (17 classes)
  PFT_groupby: true           # Plant Functional Type (16 classes)
  climate_zone_groupby: true  # Köppen climate zone (30 classes)
```

The classification masks (`IGBP.nc`, `PFT.nc`, `Climate_zone.nc`) are **bundled
with the package** (compressed integer masks, ~1.1 MB total), so group-by works
out of the box with no extra download. To use your own / higher-resolution masks,
override the bundled versions via either:

```bash
export OPENBENCH_DATASET_DIR=/path/to/your/dataset   # highest priority
# or place files in ./dataset/<name>.nc relative to where you run openbench
```

Per-class results appear under
`output/<run>/comparisons/{IGBP,PFT,Climate_zone}_groupby/`.

## Reference Data Management

```bash
# Browse built-in and locally registered reference datasets
openbench ref list

# Inspect a single dataset (a base name resolves to its resolution family)
openbench ref show GLEAM_v4.3a

# Scan a directory and auto-register reference datasets you already have
openbench ref scan /Volumes/work/Reference
```

Example `openbench ref list` output:

```
Name                           Category     Type   Res      Years          Variables
────────────────────────────────────────────────────────────────────────────────────────────────────
AH4GUC_LowRes                  Urban        grid   0.5°     2010-2010      1
BRSC_Monthly                   Water        stn    stn      2000-2020      1
Beck_2017_Daily                Water        stn    stn      1990-2025      1
CAMELSH_Hourly                 Water        stn    stn      1980-2024      1
CARE_LowRes                    Energy       grid   0.25°    2000-2020      1
CARE_MidRes                    Energy       grid   0.25°    2000-2020      1
CERES_EBAF_Ed4.2_LowRes        Energy       grid   1.0°     ?              7
...
Total: 191 datasets
```

Many datasets come in multiple resolutions (`_LowRes`, `_MidRes`); a base name
like `GLEAM_v4.3a` resolves to its family, or you can pin a specific one such as
`ET_Xu_etal_2025_LowRes`. GLEAM examples use v4.3a (1980–2025); v4.2a
remains available under its original names for existing configurations.

### Evaluate reservoir storage

Select Dam_Water_Storage and OpenBench_ResOpsUS_Storage_Daily for the
consolidated ResOpsUS station file. The storage field in this file and
the CaMa and CaMaFlood damsto field are in cubic metres. The original
per-station ResOpsUS reference remains available in its original units.
The consolidated file must contain the requested field. Use openbench
check --deep to verify the field and check for conflicting units.

### Download missing references from Zenodo

OpenBench supports on-demand downloads for the reference datasets
listed below. Enable downloads for a project to fetch missing files.
Sources outside the download catalog still use local files. For example,
GLEAM v4.3a and v4.3b require local data in this release. Selecting either
version never substitutes a different GLEAM release.

In the interactive wizard, **Local** and **Partial** indicate filename coverage.
**Zenodo** and **Partial + Zenodo** indicate a matching catalog entry for
missing files. Online availability for specific years is verified later.
When supported files are missing, the wizard offers to enable downloads for
this project. With downloads off, you can go back and select another source.
The GUI has the same option on the **Reference Data** page.

Choose the parent directory for Grid and Station. If it does not exist,
the wizard shows the full path and asks before creating it, including
any missing parent directories. Press Enter to decline or type y to create
and save the directory. Enabling downloads is a separate choice.
The GUI Reference Data scan and interactive ref scan also ask before
creating a missing folder. Automated scans and scan previews require an existing folder.

```bash
openbench init --ref-root ./Reference --download-missing -o openbench.yaml
openbench check openbench.yaml
openbench run openbench.yaml
```

The wizard works offline. Both `openbench check` and `openbench run --dry-run`
can query Zenodo for metadata. They list the planned downloads and total
size without fetching the data. The terminal and GUI log show the dataset
and URLs being contacted. During evaluation, each download shows the file
number, name, size, progress on longer transfers, retry delays and the
local path after verification. For existing files pinned by your project
or managed by OpenBench, the default quick check and dry-run compare
file sizes only. Add --deep to openbench check to verify SHA-256 as well.
Before preprocessing, an evaluation verifies both size and SHA-256 for
those files and every new download. A mismatch stops the run and leaves
the original file in place.

For published records with a CF time coordinate, the deep check and the
evaluation compare the time axis with the annual file year or the declared
first and last years. A whole-period file must include observations in the
requested window. Sparse observations can have gaps between years.
OpenBench warns if it cannot verify dates for static or non-CF inputs.

Station data and sources without a matching catalog entry still require local files.

For an existing project, set `reference.zenodo: auto` to use the bundled
Concept DOIs. OpenBench checks the configured local reference path first.
When a file is missing, it follows the Concept DOI to the latest published
manifest and downloads only the required file or years. A resumed run keeps
its original record versions even when the bundled catalog adds more volumes.
Fresh runs can discover later annual volumes. An earlier project start
does not force a lookup when all overlapping years are local. If a newer
year requires an online check and the service is offline, intersection
mode can continue with a complete local overlap. Strict alignment still
requires all requested years. Explicit year limits remain in effect.

For a whole-period file, a fresh run can check for a longer publication
when the requested period extends past the known coverage. OpenBench
also checks the time bounds of a local file when the catalog is shorter
than the request. To fetch
the newer file, select a separate reference directory. Existing files
stay in place. A resumed run uses the versions recorded for that run.

Automatic downloads use the standard layouts listed in the [bundled catalog](src/openbench/config/zenodo_catalog.yaml).
Each Zenodo record retains the source license and attribution.

In auto mode, complete local years take priority, even when you supplied
the files yourself. OpenBench does not require your own files to match
a Zenodo checksum. An annual Zenodo cache can fill an incomplete year
without joining overlapping files.
Keep the hidden JSON receipts alongside automatically downloaded data so
later runs can restore coverage and verify checksums offline. OpenBench
records each installed file’s version and saves the project’s selected
versions before transfer. Resuming a subset of variables keeps the others
pinned. Variables sharing a file keep their individual year ranges.
Downloaded files are checked for published years before installation.
Use trusted reference and project directories. Local receipts are
unsigned, and anyone with write access could modify them. Keep the
hidden lock files in place so concurrent downloads coordinate safely.

```yaml
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Surface_Soil_Moisture: SMAPL3_LowRes
  zenodo: auto
```

For a gridded reference stored as one NetCDF file, opt in for the exact
registered dataset by adding its public Zenodo record ID, file name, byte count,
and SHA-256 to the project YAML. This example uses the complete 2016–2020
SMAPL3_LowRes file, pinned to [Zenodo dataset version 1.0.0](https://doi.org/10.5281/zenodo.24787489).

```yaml
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Surface_Soil_Moisture: SMAPL3_LowRes
  zenodo:
    SMAPL3_LowRes:
      record_id: 24787489
      filename: SMAPL3_05deg_monthly_2016_2020.nc
      size: 9633645
      sha256: "f9631de568b4c4846a0997dbce913da608cf54a9821d538fabd39f78d74ec134"
```

To follow the same combined SMAPL3 archive as new versions are published, use
its [Concept DOI](https://doi.org/10.5281/zenodo.24787488) for
`reference.zenodo.SMAPL3_LowRes.variables.Surface_Soil_Moisture.concept_doi`.
The default single-file layout matches this record.

OpenBench reuses existing local files. An evaluation fetches a missing file
before preprocessing and verifies it before installation. Check and dry-run
remain read-only. The reference directory must be writable and on a filesystem
that supports hard links for atomic installation.

To evaluate `Rice_Area_Fraction`, use [MIRCA2000_v1.1_LowRes](https://doi.org/10.5281/zenodo.24792862).
Its 1998–2002 time axis repeats the same monthly rice growing area grids
for the baseline around 2000. OpenBench downloads the single file when needed.

```yaml
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Rice_Area_Fraction: MIRCA2000_v1.1_LowRes
  zenodo:
    MIRCA2000_v1.1_LowRes:
      record_id: 24792862
      filename: MIRCA2000_v1.1_rice_fraction.nc
      size: 12222543
      sha256: "a4d92a8d44465e96aeb8ae17e8277c160b0d474a2102ca10c200037f153a2382"
```

For a gridded reference split into one NetCDF file per year, use a
`years` mapping under the pinned Zenodo record. Set the reference file grouping
to `Year` and use the filename prefix of the annual files. This example pins
all five files from the [2016–2020 SMAPL3 annual dataset](https://doi.org/10.5281/zenodo.24788636)
and evaluates 2017–2018. The separate subdirectory lets the annual files
coexist with the original combined SMAPL3 file.

```yaml
project:
  years: [2017, 2018]
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Surface_Soil_Moisture: SMAPL3_LowRes
  overrides:
    SMAPL3_LowRes:
      data_groupby: Year
      variables:
        Surface_Soil_Moisture:
          sub_dir: Water/Surface_Soil_Moisture/SMAPL3/annual
          prefix: SMAPL3_05deg_monthly_
  zenodo:
    SMAPL3_LowRes:
      record_id: 24788636
      years:
        2016:
          filename: SMAPL3_05deg_monthly_2016.nc
          size: 1989749
          sha256: "283c60d0b2ce82f03dbca4743f14e972670554807fe7b9cbf0cacf7419d3666d"
        2017:
          filename: SMAPL3_05deg_monthly_2017.nc
          size: 2028274
          sha256: "7af6681e8db68901b145305bba004d54dccb84bf31d1ec676c847817c74689eb"
        2018:
          filename: SMAPL3_05deg_monthly_2018.nc
          size: 1975604
          sha256: "0a9bb2dffbcb60f502cdead8352761bed72c429d84760fe8a3f23c9adea63bca"
        2019:
          filename: SMAPL3_05deg_monthly_2019.nc
          size: 1990032
          sha256: "223eac4e8a15dc7e85bb3c175a9e06d40ec023c0675c824ed9a850f856adfd55"
        2020:
          filename: SMAPL3_05deg_monthly_2020.nc
          size: 2008208
          sha256: "014a3cef9cc5a5017c48fa5c0af1db325a79030e097de6352afd8c3bbb9dcb8c"
```

Only missing files needed for the configured evaluation period are fetched.
For the annual SMAPL3 series, keep the layout overrides above and use
[Concept DOI 24788635](https://doi.org/10.5281/zenodo.24788635) to follow
versions starting with [1.0.1](https://doi.org/10.5281/zenodo.24977212).
With the default layout, auto mode uses [24787488](https://doi.org/10.5281/zenodo.24787488)
for one combined file covering 2016–2020.

For precipitation, the [annual GPCP v3.2 dataset](https://doi.org/10.5281/zenodo.24824611)
covers 1983–2023 on the original 0.5° monthly grid. With `reference.zenodo: auto`,
OpenBench reuses complete local years and downloads only missing or incomplete
years. The verified annual files use the `GPCPMON_L3_zenodo_` prefix so a
downloaded year and its monthly files are never read together. To pin a version,
download the
[GPCP manifest](docs/manual/gpcpv32-zenodo.yaml) next to the project YAML and
include it under the registered dataset name. The annual directory can coexist
with the original monthly files.

```yaml
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Precipitation: GPCPv3.2_LowRes
  overrides:
    GPCPv3.2_LowRes:
      variables:
        Precipitation:
          sub_dir: Water/Precipitation/GPCPv3.2/annual
          suffix: _V3.2
  zenodo:
    GPCPv3.2_LowRes: !include gpcpv32-zenodo.yaml
```

The [SMAP L4 v7 annual dataset](https://doi.org/10.5281/zenodo.24826660) provides
monthly 0.5° soil moisture and temperature for 2016–2024. To pin the original
version for one variable, include its YAML under `reference.zenodo.SMAP_L4_Soil_LowRes`.

| Evaluation variable | Annual manifest |
| --- | --- |
| Surface_Soil_Moisture | [YAML](docs/manual/zenodo/smap-l4-surface-soil-moisture.yaml) |
| Root_Zone_Soil_Moisture | [YAML](docs/manual/zenodo/smap-l4-root-zone-soil-moisture.yaml) |
| Surface_Soil_Temperature | [YAML](docs/manual/zenodo/smap-l4-surface-soil-temperature.yaml) |
| Root_Zone_Soil_Temperature | [YAML](docs/manual/zenodo/smap-l4-root-zone-soil-temperature.yaml) |

Find the dataset IDs, variables, year ranges and annual YAML files for the public
ERA5-Land records in the [ERA5-Land Zenodo catalog](docs/manual/zenodo/era5-land.md).
For releases that ship an OpenBench manifest, configure a
[stable Concept DOI](docs/manual/zenodo/era5-land.md#follow-new-versions-through-a-concept-doi)
to use new published versions automatically. These additional records support
annual downloads by Concept DOI.

| Dataset | Annual coverage | Concept DOI | Version with a manifest |
| --- | --- | --- | --- |
| GPCPv3.2_LowRes | 1983–2023 | [24824610](https://doi.org/10.5281/zenodo.24824610) | [1.0.1](https://doi.org/10.5281/zenodo.24977213) |
| GRADES_LowRes (Total_Runoff) | 1979–2013 (monthly, 0.25°) | [25175744](https://doi.org/10.5281/zenodo.25175744) | [1.0.0](https://doi.org/10.5281/zenodo.25175745) |
| GRADES_MidRes (Total_Runoff) | 1979–2013 (daily, 0.25°) | [25175749](https://doi.org/10.5281/zenodo.25175749) | [1.0.0](https://doi.org/10.5281/zenodo.25175750) |
| GRFR_LowRes (Total_Runoff) | 1980–2019 (monthly, 0.25°) | [25175742](https://doi.org/10.5281/zenodo.25175742) | [1.0.0](https://doi.org/10.5281/zenodo.25175743) |
| GRFR_MidRes (Total_Runoff) | 1979–2019 (daily, 0.25°) | [25175756](https://doi.org/10.5281/zenodo.25175756) | [1.0.0](https://doi.org/10.5281/zenodo.25175757) |
| GRFR_HigRes (Total_Runoff) | 1979–1988 (daily, 0.1°) | [25176735](https://doi.org/10.5281/zenodo.25176735) | [1.0.0](https://doi.org/10.5281/zenodo.25176736) |
| GRFR_HigRes (Total_Runoff) | 1989–1998 (daily, 0.1°) | [25177563](https://doi.org/10.5281/zenodo.25177563) | [1.0.0](https://doi.org/10.5281/zenodo.25177564) |
| GRFR_HigRes (Total_Runoff) | 1999–2008 (daily, 0.1°) | [25212816](https://doi.org/10.5281/zenodo.25212816) | [1.0.0](https://doi.org/10.5281/zenodo.25212817) |
| GRFR_HigRes (Total_Runoff) | 2009–2019 (daily, 0.1°) | [25215043](https://doi.org/10.5281/zenodo.25215043) | [1.0.0](https://doi.org/10.5281/zenodo.25215044) |
| MSWX_0p25_LowRes (Surface_Downward_LW_Radiation) | 1979–2020 (monthly) | [24987524](https://doi.org/10.5281/zenodo.24987524) | [1.0.0](https://doi.org/10.5281/zenodo.24987525) |
| MSWX_0p25_LowRes (Surface_Downward_SW_Radiation) | 1979–2020 (monthly) | [24987754](https://doi.org/10.5281/zenodo.24987754) | [1.0.0](https://doi.org/10.5281/zenodo.24987755) |
| MSWX_0p25_LowRes (Diurnal_Max_Temperature) | 1979–2020 (monthly) | [24988194](https://doi.org/10.5281/zenodo.24988194) | [1.0.0](https://doi.org/10.5281/zenodo.24988195) |
| MSWX_0p25_LowRes (Diurnal_Min_Temperature) | 1979–2020 (monthly) | [24988420](https://doi.org/10.5281/zenodo.24988420) | [1.0.0](https://doi.org/10.5281/zenodo.24988421) |
| MSWX_0p25_LowRes (Surface_Air_Temperature) | 1979–2020 (monthly) | [24988648](https://doi.org/10.5281/zenodo.24988648) | [1.0.0](https://doi.org/10.5281/zenodo.24988649) |
| MSWX_0p25_LowRes (Surface_Specific_Humidity) | 1979–2020 (monthly) | [24988786](https://doi.org/10.5281/zenodo.24988786) | [1.0.0](https://doi.org/10.5281/zenodo.24988787) |
| MSWX_0p25_LowRes (Surface_Wind_Speed) | 1979–2020 (monthly) | [24988838](https://doi.org/10.5281/zenodo.24988838) | [1.0.0](https://doi.org/10.5281/zenodo.24988839) |
| MSWX_LowRes (Precipitation) | 1979–2020 (monthly) | [24988942](https://doi.org/10.5281/zenodo.24988942) | [1.0.0](https://doi.org/10.5281/zenodo.24988943) |
| MSWX_0p25_MidRes (Precipitation) | 1979–2020 (daily) | [24989268](https://doi.org/10.5281/zenodo.24989268) | [1.0.0](https://doi.org/10.5281/zenodo.24989269) |
| MSWX_0p25_MidRes (Surface_Specific_Humidity) | 1979–2019 (daily) | [25020089](https://doi.org/10.5281/zenodo.25020089) | [1.0.0](https://doi.org/10.5281/zenodo.25020090) |
| MSWX_0p25_MidRes (Surface_Specific_Humidity) | 2020 (daily) | [25026315](https://doi.org/10.5281/zenodo.25026315) | [1.0.0](https://doi.org/10.5281/zenodo.25026316) |
| MSWX_0p25_MidRes (Diurnal_Max_Temperature) | 1979–2018 (daily) | [25026444](https://doi.org/10.5281/zenodo.25026444) | [1.0.0](https://doi.org/10.5281/zenodo.25026445) |
| MSWX_0p25_MidRes (Diurnal_Max_Temperature) | 2019–2020 (daily) | [25080915](https://doi.org/10.5281/zenodo.25080915) | [1.0.0](https://doi.org/10.5281/zenodo.25080916) |
| MSWX_0p25_MidRes (Diurnal_Min_Temperature) | 1979–2018 (daily) | [25082176](https://doi.org/10.5281/zenodo.25082176) | [1.0.0](https://doi.org/10.5281/zenodo.25082177) |
| MSWX_0p25_MidRes (Diurnal_Min_Temperature) | 2019–2020 (daily) | [25079350](https://doi.org/10.5281/zenodo.25079350) | [1.0.0](https://doi.org/10.5281/zenodo.25079351) |
| MSWX_0p25_MidRes (Surface_Air_Temperature) | 1979–2015 (daily) | [25082180](https://doi.org/10.5281/zenodo.25082180) | [1.0.0](https://doi.org/10.5281/zenodo.25082181) |
| MSWX_0p25_MidRes (Surface_Air_Temperature) | 2016–2020 (daily) | [25079188](https://doi.org/10.5281/zenodo.25079188) | [1.0.0](https://doi.org/10.5281/zenodo.25079189) |
| MSWX_0p25_MidRes (Surface_Downward_LW_Radiation) | 1979–2016 (daily) | [25060204](https://doi.org/10.5281/zenodo.25060204) | [1.0.0](https://doi.org/10.5281/zenodo.25060205) |
| MSWX_0p25_MidRes (Surface_Downward_LW_Radiation) | 2017–2020 (daily) | [25082253](https://doi.org/10.5281/zenodo.25082253) | [1.0.0](https://doi.org/10.5281/zenodo.25082254) |
| MSWX_0p25_MidRes (Surface_Downward_SW_Radiation) | 1979–2020 (daily) | [25081965](https://doi.org/10.5281/zenodo.25081965) | [1.0.0](https://doi.org/10.5281/zenodo.25081966) |
| MSWX_0p25_MidRes (Surface_Wind_Speed) | 1979–1998 (daily) | [25060281](https://doi.org/10.5281/zenodo.25060281) | [1.0.0](https://doi.org/10.5281/zenodo.25060282) |
| MSWX_0p25_MidRes (Surface_Wind_Speed) | 1999–2018 (daily) | [25082116](https://doi.org/10.5281/zenodo.25082116) | [1.0.0](https://doi.org/10.5281/zenodo.25082117) |
| MSWX_0p25_MidRes (Surface_Wind_Speed) | 2019–2020 (daily) | [25079142](https://doi.org/10.5281/zenodo.25079142) | [1.0.0](https://doi.org/10.5281/zenodo.25079143) |
| MSWEP_0p25_MidRes (Precipitation) | 1979–2020 (daily, from January 2 in 1979) | [24990350](https://doi.org/10.5281/zenodo.24990350) | [1.0.0](https://doi.org/10.5281/zenodo.24990351) |
| MSWEP_V280_LowRes (Precipitation) | 1979–2020 (monthly) | [24987270](https://doi.org/10.5281/zenodo.24987270) | [1.0.0](https://doi.org/10.5281/zenodo.24987271) |
| GCOS_LowRes | June 1995–December 2023 | [24980592](https://doi.org/10.5281/zenodo.24980592) | [1.0.0](https://doi.org/10.5281/zenodo.24980593) |
| GCOS_MidRes | June 1995–December 2023 (daily with gaps) | [24983379](https://doi.org/10.5281/zenodo.24983379) | [1.0.0](https://doi.org/10.5281/zenodo.24983380) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2000–2003 (hourly, native grid) | [25026880](https://doi.org/10.5281/zenodo.25026880) | [1.0.0](https://doi.org/10.5281/zenodo.25026881) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2004–2007 (hourly, native grid) | [25063585](https://doi.org/10.5281/zenodo.25063585) | [1.0.0](https://doi.org/10.5281/zenodo.25063586) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2008–2009 (hourly, native grid) | [25077578](https://doi.org/10.5281/zenodo.25077578) | [1.0.0](https://doi.org/10.5281/zenodo.25077579) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2010–2011 (hourly, native grid) | [25082580](https://doi.org/10.5281/zenodo.25082580) | [1.0.0](https://doi.org/10.5281/zenodo.25082581) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2012–2015 (hourly, native grid) | [25085843](https://doi.org/10.5281/zenodo.25085843) | [1.0.0](https://doi.org/10.5281/zenodo.25085844) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2016–2019 (hourly, native grid) | [25094317](https://doi.org/10.5281/zenodo.25094317) | [1.0.0](https://doi.org/10.5281/zenodo.25094318) |
| CARE_MidRes (Surface_Downward_LW_Radiation) | 2020 (hourly, native grid) | [25103141](https://doi.org/10.5281/zenodo.25103141) | [1.0.0](https://doi.org/10.5281/zenodo.25103142) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2000 (hourly, cell-centered grid) | [25039525](https://doi.org/10.5281/zenodo.25039525) | [1.0.0](https://doi.org/10.5281/zenodo.25039526) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2001 (hourly, cell-centered grid) | [25082292](https://doi.org/10.5281/zenodo.25082292) | [1.0.0](https://doi.org/10.5281/zenodo.25082293) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2002 (hourly, cell-centered grid) | [25064795](https://doi.org/10.5281/zenodo.25064795) | [1.0.0](https://doi.org/10.5281/zenodo.25064796) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2003 (hourly, cell-centered grid) | [25082298](https://doi.org/10.5281/zenodo.25082298) | [1.0.0](https://doi.org/10.5281/zenodo.25082299) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2004 (hourly, cell-centered grid) | [25064924](https://doi.org/10.5281/zenodo.25064924) | [1.0.0](https://doi.org/10.5281/zenodo.25064925) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2005 (hourly, cell-centered grid) | [25088378](https://doi.org/10.5281/zenodo.25088378) | [1.0.0](https://doi.org/10.5281/zenodo.25088379) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2006–2007 (hourly, cell-centered grid) | [25075808](https://doi.org/10.5281/zenodo.25075808) | [1.0.0](https://doi.org/10.5281/zenodo.25075809) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2008–2009 (hourly, cell-centered grid) | [25082403](https://doi.org/10.5281/zenodo.25082403) | [1.0.0](https://doi.org/10.5281/zenodo.25082404) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2010–2011 (hourly, cell-centered grid) | [25086634](https://doi.org/10.5281/zenodo.25086634) | [1.0.0](https://doi.org/10.5281/zenodo.25086635) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2012–2013 (hourly, cell-centered grid) | [25091586](https://doi.org/10.5281/zenodo.25091586) | [1.0.0](https://doi.org/10.5281/zenodo.25091587) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2014–2015 (hourly, cell-centered grid) | [25099416](https://doi.org/10.5281/zenodo.25099416) | [1.0.0](https://doi.org/10.5281/zenodo.25099417) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2016–2017 (hourly, cell-centered grid) | [25105896](https://doi.org/10.5281/zenodo.25105896) | [1.0.0](https://doi.org/10.5281/zenodo.25105897) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2018–2019 (hourly, cell-centered grid) | [25107121](https://doi.org/10.5281/zenodo.25107121) | [1.0.0](https://doi.org/10.5281/zenodo.25107122) |
| CARE_LowRes (Surface_Downward_LW_Radiation) | 2020 (hourly, cell-centered grid) | [25108128](https://doi.org/10.5281/zenodo.25108128) | [1.0.0](https://doi.org/10.5281/zenodo.25108129) |
| CLARA_3_LowRes (Net_Radiation) | 1979–2024 (monthly) | [24989112](https://doi.org/10.5281/zenodo.24989112) | [1.0.1](https://doi.org/10.5281/zenodo.24991909) |
| CLARA_3_LowRes (Surface_Downward_LW_Radiation) | 1979–2024 (monthly) | [24989157](https://doi.org/10.5281/zenodo.24989157) | [1.0.0](https://doi.org/10.5281/zenodo.24989158) |
| CLARA_3_LowRes (Surface_Downward_SW_Radiation) | 1979–2024 (monthly) | [24989232](https://doi.org/10.5281/zenodo.24989232) | [1.0.0](https://doi.org/10.5281/zenodo.24989233) |
| CLARA_3_LowRes (Surface_Net_LW_Radiation) | 1979–2024 (monthly) | [24989296](https://doi.org/10.5281/zenodo.24989296) | [1.0.0](https://doi.org/10.5281/zenodo.24989297) |
| CLARA_3_LowRes (Surface_Net_SW_Radiation) | 1979–2024 (monthly) | [24989401](https://doi.org/10.5281/zenodo.24989401) | [1.0.0](https://doi.org/10.5281/zenodo.24989402) |
| CLARA_3_LowRes (Surface_Upward_LW_Radiation) | 1979–2024 (monthly) | [24989432](https://doi.org/10.5281/zenodo.24989432) | [1.0.0](https://doi.org/10.5281/zenodo.24989433) |
| CLARA_3_LowRes (Surface_Upward_SW_Radiation) | 1979–2024 (monthly) | [24989548](https://doi.org/10.5281/zenodo.24989548) | [1.0.0](https://doi.org/10.5281/zenodo.24989549) |
| CLARA_3_LowRes (Surface_Albedo) | 1979–2024 (monthly) | [24989674](https://doi.org/10.5281/zenodo.24989674) | [1.0.0](https://doi.org/10.5281/zenodo.24989675) |
| FLUXCOM_RS_METEO_Ensemble_LowRes | 2001–2010 (carbon), 2001–2013 (energy) | [24989553](https://doi.org/10.5281/zenodo.24989553) | [1.0.0](https://doi.org/10.5281/zenodo.24989554) |
| GIWUED_LowRes (Total_Irrigation_Amount) | 2011–2018 (monthly) | [24989947](https://doi.org/10.5281/zenodo.24989947) | [1.0.0](https://doi.org/10.5281/zenodo.24989948) |
| IMERG_v7_LowRes (Precipitation) | January 1998–March 2025 (monthly) | [24989852](https://doi.org/10.5281/zenodo.24989852) | [1.0.0](https://doi.org/10.5281/zenodo.24989853) |
| GLDAS-2.2_MidRes (Ground_Heat) | February 2003–June 2025 | [24984285](https://doi.org/10.5281/zenodo.24984285) | [1.0.0](https://doi.org/10.5281/zenodo.24984286) |
| globsnow_v3_MidRes | January 1979–May 2018 (seasonal daily retrievals) | [24985374](https://doi.org/10.5281/zenodo.24985374) | [1.0.0](https://doi.org/10.5281/zenodo.24985375) |
| ESACCI-L4_FIRE-BA-MODIS_LowRes (Burned_Area) | 2001–2020 (monthly) | [24987227](https://doi.org/10.5281/zenodo.24987227) | [1.0.0](https://doi.org/10.5281/zenodo.24987228) |
| GLEAM_v4.2a_LowRes (Evapotranspiration) | 1980–2023 | [24981476](https://doi.org/10.5281/zenodo.24981476) | [1.0.0](https://doi.org/10.5281/zenodo.24981477) |
| GLEAM_v4.2a_LowRes (Soil_Evaporation) | 1980–2023 | [24993300](https://doi.org/10.5281/zenodo.24993300) | [1.0.0](https://doi.org/10.5281/zenodo.24993301) |
| GLEAM_v4.2a_LowRes (Canopy_Evaporation) | 1980–2023 | [24994465](https://doi.org/10.5281/zenodo.24994465) | [1.0.0](https://doi.org/10.5281/zenodo.24994466) |
| GLEAM_v4.2a_LowRes (Open_Water_Evaporation) | 1980–2023 | [24996690](https://doi.org/10.5281/zenodo.24996690) | [1.0.0](https://doi.org/10.5281/zenodo.24996691) |
| GLEAM_v4.2a_LowRes (Sensible_Heat) | 1980–2023 | [25003004](https://doi.org/10.5281/zenodo.25003004) | [1.0.0](https://doi.org/10.5281/zenodo.25003005) |
| GLEAM_v4.2a_LowRes (Root_Zone_Soil_Moisture) | 1980–2023 | [25010416](https://doi.org/10.5281/zenodo.25010416) | [1.0.0](https://doi.org/10.5281/zenodo.25010417) |
| GLEAM_v4.2a_LowRes (Surface_Soil_Moisture) | 1980–2023 | [25012040](https://doi.org/10.5281/zenodo.25012040) | [1.0.0](https://doi.org/10.5281/zenodo.25012041) |
| GLEAM_v4.2a_LowRes (Canopy_Transpiration) | 1980–2023 | [25015860](https://doi.org/10.5281/zenodo.25015860) | [1.0.0](https://doi.org/10.5281/zenodo.25015861) |
| GLEAM_v4.2a_MidRes (Evapotranspiration) | 1980–2023 (daily) | [24985620](https://doi.org/10.5281/zenodo.24985620) | [1.0.0](https://doi.org/10.5281/zenodo.24985621) |
| GLEAM_v4.2a_MidRes (Canopy_Evaporation) | 1980–2023 (daily) | [25005512](https://doi.org/10.5281/zenodo.25005512) | [1.0.0](https://doi.org/10.5281/zenodo.25005513) |
| GLEAM_v4.2a_MidRes (Canopy_Transpiration) | 1980–2023 (daily) | [25075783](https://doi.org/10.5281/zenodo.25075783) | [1.0.0](https://doi.org/10.5281/zenodo.25075784) |
| GLEAM_v4.2a_MidRes (Open_Water_Evaporation) | 1980–2023 (daily) | [25081647](https://doi.org/10.5281/zenodo.25081647) | [1.0.0](https://doi.org/10.5281/zenodo.25081648) |
| GLEAM_v4.2a_MidRes (Root_Zone_Soil_Moisture) | 1980–2023 (daily) | [25081766](https://doi.org/10.5281/zenodo.25081766) | [1.0.0](https://doi.org/10.5281/zenodo.25081767) |
| GLEAM_v4.2a_MidRes (Sensible_Heat) | 1980–2023 (daily) | [25081911](https://doi.org/10.5281/zenodo.25081911) | [1.0.0](https://doi.org/10.5281/zenodo.25081912) |
| GLEAM_v4.2a_MidRes (Soil_Evaporation) | 1980–2023 (daily) | [25081454](https://doi.org/10.5281/zenodo.25081454) | [1.0.0](https://doi.org/10.5281/zenodo.25081455) |
| GLEAM_v4.2a_MidRes (Surface_Soil_Moisture) | 1980–2023 (daily) | [25081802](https://doi.org/10.5281/zenodo.25081802) | [1.0.0](https://doi.org/10.5281/zenodo.25081803) |
| Rn-Xu2022_0p25_MidRes (Net_Radiation) | 1982–2019 (daily) | [24997374](https://doi.org/10.5281/zenodo.24997374) | [1.0.0](https://doi.org/10.5281/zenodo.24997375) |
| Rn-Xu2022_HigRes (Net_Radiation) | 1982–2002 (daily, 0.05°) | [25060208](https://doi.org/10.5281/zenodo.25060208) | [1.0.0](https://doi.org/10.5281/zenodo.25060209) |
| Rn-Xu2022_HigRes (Net_Radiation) | 2003–2019 (daily, 0.05°) | [25082043](https://doi.org/10.5281/zenodo.25082043) | [1.0.0](https://doi.org/10.5281/zenodo.25082044) |
| Transpiration_Li_etal2024_LowRes (Canopy_Transpiration) | 2000–2020 (daily) | [25004531](https://doi.org/10.5281/zenodo.25004531) | [1.0.0](https://doi.org/10.5281/zenodo.25004532) |
| ET_Xu_etal_2025_0p25_MidRes (Evapotranspiration) | 1950–2024 (daily) | [24986433](https://doi.org/10.5281/zenodo.24986433) | [1.0.0](https://doi.org/10.5281/zenodo.24986434) |
| ET_Xu_etal_2025_LowRes | 1950–2024 (monthly) | [24985563](https://doi.org/10.5281/zenodo.24985563) | [1.0.0](https://doi.org/10.5281/zenodo.24985564) |
| GIMMS_LAI4g_LowRes | 1982–2020 | [24827138](https://doi.org/10.5281/zenodo.24827138) | [1.0.1](https://doi.org/10.5281/zenodo.24977217) |
| Linetal2023_LowRes (Leaf_Area_Index) | 2000–2020 (8-day, 0.25°) | [25173127](https://doi.org/10.5281/zenodo.25173127) | [1.0.0](https://doi.org/10.5281/zenodo.25173128) |
| GDHY2019ver_LowRes (Crop_Yield_Corn) | 1981–2016 | [24986305](https://doi.org/10.5281/zenodo.24986305) | [1.0.0](https://doi.org/10.5281/zenodo.24986306) |
| GDHY2019ver_LowRes (Crop_Yield_Rice) | 1981–2016 | [24986324](https://doi.org/10.5281/zenodo.24986324) | [1.0.0](https://doi.org/10.5281/zenodo.24986325) |
| GDHY2019ver_LowRes (Crop_Yield_Soybean) | 1981–2016 | [24986355](https://doi.org/10.5281/zenodo.24986355) | [1.0.0](https://doi.org/10.5281/zenodo.24986356) |
| GDHY2019ver_LowRes (Crop_Yield_Wheat) | 1981–2016 | [24986381](https://doi.org/10.5281/zenodo.24986381) | [1.0.0](https://doi.org/10.5281/zenodo.24986382) |
| GDHY2019ver_MajorSeason_LowRes (Crop_Yield_Corn) | 1981–2016 (annual, 0.5°) | [25078532](https://doi.org/10.5281/zenodo.25078532) | [1.0.0](https://doi.org/10.5281/zenodo.25078533) |
| GDHY2019ver_MajorSeason_LowRes (Crop_Yield_Rice) | 1981–2016 (annual, 0.5°) | [25078581](https://doi.org/10.5281/zenodo.25078581) | [1.0.0](https://doi.org/10.5281/zenodo.25078582) |
| GDHY2019ver_SecondSeason_LowRes (Crop_Yield_Corn) | 1981–2016 (annual, 0.5°) | [25078661](https://doi.org/10.5281/zenodo.25078661) | [1.0.0](https://doi.org/10.5281/zenodo.25078662) |
| GDHY2019ver_SecondSeason_LowRes (Crop_Yield_Rice) | 1981–2016 (annual, 0.5°) | [25078719](https://doi.org/10.5281/zenodo.25078719) | [1.0.0](https://doi.org/10.5281/zenodo.25078720) |
| GDHY2019ver_WinterWheat_LowRes (Crop_Yield_Wheat) | 1981–2016 (annual, 0.5°) | [25078780](https://doi.org/10.5281/zenodo.25078780) | [1.0.0](https://doi.org/10.5281/zenodo.25078781) |
| GDHY2019ver_SpringWheat_LowRes (Crop_Yield_Wheat) | 1981–2016 (annual, 0.5°) | [25078861](https://doi.org/10.5281/zenodo.25078861) | [1.0.0](https://doi.org/10.5281/zenodo.25078862) |
| SMAP_L4_MidRes (Snow_Depth) | 2016–2024 (daily) | [24987978](https://doi.org/10.5281/zenodo.24987978) | [1.0.0](https://doi.org/10.5281/zenodo.24987979) |
| SMAP_L4_0p25_MidRes (Baseflow) | 2016–2024 (daily) | [24993181](https://doi.org/10.5281/zenodo.24993181) | [1.0.0](https://doi.org/10.5281/zenodo.24993182) |
| SMAP_L4_0p25_MidRes (Snow_Depth) | 2016–2024 (daily) | [25001790](https://doi.org/10.5281/zenodo.25001790) | [1.0.0](https://doi.org/10.5281/zenodo.25001791) |
| SMAP_L4_Soil_LowRes | 2016–2024 | [24826659](https://doi.org/10.5281/zenodo.24826659) | [1.0.1](https://doi.org/10.5281/zenodo.24977215) |
| SMAP_L4_Soil_MidRes | 2016–2024 (daily) | [24984879](https://doi.org/10.5281/zenodo.24984879) | [1.0.0](https://doi.org/10.5281/zenodo.24984880) |
| FLUXCOM-X-BASE_LowRes | 2001–2020 | [24826712](https://doi.org/10.5281/zenodo.24826712) | [1.0.1](https://doi.org/10.5281/zenodo.24977216) |
| FLUXCOM-X-BASE_MidRes | 2001–2021 (daily) | [24985689](https://doi.org/10.5281/zenodo.24985689) | [1.0.0](https://doi.org/10.5281/zenodo.24985690) |

GRADES and GRFR retain the original VIC runoff values, including local
extremes. On the 0.25° grid, monthly and daily downloads use distinct
prefixes. GRADES uses runoff_zenodo_monthly_ and runoff_zenodo_daily_.
GRFR uses RUNOFF_zenodo_monthly_ and RUNOFF_zenodo_daily_. The 0.1°
GRFR_HigRes series spans four volumes. Auto mode downloads only the
requested years and assembles their parts into RUNOFF_remap_YYYY.nc.

For GDHY corn and rice, select the major or second growing season.
For wheat, select winter or spring wheat. Each seasonal reference has
its own dataset ID in the table.

The CLARA-A3 net shortwave release and net radiation version 1.0.1 mark
the February 1997 grid cell at 67.875° S, 62.625° W as missing because
its source net shortwave retrieval was negative. The net radiation
Concept DOI is unchanged. [Corrected net radiation file and manifest](https://doi.org/10.5281/zenodo.24991909)

The FireCCI v5.1 burned area files include the source provider's corrected
October–December 2019 fields. Cite the [CEDA source data](https://doi.org/10.5285/3628cb2fdba443588155e15dee8e5352)
and retain the [ESA Fire CCI terms and acknowledgments](https://artefacts.ceda.ac.uk/licences/specific_licences/esacci_fire_terms_and_conditions.pdf).

Choose MSWEP_0p25_MidRes for daily precipitation. MSWEP_MidRes is a
compatibility entry for older user registrations on that grid.
The MSWEP v2.8 monthly archive computes mean daily precipitation rates
after conservative remapping of the daily inputs. The OpenBench daily
reference uses nearest-neighbor remapping. January 1979 covers January
2–31 in both archives. [CC BY-NC 4.0 licence](https://creativecommons.org/licenses/by-nc/4.0/)

The MSWX monthly downward longwave and shortwave radiation records both
include the partial day on January 31, 1979, with source observations through
12:00 UTC. The maximum- and minimum-temperature archives average their
respective daily extrema within each month. Their NetCDF files retain the
`cell_methods` of the daily inputs, `time: maximum` and `time: minimum`.
With `reference.zenodo: auto`, both monthly MSWX names use the same records for
their seven shared variables. When setting a Concept DOI explicitly under
`MSWX_LowRes` for one of these variables, set `manifest_dataset: MSWX_0p25_LowRes`.

Select `MSWX_LowRes` directly for monthly precipitation. The archive retains
the filenames `Precipitatation_YYYY.nc` and the mean precipitation rate in
`mm 3h-1`. It uses conservative remapping before monthly averaging. The
separately processed 0.25° daily grid uses nearest-neighbour remapping.
[MSWX source and license](https://www.gloh2o.org/mswx/)

For hourly CARE radiation and daily 0.05° Rn-Xu net radiation, automatic
downloads reuse complete local years. Missing or incomplete years use a
separate annual cache. OpenBench selects the matching volumes for each
year and verifies the checksum after joining any split files.

Both daily Xu AutoML reference names use the same annual files and work with
`reference.zenodo: auto`. When setting its Concept DOI explicitly under
`ET_Xu_etal_2025_MidRes`, set `manifest_dataset: ET_Xu_etal_2025_0p25_MidRes`.

Keep the annual layout overrides shown above when pinning an annual SMAPL3
or GPCP record. With `reference.zenodo: auto`, SMAP L4 daily snow depth and
daily baseflow, as well as IMERG monthly precipitation, reuse complete
local years and download only missing or incomplete years. Both 0.25° Rn-Xu
reference names also reuse complete local monthly inputs and cache missing
years as annual NetCDFs. Each archive keeps its observation cadence.

The published IMERG archive for 2025 covers January through March. With
no annual cache, auto mode uses those three local months offline and
looks up the archive only if a month is missing. An existing annual cache
may cover more months, so it takes priority until all twelve native
monthly files are present.

Use the overrides below when explicitly configuring
annual IMERG, SMAP L4 snow depth or baseflow, or Rn-Xu with a separate
subfolder for the annual archive.

```yaml
reference:
  overrides:
    IMERG_v7_LowRes:
      data_groupby: Year
      variables:
        Precipitation:
          sub_dir: Water/Precipitation/IMERG_v7/annual
          prefix: IMERG_monthly_0p25_
    SMAP_L4_MidRes:
      data_groupby: Year
      variables:
        Snow_Depth:
          sub_dir: Water/Snow_Depth/SMAP_L4/annual
          prefix: SMAP_L4_snow_depth_
    SMAP_L4_0p25_MidRes:
      data_groupby: Year
      variables:
        Baseflow:
          sub_dir: zenodo-baseflow-annual
    Rn-Xu2022_0p25_MidRes:
      data_groupby: Year
      variables:
        Net_Radiation:
          sub_dir: Heat/Net_Radiation/Rn-Xu2022/zenodo-annual
    Rn-Xu2022_HigRes:
      data_groupby: Year
      variables:
        Net_Radiation:
          sub_dir: Heat/Net_Radiation/Rn-Xu2022/zenodo-annual-0p05
```

The monthly SMAP snow-depth archive uses the default single-file layout of
`SMAP_L4_LowRes` on a 0.25° grid. It uses Gregorian dates on the 15th of
each month from January 2016 through December 2024. Cite the original
[SMAP L4 SPL4SMGP v7 data](https://doi.org/10.5067/EVKPQZ4AFC4D).

Select `SMAP_L4_0p25_MidRes` for both daily baseflow and daily snow depth.
OpenBench caches their annual files separately. The `SMAP_L4_MidRes` snow-depth
archive also remains available.
For the alternate `Rn-Xu2022_MidRes` name, use the same 0.25° override under
that name and set `manifest_dataset: Rn-Xu2022_0p25_MidRes` for Net_Radiation.

Two registered names can share one release when they use the same reference
files. When setting a Concept DOI explicitly for an alternate name, add
`manifest_dataset` next to `concept_doi` for that variable and set it to the
dataset ID in the published manifest. OpenBench uses your selected reference's
local file layout and records the manifest dataset with the pinned version.

If one variable is published in several Zenodo records, use `concept_dois`
in place of `concept_doi` in that variable's configuration. List the public
Concept DOI for each block of years.

```yaml
reference:
  zenodo:
    Your_Dataset:
      variables:
        Your_Variable:
          concept_dois:
            - EARLIER_RECORD_CONCEPT_DOI
            - LATER_RECORD_CONCEPT_DOI
```

Each record must contain an annual OpenBench manifest with the same dataset
and variable and a distinct, consecutive block of years. Together the records
must cover consecutive years. Use an annual reference layout and matching
filenames. Each new run follows the latest published version of every record,
downloads only the input files it needs, and verifies the file checksums.
Resume uses the versions saved for all records in the run manifest.

For the publishing examples, work from the root of a Git checkout or
an unpacked source distribution with OpenBench's dependencies installed.
The wheel contains the download catalog. The source distribution also
includes the manifest builder and example YAML files.

To split verified annual files before uploading, run the manifest builder
with `--split`. It prints a JSON list in chronological order. Each entry
has the dataset, variable, and years for one record. Save each entry as
`openbench-manifest.json` and upload it alongside the listed files. The
builder includes the manifest in Zenodo's default 50 GB and 100-file limits.

```bash
python scripts/build_zenodo_manifest.py DATASET VARIABLE \
  --from-yaml verified-annual.yaml --split > zenodo-parts.json
```

Linetal2023_LowRes retains its legacy name for compatibility. It uses
[Yuan, Dai and Li's reprocessed MODIS LAI V6](http://globalchange.bnu.edu.cn/research/laiv6)
on a 0.25° grid. OpenBench downloads one file per requested year, with 46
eight-day time steps per file. The [regridded archive](https://zenodo.org/records/25173128)
is available under CC BY 4.0.

SWAMPS v3.2 provides monthly and daily inundation fractions. For daily
evaluation, select SWAMPS_v3.2_MidRes and years within 2000–2020. OpenBench
downloads the 14 parts once and verifies the assembled NetCDF. The file
also preserves the earlier twice-monthly observations from 1992–1999.
The [daily record](https://zenodo.org/records/25005750) lists the 19 missing
dates. Cite the [NASA source data](https://doi.org/10.5067/SWAMPS3.2)
and identify the OpenBench regridding when reusing this archive.

The daily FLUXCOM-X-BASE MidRes archive uses one Concept DOI for gross
primary productivity, net ecosystem exchange, evapotranspiration and
canopy transpiration. Its files use the default annual layout and the
original 0.25° grid. [ICOS source and license](https://doi.org/10.18160/5NZG-JMJE)

When one Zenodo record contains several variables, assign its Concept DOI to
each matching variable under the dataset's `reference.zenodo` entry. The
record's OpenBench manifest contains one annual file list for each variable.
To build that shared manifest, pass one pinned YAML per variable.

```bash
python scripts/build_zenodo_manifest.py SMAP_L4_Soil_LowRes \
  --variable-yaml Surface_Soil_Moisture=docs/manual/zenodo/smap-l4-surface-soil-moisture.yaml \
  --variable-yaml Root_Zone_Soil_Moisture=docs/manual/zenodo/smap-l4-root-zone-soil-moisture.yaml \
  --variable-yaml Surface_Soil_Temperature=docs/manual/zenodo/smap-l4-surface-soil-temperature.yaml \
  --variable-yaml Root_Zone_Soil_Temperature=docs/manual/zenodo/smap-l4-root-zone-soil-temperature.yaml \
  > openbench-manifest.json
```

For [FLUXCOM-X-BASE](https://doi.org/10.5281/zenodo.24826713) or
[GIMMS LAI4g](https://doi.org/10.5281/zenodo.24827139), choose the annual
manifest for one evaluation variable and include it under the dataset key.

| Dataset | Evaluation variable | Annual manifest |
| --- | --- | --- |
| FLUXCOM-X-BASE_LowRes | Gross_Primary_Productivity | [2001–2020 YAML](docs/manual/zenodo/fluxcom-x-base-gpp.yaml) |
| FLUXCOM-X-BASE_LowRes | Net_Ecosystem_Exchange | [2001–2020 YAML](docs/manual/zenodo/fluxcom-x-base-nee.yaml) |
| FLUXCOM-X-BASE_LowRes | Evapotranspiration | [2001–2020 YAML](docs/manual/zenodo/fluxcom-x-base-et.yaml) |
| FLUXCOM-X-BASE_LowRes | Canopy_Transpiration | [2001–2020 YAML](docs/manual/zenodo/fluxcom-x-base-et-t.yaml) |
| GIMMS_LAI4g_LowRes | Leaf_Area_Index | [1982–2020 YAML](docs/manual/zenodo/gimms-lai4g.yaml) |

#### Additional single-file references

Use the dataset name as the key under `reference.zenodo` and copy the record ID,
filename, size in bytes, and SHA-256 into the single-file configuration above.

For FLUXCOM_LowRes, set `reference.zenodo.FLUXCOM_LowRes.variables.Latent_Heat.concept_doi`
to [10.5281/zenodo.24983315](https://doi.org/10.5281/zenodo.24983315) to follow
new versions of the monthly 0.5° GSWP3v1 latent heat flux reference (1980–2014).

| Dataset | Evaluation variable | Record ID | Filename | Size (bytes) | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| AH4GUC_LowRes | Urban_Anthropogenic_Heat_Flux | [24805701](https://doi.org/10.5281/zenodo.24805701) | `AH4GUC_2010_monmean_settime.nc` | 1295285 | `262b8c74f2900667ca662f40007a407b19af59cf0e9079bbdf01ae7295ddf013` |
| CERES_EBAF_Ed4.2_LowRes | Net_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_net_tot_all_mon.nc` | 15646383 | `facc7b548976de3a39adbcf2bc51e5251810ffa3a46d5c0558a05eebf43d78df` |
| CERES_EBAF_Ed4.2_LowRes | Surface_Downward_LW_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_lw_down_all_mon.nc` | 15173067 | `a550b1901f77c5eebf8ee99fb25015edcd3a1f0834436afcc818e9fbd08f7b87` |
| CERES_EBAF_Ed4.2_LowRes | Surface_Downward_SW_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_sw_down_all_mon.nc` | 15233404 | `deb3185a0eb0dd3425c432d92bca477cf393af82ed0b0124058b07cf2b5ff361` |
| CERES_EBAF_Ed4.2_LowRes | Surface_Net_LW_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_net_lw_all_mon.nc` | 15617552 | `7f2ce65693b7d234f1d29ffdacf5c1e480f55a2cf87d31805406f3257c8af306` |
| CERES_EBAF_Ed4.2_LowRes | Surface_Net_SW_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_net_sw_all_mon.nc` | 15294381 | `ee7203a13b80c3843ff0480402d23c821a53abf734f15c2c08ac5f725791a5d7` |
| CERES_EBAF_Ed4.2_LowRes | Surface_Upward_LW_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_lw_up_all_mon.nc` | 15190794 | `dc275ca0c429644a32980ecb95d34beaa53592a0982f013c7da4e39ac7f14b01` |
| CERES_EBAF_Ed4.2_LowRes | Surface_Upward_SW_Radiation | [24829497](https://doi.org/10.5281/zenodo.24829497) | `CERES_EBAF_Ed4.2_land_sfc_sw_up_all_mon.nc` | 15559598 | `69d2dd25a0b2c5b5f7b9664df1635f0698fc619f161eb77334d0e5e9adcb3533` |
| FLUXCOM_LowRes | Latent_Heat | [24983316](https://doi.org/10.5281/zenodo.24983316) | `le.nc` | 142921946 | `926f3e0a8d6dade66a19ab86c140d916f45707b439954175882ea92c6aa4d879` |
| GCP-CLASSIC-GSWP3_LowRes | Wetland_Methane_Emission | [24805679](https://doi.org/10.5281/zenodo.24805679) | `GCP-CLASSIC-GSWP3_FCH4.nc` | 6443304 | `c956d1892b18d05f87f5d7f4ac5a83dabc6c2ccffaf27dfb6027ce3eca6dc47b` |
| GCP-CLASSIC-GSWP3_LowRes | Wetland_Fraction | [24805679](https://doi.org/10.5281/zenodo.24805679) | `GCP-CLASSIC-GSWP3_fw.nc` | 6442415 | `f9e3b486c83c2a08eeb9234c7c60f649ab0f70f51be75fa65af682186e83d858` |
| GCP-Ensemble_LowRes | Wetland_Methane_Emission | [24817454](https://doi.org/10.5281/zenodo.24817454) | `GCP-Ensemble_FCH4.nc` | 64212203 | `40cf88564e3f0e6fd2bea2db7a126a060ae45ea864a535a9ea8b7ddd2938e72f` |
| GCP-Ensemble_LowRes | Wetland_Fraction | [24817454](https://doi.org/10.5281/zenodo.24817454) | `GCP-Ensemble_fw.nc` | 63038616 | `d23ceb411b196109b5e5f670206460d9c57eb03adb63042164554d25bfb13068` |
| GIEMS-MC_v1.1_LowRes | Wetland_Fraction | [24806924](https://doi.org/10.5281/zenodo.24806924) | `GIEMS-MC_v1.1_fw.nc` | 158366367 | `464df2ae924564b42fd468585491c57fca6de5e9d0046396615a1a70bb894fb0` |
| GLDAS-2.2_LowRes | Ground_Heat | [24829586](https://doi.org/10.5281/zenodo.24829586) | `GLDAS_CLSM025_DA1_D.G_monmean.nc` | 248578383 | `8007f081775dff2ee73bc2a769dfdc545090d0188c86a65a643034326827ea76` |
| GLWD_v2.0_LowRes | Rice_Area_Fraction | [24806466](https://doi.org/10.5281/zenodo.24806466) | `GLWD_v2.0_rice_fraction.nc` | 38022208 | `8943417c781bec449483cdcbe532cd06105b0bcaf7176a6e9f750beb69ecd9b1` |
| GLWD_v2.0_LowRes | Lake_Fraction | [24807338](https://doi.org/10.5281/zenodo.24807338) | `GLWD_v2.0_lake_fraction.nc` | 144766384 | `ac40d94034103243fe7d93ef85f6a1532aa0976b7778dd2282b62b29bf1e2946` |
| GLWD_v2.0_LowRes | Wetland_Fraction | [24807338](https://doi.org/10.5281/zenodo.24807338) | `GLWD_v2.0_wetland_fraction.nc` | 232707580 | `5a9d784668d67a4d506216516e2277cf9dae053b2ad7a2482edf13f5017987fc` |
| GPCC_LowRes | Precipitation | [24827100](https://doi.org/10.5281/zenodo.24827100) | `precip.mon.total.0.5x0.5.v2022_mm_day.nc` | 387404733 | `10986a3d61ecd5c019e5469bd1155a5f1a1913ae27ea7ff39d8395b731e958c9` |
| GRAiCE_LowRes | Terrestrial_Water_Storage_Change | [24806843](https://doi.org/10.5281/zenodo.24806843) | `GRAiCE_twsc_ensmean.nc` | 107387338 | `2567ec04e365d210a40c31168460d496d8f27d6c8a49b07bcd23bf10381669f8` |
| GRPI_v1.0_LowRes | Rice_Methane_Emission | [24787802](https://doi.org/10.5281/zenodo.24787802) | `GRPI_v1.0_FCH4.nc` | 2083559 | `a8428c1edad60528863bf156304eeb3a7636ab5f27d25641d8329b379253f8c7` |
| GRUN_ENSEMBLE_LowRes | Total_Runoff | [24807435](https://doi.org/10.5281/zenodo.24807435) | `G-RUN_ENSEMBLE_MMM.nc` | 356056475 | `6cc9282a3a777db332c8e414240c4fc8793b94b6140014055e131e7070ba857c` |
| MODIS_LST_LowRes | Urban_Surface_Temperature | [24825248](https://doi.org/10.5281/zenodo.24825248) | `MODIS_LST_2003-2020.nc` | 42755143 | `a6a1025a35bc95255886835e7c16aa2a3416a6dbdc7635ea8d4461509e2ce65f` |
| HSWUD_v8_MidRes | Domestic_Water_Withdrawal | [24826755](https://doi.org/10.5281/zenodo.24826755) | `HSWUD_v8_dom_mm_day.nc` | 222712644 | `54d6155f4701434b94777dd527b709122f1eaaec3c1be5c24bfba4fa4f610e3b` |
| HSWUD_v8_MidRes | Thermoelectric_Water_Withdrawal | [24826755](https://doi.org/10.5281/zenodo.24826755) | `HSWUD_v8_ele_mm_day.nc` | 151012406 | `c0f7a30454c9c4b47cc3802519bc60fd74162b9e65c4e2036c879c5230ac5bea` |
| HSWUD_v8_MidRes | Irrigation_Water_Withdrawal | [24826755](https://doi.org/10.5281/zenodo.24826755) | `HSWUD_v8_irr_mm_day.nc` | 107510388 | `c01da01335e5211217dc2d07491718dd152590057be76d4208f42396a7b14d39` |
| HSWUD_v8_MidRes | Manufacturing_Water_Withdrawal | [24826755](https://doi.org/10.5281/zenodo.24826755) | `HSWUD_v8_manu_mm_day.nc` | 71179493 | `9f72c363d9ba8f9538813fcab7444b76b390358337c15482a1468a4bc7014a6a` |
| Johnson_etal_2022_LowRes | Lake_Methane_Emission | [24827305](https://doi.org/10.5281/zenodo.24827305) | `Johnson_etal_2022_FCH4.nc` | 74324427 | `33e27755c3afcc49e91192f4ba7cee489c33f62ae302d94b4b33a5b94a1c99cf` |
| Johnson_etal_2022_LowRes | Lake_Fraction | [24827305](https://doi.org/10.5281/zenodo.24827305) | `Johnson_etal_2022_lake_fraction.nc` | 99885872 | `57de3f97b82d41a739ac8d5b7a617b76b639f5b9d9744dfbac0d1bb37ff2689d` |
| UpCH4_v0.4_WAD2M_LowRes | Wetland_Methane_Emission | [24827299](https://doi.org/10.5281/zenodo.24827299) | `UpCH4_v0p4_WAD2M_gridcell_mean.nc` | 129978081 | `f85ee59769c36fbc5bcf6ee1463a1ad19f19f3b5550a7cba4e48fc3a14918580` |
| UpCH4_v0.4_GIEMS2_LowRes | Wetland_Methane_Emission | [25078846](https://doi.org/10.5281/zenodo.25078846) | `UpCH4_v0p4_GIEMS2_gridcell_mean.nc` | 33203906 | `ac5b529472c034782d077ef4ab79b5ba7bd9ae711a48966660eed3c2c4eec595` |
| WAD2M_v2.0_LowRes | Wetland_Fraction | [24805472](https://doi.org/10.5281/zenodo.24805472) | `WAD2M_v2.0_fw.nc` | 148886152 | `67f99e61fc8d2cea10d15e4afcc7a603292dd9df948e59cdc210f97ab913a3d6` |
| globsnow_v3_LowRes | Snow_Water_Equivalent | [24827041](https://doi.org/10.5281/zenodo.24827041) | `globsnow_v3_swe_monthly_lonlat_0.25deg.nc` | 18609112 | `8e8467af4495bd91ec932a27d3b19ecf88b717939a151b4fcc321fa12da6904d` |

CERES EBAF Edition 4.2 uses a 1.0° grid and its monthly files cover March
2000 through May 2024. Monthly GlobSnow covers February through May of each
year from 1979 to 2018.

The fixed-record configuration above selects one file per dataset. A published
record with an OpenBench manifest can also supply several whole-period NetCDF
files under one Concept DOI. Assign that DOI to each evaluation variable you
want to download. OpenBench retrieves one NetCDF per missing variable and checks
it against the selected version before evaluation. A large NetCDF can be stored
as numbered parts. OpenBench verifies each part and the reassembled NetCDF.
A record can also provide distinct registered datasets. For example, the
[individual GCP model collection](docs/manual/gcp-models-zenodo.md)
uses the same Concept DOI for 21 model and forcing combinations.

| Dataset | Whole-period coverage | Concept DOI | First version with a manifest |
| --- | --- | --- | --- |
| AH4GUC_LowRes | 2010 monthly climatology | [24805700](https://doi.org/10.5281/zenodo.24805700) | [1.0.1](https://doi.org/10.5281/zenodo.24987470) |
| CERES_EBAF_Ed4.2_LowRes | March 2000–May 2024 | [24829496](https://doi.org/10.5281/zenodo.24829496) | [1.0.1](https://doi.org/10.5281/zenodo.24978846) |
| CLASS_LowRes | 2003–2009 | [24985347](https://doi.org/10.5281/zenodo.24985347) | [1.0.0](https://doi.org/10.5281/zenodo.24985348) |
| GloFlux_LowRes | 2001–2023 (monthly, 0.25°) | [25004320](https://doi.org/10.5281/zenodo.25004320) | [1.0.0](https://doi.org/10.5281/zenodo.25004321) |
| GloFlux_HigRes | 2001–2023 (monthly, native grid) | [25062161](https://doi.org/10.5281/zenodo.25062161) | [1.0.0](https://doi.org/10.5281/zenodo.25062162) |
| ETMonitor_LowRes (Urban_Latent_Heat_Flux) | 2001–2019 (monthly) | [24990218](https://doi.org/10.5281/zenodo.24990218) | [1.0.0](https://doi.org/10.5281/zenodo.24990219) |
| HOMTS_LowRes (Surface_Soil_Temperature) | 1960–2017 (monthly) | [24989846](https://doi.org/10.5281/zenodo.24989846) | [1.0.0](https://doi.org/10.5281/zenodo.24989847) |
| HOMTS_MidRes (six soil temperature depths) | 1960–2017 (daily, mainland China) | [24991085](https://doi.org/10.5281/zenodo.24991085) | [1.0.0](https://doi.org/10.5281/zenodo.24991086) |
| SWAMPS_v3.2_LowRes (Inundation_Fraction) | 1992–2020 (monthly) | [25001912](https://doi.org/10.5281/zenodo.25001912) | [1.0.0](https://doi.org/10.5281/zenodo.25001913) |
| SWAMPS_v3.2_MidRes (Inundation_Fraction) | 2000–2020 (daily, 19 missing dates) | [25005749](https://doi.org/10.5281/zenodo.25005749) | [1.0.0](https://doi.org/10.5281/zenodo.25005750) |
| MCD43A3_LowRes (Urban_Albedo) | 2001–2020 monthly climatology, timestamps in 2010 | [24990094](https://doi.org/10.5281/zenodo.24990094) | [1.0.0](https://doi.org/10.5281/zenodo.24990095) |
| TRIMS_LowRes (Urban_Surface_Temperature) | 2000–2020 (monthly) | [24989941](https://doi.org/10.5281/zenodo.24989941) | [1.0.0](https://doi.org/10.5281/zenodo.24989942) |
| GCP-Ensemble_LowRes | 2000–2020 | [24817453](https://doi.org/10.5281/zenodo.24817453) | [1.0.1](https://doi.org/10.5281/zenodo.24987658) |
| GLWD_v2.0_LowRes (Rice_Area_Fraction) | 2000–2020 static baseline | [24806465](https://doi.org/10.5281/zenodo.24806465) | [1.0.1](https://doi.org/10.5281/zenodo.24987661) |
| GLWD_v2.0_LowRes (Lake_Fraction and Wetland_Fraction) | 2000–2020 static baseline | [24807337](https://doi.org/10.5281/zenodo.24807337) | [1.0.1](https://doi.org/10.5281/zenodo.24987662) |
| GPCC_LowRes | 1891–2020 | [24827099](https://doi.org/10.5281/zenodo.24827099) | [1.0.1](https://doi.org/10.5281/zenodo.24987664) |
| GRAiCE_LowRes | 1985–2021 | [24806842](https://doi.org/10.5281/zenodo.24806842) | [1.0.1](https://doi.org/10.5281/zenodo.24987774) |
| GRUN_ENSEMBLE_LowRes | July 1901–December 2019 | [24807434](https://doi.org/10.5281/zenodo.24807434) | [1.0.1](https://doi.org/10.5281/zenodo.24987685) |
| Johnson_etal_2022_LowRes | 2003–2015 monthly climatology | [24827304](https://doi.org/10.5281/zenodo.24827304) | [1.0.1](https://doi.org/10.5281/zenodo.24987815) |
| MODIS_LST_LowRes | 2003–2020 | [24825247](https://doi.org/10.5281/zenodo.24825247) | [1.0.1](https://doi.org/10.5281/zenodo.24987687) |
| WAD2M_v2.0_LowRes | 2000–2020 | [24805471](https://doi.org/10.5281/zenodo.24805471) | [1.0.1](https://doi.org/10.5281/zenodo.24987689) |
| globsnow_v3_LowRes | February–May, 1979–2018 | [24827040](https://doi.org/10.5281/zenodo.24827040) | [1.0.1](https://doi.org/10.5281/zenodo.24987690) |
| MIRCA2000_v1.1_LowRes | 1998–2002 monthly baseline | [24792861](https://doi.org/10.5281/zenodo.24792861) | [1.0.1](https://doi.org/10.5281/zenodo.24987693) |
| CRU4.02_LowRes | 1980–2017 | [24979798](https://doi.org/10.5281/zenodo.24979798) | [1.0.0](https://doi.org/10.5281/zenodo.24979799) |
| CRU_TS_4.08_LowRes | 1901–2023 | [24979804](https://doi.org/10.5281/zenodo.24979804) | [1.0.0](https://doi.org/10.5281/zenodo.24979805) |
| ESACCI-BIOMASS-L4_LowRes | 10 epochs during 2007–2022 | [24980141](https://doi.org/10.5281/zenodo.24980141) | [1.0.0](https://doi.org/10.5281/zenodo.24980142) |
| GCP-CLASSIC-GSWP3_LowRes | 2000–2016 | [24805678](https://doi.org/10.5281/zenodo.24805678) | [1.0.1](https://doi.org/10.5281/zenodo.24987453) |
| GIEMS-MC_v1.1_LowRes (components and non-rice totals) | 1992–2020 | [25173802](https://doi.org/10.5281/zenodo.25173802) | [1.0.0](https://doi.org/10.5281/zenodo.25173803) |
| GIEMS-MC_v1.1_LowRes (Wetland_Fraction) | 1992–2020 | [24806923](https://doi.org/10.5281/zenodo.24806923) | [1.0.1](https://doi.org/10.5281/zenodo.24987445) |
| GGMSEUD_LowRes (Total_Irrigation_Amount) | 1971–2010 (monthly) | [24986419](https://doi.org/10.5281/zenodo.24986419) | [1.0.0](https://doi.org/10.5281/zenodo.24986420) |
| GLDAS-2.2_LowRes (Ground_Heat) | February 2003–June 2025 | [24829585](https://doi.org/10.5281/zenodo.24829585) | [1.0.1](https://doi.org/10.5281/zenodo.24987471) |
| HSWUD_v8_MidRes | 1965–2022 | [24826754](https://doi.org/10.5281/zenodo.24826754) | [1.0.1](https://doi.org/10.5281/zenodo.24978847) |
| GRPI_v1.0_LowRes | 2022 | [24787801](https://doi.org/10.5281/zenodo.24787801) | [1.0.1](https://doi.org/10.5281/zenodo.24978848) |
| SMAP_L4_LowRes (Snow_Depth) | 2016–2024 (monthly) | [24987966](https://doi.org/10.5281/zenodo.24987966) | [1.0.0](https://doi.org/10.5281/zenodo.24987967) |
| SMAPL3_LowRes | 2016–2020 | [24787488](https://doi.org/10.5281/zenodo.24787488) | [1.0.1](https://doi.org/10.5281/zenodo.24987957) |
| TEMP_Zhang_etal_2022_LowRes | 2003–2020 | [24980526](https://doi.org/10.5281/zenodo.24980526) | [1.0.0](https://doi.org/10.5281/zenodo.24980527) |
| UpCH4_v0.4_WAD2M_LowRes | 2001–2018 | [24827298](https://doi.org/10.5281/zenodo.24827298) | [1.0.1](https://doi.org/10.5281/zenodo.24978849) |
| UpCH4_v0.4_GIEMS2_LowRes (Wetland_Methane_Emission) | 2001–2015 (monthly, 0.25°) | [25078845](https://doi.org/10.5281/zenodo.25078845) | [1.0.0](https://doi.org/10.5281/zenodo.25078846) |

For AH4GUC, use a separate reference subdirectory for the online archive
when the local copy uses a calendar-month time axis. The released file uses
CF days for its 2010 monthly climatology.

CLASS v1.1 provides monthly downward soil heat flux under the
[CC BY-NC-SA 4.0 licence](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The CRU TS v4.08 record provides monthly cloud cover, minimum, mean and maximum
near-surface temperature, precipitation rate, and ground frost days under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

For this layout, `openbench-manifest.json` maps canonical evaluation variables
under `files`. Each entry provides `filename`, `size`, `sha256`, and `coverage`
as a pair of inclusive years. A run keeps the exact resolved version and its
checksums for resume.

UpCH4_v0.4_GIEMS2_LowRes uses the GIEMS-2 freshwater wetland area
and UpCH4_v0.4_WAD2M_LowRes uses WAD2M. Both report methane emissions
per total grid-cell area. The wetland fraction is already included.

The [GCP model file list](docs/manual/gcp-models-zenodo.md) includes the
download metadata for 21 additional model and forcing combinations.

### GIEMS-MC v1.1 monthly references

Choose GIEMS-MC_v1.1_LowRes for the 0.25° monthly grids from January 1992
through December 2020. Each evaluation uses a separate NetCDF file.

| Evaluation | Definition |
| --- | --- |
| Inundated_and_Saturated_Wetland_Fraction | Inundated and saturated wetlands only |
| Wetland_Fraction | Wetlands including additional peatlands, from the original OpenBench wetland release |
| Permanent_Water_Fraction | Six open-water classes, repeated from a static map |
| Rice_Area_Fraction | Irrigated and rainfed rice, repeated from a 12-month climatology |
| Inundation_Fraction | Inundated and saturated wetlands plus permanent open water |
| Inundation_Area | The same total multiplied by cell area in m² on a sphere of radius 6,371 km |

The two totals exclude rice and additional peatlands. Ocean, snow and urban
flags in the wetland field make the corresponding totals missing. Valid zeros
are retained. For rice, sums above one are missing at two cells in July through
October each year. Static water and seasonal rice maps contain no year-to-year
variation. Use compatible model output and avoid temporal correlation scores
for constant fields.

GIEMS_MC_LowRes retains the legacy diagnostic sum including rice, which can
exceed one. GIEMS_v2_LowRes has a different definition of surface water.
Credit [Bernard et al. (2025)](https://doi.org/10.5194/essd-17-2985-2025)
and the [source data](https://doi.org/10.5281/zenodo.16530038) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and identify the
OpenBench processing and any further changes.

## Model Profiles

```bash
openbench model list            # list built-in and locally registered profiles
openbench model show CoLM2024   # variable mappings for a profile
```

Example `openbench model list` output:

```
Name                 Type   Res      Variables Complete
────────────────────────────────────────────────────────────────────
BCC_AVIM             grid   ?        69        ⚠ 40
CABLE                grid   ?        38        ✓
CLM5                 grid   1.25°    75        ⚠ 14
CaMa                 grid   0.25°    9         ✓
CaMaFlood            grid   ?        9         ✓
CoLM                 grid   0.5°     73        ✓
CoLM2024             grid   0.5°     73        ✓
...
Total: 27 model profiles
```

When `simulation.<name>.model` matches a known profile, variable file-name
patterns and unit conversions are applied automatically. Fields in the
simulation entry override the profile.

## Output Structure

```
output/<project_name>/
├── config.yaml          # the fully-resolved config actually used
├── run.log              # complete run log
├── data/                # preprocessed (regridded, clipped) sim/ref NetCDF
├── metrics/             # per-(var,sim,ref) metrics — grid: NetCDF, station: CSV
├── scores/              # per-(var,sim,ref) normalized scores
├── figures/             # per-pair visualizations (PNG)
├── comparisons/         # cross-model figures + group-by results (if enabled)
├── statistics/          # statistical analyses (if enabled)
├── reports/
│   ├── evaluation_report.html             # figures linked from reports/figures/
│   ├── evaluation_report_standalone.html  # optional single-file copy
│   └── figures/
└── .openbench_cache.json # incremental cache index
```

Grid evaluations write one NetCDF per metric
(`<var>_ref_<R>_sim_<S>_<metric>.nc`, dims `(lat, lon)` or `(time, lat, lon)`);
station evaluations write an aggregated CSV
(`<var>_stn_<R>_<S>_evaluations.csv`, one row per station). Read either directly
with `xarray` / `pandas` for downstream analysis.

## Performance Tuning

For high-resolution grids or many simulation files, tune IO and Dask in
`openbench.yaml`:

```yaml
project:
  num_cores: 16

  io:
    # true enables zlib for numeric NetCDF outputs; level 1 is the fast default.
    netcdf_compression: true
    netcdf_compression_level: 1

    # auto/null: use the resource planner; 0: disable; N: force N files per batch.
    mfdataset_batch_size: auto
    mfdataset_auto_batch_min_files: 200
    mfdataset_auto_batch_min_size_mb: 1024
    mfdataset_auto_batch_max_size: 100
    mfdataset_auto_batch_memory_fraction: 0.25

  dask:
    enabled: true
    n_workers: 4
    threads_per_worker: 1
    processes: true
    memory_limit: auto
```

Environment variables override YAML and take precedence, which is useful for
temporary benchmarking:

```bash
OPENBENCH_NETCDF_COMPRESSION=1 OPENBENCH_NETCDF_COMP_LEVEL=1 \
OPENBENCH_MFDATASET_BATCH_SIZE=50 \
OPENBENCH_DASK=1 OPENBENCH_DASK_N_WORKERS=4 \
openbench run openbench.yaml --force
```

For repeatable measurements, run the same config from a clean output directory
and keep the resolved config, run log, and environment metadata with the output:

```bash
openbench run openbench.yaml --force --dump-config
```

## Migrating from Earlier Versions

```bash
# Convert an existing JSON config
openbench migrate old_config.json -o openbench.yaml

# Convert a Fortran NML config (requires the [migration] extra)
openbench migrate main.nml -o openbench.yaml
```

The v3.0 migration path is designed to preserve the intended evaluation setup
while making defaults and generated YAML explicit. For publication comparisons,
archive the resolved `config.yaml` and rerun a small overlap case before mixing
old and new result sets.

## Requirements

- Python 3.10 or newer
- Core dependencies: xarray, numpy, scipy, pandas, netCDF4, matplotlib,
  cartopy, dask, joblib, PyYAML, Jinja2, click, tqdm, packaging
- Optional extras: `gui` (PySide6, psutil, and remote SSH dependencies), `remote` (paramiko)
- See [`pyproject.toml`](pyproject.toml) for the full pinned dependency list

## Citation

If you use OpenBench in scientific work, please cite:

> Wei, Z., Xu, Q., Bai, F., Xu, X., Wei, Z., Dong, W., Liang, H., Wei, N., Lu, X., Li, L., Zhang, S., Yuan, H., Liu, L., and Dai, Y.: OpenBench: a land model evaluation system, Geosci. Model Dev., 18, 6517–6540, <https://doi.org/10.5194/gmd-18-6517-2025>, 2025.

```bibtex
@article{wei2025openbench,
  author  = {Wei, Z. and Xu, Q. and Bai, F. and Xu, X. and Wei, Z. and Dong, W.
             and Liang, H. and Wei, N. and Lu, X. and Li, L. and Zhang, S.
             and Yuan, H. and Liu, L. and Dai, Y.},
  title   = {{OpenBench}: a land model evaluation system},
  journal = {Geoscientific Model Development},
  volume  = {18},
  pages   = {6517--6540},
  year    = {2025},
  doi     = {10.5194/gmd-18-6517-2025}
}
```

## Links

- Source: <https://github.com/CoLM-SYSU/OpenBench>
- PyPI: <https://pypi.org/project/colm-openbench/>
- User's Guide (PDF): [English](https://github.com/CoLM-SYSU/OpenBench/blob/main/docs/manual/OpenBench_UsersGuide_EN.pdf) · [中文](https://github.com/CoLM-SYSU/OpenBench/blob/main/docs/manual/OpenBench_UsersGuide.pdf)
- Issues: <https://github.com/CoLM-SYSU/OpenBench/issues>

## License

OpenBench source code is MIT licensed. See [LICENSE](LICENSE) for details.
Bundled third-party colormap resources keep their upstream terms: the vendored
`cmaps` code is GPL-3.0-only, and the NCL color tables are covered by the
included NCL source license file.
