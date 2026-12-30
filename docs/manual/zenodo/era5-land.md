# ERA5-Land on Zenodo

Select the record for the evaluation variable and matching OpenBench dataset ID.
Each manifest pins the published record ID, size and SHA-256 for every annual
NetCDF file. OpenBench downloads only the missing years in the evaluation period.

Set `reference.zenodo: auto` to use the bundled Concept DOI for each requested
variable. To pin a published version with one of the YAML manifests in the
tables below, download the YAML next to the project configuration and include it
under the corresponding dataset ID. Use the `variables` mapping under that
dataset ID to choose a Concept DOI for each of several variables explicitly.

ERA5LAND_LowRes defaults to 0.25° for monthly files and uses 0.5° for scalar
wind speed. All 21 monthly bindings can use `reference.zenodo: auto`.
OpenBench only selects a bundled DOI when its grid matches the effective
reference configuration. The daily MidRes records use the 0.25° default.
Use the cadence and grid in the table when interpreting legacy filenames.

This configuration fetches the missing monthly surface net shortwave radiation
files for the requested evaluation years.

```yaml
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Surface_Net_SW_Radiation: ERA5LAND_LowRes
  zenodo: auto
```

## Follow new versions through a Concept DOI

### Check for corrected years

With automatic downloads enabled, run **openbench check --zenodo-updates openbench.yaml**
to compare the selected download receipts with current Zenodo manifests.
This reads metadata only for the comparison. Ordinary checks still prefer
local files. A new DOI alone does not mean the requested data changed.

The 1.0.2 releases of [daily runoff](https://doi.org/10.5281/zenodo.25715384)
and [monthly runoff](https://doi.org/10.5281/zenodo.25715387) revised 2000,
2002–2008 and 2010–2017. The 2001 files are unchanged. Monthly runoff is
the mean daily depth for that month. The 1.0.2 releases of
[daily albedo](https://doi.org/10.5281/zenodo.25705824) and
[monthly albedo](https://doi.org/10.5281/zenodo.25705825) revised all years
from 1979 through 2020. For a fresh evaluation with corrected inputs, use
a separate reference directory. Keep the previous directory for reproducibility.

### Select a publication

For annual records that include `openbench-manifest.json`, configure the stable
Zenodo Concept DOI under the matching dataset and variable. Check, dry-run, and
evaluation resolve the latest public version. Evaluation uses the selected
version for the full run. It downloads only missing annual files for the
requested project years and verifies the size and SHA-256 of both downloaded
and pre-existing inputs. If a new release changes a local file, use a separate
reference directory to keep both copies. Explicit reference year overrides
continue to apply.

These ERA5-Land LowRes series support Concept DOI lookup.

| Evaluation variable | Grid | Concept DOI | First version with a manifest |
| --- | --- | --- | --- |
| Diurnal_Max_Temperature | 0.25° | [24837632](https://doi.org/10.5281/zenodo.24837632) | [1.0.1](https://doi.org/10.5281/zenodo.24973819) |
| Diurnal_Min_Temperature | 0.25° | [24837674](https://doi.org/10.5281/zenodo.24837674) | [1.0.1](https://doi.org/10.5281/zenodo.24973818) |
| Latent_Heat | 0.25° | [24829213](https://doi.org/10.5281/zenodo.24829213) | [1.0.1](https://doi.org/10.5281/zenodo.24973820) |
| Net_Radiation | 0.25° | [24909888](https://doi.org/10.5281/zenodo.24909888) | [1.0.0](https://doi.org/10.5281/zenodo.24909889) |
| Precipitation | 0.25° | [24840956](https://doi.org/10.5281/zenodo.24840956) | [1.0.1](https://doi.org/10.5281/zenodo.24972792) |
| Sensible_Heat | 0.25° | [24836539](https://doi.org/10.5281/zenodo.24836539) | [1.0.1](https://doi.org/10.5281/zenodo.24973821) |
| Surface_Air_Temperature | 0.25° | [24837286](https://doi.org/10.5281/zenodo.24837286) | [1.0.1](https://doi.org/10.5281/zenodo.24973453) |
| Surface_Albedo | 0.25° | [24828832](https://doi.org/10.5281/zenodo.24828832) | [1.0.1](https://doi.org/10.5281/zenodo.24973824) |
| Surface_Downward_LW_Radiation | 0.25° | [24839038](https://doi.org/10.5281/zenodo.24839038) | [1.0.1](https://doi.org/10.5281/zenodo.24973292) |
| Surface_Downward_SW_Radiation | 0.25° | [24837035](https://doi.org/10.5281/zenodo.24837035) | [1.0.1](https://doi.org/10.5281/zenodo.24973293) |
| Surface_Net_LW_Radiation | 0.25° | [24835383](https://doi.org/10.5281/zenodo.24835383) | [1.0.1](https://doi.org/10.5281/zenodo.24973825) |
| Surface_Net_SW_Radiation | 0.25° | [24829172](https://doi.org/10.5281/zenodo.24829172) | [1.0.1](https://doi.org/10.5281/zenodo.24966291) |
| Surface_Pressure | 0.25° | [24838442](https://doi.org/10.5281/zenodo.24838442) | [1.0.1](https://doi.org/10.5281/zenodo.24973454) |
| Surface_Soil_Moisture | 0.25° | [24840829](https://doi.org/10.5281/zenodo.24840829) | [1.0.1](https://doi.org/10.5281/zenodo.24973826) |
| Surface_Specific_Humidity | 0.25° | [24830457](https://doi.org/10.5281/zenodo.24830457) | [1.0.1](https://doi.org/10.5281/zenodo.24973455) |
| Surface_Upward_LW_Radiation | 0.25° | [24909882](https://doi.org/10.5281/zenodo.24909882) | [1.0.0](https://doi.org/10.5281/zenodo.24909883) |
| Surface_Upward_SW_Radiation | 0.25° | [24909884](https://doi.org/10.5281/zenodo.24909884) | [1.0.0](https://doi.org/10.5281/zenodo.24909885) |
| Surface_Wind_Speed | 0.5° | [24826723](https://doi.org/10.5281/zenodo.24826723) | [1.0.1](https://doi.org/10.5281/zenodo.24973827) |
| Surface_Wind_Speed_U10 | 0.25° | [24840977](https://doi.org/10.5281/zenodo.24840977) | [1.0.1](https://doi.org/10.5281/zenodo.24973833) |
| Surface_Wind_Speed_V10 | 0.25° | [24841558](https://doi.org/10.5281/zenodo.24841558) | [1.0.1](https://doi.org/10.5281/zenodo.24973832) |
| Total_Runoff | 0.25° | [24831432](https://doi.org/10.5281/zenodo.24831432) | [1.0.1](https://doi.org/10.5281/zenodo.24973834) |

This example requests 2020 for precipitation and surface net shortwave radiation.

```yaml
project:
  years: [2020, 2020]
reference:
  data_root: /path/to/Reference/Grid/LowRes
  Precipitation: ERA5LAND_LowRes
  Surface_Net_SW_Radiation: ERA5LAND_LowRes
  zenodo:
    ERA5LAND_LowRes:
      variables:
        Precipitation:
          concept_doi: https://doi.org/10.5281/zenodo.24840956
        Surface_Net_SW_Radiation:
          concept_doi: https://doi.org/10.5281/zenodo.24829172
```

Run `openbench check openbench.yaml` to see the selected DOI and planned
downloads. Keep the evaluation's `run_manifest.json` for reproducibility.
Its `zenodo_references` section records the exact version DOI and its annual
file checksums. `openbench run --resume` uses the saved version for the same
project and selected bindings.

### MidRes daily references

These ERA5-Land MidRes series use daily 0.25° NetCDF files.
Surface_Wind_Speed is the magnitude of the daily-mean 10 m wind vector.

| Evaluation variable | Published years | Concept DOI | First version with a manifest |
| --- | --- | --- | --- |
| Diurnal_Max_Temperature | 1950–2022 | [24848360](https://doi.org/10.5281/zenodo.24848360) | [1.0.1](https://doi.org/10.5281/zenodo.24975042) |
| Diurnal_Min_Temperature | 1950–2022 | [24842719](https://doi.org/10.5281/zenodo.24842719) | [1.0.1](https://doi.org/10.5281/zenodo.24975041) |
| Evapotranspiration | 1970–2022 | [24842575](https://doi.org/10.5281/zenodo.24842575) | [1.0.1](https://doi.org/10.5281/zenodo.24975040) |
| Latent_Heat | 1970–2022 | [24875724](https://doi.org/10.5281/zenodo.24875724) | [1.0.1](https://doi.org/10.5281/zenodo.24975046) |
| Net_Radiation | 1970–2020 | [24910136](https://doi.org/10.5281/zenodo.24910136) | [1.0.0](https://doi.org/10.5281/zenodo.24910137) |
| Precipitation | 1950–2022 | [24841596](https://doi.org/10.5281/zenodo.24841596) | [1.0.1](https://doi.org/10.5281/zenodo.24975045) |
| Sensible_Heat | 1970–2020 | [24842585](https://doi.org/10.5281/zenodo.24842585) | [1.0.1](https://doi.org/10.5281/zenodo.24975074) |
| Soil_Moisture_Lev2 | 1950–2022 | [24848722](https://doi.org/10.5281/zenodo.24848722) | [1.0.1](https://doi.org/10.5281/zenodo.24975077) |
| Surface_Air_Temperature | 1950–2022 | [24842692](https://doi.org/10.5281/zenodo.24842692) | [1.0.1](https://doi.org/10.5281/zenodo.24975082) |
| Surface_Albedo | 1979–2020 | [24841786](https://doi.org/10.5281/zenodo.24841786) | [1.0.1](https://doi.org/10.5281/zenodo.24975073) |
| Surface_Downward_LW_Radiation | 1950–2022 | [24851891](https://doi.org/10.5281/zenodo.24851891) | [1.0.1](https://doi.org/10.5281/zenodo.24975081) |
| Surface_Downward_SW_Radiation | 1950–2022 | [24842573](https://doi.org/10.5281/zenodo.24842573) | [1.0.1](https://doi.org/10.5281/zenodo.24975095) |
| Surface_Net_LW_Radiation | 1970–2020 | [24872836](https://doi.org/10.5281/zenodo.24872836) | [1.0.1](https://doi.org/10.5281/zenodo.24975092) |
| Surface_Net_SW_Radiation | 1970–2020 | [24842149](https://doi.org/10.5281/zenodo.24842149) | [1.0.1](https://doi.org/10.5281/zenodo.24975089) |
| Surface_Pressure | 1950–2022 | [24848578](https://doi.org/10.5281/zenodo.24848578) | [1.0.1](https://doi.org/10.5281/zenodo.24975094) |
| Surface_Soil_Moisture | 1950–2022 | [24852488](https://doi.org/10.5281/zenodo.24852488) | [1.0.1](https://doi.org/10.5281/zenodo.24975093) |
| Surface_Specific_Humidity | 1950–2022 | [24855479](https://doi.org/10.5281/zenodo.24855479) | [1.0.1](https://doi.org/10.5281/zenodo.24975099) |
| Surface_Upward_LW_Radiation | 1979–2020 | [24910132](https://doi.org/10.5281/zenodo.24910132) | [1.0.0](https://doi.org/10.5281/zenodo.24910133) |
| Surface_Upward_SW_Radiation | 1979–2020 | [24910143](https://doi.org/10.5281/zenodo.24910143) | [1.0.0](https://doi.org/10.5281/zenodo.24910144) |
| Surface_Wind_Speed | 1950–2022 | [24913911](https://doi.org/10.5281/zenodo.24913911) | [1.0.0](https://doi.org/10.5281/zenodo.24913912) |
| Surface_Wind_Speed_U10 | 1950–2022 | [24852516](https://doi.org/10.5281/zenodo.24852516) | [1.0.1](https://doi.org/10.5281/zenodo.24975100) |
| Surface_Wind_Speed_V10 | 1950–2022 | [24854246](https://doi.org/10.5281/zenodo.24854246) | [1.0.1](https://doi.org/10.5281/zenodo.24975101) |
| Total_Runoff | 1950–2022 | [24871715](https://doi.org/10.5281/zenodo.24871715) | [1.0.1](https://doi.org/10.5281/zenodo.24975102) |

### Publish an annual update

Run the builder from the root of a Git checkout or an unpacked OpenBench
source distribution with the project dependencies installed.

1. Create a new version of the existing Zenodo record. Keep the existing files
   that still belong in the new release and upload the new annual NetCDF.
2. Generate `openbench-manifest.json` for the complete new version. Reuse
   checksums for unchanged files and pass one `--year` option for each new or
   replaced file. Omit `--from-yaml` and pass every year for a first release.

   ```sh
   python scripts/build_zenodo_manifest.py ERA5LAND_LowRes Surface_Net_SW_Radiation \
     --from-yaml docs/manual/zenodo/era5-land-lowres-surface-net-sw-radiation.yaml \
     --year 2026=/data/ERA5LAND_2026_daymean_surface_net_solar_radiation_1D_0p25.nc \
     > openbench-manifest.json
   ```

3. Upload the JSON file alongside the NetCDF files and publish the version
   with open access. The Concept DOI stays the same. Projects using it see the
   new version on their next fresh run.

## Pin an annual release

These YAML files contain the file names, sizes and checksums needed to
use a specific release, including older releases published before Zenodo
records carried an OpenBench manifest. The Concept DOI tables above list
the first releases that support automatic version discovery.

For ERA5LAND_MidRes Surface_Net_LW_Radiation, the YAML pins
[version 1.0.1](https://doi.org/10.5281/zenodo.24975092). Its 51 annual
files match the names, sizes and checksums in the original YAML for
[version 1.0.0](https://doi.org/10.5281/zenodo.24872839). Existing projects
can keep their original pin.

| Dataset ID | Evaluation variable | Years | Cadence and grid | Pinned version DOI | Annual manifest |
| --- | --- | --- | --- | --- | --- |
| ERA5LAND_LowRes | Diurnal_Max_Temperature | 1950–2022 | Monthly · 0.25° | [24837633](https://doi.org/10.5281/zenodo.24837633) | [YAML](era5-land-lowres-diurnal-max-temperature.yaml) |
| ERA5LAND_LowRes | Diurnal_Min_Temperature | 1950–2022 | Monthly · 0.25° | [24837675](https://doi.org/10.5281/zenodo.24837675) | [YAML](era5-land-lowres-diurnal-min-temperature.yaml) |
| ERA5LAND_LowRes | Latent_Heat | 1980–2022 | Monthly · 0.25° | [24829214](https://doi.org/10.5281/zenodo.24829214) | [YAML](era5-land-latent-heat.yaml) |
| ERA5LAND_LowRes | Precipitation | 1950–2022 | Monthly · 0.25° | [24840957](https://doi.org/10.5281/zenodo.24840957) | [YAML](era5-land-lowres-precipitation.yaml) |
| ERA5LAND_LowRes | Sensible_Heat | 1970–2020 | Monthly · 0.25° | [24836540](https://doi.org/10.5281/zenodo.24836540) | [YAML](era5-land-lowres-sensible-heat.yaml) |
| ERA5LAND_LowRes | Surface_Air_Temperature | 1950–2022 | Monthly · 0.25° | [24837287](https://doi.org/10.5281/zenodo.24837287) | [YAML](era5-land-lowres-surface-air-temperature.yaml) |
| ERA5LAND_LowRes | Surface_Albedo | 1979–2020 | Monthly · 0.25° | [24828833](https://doi.org/10.5281/zenodo.24828833) | [YAML](era5-land-surface-albedo.yaml) |
| ERA5LAND_LowRes | Surface_Downward_LW_Radiation | 1950–2022 | Monthly · 0.25° | [24839039](https://doi.org/10.5281/zenodo.24839039) | [YAML](era5-land-lowres-surface-downward-lw-radiation.yaml) |
| ERA5LAND_LowRes | Surface_Downward_SW_Radiation | 1950–2022 | Monthly · 0.25° | [24837036](https://doi.org/10.5281/zenodo.24837036) | [YAML](era5-land-lowres-surface-downward-sw-radiation.yaml) |
| ERA5LAND_LowRes | Surface_Net_LW_Radiation | 1970–2020 | Monthly · 0.25° | [24835384](https://doi.org/10.5281/zenodo.24835384) | [YAML](era5-land-lowres-surface-net-lw-radiation.yaml) |
| ERA5LAND_LowRes | Surface_Net_SW_Radiation | 1970–2020 | Monthly · 0.25° | [24829173](https://doi.org/10.5281/zenodo.24829173) | [YAML](era5-land-lowres-surface-net-sw-radiation.yaml) |
| ERA5LAND_LowRes | Surface_Pressure | 1950–2022 | Monthly · 0.25° | [24838443](https://doi.org/10.5281/zenodo.24838443) | [YAML](era5-land-lowres-surface-pressure.yaml) |
| ERA5LAND_LowRes | Surface_Soil_Moisture | 1950–2022 | Monthly · 0.25° | [24840830](https://doi.org/10.5281/zenodo.24840830) | [YAML](era5-land-lowres-surface-soil-moisture.yaml) |
| ERA5LAND_LowRes | Surface_Specific_Humidity | 1980–2022 | Monthly · 0.25° | [24830458](https://doi.org/10.5281/zenodo.24830458) | [YAML](era5-land-lowres-surface-specific-humidity.yaml) |
| ERA5LAND_LowRes | Surface_Wind_Speed | 1950–2022 | Monthly · 0.5° | [24826724](https://doi.org/10.5281/zenodo.24826724) | [YAML](era5-land-wind-speed.yaml) |
| ERA5LAND_LowRes | Surface_Wind_Speed_U10 | 1950–2022 | Monthly · 0.25° | [24840978](https://doi.org/10.5281/zenodo.24840978) | [YAML](era5-land-lowres-surface-wind-speed-u10.yaml) |
| ERA5LAND_LowRes | Surface_Wind_Speed_V10 | 1950–2022 | Monthly · 0.25° | [24841559](https://doi.org/10.5281/zenodo.24841559) | [YAML](era5-land-lowres-surface-wind-speed-v10.yaml) |
| ERA5LAND_LowRes | Total_Runoff | 1950–2022 | Monthly · 0.25° | [24831433](https://doi.org/10.5281/zenodo.24831433) | [YAML](era5-land-lowres-total-runoff.yaml) |
| ERA5LAND_MidRes | Diurnal_Max_Temperature | 1950–2022 | Daily · 0.25° | [24848361](https://doi.org/10.5281/zenodo.24848361) | [YAML](era5-land-midres-diurnal-max-temperature.yaml) |
| ERA5LAND_MidRes | Diurnal_Min_Temperature | 1950–2022 | Daily · 0.25° | [24842720](https://doi.org/10.5281/zenodo.24842720) | [YAML](era5-land-midres-diurnal-min-temperature.yaml) |
| ERA5LAND_MidRes | Evapotranspiration | 1970–2022 | Daily · 0.25° | [24842576](https://doi.org/10.5281/zenodo.24842576) | [YAML](era5-land-midres-evapotranspiration.yaml) |
| ERA5LAND_MidRes | Latent_Heat | 1970–2022 | Daily · 0.25° | [24875725](https://doi.org/10.5281/zenodo.24875725) | [YAML](era5-land-midres-latent-heat.yaml) |
| ERA5LAND_MidRes | Precipitation | 1950–2022 | Daily · 0.25° | [24841597](https://doi.org/10.5281/zenodo.24841597) | [YAML](era5-land-midres-precipitation.yaml) |
| ERA5LAND_MidRes | Sensible_Heat | 1970–2020 | Daily · 0.25° | [24842586](https://doi.org/10.5281/zenodo.24842586) | [YAML](era5-land-midres-sensible-heat.yaml) |
| ERA5LAND_MidRes | Soil_Moisture_Lev2 | 1950–2022 | Daily · 0.25° | [24848723](https://doi.org/10.5281/zenodo.24848723) | [YAML](era5-land-midres-soil-moisture-lev2.yaml) |
| ERA5LAND_MidRes | Surface_Air_Temperature | 1950–2022 | Daily · 0.25° | [24842693](https://doi.org/10.5281/zenodo.24842693) | [YAML](era5-land-midres-surface-air-temperature.yaml) |
| ERA5LAND_MidRes | Surface_Albedo | 1979–2020 | Daily · 0.25° | [24841787](https://doi.org/10.5281/zenodo.24841787) | [YAML](era5-land-midres-surface-albedo.yaml) |
| ERA5LAND_MidRes | Surface_Downward_LW_Radiation | 1950–2022 | Daily · 0.25° | [24851892](https://doi.org/10.5281/zenodo.24851892) | [YAML](era5-land-midres-surface-downward-lw-radiation.yaml) |
| ERA5LAND_MidRes | Surface_Downward_SW_Radiation | 1950–2022 | Daily · 0.25° | [24842574](https://doi.org/10.5281/zenodo.24842574) | [YAML](era5-land-midres-surface-downward-sw-radiation.yaml) |
| ERA5LAND_MidRes | Surface_Net_LW_Radiation | 1970–2020 | Daily · 0.25° | [24975092](https://doi.org/10.5281/zenodo.24975092) | [YAML](era5-land-midres-surface-net-lw-radiation.yaml) |
| ERA5LAND_MidRes | Surface_Net_SW_Radiation | 1970–2020 | Daily · 0.25° | [24842150](https://doi.org/10.5281/zenodo.24842150) | [YAML](era5-land-midres-surface-net-sw-radiation.yaml) |
| ERA5LAND_MidRes | Surface_Pressure | 1950–2022 | Daily · 0.25° | [24848579](https://doi.org/10.5281/zenodo.24848579) | [YAML](era5-land-midres-surface-pressure.yaml) |
| ERA5LAND_MidRes | Surface_Soil_Moisture | 1950–2022 | Daily · 0.25° | [24852489](https://doi.org/10.5281/zenodo.24852489) | [YAML](era5-land-midres-surface-soil-moisture.yaml) |
| ERA5LAND_MidRes | Surface_Specific_Humidity | 1950–2022 | Daily · 0.25° | [24855480](https://doi.org/10.5281/zenodo.24855480) | [YAML](era5-land-midres-surface-specific-humidity.yaml) |
| ERA5LAND_MidRes | Surface_Wind_Speed_U10 | 1950–2022 | Daily · 0.25° | [24852517](https://doi.org/10.5281/zenodo.24852517) | [YAML](era5-land-midres-surface-wind-speed-u10.yaml) |
| ERA5LAND_MidRes | Surface_Wind_Speed_V10 | 1950–2022 | Daily · 0.25° | [24854247](https://doi.org/10.5281/zenodo.24854247) | [YAML](era5-land-midres-surface-wind-speed-v10.yaml) |
| ERA5LAND_MidRes | Total_Runoff | 1950–2022 | Daily · 0.25° | [24871716](https://doi.org/10.5281/zenodo.24871716) | [YAML](era5-land-midres-total-runoff.yaml) |
