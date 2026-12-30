"""Translate legacy station groups to their individual file products."""

from __future__ import annotations

import logging
from pathlib import Path, PureWindowsPath

from openbench.util.names import canonical_variable_name, normalize_name

from .schema import StationMatchingConfig

logger = logging.getLogger(__name__)

# Frozen aliases for configurations saved before references were keyed by file.
_PREFIX = "OBRefGen_"
_SWE = "OpenBench_Snow_Water_Equivalent_Daily"
# SnowWE 0.2.0 retains the full clock in its distribution, including seven empty years.
STATION_FIRST_VALID_YEAR = {f"{_SWE}_dist.nc": 1935}
_GROUPS = {
    "GEBA_inferred_heat_monthly": {
        var: f"OpenBench_{var}_Monthly_GEBA_Inferred" for var in ("Sensible_Heat", "Latent_Heat", "Ground_Heat")
    },
    "CMA_SURF_daily": {
        var: f"OpenBench_{var}_Daily_CMA_SURF"
        for var in (
            "Diurnal_Max_Temperature",
            "Diurnal_Min_Temperature",
            "Precipitation",
            "Surface_Air_Temperature",
            "Surface_Pressure",
            "Surface_Relative_Humidity",
            "Surface_Soil_Temperature",
            "Surface_Wind_Speed",
        )
    },
    "ReaLSAT_monthly": {"Lake_Water_Area": "OpenBench_LakeArea_Monthly"},
    "G_REALM_daily": {"Lake_Water_Level": "OpenBench_LakeLevel_Daily"},
    "WSE_EGM2008_daily": {"Water_Surface_Elevation": "OpenBench_Water_Surface_Elevation_Daily"},
    "SAPFLUXNET_hourly": {"Canopy_Transpiration": "OpenBench_Transpiration_Hourly"},
    "SAPFLUXNET_daily": {"Canopy_Transpiration": "OpenBench_Transpiration_Daily"},
    "BEFED_daily": {"Evapotranspiration": "OpenBench_Evapotranspiration_Daily"},
    "Filled_LE_daily": {
        "Ground_Heat": "OpenBench_Ground_Heat_Daily",
        "Latent_Heat": "OpenBench_Latent_Heat_Daily",
        "Net_Radiation": "OpenBench_Net_Radiation_Daily",
    },
    "Yuan2011_8day": {"Leaf_Area_Index": "OpenBench_Leaf_Area_Index_8day"},
    "Yuan2011_monthly": {"Leaf_Area_Index": "OpenBench_Leaf_Area_Index_Monthly"},
    "GEBA_monthly": {
        "Net_Radiation": "OpenBench_Net_Radiation_Monthly",
        "Surface_Downward_LW_Radiation": "OpenBench_Surface_Downward_LW_Radiation_Monthly",
        "Surface_Downward_SW_Radiation": "OpenBench_Surface_Downward_SW_Radiation_Monthly",
        "Surface_Net_LW_Radiation": "OpenBench_Surface_Net_LW_Radiation_Monthly",
        "Surface_Upward_LW_Radiation": "OpenBench_Surface_Upward_LW_Radiation_Monthly",
    },
    "USGS_WTD_daily": {"Water_Table_Depth": "OpenBench_Water_Table_Depth_Daily"},
    "USGS_WTD_monthly": {"Water_Table_Depth": "OpenBench_Water_Table_Depth_Monthly"},
    "FLUXNET_CH4_ANN_monthly": {
        "Wetland_Methane_Emission": "OpenBench_Wetland_Methane_Emission_Monthly",
        "Methane": "OpenBench_Wetland_Methane_Emission_Monthly",
    },
    "Urban_PLUMBER_30min": {
        "Precipitation": "OpenBench_Precipitation_30min",
        "Sensible_Heat": "OpenBench_Sensible_Heat_30min",
        "Surface_Air_Temperature": "OpenBench_Surface_Air_Temperature_30min",
        "Surface_Downward_LW_Radiation": "OpenBench_Surface_Downward_LW_Radiation_30min",
        "Surface_Downward_SW_Radiation": "OpenBench_Surface_Downward_SW_Radiation_30min",
        "Surface_Pressure": "OpenBench_Surface_Pressure_30min",
        "Surface_Specific_Humidity": "OpenBench_Surface_Specific_Humidity_30min",
        "Surface_Upward_LW_Radiation": "OpenBench_Surface_Upward_LW_Radiation_30min",
        "Surface_Upward_SW_Radiation": "OpenBench_Surface_Upward_SW_Radiation_30min",
        "Surface_Wind_Speed": "OpenBench_Surface_Wind_Speed_30min",
        "Urban_Latent_Heat_Flux": "OpenBench_Urban_Latent_Heat_Flux_30min",
    },
    "Urban_PLUMBER_hourly": {
        "Precipitation": "OpenBench_Precipitation_Hourly_Urban_PLUMBER",
        "Sensible_Heat": "OpenBench_Sensible_Heat_Hourly_Urban_PLUMBER",
        "Snowfall": "OpenBench_Snowfall_Hourly",
        "Surface_Air_Temperature": "OpenBench_Surface_Air_Temperature_Hourly_Urban_PLUMBER",
        "Surface_Downward_LW_Radiation": "OpenBench_Surface_Downward_LW_Radiation_Hourly_Urban_PLUMBER",
        "Surface_Downward_SW_Radiation": "OpenBench_Surface_Downward_SW_Radiation_Hourly_Urban_PLUMBER",
        "Surface_Pressure": "OpenBench_Surface_Pressure_Hourly_Urban_PLUMBER",
        "Surface_Specific_Humidity": "OpenBench_Surface_Specific_Humidity_Hourly_Urban_PLUMBER",
        "Surface_Upward_LW_Radiation": "OpenBench_Surface_Upward_LW_Radiation_Hourly_Urban_PLUMBER",
        "Surface_Upward_SW_Radiation": "OpenBench_Surface_Upward_SW_Radiation_Hourly_Urban_PLUMBER",
        "Surface_Wind_Speed": "OpenBench_Surface_Wind_Speed_Hourly_Urban_PLUMBER",
        "Urban_Latent_Heat_Flux": "OpenBench_Urban_Latent_Heat_Flux_Hourly",
    },
    "Urban_PLUMBER_daily": {
        "Precipitation": "OpenBench_Precipitation_Daily",
        "Sensible_Heat": "OpenBench_Sensible_Heat_Daily",
        "Snowfall": "OpenBench_Snowfall_Daily",
        "Surface_Air_Temperature": "OpenBench_Surface_Air_Temperature_Daily",
        "Surface_Downward_LW_Radiation": "OpenBench_Surface_Downward_LW_Radiation_Daily",
        "Surface_Downward_SW_Radiation": "OpenBench_Surface_Downward_SW_Radiation_Daily",
        "Surface_Pressure": "OpenBench_Surface_Pressure_Daily",
        "Surface_Specific_Humidity": "OpenBench_Surface_Specific_Humidity_Daily",
        "Surface_Upward_LW_Radiation": "OpenBench_Surface_Upward_LW_Radiation_Daily",
        "Surface_Upward_SW_Radiation": "OpenBench_Surface_Upward_SW_Radiation_Daily",
        "Surface_Wind_Speed": "OpenBench_Surface_Wind_Speed_Daily",
        "Urban_Latent_Heat_Flux": "OpenBench_Urban_Latent_Heat_Flux_Daily",
    },
    "SWE_daily": {"Snow_Water_Equivalent": _SWE},
    "C3S_2011_hourly": {
        "Sea_Level_Pressure": "OpenBench_Sea_Level_Pressure_Hourly",
        "Surface_Air_Temperature": "OpenBench_Surface_Air_Temperature_Hourly_C3S_2011",
        "Surface_Dew_Point_Temperature": "OpenBench_Surface_Dew_Point_Temperature_Hourly",
        "Surface_Pressure": "OpenBench_Surface_Pressure_Hourly_C3S_2011",
        "Surface_Wind_Speed": "OpenBench_Surface_Wind_Speed_Hourly_C3S_2011",
    },
    "FLUX_hourly": {
        "Ecosystem_Respiration": "OpenBench_Ecosystem_Respiration_Hourly",
        "Gross_Primary_Productivity": "OpenBench_Gross_Primary_Productivity_Hourly",
        "Ground_Heat": "OpenBench_Ground_Heat_Hourly",
        "Latent_Heat": "OpenBench_Latent_Heat_Hourly",
        "Leaf_Area_Index": "OpenBench_Leaf_Area_Index_Hourly",
        "Net_Ecosystem_Exchange": "OpenBench_Net_Ecosystem_Exchange_Hourly",
        "Net_Radiation": "OpenBench_Net_Radiation_Hourly",
        "Precipitation": "OpenBench_Precipitation_Hourly_FLUX",
        "Sensible_Heat": "OpenBench_Sensible_Heat_Hourly_FLUX",
        "Surface_Air_Temperature": "OpenBench_Surface_Air_Temperature_Hourly_FLUX",
        "Surface_Downward_LW_Radiation": "OpenBench_Surface_Downward_LW_Radiation_Hourly_FLUX",
        "Surface_Downward_SW_Radiation": "OpenBench_Surface_Downward_SW_Radiation_Hourly_FLUX",
        "Surface_Friction_Velocity": "OpenBench_Surface_Friction_Velocity_Hourly",
        "Surface_Pressure": "OpenBench_Surface_Pressure_Hourly_FLUX",
        "Surface_Relative_Humidity": "OpenBench_Surface_Relative_Humidity_Hourly",
        "Surface_Soil_Moisture": "OpenBench_Surface_Soil_Moisture_Hourly",
        "Surface_Soil_Temperature": "OpenBench_Surface_Soil_Temperature_Hourly",
        "Surface_Specific_Humidity": "OpenBench_Surface_Specific_Humidity_Hourly_FLUX",
        "Surface_Upward_LW_Radiation": "OpenBench_Surface_Upward_LW_Radiation_Hourly_FLUX",
        "Surface_Upward_SW_Radiation": "OpenBench_Surface_Upward_SW_Radiation_Hourly_FLUX",
        "Surface_Wind_Speed": "OpenBench_Surface_Wind_Speed_Hourly_FLUX",
        "Vapor_Pressure_Deficit": "OpenBench_Vapor_Pressure_Deficit_Hourly",
    },
    "FLUX_30min": {
        "Ecosystem_Respiration": "OpenBench_Ecosystem_Respiration_Native",
        "Gross_Primary_Productivity": "OpenBench_Gross_Primary_Productivity_Native",
        "Ground_Heat": "OpenBench_Ground_Heat_Native",
        "Latent_Heat": "OpenBench_Latent_Heat_Native",
        "Leaf_Area_Index": "OpenBench_Leaf_Area_Index_Native",
        "Net_Ecosystem_Exchange": "OpenBench_Net_Ecosystem_Exchange_Native",
        "Net_Radiation": "OpenBench_Net_Radiation_Native",
        "Precipitation": "OpenBench_Precipitation_Native",
        "Sensible_Heat": "OpenBench_Sensible_Heat_Native",
        "Snow_Depth": "OpenBench_Snow_Depth_Native",
        "Surface_Air_Temperature": "OpenBench_Surface_Air_Temperature_Native",
        "Surface_Downward_LW_Radiation": "OpenBench_Surface_Downward_LW_Radiation_Native",
        "Surface_Downward_SW_Radiation": "OpenBench_Surface_Downward_SW_Radiation_Native",
        "Surface_Friction_Velocity": "OpenBench_Surface_Friction_Velocity_Native",
        "Surface_Pressure": "OpenBench_Surface_Pressure_Native",
        "Surface_Relative_Humidity": "OpenBench_Surface_Relative_Humidity_Native",
        "Surface_Soil_Moisture": "OpenBench_Surface_Soil_Moisture_Native",
        "Surface_Soil_Temperature": "OpenBench_Surface_Soil_Temperature_Native",
        "Surface_Specific_Humidity": "OpenBench_Surface_Specific_Humidity_Native",
        "Surface_Upward_LW_Radiation": "OpenBench_Surface_Upward_LW_Radiation_Native",
        "Surface_Upward_SW_Radiation": "OpenBench_Surface_Upward_SW_Radiation_Native",
        "Surface_Wind_Speed": "OpenBench_Surface_Wind_Speed_Native",
        "Vapor_Pressure_Deficit": "OpenBench_Vapor_Pressure_Deficit_Native",
        "Wetland_Methane_Emission": "OpenBench_Wetland_Methane_Emission_Native",
    },
    "CEMADEN_daily": {"Surface_Soil_Moisture": "OpenBench_Surface_Soil_Moisture_Daily_CEMADEN"},
    "ISMN_Root_daily": {"Root_Zone_Soil_Moisture": "OpenBench_Root_Zone_Soil_Moisture_Daily"},
    "ISMN_Surface_daily": {"Surface_Soil_Moisture": "OpenBench_Surface_Soil_Moisture_Daily_ISMN"},
    "SONTE_daily": {"Surface_Soil_Moisture": "OpenBench_Surface_Soil_Moisture_Daily_SONTE"},
}
_LOOKUP = {(_PREFIX + group).casefold(): fields for group, fields in _GROUPS.items()}
_LEGACY_CSV = {}
for _group, _fields in _GROUPS.items():
    for _variable, _target in _fields.items():
        _suffix = {
            "Lake_Water_Area": "LakeArea",
            "Lake_Water_Level": "LakeLevel",
            "Canopy_Transpiration": "Transpiration",
            "Methane": "Wetland_Methane_Emission",
        }.get(_variable, _variable)
        _LEGACY_CSV[_target + "_full.csv"] = f"{_PREFIX}{_group}_{_suffix}.csv"


def station_products(name: str) -> dict[str, str]:
    return _LOOKUP.get(name.casefold(), {}) if isinstance(name, str) else {}


def canonical_station_name(name: str, variable: str | None = None) -> str:
    products = station_products(name)
    if not products:
        return name
    if len(set(products.values())) == 1:
        return next(iter(products.values()))
    if variable:
        wanted = canonical_variable_name(variable).casefold()
        return next((v for k, v in products.items() if k.casefold() == wanted), name)
    return name


def group_products(group: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_GROUPS[group].values()))


URBAN_PRODUCTS = {
    f"Urban-PLUMBER_{label}": {
        f"UrbanFlux_{label}": f"OpenBench_UrbanFlux_{label}",
        **{
            old: old.removesuffix("_Urban_PLUMBER") + "_full"
            for old in group_products(f"Urban_PLUMBER_{label.lower()}")
        },
    }
    for label in ("30min", "Hourly", "Daily")
}


_SEDIMENT = {"OpenBench_Sediment_Daily", "OpenBench_Sediment_Monthly", "OpenBench_Sediment_Annual"}
_RESOPS_FIELDS = {
    "OpenBench_ResOpsUS_Inflow_Daily": "Dam_Inflow",
    "OpenBench_ResOpsUS_Outflow_Daily": "Dam_Outflow",
    "OpenBench_ResOpsUS_Storage_Daily": "Dam_Water_Storage",
}


def station_product_filenames(prefix: str, suffix: str = "") -> tuple[str, ...]:
    """Keep an explicitly selected distribution pinned to its own station set."""
    filename = f"{prefix}{suffix or ''}.nc"
    if prefix == f"{_SWE}_full" and not suffix:
        return filename, f"{_SWE}_dist.nc"
    return (filename,)


def station_product_path(directory, prefix: str, suffix: str = "") -> Path:
    """Resolve a merged product locally, retaining the expected path if absent."""
    filenames = station_product_filenames(prefix, suffix)
    primary = Path(directory) / filenames[0]
    if len(filenames) > 1 and not primary.is_file():
        fallback = Path(directory) / filenames[1]
        if fallback.is_file():
            return fallback
    return primary


def station_download_names(filename: str | None) -> tuple[str, ...]:
    """Sediment 0.3.0 receipts name the original full file, 0.4.0 publishes only dist."""
    if not filename:
        return ()
    name = filename.removesuffix("_full.nc")
    if name != filename and name in _SEDIMENT:
        return filename, f"{name}_dist.nc"
    return (filename,)


def station_distribution_filename(ref_ds, mapping) -> str | None:
    """A downloadable station reference must read exactly one published file."""
    match = getattr(ref_ds, "station_matching", None)
    name = getattr(ref_ds, "name", None)
    filename = getattr(match, "dataset_file", None)
    sediment = name in _SEDIMENT
    if match is None and name in {"FLUXNET_PLUMBER2", "PLUMBER2S"}:
        filename = f"OpenBench_{name}_Hourly_full.nc"
    elif match is None and name in URBAN_PRODUCTS:
        filename = f"{name}.nc"
    elif name == _SWE:
        if (
            match is not None
            or getattr(mapping, "varname", None) != "Snow_Water_Equivalent"
            or mapping.suffix
            or mapping.prefix not in (f"{_SWE}_full", f"{_SWE}_dist")
        ):
            return None
        filename = f"{mapping.prefix}.nc"
    elif name == "Transpiration_GLEAM_hybird":
        if match is not None or getattr(mapping, "varname", None) != "et":
            return None
        filename = "gleam_history_T_daily.nc"
    elif sediment:
        expected = StationMatchingConfig(dataset_file=f"{name}_full.nc", area_var="upstream_area")
        if match != expected or getattr(mapping, "varname", None) not in {"discharge", "ssc", "ssl"}:
            return None
    elif name in _RESOPS_FIELDS:
        field = _RESOPS_FIELDS[name]
        expected = StationMatchingConfig(
            dataset_file="OpenBench_ResOpsUS_Daily_full.nc",
            station_id_var="station_id",
            area_var="upstream_area",
            discharge_var=field,
        )
        if match != expected or getattr(mapping, "varname", None) != field:
            return None
    elif name == "USGS_PR_Hourly":
        expected = StationMatchingConfig(method="direct", dataset_file="USGS_PR_Hourly.nc", area_var="")
        if match != expected or getattr(mapping, "varname", None) != "discharge":
            return None
    elif not isinstance(filename, str) or not filename.endswith("_dist.nc") or "/" in filename or "\\" in filename:
        return None
    if (
        getattr(ref_ds, "data_type", None) == "stn"
        and mapping is not None
        and not (
            mapping.sub_dir
            or mapping.prefix_fallback
            or mapping.fulllist
            or getattr(ref_ds, "fulllist", None)
            or mapping.compute
        )
        and (
            not (mapping.prefix or mapping.suffix)
            if sediment
            else filename == f"{mapping.prefix}{mapping.suffix or ''}.nc"
        )
    ):
        return f"{_SWE}_dist.nc" if name == _SWE else filename
    return None


# Exact names of merged products that do not end in _full.
_MERGED_STEMS = {
    f"{_SWE}_dist",
    *URBAN_PRODUCTS,
    "gleam_history_T_daily",
    "OpenBench_LAI_8day_Yuan2011",
    "OpenBench_LAI_monthly_Yuan2011",
    "OpenBench_LAKE_daily_GLAST_LakeSurfaceWaterTemperature",
    "OpenBench_LAKE_mixed_G-REALM_LakeLevel",
    "OpenBench_LAKE_monthly_ReaLSAT_LakeArea",
    "OpenBench_NPP_Rodai2025",
    "OpenBench_Transpiration_Benchmark_Daily",
    "OpenBench_Transpiration_Daily_redist",
    "OpenBench_UrbanFlux_30min",
    "OpenBench_UrbanFlux_Daily",
    "OpenBench_UrbanFlux_Hourly",
}


def is_station_product(name: str, prefix: str | None = None) -> bool:
    """A standard merged reference, including products registered by the user."""
    return f"{name}_full.csv" in _LEGACY_CSV or bool(
        prefix and (prefix in _MERGED_STEMS or (prefix.startswith("OpenBench_") and prefix.endswith("_full")))
    )


def _without_generated_list(name, mapping):
    """Retire only the two shipped list paths, preserving custom station selections."""
    if not isinstance(mapping, dict) or not isinstance(mapping.get("fulllist"), str):
        return mapping
    path = PureWindowsPath(mapping["fulllist"])
    csv = name + "_full.csv"
    if path.parent.name != "openbench_station_new" or path.name not in (csv, _LEGACY_CSV.get(csv)):
        return mapping
    return {k: v for k, v in mapping.items() if k != "fulllist"}


def canonical_station_overlays(catalog: dict, *, rename_lists: bool = True, strict: bool = True) -> dict:
    """Split old multi-file overrides without changing unrelated user-defined sources."""
    out = {}
    out_norm: set[str] = set()
    catalog_norm = {normalize_name(k) for k in catalog}
    items = catalog.items() if strict else sorted(catalog.items(), key=lambda item: bool(station_products(item[0])))
    for name, raw in items:
        products = station_products(name)
        if not products or not isinstance(raw, dict):
            if name in out:
                if strict:
                    raise ValueError(f"Duplicate station product {name}")
                logger.warning("Ignoring duplicate station product %r", name)
                continue
            if rename_lists and is_station_product(name) and isinstance(raw, dict):
                raw = _without_generated_list(name, raw)
                if isinstance(raw.get("variables"), dict):
                    raw = dict(
                        raw, variables={k: _without_generated_list(name, v) for k, v in raw["variables"].items()}
                    )
            out[name] = raw
            out_norm.add(normalize_name(name))
            continue
        raw_variables = raw.get("variables") or {}
        variables = raw_variables
        unknown = [v for v in variables if canonical_station_name(name, v) == name]
        if unknown:
            if strict:
                raise ValueError(f"Unknown variable in legacy station group {name}")
            for var in unknown:
                logger.warning("Skipping unknown variable %r in legacy station group %s", var, name)
            variables = {k: val for k, val in variables.items() if canonical_station_name(name, k) != name}
            if raw_variables and not variables:
                continue
        for target in dict.fromkeys(products.values()):
            target_norm = normalize_name(target)
            if target_norm in out_norm or (strict and target_norm in catalog_norm):
                if strict:
                    raise ValueError(f"Duplicate station product {target}")
                logger.warning("Ignoring duplicate legacy station overlay %r for %r", name, target)
                continue
            entry = dict(raw)
            if "name" in entry:
                entry["name"] = target
            if variables:
                selected = {}
                for var, mapping in variables.items():
                    if canonical_station_name(name, var) != target:
                        continue
                    selected[var] = _without_generated_list(target, mapping) if rename_lists else mapping
                if not selected:
                    continue
                entry["variables"] = selected
                if "scan" in entry and isinstance(entry["scan"], dict):
                    globs = [m["prefix"] + ".nc" for m in selected.values() if isinstance(m, dict) and m.get("prefix")]
                    if globs:
                        entry["scan"] = dict(entry["scan"], file_glob=sorted(set(globs)))
            out[target] = entry
            out_norm.add(target_norm)
    return out
