import logging
import re
import threading


# Module-level cache for case-insensitive unit lookup
# Format: normalized_unit_lowercase -> (base_unit, conversion_func or None)
_UNIT_LOOKUP_CACHE = None
_UNIT_CACHE_LOCK = threading.Lock()
_FILE_UNIT_WARNINGS = set()


SECONDS_PER_DAY = 86400.0
LATENT_HEAT_VAPORIZATION_J_KG = 2.5e6

# Spellings of W m-2 that the unit table resolves to the "w m-2" base.
ENERGY_FLUX_UNITS = {"w m-2", "w/m2", "watt/m2", "watt m-2", "w m**-2"}

# Label form of base units whose lowercase key reads wrongly on a figure.
BASE_UNIT_LABELS = {
    "k": "K",
    "gc m-2 day-1": "gC m-2 day-1",
    "kg c m-2": "kgC m-2",
    "mg l-1": "mg L-1",
}


def _time_coord(x):
    if hasattr(x, "coords") and "time" in x.coords:
        return x.time
    return None


def _original_calendar(time):
    return str(getattr(time, "attrs", {}).get("original_calendar", "")).lower()


def _cftime_calendar_class(calendar: str):
    aliases = {
        "noleap": "DatetimeNoLeap",
        "365_day": "DatetimeNoLeap",
        "all_leap": "DatetimeAllLeap",
        "366_day": "DatetimeAllLeap",
        "360_day": "Datetime360Day",
        "julian": "DatetimeJulian",
    }
    class_name = aliases.get(calendar)
    if not class_name:
        return None
    import cftime

    return getattr(cftime, class_name)


def _calendar_day_counts(time, period: str):
    cls = _cftime_calendar_class(_original_calendar(time))
    if cls is None:
        return None

    years = time.dt.year.values
    if period == "month":
        months = time.dt.month.values
        values = [cls(int(year), int(month), 1).daysinmonth for year, month in zip(years, months)]
    else:
        values = [sum(cls(int(year), month, 1).daysinmonth for month in range(1, 13)) for year in years]
    return time.copy(data=values).astype("float64")


def _per_day_to_per_year(x):
    """Convert mm/day → mm/year using the source calendar when known."""
    time = _time_coord(x)
    if time is not None:
        days = _calendar_day_counts(time, "year")
        if days is not None:
            return x * days
        try:
            years = time.dt.year
            is_leap = ((years % 4 == 0) & (years % 100 != 0)) | (years % 400 == 0)
            return x * (is_leap.astype("float64") + 365.0)
        except (AttributeError, TypeError, ValueError):
            pass
    return x * 365.25


def _per_month_to_per_day(x):
    """Convert mm/month → mm/day using the source calendar when known."""
    time = _time_coord(x)
    if time is not None:
        days = _calendar_day_counts(time, "month")
        if days is not None:
            return x / days
        try:
            return x / time.dt.days_in_month
        except (AttributeError, TypeError, ValueError):
            pass
    return x / 30.4375


class UnitProcessing:
    def __init__(self, info):
        self.name = "plotting"
        self.version = "0.1"
        self.release = "0.1"
        self.date = "Mar 2023"
        self.author = "Zhongwang Wei / zhongwang007@gmail.com"
        self.__dict__.update(info)

    @staticmethod
    def convert_unit(data, input_unit):
        """
        Generic unit conversion method.
        Converts input unit to the base unit if possible.
        If data is None, only returns the converted unit without data conversion.

        Fully case-insensitive: All units are stored and compared in lowercase.
        Uses O(1) dictionary lookup for high performance.
        """
        # Define conversion factors in lowercase for case-insensitive matching
        # Format: base_unit_lowercase -> {input_unit_lowercase: conversion_func}
        conversion_factors = {
            "gc m-2 day-1": {  # Carbon flux unit (for GPP, NPP, NEE, etc.)
                "gc m-2 s-1": lambda x: x * 86400,  # Carbon-specific (explicit)
                "g c m-2 s-1": lambda x: x * 86400,  # Carbon-specific with space
                "g c m-2 day-1": lambda x: x,  # Carbon-specific with day
                "gc m-2 d-1": lambda x: x,  # Carbon-specific day alias
                "kg c m-2 s-1": lambda x: x * 1000 * 86400,
                "g co2 m-2 s-1": lambda x: x * 86400 * 12.011 / 44.01,
                "g c m-2 d-1": lambda x: x,
                "g c m-2 yr-1": lambda x: x / 365.25,
                # CO2 mass flux (e.g. ecLand/CTESSEL); carbon is 12.011/44.01 of CO2 mass.
                "kg co2 m-2 s-1": lambda x: x * 1000 * 86400 * 12.011 / 44.01,
                # CH4 mass and molar fluxes; carbon is 12.011/16.043 of CH4 mass, one C per molecule.
                "kg ch4 m-2 s-1": lambda x: x * 1000 * 86400 * 12.011 / 16.043,
                "g ch4 m-2 s-1": lambda x: x * 86400 * 12.011 / 16.043,
                "g ch4 m-2 d-1": lambda x: x * 12.011 / 16.043,
                "g ch4 m-2 day-1": lambda x: x * 12.011 / 16.043,
                "g ch4 m-2 yr-1": lambda x: x / 365.25 * 12.011 / 16.043,
                "mg ch4 m-2 d-1": lambda x: x * 1e-3 * 12.011 / 16.043,
                "mg ch4 m-2 day-1": lambda x: x * 1e-3 * 12.011 / 16.043,
                "umol ch4 m-2 s-1": lambda x: x * 1e-6 * 86400 * 12.011,
                "nmol ch4 m-2 s-1": lambda x: x * 1e-9 * 86400 * 12.011,
                "nmol m-2 s-1": lambda x: x * 1e-9 * 86400 * 12.011,
                "kgc m-2 s-1": lambda x: x * 1000 * 86400,
                "g m-2 s-1": lambda x: x * 86400,  # Carbon-implicit (common in models)
                "mol m-2 s-1": lambda x: x * (86400 * 12.011),  # Molar carbon
                "mumolco2 m-2 s-1": lambda x: x * (12.011e-6 * 86400),  # CO2 flux
                "umol/m2/s": lambda x: x * (12.011e-6 * 86400),  # micromol CO2/C flux
                "umol m-2 s-1": lambda x: x * (12.011e-6 * 86400),
                "umol m^-2 s^-1": lambda x: x * (12.011e-6 * 86400),
                "umolco2 m-2 s-1": lambda x: x * (12.011e-6 * 86400),
                "umol co2 m-2 s-1": lambda x: x * (12.011e-6 * 86400),
                "µmol/m2/s": lambda x: x * (12.011e-6 * 86400),
                "μmol/m2/s": lambda x: x * (12.011e-6 * 86400),
            },
            "mm": {
                # Water-equivalent depth/stock. Keep this separate from
                # rate units (mm day-1 / mm year-1) so SWE, soil water, and
                # other kg m-2 water-column state variables are not mislabeled
                # as annual fluxes.
                "kg m-2": lambda x: x,
                "kg/m2": lambda x: x,
                "kg m**-2": lambda x: x,
                # Equivalent-water-thickness depth (e.g. GRAiCE/GRACE TWSC in
                # centimetres). 1 cm = 10 mm. Matched on the full descriptive
                # string the catalogue uses so a bare "cm" stays a length
                # (mapped to metres below), not a water depth.
                "cm of equivalent water thickness": lambda x: x * 10,
                "cm of water": lambda x: x * 10,
                "cm water equivalent": lambda x: x * 10,
                "m of water equivalent": lambda x: x * 1000,
            },
            "mm day-1": {
                "mm d-1": lambda x: x,
                "kg m-2 s-1": lambda x: x * 86400,
                "kg/m2/s": lambda x: x * 86400,
                "mm s-1": lambda x: x * 86400,
                "mm/s": lambda x: x * 86400,
                "mm h2o/s": lambda x: x * 86400,
                "mm h2o s-1": lambda x: x * 86400,
                "mm hr-1": lambda x: x * 24,
                "mm h-1": lambda x: x * 24,
                "mm hour-1": lambda x: x * 24,
                "mm mon-1": lambda x: _per_month_to_per_day(x),
                "mm month-1": lambda x: _per_month_to_per_day(x),
                "w m-2 heat": lambda x: x * SECONDS_PER_DAY / LATENT_HEAT_VAPORIZATION_J_KG,
                "w m-2": lambda x: x * SECONDS_PER_DAY / LATENT_HEAT_VAPORIZATION_J_KG,
                "mm 3hour-1": lambda x: x * 8,
                "mm 3h-1": lambda x: x * 8,
                "m hr-1": lambda x: x * 1000 * 24,
                "m 3hr-1": lambda x: x * 1000 * 8,
                "m 6hr-1": lambda x: x * 1000 * 4,
                "m 12hr-1": lambda x: x * 1000 * 2,
                "mm 6hr-1": lambda x: x * 4,
                "mm 6h-1": lambda x: x * 4,
                "mm 12hr-1": lambda x: x * 2,
                "mm 12h-1": lambda x: x * 2,
                # Daily runoff/flux depth expressed in metres of water
                # (e.g. ERA5-Land "ro"). 1 m = 1000 mm.
                "m day-1": lambda x: x * 1000,
                "m d-1": lambda x: x * 1000,
            },
            "w m-2": {
                "w/m2": lambda x: x,
                "watt/m2": lambda x: x,
                "watt m-2": lambda x: x,
                "w m**-2": lambda x: x,
                "mj m-2 day-1": lambda x: x * 11.574074074074074,  # 1 / 0.0864
                "mj m-2 d-1": lambda x: x * 11.574074074074074,  # 1 / 0.0864
                # Daily accumulated energy, e.g. ERA5-Land monthly means of daily totals.
                "j m-2 s-1": lambda x: x,
                "j m-2 day-1": lambda x: x / 86400,
                "j m-2 hr-1": lambda x: x / 3600.0,
                "j m-2 h-1": lambda x: x / 3600.0,
                "j m-2 3hr-1": lambda x: x / 10800.0,
                "j m-2 6hr-1": lambda x: x / 21600.0,
                "j m-2 12hr-1": lambda x: x / 43200.0,
            },
            "unitless": {
                "percent": lambda x: x / 100,
                "percentage": lambda x: x / 100,
                "%": lambda x: x / 100,
                "g kg-1": lambda x: x / 1000,
                "kg kg-1": lambda x: x,
                "kg/kg": lambda x: x,
                "fraction": lambda x: x,
                "dimensionless": lambda x: x,
                "m3 m-3": lambda x: x,
                "m3/m3": lambda x: x,
                "m**3 m**-3": lambda x: x,
                "cm**3/cm**3": lambda x: x,
                "mm3 mm-3": lambda x: x,
                "m2 m-2": lambda x: x,
                "g g-1": lambda x: x,
                "1": lambda x: x,  # Dimensionless (numeric representation)
                "0": lambda x: x,  # Sometimes used as placeholder for unitless
                "-": lambda x: x,  # Dimensionless ratio (e.g. albedo "f_sr/f_solarin")
                "none": lambda x: x,  # Sometimes written for unitless fields
            },
            "k": {
                "c": lambda x: x + 273.15,
                "degc": lambda x: x + 273.15,
                "degreec": lambda x: x + 273.15,
                "degree c": lambda x: x + 273.15,
                "degrees c": lambda x: x + 273.15,
                "degree_celsius": lambda x: x + 273.15,
                "celsius": lambda x: x + 273.15,
                "degrees celsius": lambda x: x + 273.15,
                "kelvin": lambda x: x,
                "f": lambda x: (x - 32) * 5 / 9 + 273.15,
                "degf": lambda x: (x - 32) * 5 / 9 + 273.15,
                "degreef": lambda x: (x - 32) * 5 / 9 + 273.15,
                "degree f": lambda x: (x - 32) * 5 / 9 + 273.15,
                "fahrenheit": lambda x: (x - 32) * 5 / 9 + 273.15,
            },
            "m3 s-1": {
                "m3 day-1": lambda x: x / 86400,
                "m3 d-1": lambda x: x / 86400,
                "l s-1": lambda x: x / 1000,
            },
            "mcm": {
                "m3": lambda x: x / 1e6,
                "km3": lambda x: x * 1000,
                "million cubic meters": lambda x: x,
            },
            "mm year-1": {
                "m year-1": lambda x: x * 1000,
                "cm year-1": lambda x: x * 10,
                # Calendar-aware factor: use the actual day count of each
                # timestamp's year (365 or 366) when xarray supplies a
                # time coordinate; otherwise fall back to 365.25 (Julian
                # year) which averages out the leap-year drift instead of
                # the 0.27% systematic bias produced by a flat * 365.
                "mm day-1": lambda x: _per_day_to_per_year(x),
            },
            "m": {
                "cm": lambda x: x / 100,
                "mm": lambda x: x / 1000,
            },
            "pa": {
                "hpa": lambda x: x * 100,
                "kpa": lambda x: x * 1000,
                "mbar": lambda x: x * 100,
                "mb": lambda x: x * 100,
            },
            "km2": {
                "m2": lambda x: x / 1.0e6,
            },
            "m s-1": {
                "km h-1": lambda x: x / 3.6,
                "m s**-1": lambda x: x,
                "m/s": lambda x: x,
            },
            "t ha-1": {
                "kg ha-1": lambda x: x / 1000,
                # Mg (megagram) = t; lookup is lowercase, and milligram per ha is never used here.
                "mg ha-1": lambda x: x,
                "mg/ha": lambda x: x,
            },
            "kg c m-2": {
                # kgC m-2 is the same unit; one base keeps the spellings comparable
                "kgc m-2": lambda x: x,
                "g c m-2": lambda x: x / 1000,
                "gc m-2": lambda x: x / 1000,
            },
            # Suspended sediment concentration: mass of sediment per volume of water.
            "mg l-1": {
                "mg/l": lambda x: x,
                "g m-3": lambda x: x,
                "g/m3": lambda x: x,
                "kg m-3": lambda x: x * 1000,
                "kg/m3": lambda x: x * 1000,
                "g l-1": lambda x: x * 1000,
                "g/l": lambda x: x * 1000,
            },
            # Suspended sediment load: mass of sediment per time.
            "t day-1": {
                "t d-1": lambda x: x,
                "t/d": lambda x: x,
                "t/day": lambda x: x,
                "kg s-1": lambda x: x * 86.4,
                "kg/s": lambda x: x * 86.4,
                "kg day-1": lambda x: x / 1000,
                "kg d-1": lambda x: x / 1000,
                "t yr-1": lambda x: x / 365.25,
                "t year-1": lambda x: x / 365.25,
            },
        }

        # Build case-insensitive lookup dictionary (cached at module level)
        # This converts O(n) iteration to O(1) dictionary lookup
        # Use thread-safe initialization with double-checked locking
        global _UNIT_LOOKUP_CACHE
        if _UNIT_LOOKUP_CACHE is None:
            with _UNIT_CACHE_LOCK:
                if _UNIT_LOOKUP_CACHE is None:
                    temp_cache = {}

                    # A base unit maps to itself even when another group also
                    # lists it as an input unit: "w m-2" is listed under
                    # "mm day-1" for water fluxes, which would otherwise turn
                    # every energy flux into mm day-1. Water fluxes given as
                    # heat use the explicit "w m-2 heat".
                    for base_unit in conversion_factors:
                        temp_cache[base_unit] = (base_unit, None)

                    for base_unit, conversions in conversion_factors.items():
                        for conv_unit, conv_func in conversions.items():
                            # Only add if not already present (prefer first match)
                            if conv_unit not in temp_cache:
                                temp_cache[conv_unit] = (base_unit, conv_func)

                    # Atomic assignment after cache is fully built
                    _UNIT_LOOKUP_CACHE = temp_cache
                    logging.info(f"Unit lookup cache initialized with {len(_UNIT_LOOKUP_CACHE)} entries")

        logging.info(f"Converting {input_unit} to base unit...")

        # Normalize input unit to lowercase for comparison
        input_key = input_unit.lower().strip()

        # O(1) dictionary lookup - much faster than O(n) iteration
        if input_key in _UNIT_LOOKUP_CACHE:
            base_unit, conv_func = _UNIT_LOOKUP_CACHE[input_key]

            # If no conversion needed (input is already a base unit)
            if conv_func is None:
                logging.info(f"No conversion needed for {input_unit} -> {base_unit}")
                return data, base_unit

            if data is None:
                logging.info(f"Unit mapping found (case-insensitive): {input_unit} -> {base_unit}")
                return None, base_unit
            else:
                converted_data = conv_func(data)
                logging.info(f"Successfully converted (case-insensitive): {input_unit} -> {base_unit}")
                return converted_data, base_unit

        # If no conversion is found
        logging.warning(
            f"No conversion found for {input_unit} (case-insensitive search). Using original data and unit."
        )
        return data, input_unit

    @staticmethod
    def lookup_key(unit, item=""):
        """Table key of a declared unit; a water flux given in W m-2 is read as its latent heat."""
        key = str(unit or "").lower().strip()
        name = str(item or "").lower()
        if key in ENERGY_FLUX_UNITS and ("evapo" in name or "transpiration" in name):
            key = "w m-2 heat"
        return key

    @staticmethod
    def base_unit(unit, item=""):
        """Base unit the data of a declared unit end up in, or None if the table does not know it."""
        if _UNIT_LOOKUP_CACHE is None:
            UnitProcessing.convert_unit(None, "unitless")  # builds the lookup table
        entry = _UNIT_LOOKUP_CACHE.get(UnitProcessing.lookup_key(unit, item))
        return entry[0] if entry else None

    @staticmethod
    def display_unit(unit, item=""):
        """Unit of the data after conversion, for labels.

        A unit that is already a base unit, or that the table does not know,
        is returned as declared; a converted unit gives its base unit.
        """
        if _UNIT_LOOKUP_CACHE is None:
            UnitProcessing.convert_unit(None, "unitless")  # builds the lookup table
        base_unit, conv_func = _UNIT_LOOKUP_CACHE.get(UnitProcessing.lookup_key(unit, item), (None, None))
        if conv_func is None:
            return unit
        return BASE_UNIT_LABELS.get(base_unit, base_unit)

    def process_unit(self, data, unit):
        """
        Process unit conversion for a specific item.

        Note: this used to be decorated `@staticmethod` but kept `self` in
        its signature, which made it un-callable both as a method
        (TypeError on extra arg) and as a function (no `item` available).
        Removed the decorator so it works as a normal instance method.
        """
        if hasattr(UnitProcessing, f"Unit_{self.item}"):
            return getattr(UnitProcessing, f"Unit_{self.item}")(self, data, unit)
        else:
            logging.error(f"Unit conversion for {self.item} is not supported!")
            raise ValueError(f"Unit conversion for {self.item} is not supported!")

    @staticmethod
    def check_units(input_units, target_units):
        """
        Check if input units match target units.
        """
        return sorted(input_units.lower().split()) == sorted(target_units.lower().split())


def check_comparable_units(item, ref_unit, sim_unit):
    """Raise ValueError when reference and simulation units convert to different base units.

    Units the converter does not recognize are compared as declared, so they
    are left alone here.
    """
    ref_base = UnitProcessing.base_unit(ref_unit, item)
    sim_base = UnitProcessing.base_unit(sim_unit, item)
    if ref_base and sim_base and ref_base != sim_base:
        raise ValueError(
            f"{item}: reference unit '{ref_unit}' converts to '{ref_base}' but simulation unit "
            f"'{sim_unit}' converts to '{sim_base}'; correct the varunit of one source"
        )


def _normalize_unit_attribute(unit):
    """Normalize a NetCDF units attribute such as 'mm.month-1' to the catalog spelling 'mm month-1'."""
    return " ".join(re.sub(r"(?<=[\w-])\.(?=[a-zA-Z])", " ", str(unit)).lower().split())


def _converts_alike(unit_a, unit_b, item):
    """Whether two recognized units apply the same conversion to a sample January value."""
    import numpy as np
    import pandas as pd
    import xarray as xr

    sample = xr.DataArray([1.0], dims="time", coords={"time": pd.DatetimeIndex(["2001-01-15"])})
    converted_a, _ = UnitProcessing.convert_unit(sample, UnitProcessing.lookup_key(unit_a, item))
    converted_b, _ = UnitProcessing.convert_unit(sample, UnitProcessing.lookup_key(unit_b, item))
    return bool(np.allclose(np.asarray(converted_a), np.asarray(converted_b)))


def file_unit_differs(file_unit, declared_unit, item=None) -> bool:
    """Compare recognized file and catalog units using the runtime conversion rules."""
    if not file_unit or not declared_unit:
        return False
    file_key = _normalize_unit_attribute(file_unit)
    declared_key = str(declared_unit).lower().strip()
    if file_key == declared_key:
        return False
    file_base = UnitProcessing.base_unit(file_key, item)
    declared_base = UnitProcessing.base_unit(declared_key, item)
    if file_base is None or declared_base is None:
        return False
    return file_base != declared_base or not _converts_alike(file_key, declared_key, item)


def warn_if_file_unit_differs(file_unit, declared_unit, item=None, source=""):
    """Warn once when a file's units differ from the declared varunit."""
    if not file_unit_differs(file_unit, declared_unit, item):
        return
    declared_key = str(declared_unit).lower().strip()
    key = (source, str(file_unit), declared_key)
    if key in _FILE_UNIT_WARNINGS:
        return
    _FILE_UNIT_WARNINGS.add(key)
    logging.warning(
        f"{source}: the file says units '{file_unit}' but varunit is '{declared_unit}'; "
        f"the data are converted as '{declared_unit}'. Check the varunit in the catalog or config."
    )
