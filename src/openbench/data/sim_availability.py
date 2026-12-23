"""Advisory variable coverage from simulation scan metadata only."""

from openbench.data.compute import compute_dependency_names, compute_inputs_known, compute_required_inputs
from openbench.util.names import canonical_variable_name, get_mapping_value_case_insensitive


def _field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def simulation_availability(variables, available, profile, overrides=None, *, sampled=False) -> dict[str, str]:
    """Classify scanned names without reading files or evaluating expressions."""
    fields = {name.casefold() for name in available or () if isinstance(name, str)}
    mappings = _field(profile, "variables") or {}
    absent = "Unknown" if sampled or not fields else "Missing"

    def status(variable):
        key = canonical_variable_name(variable)
        mapping = get_mapping_value_case_insensitive(mappings, key)
        override = get_mapping_value_case_insensitive(overrides or {}, key) or {}
        primary = override.get("varname", _field(mapping, "varname"))
        candidates = [primary] if isinstance(primary, str) else list(primary or ())
        fallbacks = override.get("fallbacks", _field(mapping, "fallbacks"))
        candidates.extend(_field(item, "varname") for item in fallbacks or ())
        names = {name.casefold() for name in candidates if name}
        expression = override.get("compute", _field(mapping, "compute"))
        if expression:
            if not compute_inputs_known(expression):
                return "Unknown"
            inputs = {name.casefold() for name in compute_dependency_names(expression)}
            if inputs and inputs <= fields:
                return "Computable"
            required, groups = compute_required_inputs(expression)
            for group in groups:
                parts = {name.casefold() for name in group}
                if fields & parts and not parts <= fields:
                    return absent
            if (names - inputs) & fields:
                return "Direct"
            return absent if any(name.casefold() not in fields for name in required) else "Unknown"
        if (names or {key.casefold()}) & fields:
            return "Direct"
        return absent if names else "Unknown"

    return {variable: status(variable) for variable in variables}


def scan_diagnostics(case):
    """Metadata for scan reports and previews only, never runtime overrides."""
    return {
        key: value
        for key in (
            "native_id_fields",
            "time_count_kind",
            "lon_res",
            "coverage_periods",
            "coverage_gaps",
            "excluded_files",
            "damaged_files",
        )
        if (value := _field(case, key)) not in (None, [], {})
    }


def scan_details(case):
    """Bound long lists in previews while retaining all entries in the report."""
    if fields := _field(case, "native_id_fields"):
        yield (
            "Native ID fields (verify station mapping)",
            ", ".join(sorted({key for keys in fields.values() for key in keys})),
        )
    lon, lat = _field(case, "lon_res"), _field(case, "grid_res")
    if lon is not None and lat is not None:
        yield "Grid (lon × lat)", f"{lon}° × {lat}°"
    count = _field(case, "time_count")
    if count is not None:
        label = {
            "estimated": "Time steps (estimated)",
            "sample": "Time steps (sample)",
            "measured": "Time steps (measured)",
        }
        yield label.get(_field(case, "time_count_kind"), "Time steps"), str(count)
    for key, title in (
        ("coverage_periods", "File periods"),
        ("coverage_gaps", "Missing file periods"),
        ("excluded_files", "Excluded from simulation outputs"),
        ("damaged_files", "Damaged files"),
    ):
        entries = _field(case, key)
        if entries:
            tail = f" … (+{len(entries) - 3})" if len(entries) > 3 else ""
            yield title, ", ".join(entries[:3]) + tail
