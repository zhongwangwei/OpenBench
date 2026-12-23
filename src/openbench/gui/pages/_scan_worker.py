"""Background workers for GUI registry scans."""

from __future__ import annotations

import dataclasses
import json
from contextlib import contextmanager
from copy import copy
from threading import Event

from PySide6.QtCore import QThread, Signal


def _local_reference_names() -> set[str]:
    """Names already registered in the LOCAL catalog (the one we write to)."""
    from openbench.data.registry.manager import get_registry

    # get_registry() is cached and both registration paths invalidate the
    # cache after writing, so this is always fresh without a full re-parse.
    return {r.name for r in get_registry().list_references()}


def _skips_station_list_generation(name: str) -> bool:
    from openbench.data.registry.scanner import get_reference_profile, has_variable_station_lists
    from openbench.data.registry.station_names import is_station_product

    return is_station_product(name) or has_variable_station_lists(get_reference_profile(name) or {})


def remote_scan_caveats(variants) -> str:
    """Describe what registration could not do for remote-scanned datasets."""
    messages = []
    inspection = sorted(
        (
            v.registry_name,
            getattr(v, "remote_inspection_error", ""),
        )
        for v in variants
        if getattr(v, "remote_inspection_error", "")
    )
    if inspection:
        messages.append(
            "Remote NetCDF metadata/data_groupby inspection degraded for:\n"
            + "\n".join(f"• {name}: {reason}" for name, reason in inspection)
        )
    station = sorted(
        (
            v.registry_name,
            getattr(v, "remote_fulllist_error", "") or "reason not reported by the remote checkout",
        )
        for v in variants
        if getattr(v, "data_type", "") == "stn"
        and not getattr(v, "remote_fulllist", "")
        and not _skips_station_list_generation(v.registry_name)
        and not (
            getattr(v, "nc_inspections", None)
            and len(v.nc_inspections) == len(v.variables)
            and all(i.get("merged_station") for i in v.nc_inspections.values())
        )
    )
    if station:
        messages.append(
            "Station fulllist generation was unavailable for:\n"
            + "\n".join(f"• {name}: {reason}" for name, reason in station)
            + "\nComplete their fulllist manually in the Data Registry page."
        )
    return "\n".join(messages)


def unpack_scan_result(result):
    """Return ``(groups, skipped)`` while accepting legacy list results."""
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, []


def format_scan_skips(skipped, *, limit: int = 20) -> str:
    """Format unsupported reference folders for a GUI warning."""
    total = len(skipped)
    shown = skipped[:limit]
    lines = [f"The scanner skipped {total} unsupported folder(s):"]
    for item in shown:
        path = getattr(item, "path", str(item))
        reason = getattr(item, "reason", "unsupported_layout")
        hint = getattr(item, "hint", "")
        lines.append(f"• {path}: {reason}")
        if hint:
            lines.append(f"  {hint}")
    if total > len(shown):
        lines.append(f"… and {total - len(shown)} more. See details for the full list.")
    return "\n".join(lines)


def show_scan_incomplete(parent, skipped) -> None:
    from PySide6.QtWidgets import QMessageBox

    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("Scan Incomplete")
    box.setText(
        f"The scanner skipped {len(skipped)} unsupported folder(s). "
        "Open Details for the full list and remediation hints."
    )
    box.setDetailedText(format_scan_skips(skipped, limit=len(skipped)))
    box.exec()


def _remote_ref_root_path(value: str, data_root: str) -> str:
    if not isinstance(value, str) or "OPENBENCH_REF_ROOT" not in value:
        return value
    root = data_root.rstrip("/")
    return value.replace("${OPENBENCH_REF_ROOT}", root).replace("$OPENBENCH_REF_ROOT", root)


def _remote_bootstrap(openbench_source_path: str) -> str:
    if not openbench_source_path:
        return ""
    root = openbench_source_path.rstrip("/")
    # Make a plain git checkout importable even when the pip-install
    # dependency step was skipped or failed on the remote host.
    return (
        "import sys\n"
        f"for _path in ({json.dumps(root)}, {json.dumps(root + '/src')}):\n"
        "    _path = os.path.expanduser(_path)\n"
        "    if _path not in sys.path:\n"
        "        sys.path.insert(0, _path)\n"
    )


def _remote_ref_root_setup(data_root: str) -> str:
    return (
        f"_data_root = os.path.abspath(os.path.expanduser({json.dumps(data_root)}))\n"
        "_scan_root = _data_root\n"
        'if os.path.basename(_data_root).casefold() in {"grid", "station"}:\n'
        "    _data_root = os.path.dirname(_data_root)\n"
        'os.environ["OPENBENCH_REF_ROOT"] = _data_root\n'
    )


def show_scan_complete(parent, message: str, details: str = "") -> None:
    from PySide6.QtWidgets import QMessageBox

    if not details:
        QMessageBox.information(parent, "Scan Complete", message)
        return
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Information)
    box.setWindowTitle("Scan Complete")
    box.setText(message)
    box.setDetailedText(details)
    box.exec()


def show_registration_result(parent, selected, result):
    skipped = result.get("skipped", []) if isinstance(result, dict) else []
    message = f"Registered/updated {selected - len(skipped)} dataset(s)."
    if skipped:
        message += f" Skipped {len(skipped)}. See details."
    details = list(skipped)
    if getattr(parent, "_scan_was_remote", False):
        details.append(remote_scan_caveats(getattr(parent, "_register_variants", [])))
    show_scan_complete(parent, message, "\n".join(filter(None, details)))


def scan_reference_datasets_remote(
    ssh_manager,
    data_root: str,
    *,
    python_path: str = "",
    conda_env: str = "",
    openbench_path: str = "",
    openbench_source_path: str = "",
    timeout: int = 900,
    should_abort=None,
    rescan: bool = False,
    only_names: set[str] | None = None,
    selected_variants=None,
    on_skip=None,
    remember_root: bool = False,
):
    """Run reference registry discovery on the remote host and rehydrate groups.

    Discovery skips per-variable inspection until registration is confirmed.
    When ``selected_variants`` is provided it skips discovery entirely and
    inspects only those paths. The remote catalog determines discovery status.
    """
    from openbench.data.registry.scanner import DatasetGroup, ScannedDataset, ScanSkip, get_reference_profile
    from openbench.data.registry.station_names import canonical_station_overlays, station_products
    from openbench.gui.remote_python import run_remote_python_json

    only_names_expr = "None" if only_names is None else f"set({json.dumps(sorted(only_names))})"
    skip_station_lists = sorted(name for name in only_names or () if _skips_station_list_generation(name))
    selected_payload = None
    if selected_variants is not None:
        selected_payload = []
        for variant in selected_variants:
            data = dataclasses.asdict(variant)
            data["registry_name"] = variant.registry_name
            selected_payload.append(data)
    selected_variants_json = json.dumps(selected_payload)

    bootstrap = _remote_bootstrap(openbench_source_path)
    ref_root_setup = _remote_ref_root_setup(data_root)

    script = f"""import os
{bootstrap}{ref_root_setup}import dataclasses
import inspect
import json
from types import SimpleNamespace

selected_variants = json.loads({selected_variants_json!r})

try:
    from openbench.data.registry.scanner import find_new_datasets
except ImportError:
    find_new_datasets = None

try:
    from openbench.data.registry.scanner import scan_reference_directory
except ImportError:
    scan_reference_directory = None

if selected_variants is None and find_new_datasets is None and scan_reference_directory is None:
    raise RuntimeError("remote OpenBench scanner API is unavailable")

try:
    from openbench.data.registry.scanner import _detect_data_groupby, _expand_path, _inspect_nc_file
    _inspection_import_error = ""
except ImportError as exc:  # older remote checkout: scan still works, inspection degrades
    _detect_data_groupby = _expand_path = _inspect_nc_file = None
    _inspection_import_error = "missing scanner metadata API: %s" % exc

try:
    from openbench.data.coordinates import glob_nc as _glob_nc
    from openbench.data.registry.scanner import generate_station_list, resolve_station_nc_dir
    _fulllist_import_error = ""
except ImportError as exc:  # older remote checkout: station fulllist degrades
    generate_station_list = _glob_nc = resolve_station_nc_dir = None
    _fulllist_import_error = "missing station-list API: %s" % exc


def _station_fulllist(variant):
    if generate_station_list is None or resolve_station_nc_dir is None or _glob_nc is None:
        return "", _fulllist_import_error or "station-list API unavailable"
    nc_dir = resolve_station_nc_dir(variant.root_dir, variant.variables)
    if not _glob_nc(nc_dir):
        return "", "no NetCDF files found in %s" % nc_dir
    import pathlib

    lists_dir = pathlib.Path.home() / ".openbench" / "station_lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    output_csv = lists_dir / (variant.registry_name + ".csv")
    generate_station_list(nc_dir, output_csv)
    return str(output_csv), ""


def _json_default(value):
    item = getattr(value, "item", None)
    if callable(item):  # numpy scalars
        return item()
    return str(value)


def _scan_with_skips(scan_fn, *args, **kwargs):
    parameters = inspect.signature(scan_fn).parameters
    kwargs = {{key: value for key, value in kwargs.items() if key in parameters}}
    if "on_skip" in parameters:
        kwargs["on_skip"] = skipped.append
    return scan_fn(*args, **kwargs)


skipped = []
try:
    from openbench.data.registry.manager import get_registry
    registered_names = {{ref.name for ref in get_registry().list_references()}}
except Exception as exc:
    raise RuntimeError("remote registry load failed: %s: %s" % (type(exc).__name__, exc)) from exc
only_names = {only_names_expr}
if selected_variants is not None:
    groups = [
        SimpleNamespace(
            base_name=item["name"],
            variants={{item["resolution"]: SimpleNamespace(**item)}},
        )
        for item in selected_variants
    ]
elif {rescan!r}:
    scan_fn = scan_reference_directory or find_new_datasets
    scan_kwargs = {{}} if scan_reference_directory is not None else {{"existing_names": set()}}
    groups = _scan_with_skips(scan_fn, _scan_root, **scan_kwargs)
else:
    scan_fn = find_new_datasets or scan_reference_directory
    scan_kwargs = {{"existing_names": registered_names}} if find_new_datasets is not None else {{}}
    groups = _scan_with_skips(scan_fn, _scan_root, **scan_kwargs)
payload = []
for group in groups:
    variants = {{}}
    for resolution, variant in group.variants.items():
        registry_name = variant.registry_name
        if only_names is not None and registry_name not in only_names:
            continue
        data = dataclasses.asdict(variant) if dataclasses.is_dataclass(variant) else vars(variant).copy()
        data.pop("registry_name", None)
        if only_names is not None:
            data["remote_inspection_error"] = _inspection_import_error
            inspections = {{}}
            samples = {{}}
            if _inspect_nc_file is not None:
                for var_name, sub_dir in variant.variables.items():
                    dataset_path = _expand_path(variant.root_dir) / sub_dir
                    if dataset_path.is_dir():
                        file_glob = getattr(variant, "file_globs", {{}}).get(var_name)
                        key = dataset_path, tuple(file_glob) if isinstance(file_glob, list) else file_glob
                        if key not in samples:
                            samples[key] = _inspect_nc_file(dataset_path, file_glob=file_glob)
                        inspections[var_name] = samples[key]
            data["nc_inspections"] = inspections
            if _detect_data_groupby is not None:
                data["detected_data_groupby"] = _detect_data_groupby(variant)
            merged = inspections and len(inspections) == len(variant.variables) and all(
                info.get("merged_station") for info in inspections.values()
            )
            if variant.data_type == "stn" and not merged and registry_name not in {skip_station_lists!r}:
                try:
                    data["remote_fulllist"], data["remote_fulllist_error"] = _station_fulllist(variant)
                except Exception as exc:
                    data["remote_fulllist"] = ""
                    data["remote_fulllist_error"] = "generation failed: %s: %s" % (type(exc).__name__, exc)
        variants[resolution] = data
    if variants:
        payload.append({{"base_name": group.base_name, "variants": variants}})
if {remember_root!r} and selected_variants is None:
    from openbench.config.user_settings import remember_reference_root

    if not os.path.isdir(_scan_root):
        raise NotADirectoryError(_scan_root)
    try:
        remember_reference_root(_data_root)
    except OSError as exc:
        raise SystemExit("Cannot save the remote reference root: %s" % exc) from None
print(json.dumps({{"groups": payload, "skipped": [dataclasses.asdict(item) for item in skipped], "data_root": _data_root}}, default=_json_default))
"""
    payload = run_remote_python_json(
        ssh_manager,
        script,
        python_path=python_path,
        conda_env=conda_env,
        timeout=timeout,
        should_abort=should_abort,
    )

    raw_groups = payload.get("groups", []) if isinstance(payload, dict) else payload
    raw_skips = payload.get("skipped", []) if isinstance(payload, dict) else []
    remote_data_root = payload.get("data_root", data_root) if isinstance(payload, dict) else data_root
    if on_skip:
        skip_fields = {f.name for f in dataclasses.fields(ScanSkip)}
        for item in raw_skips:
            on_skip(ScanSkip(**{key: value for key, value in item.items() if key in skip_fields}))

    # Rehydrate tolerantly: the remote checkout may be a different OpenBench
    # version, so drop unknown fields instead of crashing on them.
    field_names = {f.name for f in dataclasses.fields(ScannedDataset)}
    groups = []
    for item in raw_groups:
        variants = {}
        for resolution, variant in (item.get("variants") or {}).items():
            if "root_dir" in variant:
                variant["root_dir"] = _remote_ref_root_path(variant["root_dir"], remote_data_root)
            if "remote_fulllist" in variant:
                variant["remote_fulllist"] = _remote_ref_root_path(variant["remote_fulllist"], remote_data_root)
            known = {key: value for key, value in variant.items() if key in field_names}
            try:
                if known.get("data_type") == "stn" and station_products(known.get("name")):
                    # Older servers used one station group and shared globs for several files.
                    products = canonical_station_overlays({known["name"]: known}, rename_lists=False)
                    for name, entry in products.items():
                        globs = (get_reference_profile(name) or {}).get("scan", {}).get("file_glob")
                        if not globs or not entry.get("variables"):
                            if on_skip:
                                on_skip(ScanSkip(entry["root_dir"], f"No station file mapping for {name}"))
                            continue
                        product = ScannedDataset(**entry)
                        product.file_globs = dict.fromkeys(product.variables, globs)
                        product.file_count = 1
                        product.nc_inspections = {
                            key: value for key, value in product.nc_inspections.items() if key in product.variables
                        }
                        product.remote_fulllist = product.remote_fulllist_error = ""
                        groups.append(DatasetGroup(base_name=name, variants={resolution: product}))
                    continue
                variants[resolution] = ScannedDataset(**known)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Remote scan returned data incompatible with this OpenBench "
                    f"version (local/remote version mismatch?): {exc}"
                ) from exc
        if variants:
            groups.append(DatasetGroup(base_name=item.get("base_name", ""), variants=variants))
    return groups


def scan_busy(page) -> bool:
    return any(
        getattr(page, attr, None) is not None for attr in ("_scan_worker", "_inspection_cancel", "_register_worker")
    )


def inspect_and_register(page, variants, existing_names):
    """Keep the scan locked across nested dialogs and metadata reads."""
    from shiboken6 import isValid

    cancel = page._inspection_cancel = Event()
    button = getattr(page, "btn_scan", None)
    if button is not None:
        button.setEnabled(False)
    try:
        variants = enrich_selected_variants(variants, getattr(page, "_scan_remote_context", None), page)
        if cancel.is_set():
            return
        page._choose_scanned_nc_variables(variants, existing_names)
        if cancel.is_set():
            return
        page._register_variants = list(variants)
        page._start_register_worker(variants)
    except InterruptedError:
        return
    finally:
        page._inspection_cancel = None
        if button is not None and isValid(button) and not scan_busy(page):
            button.setEnabled(True)


@contextmanager
def _inspection_progress(parent):
    """Run both local and remote inspection under the same cancellation rules."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QProgressDialog
    from shiboken6 import isValid

    cancel = getattr(parent, "_inspection_cancel", None) or Event()
    progress = None
    if parent is not None:
        progress = QProgressDialog("Inspecting selected reference datasets...", "Cancel", 0, 0, parent)
        progress.setWindowTitle("Inspecting")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.canceled.connect(cancel.set)
        progress.show()
    try:
        yield cancel.is_set
        if progress is not None and (not isValid(progress) or progress.wasCanceled()):
            cancel.set()
        if cancel.is_set():
            raise InterruptedError("Cancelled")
    except Exception as exc:
        if cancel.is_set() or not isValid(parent):
            raise InterruptedError("Cancelled") from exc
        raise
    finally:
        if progress is not None and isValid(progress):
            # QProgressDialog.close() also emits canceled on a successful read.
            if hasattr(progress.canceled, "disconnect"):
                progress.canceled.disconnect(cancel.set)
            progress.close()
            progress.deleteLater()


def enrich_selected_remote_variants(
    ssh_manager,
    data_root: str,
    variants,
    *,
    python_path: str = "",
    conda_env: str = "",
    openbench_path: str = "",
    openbench_source_path: str = "",
    parent=None,
):
    """Inspect only variants selected in the discovery dialog."""
    refresh_names = {variant.registry_name for variant in variants}
    if not refresh_names:
        return variants
    with _inspection_progress(parent) as should_abort:
        groups = scan_reference_datasets_remote(
            ssh_manager,
            data_root,
            python_path=python_path,
            conda_env=conda_env,
            openbench_path=openbench_path,
            openbench_source_path=openbench_source_path,
            only_names=refresh_names,
            selected_variants=variants,
            should_abort=should_abort if parent is not None else None,
        )
    refreshed = {variant.registry_name: variant for group in groups for variant in group.variants.values()}
    missing = refresh_names - set(refreshed)
    if missing:
        raise RuntimeError("Selected remote datasets disappeared during refresh: " + ", ".join(sorted(missing)))
    return [refreshed.get(variant.registry_name, variant) for variant in variants]


def enrich_selected_variants(variants, remote_context, parent):
    """Read metadata after selection, on the host containing the files."""
    if remote_context:
        data_root, remote_kwargs = remote_context
        return enrich_selected_remote_variants(data_root=data_root, variants=variants, parent=parent, **remote_kwargs)

    from openbench.gui.widgets._ssh_worker import call_responsive

    with _inspection_progress(parent) as should_abort:
        call_responsive(lambda: enrich_local_variant_metadata(variants, should_abort=should_abort))
    return variants


def enrich_local_variant_metadata(variants, *, should_abort) -> None:
    """Inspect only selected local datasets before showing the variable picker."""
    from openbench.data.registry import scanner as scanner_module

    for variant in variants:
        inspections = dict(getattr(variant, "nc_inspections", None) or {})
        samples = {}
        for var_name, sub_dir in variant.variables.items():
            if should_abort():
                return
            if var_name in inspections:
                continue
            dataset_path = scanner_module._expand_path(variant.root_dir) / sub_dir
            if dataset_path.is_dir():
                file_glob = getattr(variant, "file_globs", {}).get(var_name)
                key = dataset_path, tuple(file_glob) if isinstance(file_glob, list) else file_glob
                if key not in samples:
                    samples[key] = scanner_module._inspect_nc_file(dataset_path, file_glob=file_glob)
                inspections[var_name] = copy(samples[key])
        if should_abort():
            return
        variant.nc_inspections = inspections
        if not getattr(variant, "detected_data_groupby", ""):
            variant.detected_data_groupby = scanner_module._detect_data_groupby(variant)


def register_scanned_datasets_remote(
    ssh_manager,
    datasets,
    data_root: str,
    *,
    python_path: str = "",
    conda_env: str = "",
    openbench_path: str = "",
    openbench_source_path: str = "",
    timeout: int = 900,
    should_abort=None,
):
    from openbench.gui.remote_python import run_remote_python_json

    payload = []
    for dataset in datasets:
        data = dataclasses.asdict(dataset)
        data["registry_name"] = dataset.registry_name
        payload.append(data)

    script = f"""import os
{_remote_bootstrap(openbench_source_path)}{_remote_ref_root_setup(data_root)}import dataclasses
import json

from openbench.data.registry.scanner import ScannedDataset, register_scanned_datasets_batch
from openbench.config.user_settings import remember_reference_root

field_names = {{field.name for field in dataclasses.fields(ScannedDataset)}}
datasets = []
for item in json.loads({json.dumps(payload)!r}):
    item.pop("registry_name", None)
    datasets.append(ScannedDataset(**{{key: value for key, value in item.items() if key in field_names}}))
try:
    remember_reference_root(_data_root)
except OSError as exc:
    raise SystemExit("Cannot save the remote reference root: %s" % exc) from None
progress = []
catalog_path = register_scanned_datasets_batch(datasets, on_progress=progress.append)
skipped = [line for line in progress if line.startswith("Skipped ")]
print(json.dumps({{"catalog_path": str(catalog_path), "data_root": _data_root, "skipped": skipped}}))
"""
    return run_remote_python_json(
        ssh_manager,
        script,
        python_path=python_path,
        conda_env=conda_env,
        timeout=timeout,
        should_abort=should_abort,
    )


class RegisterScannedDatasetsWorker(QThread):
    """Register selected scanned datasets off the Qt main thread."""

    finished_with_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        datasets,
        parent=None,
        ssh_manager=None,
        data_root: str = "",
        python_path: str = "",
        conda_env: str = "",
        openbench_path: str = "",
        openbench_source_path: str = "",
    ):
        super().__init__(parent)
        self._datasets = list(datasets)
        self._ssh_manager = ssh_manager
        self._data_root = data_root
        self._python_path = python_path
        self._conda_env = conda_env
        self._openbench_path = openbench_path
        self._openbench_source_path = openbench_source_path
        self._interruption_requested = False

    def requestInterruption(self) -> None:  # noqa: N802 - Qt API name
        self._interruption_requested = True
        super().requestInterruption()

    def _should_abort(self) -> bool:
        return self._interruption_requested or self.isInterruptionRequested()

    def run(self) -> None:  # pragma: no cover - exercised through GUI integration
        try:
            if self._ssh_manager is not None:
                if self._should_abort():
                    raise InterruptedError("Cancelled")
                result = register_scanned_datasets_remote(
                    self._ssh_manager,
                    self._datasets,
                    self._data_root,
                    python_path=self._python_path,
                    conda_env=self._conda_env,
                    openbench_path=self._openbench_path,
                    openbench_source_path=self._openbench_source_path,
                    should_abort=self._should_abort,
                )
            else:
                from openbench.data.registry.scanner import register_scanned_datasets_batch

                progress = []
                result = register_scanned_datasets_batch(self._datasets, on_progress=progress.append)
                skipped = [line for line in progress if line.startswith("Skipped ")]
                if skipped:
                    result = {"catalog_path": str(result), "skipped": skipped}
            self.finished_with_result.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class FindDatasetsWorker(QThread):
    """Run registry discovery off the Qt main thread."""

    finished_with_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        data_root: str,
        parent=None,
        ssh_manager=None,
        python_path: str = "",
        conda_env: str = "",
        openbench_path: str = "",
        openbench_source_path: str = "",
        *,
        remember_root: bool = False,
    ):
        super().__init__(parent)
        self._data_root = data_root
        self._remember_root = remember_root
        self._ssh_manager = ssh_manager
        self._python_path = python_path
        self._conda_env = conda_env
        self._openbench_path = openbench_path
        self._openbench_source_path = openbench_source_path

    def run(self) -> None:  # pragma: no cover - exercised through GUI integration
        try:
            if self._ssh_manager is not None:
                skipped = []
                result = scan_reference_datasets_remote(
                    self._ssh_manager,
                    self._data_root,
                    python_path=self._python_path,
                    conda_env=self._conda_env,
                    openbench_path=self._openbench_path,
                    openbench_source_path=self._openbench_source_path,
                    should_abort=self.isInterruptionRequested,
                    rescan=True,
                    on_skip=skipped.append,
                    remember_root=self._remember_root,
                )
            else:
                from openbench.data.registry.scanner import scan_reference_directory

                skipped = []
                result = scan_reference_directory(self._data_root, on_skip=skipped.append)
            self.finished_with_result.emit((result, skipped))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
