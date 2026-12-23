# -*- coding: utf-8 -*-
"""
Reference Data configuration page.

Each evaluation variable has exactly ONE reference source selected via a
registry combo box.  A collapsible "Advanced" section shows auto-filled
fields (varname, varunit, sub_dir, prefix, suffix) that the user can
override.

Internal data structure:
    _source_configs[var_name][source_name] = {
        "general": {...},           # Shared settings (root_dir, data_type, etc.)
        "varname": ..., "varunit": ..., "prefix": ..., "suffix": ..., "sub_dir": ...
    }
"""

import logging
import posixpath
from pathlib import Path
from typing import Dict, Any

from PySide6.QtWidgets import (
    QApplication,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QPushButton,
    QLabel,
    QLineEdit,
    QWidget,
    QMessageBox,
    QDialog,
    QComboBox,
    QCheckBox,
    QToolButton,
    QProgressDialog,
)
from PySide6.QtCore import Qt

from openbench.core.evaluation_items import LEGACY_CORRECTED_WSE, WATER_SURFACE_ELEVATION
from openbench.data.registry.schema import reference_grid_res, reference_years
from openbench.gui.remote_python import quote_remote_path
from openbench.gui.localization import get_language_manager, translate_text
from openbench.gui.widgets.time_position import TimePositionCombo
from openbench.gui.widgets._ssh_worker import call_responsive, execute_responsive
from openbench.gui.pages.base_page import BasePage
from openbench.gui.path_utils import browse_directory, to_absolute_path
from openbench.util.names import get_mapping_value_case_insensitive

logger = logging.getLogger(__name__)

_DETACHED_SCAN_WORKERS = []


from openbench.gui.path_utils import get_remote_ssh_manager


def _registry_source_data(var_name: str, source_name: str, registry=None) -> dict | None:
    """Build the GUI source config directly from a registry descriptor."""
    from openbench.util.names import get_mapping_key_case_insensitive

    if registry is None:
        from openbench.data.registry.manager import get_registry

        registry = get_registry()
    ref = registry.get_reference(source_name)
    if ref is None:
        return None

    var_key = get_mapping_key_case_insensitive(ref.variables or {}, var_name)
    var_mapping = ref.variables.get(var_key) if var_key is not None else None
    years = list(reference_years(ref, var_mapping) or [])
    general = {
        "root_dir": ref.root_dir or "",
        "data_type": ref.data_type,
        "tim_res": ref.tim_res,
        "data_groupby": ref.data_groupby,
        "timezone": ref.timezone,
        "syear": years[0] if years else "",
        "eyear": years[1] if len(years) > 1 else "",
    }
    if position := getattr(var_mapping, "time_position", None) or getattr(ref, "time_position", None):
        general["time_position"] = position
    grid_res = reference_grid_res(ref, var_mapping)
    if grid_res is not None:
        general["grid_res"] = grid_res
    if fulllist := getattr(var_mapping, "fulllist", None) or ref.fulllist:
        general["fulllist"] = fulllist

    source_data = {
        "general": general,
        "_registry_general": general.copy(),
        "_explicit_override": False,
        "_years_scope": "variable",
        "_dataset_years": list(ref.years or []),
    }
    if var_mapping:
        source_data.update(
            {
                "varname": var_mapping.varname,
                "varunit": var_mapping.varunit,
                "prefix": var_mapping.prefix,
                "suffix": var_mapping.suffix,
            }
        )
        if getattr(var_mapping, "vertical_datum", None) is not None:
            source_data["vertical_datum"] = dict(var_mapping.vertical_datum)
        if var_mapping.sub_dir:
            source_data["sub_dir"] = var_mapping.sub_dir
    return source_data


def _infer_ref_data_root(general_section, selected_vars, registry=None) -> str:
    """Fallback scan root when the GUI has no persisted ``_scan_root``.

    Runtime configs normally resolve sources through the registry, so derive
    the directory accepted by ``openbench ref scan`` from the selected
    sources' registry roots instead of leaving the scan field empty.
    """
    try:
        if registry is None:
            from openbench.data.registry.manager import get_registry

            registry = get_registry()
    except Exception:
        return ""
    roots = []
    for var_name in selected_vars:
        raw = general_section.get(f"{var_name}_ref_source", "")
        names = raw if isinstance(raw, list) else [raw]
        for name in names:
            if not name:
                continue
            try:
                dataset = registry.get_reference(name)
            except Exception:
                dataset = None
            root_dir = getattr(dataset, "root_dir", "") if dataset else ""
            if root_dir:
                roots.append(str(root_dir))
    from openbench.gui.path_utils import infer_common_scan_root, to_posix_path

    # Registry roots sit below the directory accepted by ``openbench ref scan``
    # (for example, Reference/Grid/MidRes). Strip that hierarchy first.
    scan_roots = []
    for root in roots:
        parts = to_posix_path(root).rstrip("/").split("/")
        marker_index = next(
            (index for index, part in enumerate(parts) if part.lower() in {"grid", "station"}),
            None,
        )
        if marker_index is None:
            break
        scan_roots.append("/".join(parts[:marker_index]) or "/")
    else:
        if scan_roots:
            try:
                return posixpath.commonpath(scan_roots)
            except ValueError:
                pass

    return infer_common_scan_root(roots)


def _confirm_create_root(parent, path: str, *, remote: bool = False) -> bool:
    language = get_language_manager().language
    question = "This remote folder does not exist. Create it?" if remote else "This folder does not exist. Create it?"
    answer = QMessageBox.question(
        parent,
        translate_text("Create Reference Folder", language),
        translate_text(question, language) + f"\n{path}",
        QMessageBox.Yes | QMessageBox.No,
        QMessageBox.No,
    )
    return answer == QMessageBox.Yes


class PageRefData(BasePage):
    """Reference Data configuration page."""

    PAGE_ID = "ref_data"
    PAGE_TITLE = "Reference Data"
    PAGE_SUBTITLE = "Configure reference data sources for each evaluation variable"
    CONTENT_EXPAND = True  # Allow content to fill available space
    zenodo_auto: QCheckBox | None = None
    _preview_busy = False

    def _registry(self):
        controller = getattr(self, "controller", None)
        is_remote = getattr(controller, "is_remote_mode", None)
        if callable(is_remote) and is_remote():
            from openbench.gui.remote_registry import get_registry

            return get_registry(controller)
        from openbench.data.registry.manager import get_registry

        return get_registry()

    def _clear_registry_cache(self):
        controller = getattr(self, "controller", None)
        is_remote = getattr(controller, "is_remote_mode", None)
        if callable(is_remote) and is_remote():
            from openbench.gui.remote_registry import clear_registry

            clear_registry(controller)
        else:
            from openbench.data.registry.manager import clear_registry_cache

            clear_registry_cache()

    def _setup_content(self):
        """Setup page content."""
        scan_group = QGroupBox("Reference Scan Root")
        scan_layout = QHBoxLayout(scan_group)

        self.data_root_input = QLineEdit()
        self.data_root_input.setPlaceholderText(
            "Directory to scan for reference datasets (e.g., /Volumes/work/Reference)"
        )
        # Use the saved local default without probing candidate directories.
        import os

        default_root = ""
        is_remote = getattr(self.controller, "is_remote_mode", None)
        if not (callable(is_remote) and is_remote()):
            from openbench.config.user_settings import resolve_reference_root

            default_root = resolve_reference_root() or os.environ.get("OPENBENCH_DATA_ROOT", "")
        self.data_root_input.setText(default_root)
        scan_layout.addWidget(self.data_root_input, stretch=1)

        self.btn_browse_root = QPushButton("Browse")
        self.btn_browse_root.clicked.connect(self._browse_data_root)
        scan_layout.addWidget(self.btn_browse_root)

        self.btn_scan = QPushButton("Scan for Datasets")
        self.btn_scan.setToolTip("Scan the data root directory for reference datasets and register new ones")
        self.btn_scan.clicked.connect(self._scan_data_root)
        scan_layout.addWidget(self.btn_scan)

        self.content_layout.addWidget(scan_group)
        hint = QLabel(
            "Choose the parent of Grid and Station. If it is missing, Scan asks before creating it. "
            "Enable Zenodo downloads below. An explicit project data root takes precedence."
        )
        hint.setWordWrap(True)
        self.content_layout.addWidget(hint)
        self.root_preview = QLabel()
        self.root_preview.setWordWrap(True)
        self.root_preview.hide()
        self.data_root_input.textChanged.connect(self.root_preview.hide)
        self.content_layout.addWidget(self.root_preview)

        mgr = self._registry()
        ref_count = len(mgr.list_references())
        self.registry_label = QLabel(f"Registry: {ref_count} datasets available")
        self.content_layout.addWidget(self.registry_label)

        self.zenodo_auto = QCheckBox("Download missing grid data from Zenodo when running")
        self._load_zenodo_setting()
        self.zenodo_auto.toggled.connect(self._save_zenodo_setting)
        self.content_layout.addWidget(self.zenodo_auto)
        self.availability_hint = QLabel()
        self.availability_hint.setWordWrap(True)
        self.content_layout.addWidget(self.availability_hint)

        # Container for variable groups
        self.var_container = QWidget()
        self.var_layout = QVBoxLayout(self.var_container)
        self.var_layout.setContentsMargins(0, 0, 0, 0)
        self.var_layout.setSpacing(15)

        self.content_layout.addWidget(self.var_container)

        # Store references to per-variable combo boxes and advanced fields
        self._var_combos: Dict[str, QComboBox] = {}
        self._var_advanced_fields: Dict[str, Dict[str, QLineEdit | TimePositionCombo]] = {}
        # Structure: _source_configs[var_name][source_name] = {"general": {...}, ...}
        self._source_configs: Dict[str, Dict[str, Any]] = {}

        validate_layout = QHBoxLayout()
        validate_layout.addStretch()
        self.validate_btn = QPushButton("Validate Data")
        self.validate_btn.setToolTip("Check files, variable names, time and spatial ranges for all data sources")
        self.validate_btn.clicked.connect(self._validate_data)
        validate_layout.addWidget(self.validate_btn)
        self.content_layout.addLayout(validate_layout)

    def _rebuild_variable_groups(self):
        """Rebuild variable groups based on selected evaluation items.

        Each variable gets a single combo box to select the registry dataset
        and a collapsible "Advanced" section with auto-filled fields.
        """
        if self._preview_busy:
            return
        # Clear existing
        while self.var_layout.count():
            child = self.var_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self._var_combos.clear()
        self._var_advanced_fields.clear()

        eval_items = self.controller.config.get("evaluation_items", {})
        selected = [k for k, v in eval_items.items() if v]

        if not selected:
            label = QLabel("No evaluation items selected. Please go back and select items.")
            label.setStyleSheet("color: #666; font-style: italic;")
            self.var_layout.addWidget(label)
            return

        self._reference_statuses = self._preview_reference_statuses(selected)
        for var_name in selected:
            group = QGroupBox(var_name.replace("_", " "))
            group_layout = QVBoxLayout(group)

            combo_layout = QHBoxLayout()
            combo_label = QLabel("Dataset:")
            combo_layout.addWidget(combo_label)

            combo = QComboBox()
            combo.setMinimumWidth(300)
            combo.setProperty("var_name", var_name)
            self._populate_registry_combo(combo, var_name)
            combo.currentIndexChanged.connect(lambda _idx, v=var_name, c=combo: self._on_dataset_selected(v, c))
            combo_layout.addWidget(combo, stretch=1)
            self._var_combos[var_name] = combo

            gear_btn = QPushButton("⚙")
            gear_btn.setFixedWidth(30)
            gear_btn.setToolTip("Manage datasets in Data Registry")
            gear_btn.clicked.connect(lambda: self.controller.go_to_page("registry"))
            combo_layout.addWidget(gear_btn)

            group_layout.addLayout(combo_layout)

            toggle_btn = QToolButton()
            toggle_btn.setText("Advanced")
            toggle_btn.setCheckable(True)
            toggle_btn.setChecked(False)
            toggle_btn.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
            toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            toggle_btn.setArrowType(Qt.RightArrow)

            advanced_widget = QWidget()
            advanced_form = QFormLayout(advanced_widget)
            advanced_form.setContentsMargins(20, 4, 0, 4)

            fields = {}
            for field_name in ("varname", "varunit", "sub_dir", "prefix", "suffix"):
                le = QLineEdit()
                le.setPlaceholderText("(auto-filled from registry)")
                le.setProperty("var_name", var_name)
                le.setProperty("field_name", field_name)
                le.editingFinished.connect(lambda v=var_name: self._on_advanced_field_edited(v))
                advanced_form.addRow(field_name + ":", le)
                fields[field_name] = le

            position = TimePositionCombo()
            position.set_position(None, "auto")
            position.currentIndexChanged.connect(
                lambda _, v=var_name: self._on_advanced_field_edited(v, "time_position")
            )
            advanced_form.addRow("Time Position:", position)
            fields["time_position"] = position
            self._var_advanced_fields[var_name] = fields
            advanced_widget.setVisible(False)

            def _toggle_advanced(checked, btn=toggle_btn, widget=advanced_widget):
                widget.setVisible(checked)
                btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)

            toggle_btn.toggled.connect(_toggle_advanced)

            group_layout.addWidget(toggle_btn)
            group_layout.addWidget(advanced_widget)

            self.var_layout.addWidget(group)

        self.var_layout.addStretch()

    def _browse_data_root(self):
        """Browse for reference data root directory."""
        if self._preview_busy:
            return
        original = self.data_root_input.text()
        path = browse_directory(self.controller, self, "Select Reference Scan Root", original.strip())
        if not path:
            return
        if self.controller.is_remote_mode():
            self.data_root_input.setText(path)
            return
        from openbench.data.path_guidance import reference_overview
        from shiboken6 import isValid

        self._preview_busy = True
        try:
            path = self._confirm_local_root(path)
            if not path:
                return
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                counts = call_responsive(lambda: reference_overview(Path(path)))
            finally:
                QApplication.restoreOverrideCursor()
        finally:
            self._preview_busy = False
        if not isValid(self.data_root_input) or self.data_root_input.text() != original:
            return
        self.data_root_input.setText(path)
        self.root_preview.setText("Candidate folders · " + " · ".join(f"{k} {v}" for k, v in counts.items()))
        get_language_manager().apply(self.root_preview)
        self.root_preview.show()

    def _confirm_local_root(self, path):
        from openbench.data.path_guidance import suggest_reference_root

        suggested = call_responsive(lambda: suggest_reference_root(Path(path)))
        if not suggested:
            return path
        language = get_language_manager().language
        answer = QMessageBox.question(
            self,
            translate_text("Reference Scan Root", language),
            translate_text("Use the parent of Grid and Station instead?", language) + f"\n{suggested}",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        return str(suggested) if answer == QMessageBox.Yes else None

    def _scan_data_root(self):
        """Scan the data root for new reference datasets."""
        from openbench.gui.pages._scan_worker import scan_busy

        if self._preview_busy or scan_busy(self):
            return
        data_root = self.data_root_input.text().strip()
        if not data_root:
            QMessageBox.warning(self, "No Path", "Please enter or browse for the reference data root directory.")
            return

        # Disable before any remote round trip: the existence check below
        # spins a nested event loop, so a second click would re-enter this
        # handler and orphan the first worker.
        self.btn_scan.setEnabled(False)
        started = False
        try:
            from openbench.gui.path_utils import remote_exec_context

            worker_kwargs = remote_exec_context(self.controller, self)
            if worker_kwargs is None:
                return

            import os

            from openbench.config.adapter import UNRESOLVED_ENV_RE

            if not worker_kwargs:
                data_root = os.path.expanduser(os.path.expandvars(data_root))
            if not data_root.strip() or UNRESOLVED_ENV_RE.search(data_root):
                QMessageBox.warning(
                    self, "Invalid Path", "Please enter a reference directory without unresolved variables."
                )
                return

            if worker_kwargs:
                from openbench.gui.path_utils import _remote_directory_exists
                from openbench.gui.widgets.remote_config import _safe_remote_path
                from openbench.remote.ssh import SSHConnectionError

                ssh = worker_kwargs["ssh_manager"]
                try:
                    if not _remote_directory_exists(ssh, data_root):
                        quoted = _safe_remote_path(data_root)
                        if data_root.startswith("~") and not data_root.startswith("~/"):
                            raise ValueError(f"Invalid remote directory: {data_root}")
                        absolute = quoted if data_root.startswith(("/", "~/")) else f'"$PWD"/{quoted}'
                        stdout, stderr, status = execute_responsive(
                            ssh, f"test ! -e {quoted} && test ! -L {quoted} && printf '%s\\n' {absolute}", timeout=10
                        )
                        path = stdout.rstrip("\n")
                        if status or not posixpath.isabs(path) or "\n" in path:
                            raise OSError(stderr.strip() or f"Cannot use remote directory: {data_root}")
                        if not _confirm_create_root(self, path, remote=True):
                            return
                        _, stderr, status = execute_responsive(ssh, f"mkdir -p -- {quoted}", timeout=30)
                        if status:
                            raise OSError(stderr.strip() or f"Cannot create remote directory: {data_root}")
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Invalid Path", str(exc))
                    return
                except SSHConnectionError:
                    QMessageBox.warning(
                        self,
                        "Connection Lost",
                        "The SSH session dropped. Reconnect on the Runtime Environment page and try again.",
                    )
                    return
            else:
                from openbench.config.user_settings import remember_reference_root

                if data_root.startswith("~"):
                    QMessageBox.warning(self, "Invalid Path", f"Cannot expand home directory: {data_root}")
                    return
                data_root = self._confirm_local_root(os.path.abspath(data_root))
                if not data_root:
                    return
                try:
                    if not os.path.isdir(data_root):
                        if os.path.lexists(data_root):
                            raise NotADirectoryError(f"Not a directory: {data_root}")
                        if not _confirm_create_root(self, data_root):
                            return
                        Path(data_root).mkdir(parents=True, exist_ok=True)
                except (ValueError, OSError) as exc:
                    QMessageBox.warning(self, "Invalid Path", str(exc))
                    return
                try:
                    remember_reference_root(data_root)
                except OSError as exc:
                    QMessageBox.warning(self, "Cannot Save Reference Root", str(exc))
                    return
                self.data_root_input.setText(data_root)
                os.environ["OPENBENCH_REF_ROOT"] = data_root
                # Re-expand bundled paths even if discovery finds no new datasets.
                self._clear_registry_cache()
                self.save_to_config()

            progress = QProgressDialog(
                "Scanning reference datasets...", "Cancel" if worker_kwargs else None, 0, 0, self
            )
            progress.setWindowTitle("Scanning")
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            canceled = getattr(progress, "canceled", None)
            if worker_kwargs and canceled is not None and hasattr(canceled, "connect"):
                canceled.connect(lambda: self._finish_scan_worker(cancel=True))

            from openbench.gui.pages._scan_worker import FindDatasetsWorker

            self._scan_was_remote = bool(worker_kwargs)
            self._scan_remote_context = (data_root, dict(worker_kwargs)) if worker_kwargs else None

            worker = FindDatasetsWorker(data_root, remember_root=self._scan_was_remote, **worker_kwargs)
            self._scan_worker = worker
            self._scan_progress = progress
            worker.finished_with_result.connect(self._on_scan_data_root_finished)
            worker.failed.connect(self._on_scan_data_root_failed)
            worker.finished.connect(worker.deleteLater)
            worker.start()
            progress.show()
            started = True
        finally:
            if not started:
                self.btn_scan.setEnabled(True)

    def _detach_scan_worker(self, worker):
        """Keep an unparented QThread alive until Qt emits finished."""
        from openbench.gui.widgets._task_worker import detach_worker

        detach_worker(worker, _DETACHED_SCAN_WORKERS)

    def _finish_scan_worker(self, cancel: bool = False):
        progress = getattr(self, "_scan_progress", None)
        if progress is not None:
            progress.close()
            progress.deleteLater()
        worker = getattr(self, "_scan_worker", None)
        if worker is not None:
            if cancel:
                from openbench.gui.widgets._task_worker import safe_disconnect

                # The page slots are the only receivers of these signals.
                safe_disconnect(worker.finished_with_result, worker.failed)
                if worker.isRunning():
                    worker.requestInterruption()
                    worker.quit()
                    worker.wait(3000)
            if worker.isRunning():
                self._detach_scan_worker(worker)
        self._scan_progress = None
        self._scan_worker = None
        self.btn_scan.setEnabled(True)

    def hideEvent(self, event):
        if cancel := getattr(self, "_inspection_cancel", None):
            cancel.set()
        super().hideEvent(event)

    def closeEvent(self, event):
        if cancel := getattr(self, "_inspection_cancel", None):
            cancel.set()
        self._finish_scan_worker(cancel=True)
        self._finish_register_worker(cancel=True)
        super().closeEvent(event)

    def _finish_register_worker(self, cancel: bool = False):
        progress = getattr(self, "_register_progress", None)
        if progress is not None:
            progress.close()
            progress.deleteLater()
        worker = getattr(self, "_register_worker", None)
        if worker is not None:
            if cancel:
                from openbench.gui.widgets._task_worker import safe_disconnect

                safe_disconnect(worker.finished_with_result, worker.failed)
                if worker.isRunning():
                    worker.requestInterruption()
                    worker.quit()
                    worker.wait(3000)
            if worker.isRunning():
                self._detach_scan_worker(worker)
        self._register_progress = None
        self._register_worker = None
        self.btn_scan.setEnabled(True)

    def _choose_scanned_nc_variables(self, variants, existing_names: set[str]) -> None:
        from openbench.gui.dialogs.data_discovery import choose_nc_variable

        registry = self._registry()
        for variant in variants:
            existing = (
                registry.get_reference(variant.registry_name) if variant.registry_name in existing_names else None
            )
            existing_vars = existing.variables if existing is not None else {}
            inspections = getattr(variant, "nc_inspections", None)
            if inspections is None:
                inspections = {}
                variant.nc_inspections = inspections
            for var_name, sub_dir in variant.variables.items():
                if var_name in existing_vars:
                    continue
                nc_info = inspections.setdefault(var_name, {})
                all_vars = nc_info.get("all_data_vars", [])
                if len(all_vars) <= 1:
                    continue
                chosen = choose_nc_variable(self, var_name, sub_dir, all_vars)
                if chosen:
                    nc_info["varname"] = chosen
                    for item in all_vars:
                        if item.get("name") == chosen:
                            nc_info["varunit"] = item.get("unit", "")
                            break

    def _start_register_worker(self, variants):
        from openbench.gui.pages._scan_worker import RegisterScannedDatasetsWorker

        remote_register_kwargs = {}
        remote_context = getattr(self, "_scan_remote_context", None)
        if remote_context:
            data_root, worker_kwargs = remote_context
            remote_register_kwargs = {"data_root": data_root, **worker_kwargs}

        progress = QProgressDialog(
            "Registering selected reference datasets...",
            "Cancel" if remote_register_kwargs else None,
            0,
            0,
            self,
        )
        progress.setWindowTitle("Registering")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        canceled = getattr(progress, "canceled", None)
        if remote_register_kwargs and canceled is not None and hasattr(canceled, "connect"):
            canceled.connect(lambda: self._finish_register_worker(cancel=True))

        self.btn_scan.setEnabled(False)
        worker = RegisterScannedDatasetsWorker(variants, **remote_register_kwargs)
        self._register_worker = worker
        self._register_progress = progress
        worker.finished_with_result.connect(lambda result: self._on_register_finished(len(variants), result))
        worker.failed.connect(self._on_register_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        progress.show()

    def _on_register_failed(self, message: str):
        self._finish_register_worker()
        QMessageBox.critical(self, "Scan Failed", f"Error registering scanned datasets: {message}")
        logger.error("Data scan registration failed: %s", message)

    def _on_register_finished(self, selected: int, result):
        self._finish_register_worker()
        self._clear_registry_cache()
        self._refresh_registry_after_scan()

        from openbench.gui.pages._scan_worker import show_registration_result

        show_registration_result(self, selected, result)

    def _on_scan_data_root_failed(self, message: str):
        self._finish_scan_worker()
        QMessageBox.critical(self, "Scan Failed", f"Error scanning: {message}")
        logger.error("Data scan failed: %s", message)

    def _on_scan_data_root_finished(self, new_groups):
        self._finish_scan_worker()
        try:
            from openbench.gui.dialogs.data_discovery import DataDiscoveryDialog
            from openbench.gui.pages._scan_worker import show_scan_incomplete, unpack_scan_result

            new_groups, skipped = unpack_scan_result(new_groups)
            if getattr(self, "_scan_was_remote", False):
                # Refresh the remote snapshot even when the chosen root is empty.
                self._clear_registry_cache()
                self.save_to_config()
            self._available_registry_names = {
                variant.registry_name for group in new_groups for variant in group.variants.values()
            }
            if skipped:
                show_scan_incomplete(self, skipped)

            if not new_groups:
                self._refresh_registry_after_scan()
                if not skipped:
                    message = "No supported reference datasets found."
                    if self.zenodo_auto is not None:
                        if not self.zenodo_auto.isEnabled():
                            message = "No datasets found here. The project's custom Zenodo settings still apply."
                        elif self.zenodo_auto.isChecked():
                            message = (
                                "No datasets found here. Zenodo downloads are enabled for supported grid datasets."
                            )
                        else:
                            message = (
                                "No datasets found here. Enable Zenodo downloads to select supported grid datasets."
                            )
                        message = translate_text(message, get_language_manager().language)
                    QMessageBox.information(self, "Scan Complete", message)
                return

            existing_names = {ref.name for ref in self._registry().list_references()}
            dlg = DataDiscoveryDialog(new_groups, existing_names=existing_names, parent=self)
            if dlg.exec():
                selected = dlg.get_selected()
                if not selected:
                    self._refresh_registry_after_scan()
                    return

                variants = [variant for _base, _res, variant in selected]
                from openbench.gui.pages._scan_worker import inspect_and_register

                inspect_and_register(self, variants, existing_names)
            else:
                self._refresh_registry_after_scan()

        except InterruptedError:
            self._refresh_registry_after_scan()
            return
        except Exception as e:
            QMessageBox.critical(self, "Scan Failed", f"Error scanning: {e}")
            logger.exception("Data scan registration failed")

    def _refresh_registry_after_scan(self):
        """Report the scan count without hiding other registered choices."""
        registered = {ref.name for ref in self._registry().list_references()}
        available = getattr(self, "_available_registry_names", set())
        self.registry_label.setText(f"Registered datasets found in this folder: {len(registered & available)}")
        if isinstance(self.registry_label, QLabel):
            get_language_manager().apply(self.registry_label)
        self.load_from_config()

    def _preview_reference_statuses(self, variables):
        """Batch availability checks once per page visit, independent of download consent."""
        from openbench.data.path_guidance import reference_statuses
        from openbench.gui.config_manager import ConfigManager

        hint = "Grid previews use filenames. Merged station previews check fields and time endpoints. "
        if self._preview_busy:
            return getattr(self, "_reference_statuses", {})
        self._preview_busy = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        result = {}
        try:
            config = self.controller.config
            general = config.get("general", {})
            years = (int(general.get("syear", 2000)), int(general.get("eyear", 2020)))
            section = ConfigManager.build_reference_section(config, variables)
            kwargs = {"data_root": section.get("data_root", ""), "overrides": section.get("overrides", {})}
            if isinstance(section.get("zenodo"), dict):
                kwargs["zenodo"] = section["zenodo"]
                hint += "Zenodo indicates a project mapping only."
            else:
                hint += "Zenodo indicates catalog support only."
            registry = self._registry()
            if self.controller.is_remote_mode():
                # The SSH adapter keeps Qt responsive. Never probe remote paths on the desktop.
                result = registry.reference_statuses(variables, years, **kwargs)
                if result is None:
                    hint = (
                        "Remote OpenBench cannot preview custom Zenodo settings. Availability is unknown."
                        if "zenodo" in kwargs
                        else "Remote OpenBench lacks reference preview. Availability is unknown."
                    )
            else:
                result = call_responsive(lambda: reference_statuses(registry, variables, years, **kwargs))
        except Exception as exc:
            logger.warning("Reference preview failed: %s", exc)
            hint = "Reference preview failed. Use openbench check to verify availability."
        finally:
            QApplication.restoreOverrideCursor()
            self._preview_busy = False
        if getattr(self, "availability_hint", None) is not None:
            self.availability_hint.setText(hint)
            get_language_manager().apply(self.availability_hint)
        return result or {}

    def _status_label(self, variable, source):
        return getattr(self, "_reference_statuses", {}).get(variable, {}).get(source, "Unknown")

    def _populate_registry_combo(self, combo, var_name):
        """Populate registry combo with available reference datasets for this variable.

        Datasets with multiple resolutions are grouped: selecting one opens
        a resolution picker dialog.
        """
        combo.clear()
        combo.setProperty("i18n_reference_status", True)
        combo.addItem("-- Select from Registry --", None)

        try:
            mgr = self._registry()
            from openbench.data.path_guidance import preferred_station_sources

            refs_with_var = preferred_station_sources(
                mgr.references_for_variable(var_name),
                lambda ref: self._status_label(var_name, ref.name) in ("Local", "Partial"),
            )
            if refs_with_var:
                # Group by base name (strip _LowRes/_MidRes/_HigRes suffix)
                groups = {}
                for ref in refs_with_var:
                    base = ref.name
                    for suffix in ("_LowRes", "_MidRes", "_HigRes"):
                        if base.endswith(suffix):
                            base = base[: -len(suffix)]
                            break
                    if base not in groups:
                        groups[base] = []
                    groups[base].append(ref)

                for base_name in sorted(groups.keys()):
                    variants = groups[base_name]
                    if len(variants) == 1:
                        ref = variants[0]
                        mapping = get_mapping_value_case_insensitive(getattr(ref, "variables", {}) or {}, var_name)
                        spacing = reference_grid_res(ref, mapping)
                        label = f"{ref.name}  ({ref.data_type}, {ref.tim_res}, {spacing or 'stn'})"
                        combo.addItem(f"{label} [{self._status_label(var_name, ref.name)}]", ref.name)
                    else:
                        # Multiple resolutions available — show as group
                        res_labels = []
                        for v in sorted(variants, key=lambda r: r.name):
                            resolution = v.name.removeprefix(base_name + "_") if v.name != base_name else v.data_type
                            res_labels.append(f"{resolution} [{self._status_label(var_name, v.name)}]")
                        label = f"{base_name}  ({' / '.join(res_labels)})"
                        # Store the list of variant names for resolution picker
                        combo.addItem(label, {"group": base_name, "variants": [v.name for v in variants]})
            else:
                combo.addItem("(No registry datasets for this variable)", None)
        except Exception as exc:
            logger.warning("Registry unavailable while populating %s: %s", var_name, exc)
            combo.addItem("(Registry not available)", None)
        get_language_manager().apply(combo)

    def _on_dataset_selected(self, var_name: str, combo: QComboBox):
        """Handle dataset selection from the combo box.

        For multi-resolution groups, opens the resolution picker.
        Looks up the dataset + variable from the registry, fills the
        advanced fields, and stores the result in ``_source_configs``.
        """
        combo_data = combo.currentData()
        previous = self._source_configs.get(var_name, {})
        had_overrides = any(data.get("_explicit_override") for data in previous.values())
        if not combo_data:
            # Placeholder selected — clear source config for this variable
            self._source_configs.pop(var_name, None)
            self._clear_advanced_fields(var_name)
            self.save_to_config()
            if had_overrides:
                self._update_variable_status(var_name)
            return

        if isinstance(combo_data, dict) and "group" in combo_data:
            source_name = self._pick_resolution(combo_data, var_name)
            if not source_name:
                # Cancelling the resolution picker must preserve the saved selection.
                if previous:
                    self._select_combo_source(combo, next(iter(previous)))
                else:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(0)
                    combo.blockSignals(False)
                return
            self._select_combo_source(combo, source_name)
        else:
            source_name = combo_data

        try:
            controller = getattr(self, "controller", None)
            is_remote = getattr(controller, "is_remote_mode", None)
            source_data = (
                _registry_source_data(var_name, source_name, self._registry())
                if callable(is_remote) and is_remote()
                else _registry_source_data(var_name, source_name)
            )
            if source_data is None:
                QMessageBox.warning(self, "Not Found", f"Dataset '{source_name}' not found in registry.")
                return

            # Store as the single source for this variable
            self._source_configs[var_name] = {source_name: source_data}
            self._fill_advanced_fields(var_name, source_data)
            self.save_to_config()
            if had_overrides:
                self._update_variable_status(var_name)

        except ImportError:
            QMessageBox.warning(self, "Error", "Registry module not available.")

    def _select_combo_source(self, combo: QComboBox, source_name: str):
        """Make combo state reflect a resolved dataset name instead of a group row."""
        combo.blockSignals(True)
        try:
            for i in range(combo.count()):
                if combo.itemData(i) == source_name:
                    combo.setCurrentIndex(i)
                    return
            label = source_name
            if getattr(self, "_reference_statuses", None):
                label += f" [{self._status_label(combo.property('var_name'), source_name)}]"
            combo.addItem(label, source_name)
            if getattr(self, "_reference_statuses", None):
                get_language_manager().apply(combo)
            combo.setCurrentIndex(combo.count() - 1)
        finally:
            combo.blockSignals(False)

    def _fill_advanced_fields(self, var_name: str, source_data: dict):
        """Populate the Advanced fields from *source_data*."""
        fields = self._var_advanced_fields.get(var_name, {})
        for key, line_edit in fields.items():
            value = source_data.get(key, "")
            if key == "time_position":
                line_edit.set_position(value, (source_data.get("general") or {}).get(key) or "auto")
                continue
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            line_edit.setText(str(value) if value else "")

    def _clear_advanced_fields(self, var_name: str):
        """Reset all Advanced fields for *var_name* to empty."""
        fields = self._var_advanced_fields.get(var_name, {})
        for key, line_edit in fields.items():
            if key == "time_position":
                line_edit.set_position(None, "auto")
            else:
                line_edit.setText("")

    def _on_advanced_field_edited(self, var_name: str, changed_field: str | None = None):
        """Persist manual overrides from the Advanced fields back to _source_configs."""
        sources = self._source_configs.get(var_name, {})
        if not sources:
            return
        source_name = next(iter(sources))
        source_data = sources[source_name]

        path_fields = ("sub_dir", "prefix", "suffix")
        before = [source_data.get(key) or "" for key in path_fields]
        source_data["_explicit_override"] = True

        fields = self._var_advanced_fields.get(var_name, {})
        for key, line_edit in fields.items():
            if changed_field and key != changed_field:
                continue
            text = line_edit.currentData() if key == "time_position" else line_edit.text().strip()
            if text:
                source_data[key] = text
            else:
                source_data.pop(key, None)

        self.save_to_config()
        if before != [source_data.get(key) or "" for key in path_fields]:
            self._update_variable_status(var_name)

    def _update_variable_status(self, var_name):
        """Refresh edited file patterns without changing selection or other variables."""
        combo = self._var_combos[var_name]
        statuses = self._preview_reference_statuses([var_name])
        if self._var_combos.get(var_name) is not combo:
            return
        self._reference_statuses[var_name] = statuses.get(var_name, {})
        selected = combo.currentData()
        combo.blockSignals(True)
        try:
            self._populate_registry_combo(combo, var_name)
            if isinstance(selected, str):
                self._select_combo_source(combo, selected)
        finally:
            combo.blockSignals(False)

    def _pick_resolution(self, group_data, var_name):
        """Open resolution picker dialog for a multi-resolution dataset.

        Returns selected source_name or None if cancelled.
        """
        mgr = self._registry()
        base_name = group_data["group"]
        variant_names = group_data["variants"]

        variants = {}
        for vname in variant_names:
            ref = mgr.get_reference(vname)
            if ref:
                for suffix in ("_LowRes", "_MidRes", "_HigRes"):
                    if vname.endswith(suffix):
                        res_label = suffix[1:]
                        break
                else:
                    res_label = vname
                variants[res_label] = ref

        if not variants:
            return None

        # Let the user choose any registered resolution. A lower-frequency
        # variant such as LowRes/Month is a valid CLI/config choice and should
        # not be disabled just because a higher-frequency MidRes/Day variant
        # is also present.
        from openbench.gui.dialogs.data_discovery import ResolutionPickerDialog

        options = {}
        if getattr(self, "_reference_statuses", None):
            language = get_language_manager().language
            options["statuses"] = {
                res: translate_text(self._status_label(var_name, ref.name), language) for res, ref in variants.items()
            }
        dlg = ResolutionPickerDialog(base_name, variants, compatible=None, parent=self, variable=var_name, **options)
        if dlg.exec():
            res = dlg.selected_resolution()
            if res:
                # Map back to full registry name
                return variants[res].name
        return None

    def _save_zenodo_setting(self):
        config = self.controller.config
        if self.zenodo_auto is not None and config.get("_reference_zenodo") in (None, "auto"):
            if self.zenodo_auto.isChecked():
                config["_reference_zenodo"] = "auto"
            else:
                config.pop("_reference_zenodo", None)

    def _load_zenodo_setting(self):
        if self.zenodo_auto is None:
            return
        setting = self.controller.config.get("_reference_zenodo")
        custom = setting not in (None, "auto")
        self.zenodo_auto.setEnabled(not custom)
        self.zenodo_auto.setChecked(setting == "auto")
        self.zenodo_auto.setToolTip(
            "This project uses a custom Zenodo configuration. Edit it in the YAML file."
            if custom
            else "Use local files first. Download missing files for supported references into their data directories."
        )
        get_language_manager().apply(self.zenodo_auto)

    def load_from_config(self):
        """Load from config.

        For each variable, reads the ``{var}_ref_source`` value, restores
        all selected sources, and fills the advanced fields from the first
        source that the single-select GUI can display.
        """
        import os

        try:
            registry = self._registry()
        except Exception as exc:
            registry = None
            self.registry_label.setText("Registry: remote registry unavailable")
            logger.warning("Remote registry unavailable while loading reference data: %s", exc)

        self._load_zenodo_setting()

        # Clear existing source configs before reloading
        self._source_configs.clear()

        self._rebuild_variable_groups()

        ref_data = self.controller.config.get("ref_data", {})
        general_section = ref_data.get("general", {})
        def_nml = ref_data.get("def_nml", {})
        corrected_def_nml = ref_data.get("_legacy_corrected_wse_def_nml", {})
        saved_source_configs = ref_data.get("source_configs", {})

        # The scan root is GUI-only state. Runtime ``reference.data_root`` is
        # a separate explicit override and must not be inferred from this box.
        saved_data_root = ref_data.get("_scan_root", "")
        if not saved_data_root:
            eval_items_cfg = self.controller.config.get("evaluation_items", {})
            saved_data_root = (
                _infer_ref_data_root(
                    general_section,
                    [k for k, v in eval_items_cfg.items() if v],
                    registry,
                )
                if registry is not None
                else ""
            )
        if not saved_data_root and ref_data.get("_data_root_explicit"):
            saved_data_root = general_section.get("data_root", "")
        if saved_data_root:
            self.data_root_input.setText(saved_data_root)

        # Check if in remote mode using storage type
        from openbench.remote.storage import RemoteStorage

        is_remote = isinstance(self.controller.storage, RemoteStorage)
        ssh_manager = get_remote_ssh_manager(self.controller) if is_remote else None

        eval_items = self.controller.config.get("evaluation_items", {})
        selected = [k for k, v in eval_items.items() if v]

        for var_name in selected:
            key = f"{var_name}_ref_source"
            raw = general_section.get(key, "")
            source_names = [name for name in raw if name] if isinstance(raw, list) else ([raw] if raw else [])
            if not source_names:
                continue

            loaded_sources = {}
            first_source_data = None
            for source_name in source_names:
                # Try to restore from saved source_configs (compound key)
                compound_key = f"{var_name}::{source_name}"
                source_data = None

                explicit_override = False
                if compound_key in saved_source_configs and isinstance(saved_source_configs[compound_key], dict):
                    source_data = saved_source_configs[compound_key].copy()
                    source_data.setdefault("_explicit_override", True)
                    explicit_override = bool(source_data.get("_explicit_override"))

                # Fall back to def_nml file
                if source_data is None:
                    def_nml_path = def_nml.get(source_name, "")
                    source_data = {"def_nml_path": def_nml_path}

                    if def_nml_path:
                        nml_content = None

                        if is_remote:
                            if ssh_manager and ssh_manager.is_connected:
                                remote_path = self._resolve_remote_def_nml_path(ssh_manager, def_nml_path)
                                nml_content = self._load_remote_nml_content(ssh_manager, remote_path)
                        else:
                            full_path = self._resolve_def_nml_path(def_nml_path)
                            if full_path and os.path.exists(full_path):
                                try:
                                    from openbench.gui.config_manager import _read_definition

                                    nml_content = _read_definition(full_path)
                                except ValueError as e:
                                    logger.warning("Failed to load def_nml file %s: %s", full_path, e)

                        if nml_content:
                            explicit_override = True
                            if "general" in nml_content:
                                source_data["general"] = nml_content["general"].copy()
                            section_name = (
                                LEGACY_CORRECTED_WSE
                                if var_name == WATER_SURFACE_ELEVATION
                                and corrected_def_nml.get(source_name) == def_nml_path
                                else var_name
                            )
                            section = get_mapping_value_case_insensitive(nml_content, section_name)
                            if isinstance(section, dict):
                                source_data.update(section)
                            source_data["_explicit_override"] = True

                registry_data = None
                if registry is not None:
                    try:
                        registry_data = (
                            _registry_source_data(var_name, source_name, registry)
                            if is_remote
                            else _registry_source_data(var_name, source_name)
                        )
                    except ValueError as exc:
                        self.registry_label.setText(f"Registry: {exc}")
                        raise
                if registry_data:
                    if explicit_override:
                        from openbench.gui.config_manager import _reference_general_overrides

                        saved_general = _reference_general_overrides(source_data)
                        if "_years_scope" not in source_data and any(
                            key in saved_general for key in ("syear", "eyear")
                        ):
                            # Older GUI/namelist general years are dataset-wide overrides.
                            registry_data["_years_scope"] = "dataset"
                        registry_data["general"].update(saved_general)
                        # Imported overrides stay explicit even if equal to today's defaults.
                        for key in saved_general:
                            registry_data["_registry_general"].pop(key, None)
                        registry_data.update(
                            {
                                key: value
                                for key, value in source_data.items()
                                if key not in {"general", "_registry_general"}
                            }
                        )
                    else:
                        def_nml_path = source_data.get("def_nml_path") or def_nml.get(source_name, "")
                        if def_nml_path:
                            registry_data["def_nml_path"] = def_nml_path
                    registry_data["_explicit_override"] = explicit_override
                    source_data = registry_data
                else:
                    source_data["_explicit_override"] = explicit_override

                loaded_sources[source_name] = source_data
                if first_source_data is None:
                    first_source_data = source_data

            self._source_configs[var_name] = loaded_sources

            first_source_name = next(iter(loaded_sources))
            # Set the combo to the first matching item (block signals to avoid re-trigger)
            combo = self._var_combos.get(var_name)
            if combo:
                self._select_combo_source(combo, first_source_name)

            # Fill advanced fields from the first displayed source
            if first_source_data is not None:
                self._fill_advanced_fields(var_name, first_source_data)

        # Persist loaded state back
        if self._source_configs and (registry is not None or not is_remote):
            self.save_to_config()

    def _load_remote_nml_content(self, ssh_manager, def_nml_path: str) -> dict:
        """Load NML content from remote server."""
        import yaml

        if not def_nml_path:
            return None

        try:
            stdout, stderr, exit_code = execute_responsive(
                ssh_manager, f"cat {quote_remote_path(def_nml_path)}", timeout=30
            )
            if exit_code == 0 and stdout.strip():
                return yaml.safe_load(stdout) or {}
            else:
                print(f"Warning: Failed to read remote file {def_nml_path}: {stderr}")
        except Exception as e:
            print(f"Warning: Failed to load remote def_nml file {def_nml_path}: {e}")

        return None

    def _resolve_remote_def_nml_path(self, ssh_manager, def_nml_path: str) -> str:
        """Resolve def_nml path on remote server.

        Works the same way as _resolve_def_nml_path for local mode:
        to_absolute_path(def_nml_path, openbench_root)

        Handles both Unix and Windows local paths.
        """
        from openbench.gui.path_utils import to_posix_path

        if not def_nml_path:
            return ""

        # Get remote OpenBench path from config
        remote_openbench_path = self.controller.remote_settings().get("openbench_path", "")

        if not remote_openbench_path:
            return def_nml_path

        # Convert to POSIX format (forward slashes)
        path = to_posix_path(def_nml_path)

        # Handle Windows absolute paths (e.g., C:/Users/...)
        if len(path) >= 2 and path[1] == ":":
            # This is a Windows local path - extract relative part if contains /nml/
            if "/nml/" in path:
                relative_path = "nml/" + path.split("/nml/", 1)[1]
                return f"{remote_openbench_path.rstrip('/')}/{relative_path}"
            # Unknown Windows path - cannot convert to remote
            return path

        relative_path = path

        # If path contains /nml/, extract from that point (handles local temp paths)
        if "/nml/" in path:
            relative_path = "nml/" + path.split("/nml/", 1)[1]
        elif path.startswith("./"):
            relative_path = path[2:]
        elif path.startswith("/"):
            # Check if it's already a valid remote path
            if any(path.startswith(prefix) for prefix in ["/home/", "/share/", "/data/", "/work/", "/scratch/"]):
                return path
            if "/nml/" in path:
                relative_path = "nml/" + path.split("/nml/", 1)[1]
            else:
                return path

        # Same as local: to_absolute_path(def_nml_path, openbench_root)
        return f"{remote_openbench_path.rstrip('/')}/{relative_path}"

    def _resolve_def_nml_path(self, def_nml_path: str) -> str:
        """Resolve def_nml path to YAML file."""
        import os

        if not def_nml_path:
            return ""

        openbench_root = self._get_openbench_root()

        full_path = to_absolute_path(def_nml_path, openbench_root)

        # If already absolute and exists, return it
        if os.path.exists(full_path):
            return full_path

        # Try converting .nml to .yaml
        yaml_path = full_path.replace("nml-Fortran", "nml-yaml").replace(".nml", ".yaml")
        if os.path.exists(yaml_path):
            return yaml_path

        return full_path  # Return even if doesn't exist, let validation catch it

    def save_to_config(self):
        """Save to config.

        Each variable stores a source name as a string or a list of names in
        ``ref_data["general"]["{var}_ref_source"]``.
        """
        existing_ref_data = self.controller.config.get("ref_data", {})
        explicit_data_root = (
            existing_ref_data.get("general", {}).get("data_root", "")
            if existing_ref_data.get("_data_root_explicit")
            else ""
        )
        preserved = {
            key: value
            for key, value in existing_ref_data.items()
            if key not in {"general", "def_nml", "source_configs", "_scan_root", "_data_root_explicit"}
        }
        existing_general = existing_ref_data.get("general", {})
        general = {
            key: value
            for key, value in existing_general.items()
            if key != "data_root" and not key.endswith("_ref_source")
        }
        if explicit_data_root:
            general["data_root"] = explicit_data_root
        def_nml = {}
        source_configs = {}

        for var_name, sources in self._source_configs.items():
            if sources:
                source_names = [name for name in sources if name]
                if not source_names:
                    continue
                general[f"{var_name}_ref_source"] = source_names[0] if len(source_names) == 1 else source_names

                for source_name in source_names:
                    source_data = sources[source_name]
                    def_nml_path = source_data.get("def_nml_path", "")
                    if not def_nml_path:
                        basedir = self.controller.config.get("general", {}).get("basedir", "./output")
                        def_nml_path = f"{basedir}/nml/ref/{source_name}.yaml"
                    def_nml[source_name] = def_nml_path

                    compound_key = f"{var_name}::{source_name}"
                    source_configs[compound_key] = source_data.copy()
                    source_configs[compound_key]["_var_name"] = var_name

        ref_data = {
            **preserved,
            "general": general,
            "def_nml": def_nml,
            "source_configs": source_configs,
            "_scan_root": self.data_root_input.text().strip(),
            **({"_data_root_explicit": True} if explicit_data_root else {}),
        }
        self._save_zenodo_setting()
        self.controller.update_section("ref_data", ref_data)

        # Trigger namelist sync
        self.controller.sync_namelists()

    def validate(self) -> bool:
        """Validate page input - ensure all evaluation items have data sources."""
        from openbench.gui.validation import ValidationError, ValidationManager

        eval_items = self.controller.config.get("evaluation_items", {})
        selected = [k for k, v in eval_items.items() if v]

        manager = ValidationManager(self)

        for var_name in selected:
            sources = self._source_configs.get(var_name, {})
            if not sources:
                error = ValidationError(
                    field_name="data_source",
                    message=f"{var_name.replace('_', ' ')} is missing reference data source configuration",
                    page_id=self.PAGE_ID,
                    context={"var_name": var_name},
                )
                if not manager.show_error_and_focus(error):
                    return False

            for source_name, source_data in sources.items():
                general = source_data.get("general", {})
                var_config = source_data.get("var_config", {})
                varname = source_data.get("varname") or var_config.get("varname") or general.get("varname") or ""
                if not varname:
                    reply = QMessageBox.warning(
                        self,
                        "Variable Name Missing",
                        f"Variable name is not set for:\n\n"
                        f"Data source: {source_name}\n"
                        f"Variable: {var_name.replace('_', ' ')}\n\n"
                        f"Is this variable defined in the filter configuration?\n\n"
                        f"Click 'Yes' to continue, 'No' to go back and fix it.",
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    if reply == QMessageBox.No:
                        return False

                data_type = general.get("data_type", "grid")
                if data_type != "stn":
                    prefix = source_data.get("prefix") or general.get("prefix") or ""
                    suffix = source_data.get("suffix") or general.get("suffix") or ""
                    if not prefix and not suffix:
                        error = ValidationError(
                            field_name="prefix/suffix",
                            message=f"At least one of file prefix or suffix is required\n\nData source: {source_name}\nVariable: {var_name.replace('_', ' ')}",
                            page_id=self.PAGE_ID,
                            context={"var_name": var_name, "source_name": source_name},
                        )
                        if not manager.show_error_and_focus(error):
                            return False

                root_dir = general.get("root_dir", "") or general.get("dir", "")
                if not root_dir:
                    error = ValidationError(
                        field_name="root_dir",
                        message=f"Root directory is required\n\nData source: {source_name}\nVariable: {var_name.replace('_', ' ')}",
                        page_id=self.PAGE_ID,
                        context={"var_name": var_name, "source_name": source_name},
                    )
                    if not manager.show_error_and_focus(error):
                        return False

        self.save_to_config()
        return True

    def _validate_data(self):
        """Validate all configured data sources."""
        from openbench.gui.data_validator import DataValidator
        from openbench.gui.widgets.validation_dialog import ValidationProgressDialog, ValidationResultsDialog

        if not self._source_configs:
            QMessageBox.information(self, "No Data", "No data sources configured. Please add a data source first.")
            return

        general_config = self.controller.config.get("general", {})

        # Remote execution context (shared gathering point for scan/import/validate)
        from openbench.gui.path_utils import remote_exec_context

        context = remote_exec_context(self.controller, self)
        if context is None:
            return
        is_remote = bool(context)

        ref_data = self.controller.config.get("ref_data", {})
        reference_data_root = (
            ref_data.get("general", {}).get("data_root", "") if ref_data.get("_data_root_explicit") else ""
        )
        validator = DataValidator(
            is_remote=is_remote,
            ssh_manager=context.get("ssh_manager"),
            remote_openbench_root=context.get("openbench_path", ""),
            python_path=context.get("python_path", ""),
            conda_env=context.get("conda_env", ""),
            reference_data_root=reference_data_root,
        )

        progress_dialog = ValidationProgressDialog(validator, self._source_configs, general_config, parent=self)

        if progress_dialog.exec() == QDialog.Accepted:
            report = progress_dialog.get_report()
            if report:
                results_dialog = ValidationResultsDialog(report, parent=self)
                results_dialog.exec()
