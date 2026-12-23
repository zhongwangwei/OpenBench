# -*- coding: utf-8 -*-
"""
Scan confirmation dialog for simulation data.

Shows discovered cases with auto-detected model, lets user adjust
model per-case and confirm/cancel before populating the page.
"""

from typing import Any, Dict, List

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

from openbench.gui.localization import get_language_manager, translate_text
from openbench.util.names import model_display_name


class ScanConfirmDialog(QDialog):
    """Confirm scan results: cases discovered, model detected, user adjusts and accepts."""

    def __init__(
        self,
        discovered: List[tuple],  # [(label, nc_dir, prefix), ...]
        model_names: List[str],  # available model names
        auto_model: str,  # auto-detected model name (or "")
        match_info: str,  # human-readable match summary
        nc_var_count: int | None,  # None for a filename-only preview
        parent=None,
        case_models: Dict[str, str] | None = None,
        fixed_cases: set[str] | None = None,
        routing_choices: dict[str, dict] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Confirm Scan Results")
        self.setMinimumWidth(750)
        self.setMinimumHeight(400)

        self._discovered = discovered
        self._model_names = model_names
        self._auto_model = auto_model
        self._case_models = case_models or {}
        self._routing_choices = routing_choices or {}

        layout = QVBoxLayout(self)

        detected_models = {model for model in self._case_models.values() if model}
        if nc_var_count is None:
            summary = QLabel(f"Found <b>{len(discovered)}</b> cases. Variables not inspected.")
        elif auto_model or detected_models:
            summary = QLabel(f"Found <b>{len(discovered)}</b> cases with <b>{nc_var_count}</b> NC variables.\n")
        else:
            summary = QLabel(
                f"Found <b>{len(discovered)}</b> cases with "
                f"<b>{nc_var_count}</b> NC variables. "
                f"<span style='color:orange'>No model auto-detected.</span>"
            )
        get_language_manager().apply(summary)
        summary.setWordWrap(True)
        layout.addWidget(summary)

        if match_info:
            match_box = QPlainTextEdit(match_info)
            match_box.setReadOnly(True)
            match_box.setMaximumHeight(160)
            match_box.setStyleSheet("background: #f8f8f8; padding: 6px; border-radius: 4px;")
            layout.addWidget(match_box)

        layout.addWidget(QLabel("Select cases to run and assign models:"))

        self._table = QTableWidget(len(discovered), 4)
        self._table.setHorizontalHeaderLabels(["Run", "Case", "Path", "Model"])
        if self._routing_choices:
            title = translate_text("Model / Routing source", get_language_manager().language)
            self._table.horizontalHeaderItem(3).setText(title)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)

        self._checkboxes: List[QCheckBox] = []
        self._model_combos: List[QComboBox] = []

        for i, (label, nc_dir, prefix) in enumerate(discovered):
            # Checkbox
            cb = QCheckBox()
            cb.setChecked(True)
            self._checkboxes.append(cb)
            cell_widget = QWidget()
            cell_layout = QHBoxLayout(cell_widget)
            cell_layout.addWidget(cb)
            cell_layout.setAlignment(Qt.AlignCenter)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            self._table.setCellWidget(i, 0, cell_widget)

            # Label
            self._table.setItem(i, 1, QTableWidgetItem(label))

            # Path (truncated)
            path_item = QTableWidgetItem(nc_dir)
            path_item.setToolTip(nc_dir)
            self._table.setItem(i, 2, path_item)

            # Model combo
            combo = QComboBox()
            if choices := self._routing_choices.get(label):
                combo.addItem(translate_text("Choose routing source...", get_language_manager().language), "")
                for title, fields in choices.items():
                    combo.addItem(title, fields["model"])
                self._model_combos.append(combo)
                self._table.setCellWidget(i, 3, combo)
                continue
            combo.addItem("Select model...", "")
            detected_model = self._case_models.get(label) or auto_model
            fixed = label in (fixed_cases or ())
            for mn in [detected_model] if fixed else model_names:
                combo.addItem(model_display_name(mn), mn)
            combo.setEnabled(not fixed)
            if detected_model:
                idx = combo.findData(detected_model)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            self._model_combos.append(combo)
            self._table.setCellWidget(i, 3, combo)

        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self._table, stretch=1)

        sel_row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_all.clicked.connect(lambda: self._set_all(True))
        sel_row.addWidget(btn_all)
        btn_none = QPushButton("Deselect All")
        btn_none.clicked.connect(lambda: self._set_all(False))
        sel_row.addWidget(btn_none)

        # Register new model button
        self._btn_register = QPushButton("Register New Model...")
        self._btn_register.setToolTip("Open Data Registry to register a new model")
        sel_row.addWidget(self._btn_register)
        sel_row.addStretch()
        layout.addLayout(sel_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            self.setMaximumHeight(max(420, screen.availableGeometry().height() - 80))

    @property
    def register_button(self) -> QPushButton:
        """Expose the register button so the caller can connect it."""
        return self._btn_register

    def _set_all(self, checked: bool):
        for cb in self._checkboxes:
            cb.setChecked(checked)

    def accept(self):
        for i, (label, _, _) in enumerate(self._discovered):
            if (
                label in self._routing_choices
                and self._checkboxes[i].isChecked()
                and not self._model_combos[i].currentIndex()
            ):
                self._model_combos[i].setFocus()
                message = translate_text("Choose a routing source for this case.", get_language_manager().language)
                QMessageBox.warning(self, "River & Lake Routing", f"{label}\n{message}")
                return
        super().accept()

    def get_results(self) -> List[Dict[str, Any]]:
        """Return all discovered cases with their run-selection state."""
        results = []
        for i, (label, nc_dir, prefix) in enumerate(self._discovered):
            combo = self._model_combos[i]
            model = combo.currentData() or ""
            choice = None
            if choices := self._routing_choices.get(label):
                if not combo.currentIndex():
                    # Unselected alternatives cannot be enabled later without resolving their source.
                    continue
                choice = list(choices)[combo.currentIndex() - 1]
                prefix = choices[choice].get("prefix") or ""
            results.append(
                {
                    "label": label,
                    **({"routing_choice": choice} if choice else {}),
                    "nc_dir": nc_dir,
                    "prefix": prefix,
                    "model": model,
                    "checked": self._checkboxes[i].isChecked(),
                }
            )
        return results
