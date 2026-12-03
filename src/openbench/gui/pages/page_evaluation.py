# -*- coding: utf-8 -*-
"""
Evaluation Items selection page.
"""

from openbench.core.evaluation_items import EVALUATION_ITEMS
from openbench.gui.pages.base_page import BasePage
from openbench.gui.config_manager import migrate_gui_variable_config
from openbench.gui.widgets import CheckboxGroup


class PageEvaluation(BasePage):
    """Evaluation Items selection page."""

    PAGE_ID = "evaluation_items"
    PAGE_TITLE = "Evaluation Items"
    PAGE_SUBTITLE = "Select the variables to evaluate"
    CONTENT_EXPAND = True  # Allow content to fill available space

    def _setup_content(self):
        """Setup page content."""
        self.checkbox_group = CheckboxGroup(EVALUATION_ITEMS)
        self.checkbox_group.selection_changed.connect(self._on_selection_changed)
        self.content_layout.addWidget(self.checkbox_group)

    def _on_selection_changed(self, _selection):
        """Handle selection changes."""
        self.save_to_config()

    def load_from_config(self):
        """Load from config."""
        config = migrate_gui_variable_config(self.controller.config)
        self.checkbox_group.set_selection(config.get("evaluation_items", {}))

    def save_to_config(self):
        """Save to config."""
        selection = self.checkbox_group.get_selection()
        self.controller.update_section("evaluation_items", selection)

        # Trigger namelist sync (evaluation items affect filtering)
        self.controller.sync_namelists()

    def validate(self) -> bool:
        """Validate page input."""
        from openbench.gui.validation import FieldValidator, ValidationManager

        selection = self.checkbox_group.get_selection()
        error = FieldValidator.selection_required(
            selection, "evaluation_items", "Please select at least one evaluation item", page_id=self.PAGE_ID
        )

        if error:
            manager = ValidationManager(self)
            if not manager.show_error_and_focus(error):
                return False

        self.save_to_config()
        return True
