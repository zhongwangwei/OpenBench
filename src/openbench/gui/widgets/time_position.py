"""Timestamp conventions shared by the simulation and reference pages."""

from PySide6.QtCore import QSignalBlocker

from openbench.data.time_position import TIME_POSITIONS
from openbench.gui.widgets.no_scroll_widgets import NoScrollComboBox


class TimePositionCombo(NoScrollComboBox):
    def __init__(self):
        super().__init__()
        self.setToolTip(
            "Choose where the timestamp falls in the reporting interval. "
            "Use end for the last tick of an interval or the start of the next hour, day, month or year. "
            "Choose instant for a point measurement."
        )
        self.set_position(None)

    def set_position(self, value, inherited=None):
        with QSignalBlocker(self):
            self.clear()
            if inherited:
                self.addItem(f"Default ({inherited})", "")
            for position in TIME_POSITIONS:
                self.addItem(position, position)
            if value:
                index = self.findData(str(value).strip().lower())
                if index < 0:
                    # Preserve invalid imported values for the config validator.
                    self.addItem(str(value), value)
                    index = self.count() - 1
                self.setCurrentIndex(index)
