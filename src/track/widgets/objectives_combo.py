from __future__ import annotations

from pymmcore_plus import CMMCorePlus
from qtpy.QtCore import Slot  # type: ignore[attr-defined]
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSizePolicy, QWidget

from pymmcore_widgets._deprecated._device_widget import StateDeviceWidget
from pymmcore_widgets._util import guess_objective_or_prompt


class ObjectivesWidget(QWidget):
    """A QComboBox-based Widget to select the microscope objective.

    Parameters
    ----------
    objective_device : str | None
        Device label for the micromanager objective device. By default, it will be
        guessed using the
        [`CMMCorePlus.guessObjectiveDevices`][pymmcore_plus.core._mmcore_plus.CMMCorePlus.guessObjectiveDevices]
        method and a choice dialog will be presented if there are multiple options.
        This method looks for a micromanager device matching the default regex
        `re.compile("(.+)?(nosepiece|obj(ective)?)(turret)?s?", re.IGNORECASE)`.
        To change the search pattern, set
        [`CMMCorePlus.objective_device_pattern`][pymmcore_plus.core._mmcore_plus.CMMCorePlus.objective_device_pattern].
    parent : QWidget | None
        Optional parent widget, by default None
    mmcore : CMMCorePlus | None
        Optional [`pymmcore_plus.CMMCorePlus`][] micromanager core.
        By default, None. If not specified, the widget will use the active
        (or create a new)
        [`CMMCorePlus.instance`][pymmcore_plus.core._mmcore_plus.CMMCorePlus.instance].
    """

    def __init__(
        self,
        objective_device: str | None = None,
        *,
        parent: QWidget | None = None,
        mmcore: CMMCorePlus | None = None,
    ):
        super().__init__(parent=parent)
        self._mmc = mmcore or CMMCorePlus.instance()
        self._objective_device = objective_device or guess_objective_or_prompt(
            self._mmc, parent=self
        )
        self._combo = self._create_objective_combo(objective_device)

        lbl = QLabel("Objectives:")
        lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)

        self.setLayout(QHBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().addWidget(lbl)
        self.layout().addWidget(self._combo)

        self._mmc.events.systemConfigurationLoaded.connect(self._on_sys_cfg_loaded)
        self.destroyed.connect(self._disconnect)
        self._on_sys_cfg_loaded()

    def _disconnect(self) -> None:
        self._mmc.events.systemConfigurationLoaded.disconnect(self._on_sys_cfg_loaded)

    @Slot()
    def _on_sys_cfg_loaded(self) -> None:
        """When config is loaded, check objective still exists, recreate combo."""
        loaded = self._mmc.getLoadedDevices()
        if self._objective_device not in loaded:
            self._objective_device = None
        if len(loaded) > 1:
            if not self._objective_device:
                self._objective_device = guess_objective_or_prompt(
                    self._mmc, parent=self
                )
            self._combo.setParent(QWidget())
            self._combo = self._create_objective_combo(self._objective_device)
            self.layout().addWidget(self._combo)

    def _create_objective_combo(
        self, device_label: str | None
    ) -> StateDeviceWidget | QComboBox:
        if device_label:
            combo = StateDeviceWidget(device_label, parent=self, mmcore=self._mmc)
            combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            self.setMinimumWidth(0)
            combo.adjustSize()
            combo._combo.currentIndexChanged.connect(self._on_obj_changed)
        else:
            combo = QComboBox(parent=self)
            combo.setEnabled(False)
        return combo

    @Slot()
    def _on_obj_changed(self) -> None:
        self._mmc.events.pixelSizeChanged.emit(self._mmc.getPixelSizeUm() or 0.0)
