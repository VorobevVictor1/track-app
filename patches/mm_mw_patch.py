from napari_micromanager import get_main_window
from PyQt6.QtWidgets import QToolBar


def apply_mm_mw_patch():
    mw = get_main_window()

    for toolbar in mw.findChildren(QToolBar):
        if toolbar.windowTitle() in (
            "Objectives",
            "Configuration",
            "Channels",
            "Shutters",
        ):
            mw.removeToolBar(toolbar)
            toolbar.deleteLater()
