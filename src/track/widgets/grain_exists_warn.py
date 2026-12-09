from PyQt6.QtWidgets import QMessageBox
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def check_grain_exists(
    num: int, source_dir_path: "Path", parent=None, attempt: int = 1
) -> tuple["Path", int] | tuple[None, None]:
    if not source_dir_path.exists():
        return source_dir_path, attempt - 1
    else:
        reply = QMessageBox.warning(
            parent,
            "Grain already exists.",
            (
                f"Grain with number {num} already exists in folder {source_dir_path.name}.<br>"
                "Press Save to rewrite data.<br>"
                "Press Cancel to cancel saving.<br>"
                f"Press Retry to try saving to folder Grain_{num}_{attempt}"
            ),
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Cancel
            | QMessageBox.StandardButton.Retry,
        )
        if reply == QMessageBox.StandardButton.Save:
            return source_dir_path, attempt - 1
        elif reply == QMessageBox.StandardButton.Retry:
            return check_grain_exists(
                num,
                source_dir_path.with_name(f"Grain_{num}_{attempt}"),
                parent,
                attempt + 1,
            )
        else:
            return None, None
