from PyQt6.QtCore import Qt, QAbstractTableModel, QModelIndex, QTimer
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTableView, QApplication

from src.track.data_model.data_models import SaveCalcData
from src.track.services.data_io import format_for_excel


class ResultTableModel(QAbstractTableModel):
    def __init__(self, data, headers):
        super().__init__()
        self._data = data
        self._headers = headers

    def data(self, index, role):
        if role == Qt.ItemDataRole.DisplayRole:
            # See below for the nested-list data structure.
            # .row() indexes into the outer list,
            # .column() indexes into the sub-list
            return self._data[index.row()][index.column()]

    def rowCount(self, index=QModelIndex()):
        # The `index` argument is not used for table models.
        # The length of the outer list.
        return len(self._data)

    def columnCount(self, index=QModelIndex()):
        # The `index` argument is not used for table models.
        # The following takes the first sub-list, and returns
        # the length (only works if all rows are an equal length)
        return len(self._headers)

    def headerData(self, section, orientation, role):
        # section is the index of the column/row.
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                return self._headers[section]

            if orientation == Qt.Orientation.Vertical:
                return str(section + 1)

    def add_row(self, row_data: SaveCalcData):
        self._data.append(format_for_excel(row_data))
        self.layoutChanged.emit()


class ResultsTableWindow(QWidget):
    def __init__(self, data=None, headers=None, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Counting results")
        self.resize(600, 400)

        layout = QVBoxLayout()
        self.setLayout(layout)

        self.table_view = QTableView()
        layout.addWidget(self.table_view)

        if data and headers:
            self.set_data(data, headers)

    def set_data(self, data, headers):
        self.model = ResultTableModel(data, headers)
        self.table_view.setModel(self.model)
        self.model.layoutChanged.connect(self.schedule_fit)
        self.schedule_fit()

    def schedule_fit(self):
        if self.isVisible():
            QTimer.singleShot(0, self.fit_window_to_table)

    def showEvent(self, event):
        super().showEvent(event)
        self.schedule_fit()

    def fit_window_to_table(self):
        self.table_view.resizeColumnsToContents()
        self.table_view.resizeRowsToContents()

        v_header = self.table_view.verticalHeader()
        width = (
            v_header.width() if (v_header is not None and v_header.isVisible()) else 0
        )
        for col in range(self.model.columnCount()):
            width += self.table_view.columnWidth(col)

        width += self.table_view.frameWidth() * 2 + 20

        h_header = self.table_view.horizontalHeader()
        height = (
            h_header.height() if (h_header is not None and h_header.isVisible()) else 0
        )
        for row in range(self.model.rowCount()):
            height += self.table_view.rowHeight(row)

        height += self.table_view.frameWidth() * 2 + 20

        layout = self.layout()
        if layout is not None:
            margins = layout.contentsMargins()
            width += margins.left() + margins.right()
            height += margins.top() + margins.bottom()

        screen = QApplication.primaryScreen()
        if screen is not None:
            screen_rect = screen.availableGeometry()
            max_w = int(screen_rect.width() * 0.9)
            max_h = int(screen_rect.height() * 0.9)
        else:
            max_w = int(1920 * 0.9)
            max_h = int(1080 * 0.9)

        self.resize(min(width, max_w), min(height, max_h))
