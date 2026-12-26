from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHeaderView, QHBoxLayout,
    QLineEdit, QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from station_log import Entry, LEVELS, VIEW_LIMIT, read_tail
from .graphics import MINT, AMBER, BLUE, RED
from .panels import button, heading, label, panel


class LogPage(QWidget):
    def __init__(self, journal):
        super().__init__()
        self.journal = journal
        self.position = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        card, col = panel(pad=16)
        layout.addWidget(card)
        head = heading("log", "运行记录")
        self.session = QComboBox()
        self.session.addItem("本次运行")
        try:
            files = sorted(journal.directory.glob("go2-*.log"), reverse=True)
            for path in files:
                if path != journal.path and path.is_file():
                    name = path.stem[4:19]
                    self.session.addItem(f"{name[:4]}-{name[4:6]}-{name[6:8]}  "
                                         f"{name[9:11]}:{name[11:13]}:{name[13:15]}", path)
        except OSError:
            pass
        self.session.currentIndexChanged.connect(self.change_session)
        head.addWidget(self.session)
        folder = button("打开目录")
        folder.clicked.connect(self.open_folder)
        head.addWidget(folder)
        self.export = button("导出当前列表")
        self.export.setToolTip("将筛选后可见的记录另存为 UTF-8 文本文件")
        self.export.clicked.connect(self.export_visible)
        head.addWidget(self.export)
        col.addLayout(head)

        tools = QHBoxLayout()
        self.level = QComboBox()
        self.level.addItems(["全部类型", *LEVELS])
        self.level.currentIndexChanged.connect(self.apply_filter)
        tools.addWidget(self.level)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索时间、错误类型或内容")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.apply_filter)
        tools.addWidget(self.search, 1)
        self.follow = QCheckBox("自动滚动")
        self.follow.setChecked(True)
        self.follow.toggled.connect(self.scroll_end)
        tools.addWidget(self.follow)
        self.clear = button(" 清空显示", "link", "trash")
        self.clear.setToolTip("仅清空本次运行的列表，保留磁盘日志")
        self.clear.clicked.connect(self.clear_view)
        tools.addWidget(self.clear)
        col.addLayout(tools)

        table = self.table = QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(["时间", "类型", "内容"])
        table.verticalHeader().hide()
        table.setColumnWidth(0, 133)
        table.setColumnWidth(1, 84)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        col.addWidget(table)
        self.status = label("", "small")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.status.setWordWrap(True)
        col.addWidget(self.status)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh)
        self.refresh_timer.setInterval(200)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.refresh_timer.start()

    def hideEvent(self, event):
        self.refresh_timer.stop()
        super().hideEvent(event)

    def refresh(self):
        if self.session.currentIndex() == 0:
            self.position, rows = self.journal.since(self.position)
            self.add_rows(rows)
        self.update_status()

    def clear_view(self):
        self.position = self.journal.count
        self.table.setRowCount(0)
        self.update_status()

    def change_session(self):
        path = self.session.currentData()
        self.clear.setEnabled(path is None)
        self.table.setRowCount(0)
        if path is None:
            self.position = 0
            self.refresh()
        else:
            try:
                self.add_rows(read_tail(path))
            except OSError:
                QMessageBox.warning(self, "读取失败", "历史日志文件已移走或无法读取。")
            self.update_status()

    def matches(self, entry):
        return ((not self.level.currentIndex() or entry.level == self.level.currentText())
                and self.search.text().strip().casefold() in entry.line().casefold())

    def add_rows(self, rows):
        if not rows:
            return
        table = self.table
        table.setUpdatesEnabled(False)
        for entry in rows:
            if table.rowCount() >= VIEW_LIMIT:
                table.removeRow(0)
            row = table.rowCount()
            table.insertRow(row)
            for col, value in enumerate((entry.timestamp[11:], entry.level, entry.message)):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.UserRole, entry.timestamp)
                    item.setToolTip(entry.timestamp)
                if col == 1:
                    item.setForeground(QColor({"ERROR": RED, "WARN": AMBER, "MOVE": MINT}.get(value, BLUE)))
                if col == 2:
                    item.setToolTip(entry.message)
                table.setItem(row, col, item)
            table.setRowHidden(row, not self.matches(entry))
            table.resizeRowToContents(row)
        table.setUpdatesEnabled(True)
        self.scroll_end()

    def entry(self, row):
        return Entry(self.table.item(row, 0).data(Qt.UserRole),
                     self.table.item(row, 1).text(), self.table.item(row, 2).text())

    def visible_entries(self):
        return [self.entry(i) for i in range(self.table.rowCount()) if not self.table.isRowHidden(i)]

    def apply_filter(self):
        for row in range(self.table.rowCount()):
            self.table.setRowHidden(row, not self.matches(self.entry(row)))
        self.scroll_end()
        self.update_status()

    def scroll_end(self):
        if self.follow.isChecked():
            self.table.scrollToBottom()

    def update_status(self):
        journal = self.journal
        path = self.session.currentData() or journal.path
        path = journal.physical_directory / path.name
        count = self.table.rowCount()
        visible = count - sum(self.table.isRowHidden(i) for i in range(count))
        self.export.setEnabled(bool(visible))
        state = journal.failure or f"本次已保存 {journal.saved} 条"
        self.status.setStyleSheet(f"color: {RED};" if journal.failure else "")
        self.status.setText(f"{state}    ·    显示 {visible} / {count} 条    ·    最多显示最近 {VIEW_LIMIT} 条\n{path}")

    def open_folder(self):
        directory = str(self.journal.physical_directory)
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(directory)):
            QMessageBox.warning(self, "无法打开目录", directory)

    def export_visible(self):
        rows = self.visible_entries()
        target, _ = QFileDialog.getSaveFileName(
            self, "导出当前可见日志", str(self.journal.physical_directory / "Go2-日志.txt"),
            "文本文件 (*.txt);;日志文件 (*.log)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if not target:
            return
        path = Path(target)
        try:
            if (path.resolve().parent == self.journal.directory.resolve()
                    and path.name.lower().startswith("go2-") and path.suffix.lower() == ".log"):
                QMessageBox.warning(self, "请选择其他文件", "该文件名保留给自动日志，请换一个名称或目录。")
                return
            path.write_text("".join(entry.line() for entry in rows), encoding="utf-8-sig")
        except OSError:
            QMessageBox.warning(self, "导出失败", "请检查目录写入权限及剩余空间。")
            return
        QMessageBox.information(self, "导出成功", f"已保存 {len(rows)} 条日志。\n{path}")
