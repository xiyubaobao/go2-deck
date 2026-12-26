from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from station_log import LOG_DIRECTORY, StationLog, VIEW_LIMIT, read_tail
from ui.log_page import LogPage


class LogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def journal(self):
        journal = StationLog(self.directory)
        self.addCleanup(journal.close)
        return journal

    def test_log_directory_is_next_to_main(self):
        self.assertEqual(LOG_DIRECTORY, Path(__file__).resolve().parents[1] / "log")

    def test_open_folder_and_default_export_location(self):
        log = self.journal()
        log.append("INFO", "测试目录")
        log.close()
        page = LogPage(log)
        self.addCleanup(page.close)
        page.refresh()
        with patch("ui.log_page.QDesktopServices.openUrl", return_value=True) as launch:
            page.open_folder()
            self.assertEqual(Path(launch.call_args.args[0].toLocalFile()), self.directory.resolve())
        with patch("ui.log_page.QFileDialog.getSaveFileName", return_value=("", "")) as dialog:
            page.export.click()
            self.assertEqual(Path(dialog.call_args.args[2]).parent, self.directory.resolve())

    def test_worker_and_gui_entries_survive_close(self):
        log = self.journal()
        worker = Thread(target=lambda: [log.append("INFO", f"连接 {i}") for i in range(600)])
        worker.start()
        for i in range(600):
            log.append("MOVE", f"移动 {i}")
        worker.join()
        log.close()
        self.assertEqual(log.saved, 1200)
        file_rows = log.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(sum("连接" in row for row in file_rows), 600)
        self.assertEqual(sum("移动" in row for row in file_rows), 600)
        self.assertEqual(len(read_tail(log.path)), VIEW_LIMIT)
        self.assertEqual(read_tail(log.path), log.since(0)[1])

    def test_redact_and_no_fake_newlines(self):
        log = self.journal()
        log.append("WARN", "password=not-for-log")
        log.append("INFO", "密钥：" + "a" * 32)
        log.append("ERROR", "超时\n\t" + "0" * 32)
        log.close()
        content = log.path.read_text(encoding="utf-8")
        self.assertNotIn("not-for-log", content)
        self.assertNotIn("a" * 32, content)
        self.assertNotIn("0" * 32, content)
        self.assertEqual(len(content.splitlines()), 3)
        self.assertIn("超时", content)

    def test_write_failure_keeps_memory(self):
        file = self.directory / "file"
        file.write_text("unchanged", encoding="utf-8")
        log = StationLog(file)
        log.append("ERROR", "测试写入失败")
        log.close()
        self.assertIn("保存失败", log.failure)
        self.assertEqual(log.since(0)[1][0].message, "测试写入失败")
        self.assertEqual(file.read_text(encoding="utf-8"), "unchanged")

    def test_same_timestamp_does_not_overwrite_history(self):
        from datetime import datetime
        with patch("station_log.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 21, 12, 0)
            first = self.journal()
            second = self.journal()
            first.append("INFO", "first")
            second.append("INFO", "second")
            first.close()
            second.close()
        self.assertNotEqual(first.path, second.path)
        self.assertEqual(read_tail(first.path)[0].message, "first")
        self.assertEqual(read_tail(second.path)[0].message, "second")

    def test_history_filter_clear_and_export(self):
        old = self.journal()
        old.append("INFO", "历史会话")
        old.close()
        current = self.journal()
        current.append("INFO", "连接中")
        current.append("ERROR", "握手失败 TimeoutError")
        current.append("ERROR", "模式错误")
        page = LogPage(current)
        self.addCleanup(page.close)
        page.refresh()
        self.assertEqual(len(page.visible_entries()), 3)
        page.level.setCurrentText("ERROR")
        self.assertEqual(len(page.visible_entries()), 2)
        page.search.setText("timeout")
        self.assertEqual(len(page.visible_entries()), 1)
        target = self.directory / "export.txt"
        with patch("ui.log_page.QFileDialog.getSaveFileName", return_value=(str(target), "")), \
                patch("ui.log_page.QMessageBox.information"):
            page.export.click()
        self.assertEqual(read_tail(target), page.visible_entries())
        page.search.clear()
        page.level.setCurrentIndex(0)
        page.clear.click()
        page.refresh()
        self.assertFalse(page.visible_entries())
        current.append("INFO", "新记录")
        page.refresh()
        self.assertEqual(len(page.visible_entries()), 1)
        page.session.setCurrentIndex(1)
        self.assertEqual(page.visible_entries()[0].message, "历史会话")
        self.assertFalse(page.clear.isEnabled())
        page.session.setCurrentIndex(0)
        self.assertEqual(len(page.visible_entries()), 4)
        current.close()
        self.assertEqual(len(read_tail(current.path)), 4)
