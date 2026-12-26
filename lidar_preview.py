"""Offline viewer for recorded odom scans. Never opens a robot connection."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QVBoxLayout, QMessageBox

from communication.lidar import Pose, project
from ui.graphics import AMBER, icon
from ui.lidar import RadarView
from ui.panels import badge, button, label, picture
from ui.theme import apply_light_theme, create_application

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parents[1] / "Go2_EDU_GitHub_Course" / "Go2_EDU_GitHub_Course" / "03_激光雷达自主避障" / "records"
EXAMPLE = Pose(.90, .50, 0.)


def load_points(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data["frame_id"]) != "odom":
            raise ValueError("坐标系不匹配")
        return data["points"]


class Replay(QFrame):
    def __init__(self, paths):
        super().__init__()
        apply_light_theme(QApplication.instance())
        self.paths = paths
        self.index = 0
        self.setWindowTitle("Go2 · 离线雷达回放")
        self.setObjectName("card")
        self.resize(930, 570)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 0, 1, 1)
        layout.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(13, 8, 10, 8)
        head.setSpacing(6)
        self.symbol = picture("radar")
        self.title = label("地图与雷达", "heading")
        self.tag = label("")
        badge(self.tag, "离线回放", AMBER)
        for widget in (self.symbol, self.title, self.tag):
            head.addWidget(widget)
        head.addStretch()
        self.frame_id = label("", "small")
        self.mode = button("原始坐标", "link")
        self.mode.setCheckable(True)
        self.mode.setChecked(True)
        self.mode.setToolTip("切换原始坐标和示例位姿。示例位姿取 x=0.90 m、y=0.50 m、偏航角 0°，仅演示距离配色。")
        self.play = button("暂停", "link")
        self.next = button("下一帧", "link")
        self.expand = button("", "link", "expand")
        self.expand.setToolTip("双击画面切换全屏，Esc 退出全屏")
        for widget in (self.frame_id, self.mode, self.play, self.next, self.expand):
            head.addWidget(widget)
        layout.addLayout(head)
        self.view = RadarView()
        self.view.setProperty("example", True)
        layout.addWidget(self.view, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(900)
        self.mode.clicked.connect(self.refresh)
        self.play.clicked.connect(self.toggle)
        self.next.clicked.connect(lambda: self.step())
        self.expand.clicked.connect(self.fullscreen)
        self.view.double_clicked.connect(self.fullscreen)
        for key, action in [("Space", self.toggle), ("Right", self.step), ("Left", lambda: self.step(-1)),
                            ("Esc", self.leave_fullscreen)]:
            shortcut = QShortcut(key, self)
            shortcut.activated.connect(action)
        self.refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.next.setVisible(self.width() >= 500)
        self.frame_id.setVisible(self.width() >= 445)
        self.symbol.setVisible(self.width() >= 410)
        self.title.setText("地图与雷达" if self.width() >= 410 else "雷达")

    def refresh(self):
        path = self.paths[self.index]
        self.frame_id.setText(f"{self.index+1:02} / {len(self.paths):02}")
        self.frame_id.setToolTip(path.name)
        example = self.mode.isChecked()
        self.mode.setText("示例位姿" if example else "原始坐标")
        try:
            self.view.display(project(load_points(path), EXAMPLE if example else None))
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as err:
            self.view.display(None, f"样本不可用 · {type(err).__name__}")
        self.view.animate(self.timer.isActive())

    def advance(self, delta=1):
        self.index = (self.index + delta) % len(self.paths)
        self.refresh()

    def step(self, delta=1):
        if self.timer.isActive():
            self.toggle()
        self.advance(delta)

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.timer.start()
        self.play.setText("暂停" if self.timer.isActive() else "播放")
        self.view.animate(self.timer.isActive())

    def fullscreen(self):
        if self.isFullScreen():
            self.leave_fullscreen()
        else:
            self.previous = self.windowState()
            self.setWindowState(Qt.WindowFullScreen)
            self.expand.setIcon(icon("shrink", size=18))

    def leave_fullscreen(self):
        if self.isFullScreen():
            self.setWindowState(self.previous)
            self.expand.setIcon(icon("expand", size=18))


def capture(panel, app):
    from ui.main_window import MainWindow
    panel.toggle()
    if not panel.grab().scaledToWidth(930, Qt.SmoothTransformation).save(str(HERE/"design"/"lidar-view.png")):
        raise OSError("无法保存预览")
    # Embed only in a hidden window for sizing. No preview hooks in the production UI.
    with TemporaryDirectory() as temp:
        w = MainWindow(profile_path=Path(temp)/"speeds.json", log_directory=Path(temp)/"log")
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.timer.stop()
        w.link.setEnabled(False)
        badge(w.mode, "离线预览", AMBER)
        w.console.hint.setText("雷达使用本地样本，示例位姿仅用于演示距离配色。")
        old = w.console.map_slot
        w.console.layout().replaceWidget(old, panel)
        old.hide()
        w.show()
        for size, name in [((1264,790), "lidar-console"), ((960,660), "lidar-small")]:
            w.resize(*size)
            app.processEvents()
            if not w.grab().scaledToWidth(size[0], Qt.SmoothTransformation).save(str(HERE/"design"/(name+".png"))):
                raise OSError("无法保存预览")
        w.close()


def benchmark(panel):
    panel.timer.stop()
    panel.resize(562, 320)
    panel.setAttribute(Qt.WA_DontShowOnScreen)
    panel.show()
    QApplication.processEvents()
    scans = [load_points(path) for path in panel.paths]
    for pose in (None, EXAMPLE):
        times = []
        for _ in range(5):
            for points in scans:
                t = perf_counter()
                frame = project(points, pose)
                panel.view.display(frame)
                panel.view.animate(False)
                panel.view.grab()
                times.append((perf_counter()-t)*1000)
        print(f"pose={pose} n={len(times)} ms median/p95/max", np.round(np.percentile(times, [50,95,100]), 2))
    panel.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=SAMPLES)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    app = create_application(sys.argv[:1])
    paths = sorted(args.samples.glob("lidar_*.npz"))
    if not paths:
        if args.capture or args.benchmark:
            raise FileNotFoundError(args.samples)
        QMessageBox.warning(None, "未找到样本", str(args.samples))
        return 1
    panel = Replay(paths)
    if args.capture:
        capture(panel, app)
    elif args.benchmark:
        benchmark(panel)
    else:
        panel.show()
        return app.exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
