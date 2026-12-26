"""Offline geometry, recorded samples and the unconnected replay tool."""
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from communication.lidar import Pose, project
from lidar_preview import EXAMPLE, SAMPLES, Replay, load_points


class ProjectionTests(unittest.TestCase):
    def test_translation_rotation_and_left_right(self):
        points = [[1, 3, .25], [0, 2, .25], [1, 1, .25], [2, 2, .25]]
        for point, expected in zip(points, [[1, 0], [0, 1], [-1, 0], [0, -1]]):
            scan = project([point], Pose(1, 2, pi/2))
            np.testing.assert_allclose(scan.xy[0], expected, atol=1e-8)
            self.assertAlmostEqual(scan.nearest, 1)

    def test_distance_colors_and_footprint(self):
        scan = project([[x, 0, .35] for x in [.2, .42, .5, 1.49, 1.5, 2]],
                       Pose(0, 0, 0))
        self.assertAlmostEqual(scan.nearest, .42)
        self.assertEqual([len(layer) for layer in scan.layers()], [2, 2, 1])

    def test_odom_has_no_robot_distance(self):
        scan = project([[.1, 0, .1], [1, 0, .2]])
        self.assertIsNone(scan.nearest)
        self.assertIsNone(scan.pose)
        self.assertEqual(len(scan.layers()), 1)
        self.assertEqual(len(scan.xy), 2)

    def test_invalid_points_height_and_closest_in_cell(self):
        scan = project([[np.nan, 0, .2], [0, np.inf, .3], [0, 1, -.02], [0, 1, 1.7],
                        [.44, .1, .2], [.42, .1, .45]], Pose(0, 0, 0))
        np.testing.assert_allclose(scan.xy, [[.42, .1]])
        self.assertEqual(scan.total, 6)
        self.assertEqual(len(project(np.empty((0, 3))).xy), 0)
        with self.assertRaises(ValueError):
            project(np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            project([[0, 0, .3]], Pose(1, 1, np.nan))

    def test_course_recordings(self):
        paths = sorted(SAMPLES.glob("lidar_*.npz"))
        if not paths:
            self.skipTest("Optional course recordings unavailable")
        for path in paths:
            with self.subTest(path=path):
                data = load_points(path)
                for pose in (None, EXAMPLE):
                    scan = project(data, pose)
                    self.assertTrue(0 < len(scan.xy) <= len(data))
                    self.assertTrue(np.isfinite(scan.xy).all())


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_playback_and_bad_frame_clear(self):
        with TemporaryDirectory() as root, patch("communication.webrtc_client.WebRTCClient.connect") as connect:
            paths = [Path(root)/f"{n}.npz" for n in range(4)]
            for path, frame_id, data in zip(paths, ["odom","other","odom"],
                                            [[[1.5,.1,.15]], [[2,.1,.1]], np.empty((0,3))]):
                np.savez(path, points=data, frame_id=frame_id)
            panel = Replay(paths)
            self.addCleanup(panel.close)
            panel.setAttribute(Qt.WA_DontShowOnScreen)
            panel.show()
            self.app.processEvents()
            self.assertTrue(panel.view.timer.isActive())
            panel.play.click()
            self.assertFalse(panel.view.timer.isActive())
            self.assertIsNotNone(panel.view.scan.pose)
            panel.mode.click()
            self.assertIsNone(panel.view.scan.pose)
            self.assertFalse(panel.view.grab().isNull())
            for i in [1, 2, 3]:
                panel.next.click()
                self.assertEqual(panel.index, i)
                self.assertFalse(panel.view.layers)
            panel.next.click()
            self.assertTrue(panel.view.layers)
            QTest.mouseDClick(panel.view, Qt.LeftButton)
            self.assertTrue(panel.isFullScreen())
            panel.leave_fullscreen()
            self.assertFalse(panel.isFullScreen())
            panel.play.click()
            self.assertTrue(panel.view.timer.isActive())
            connect.assert_not_called()
