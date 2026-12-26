"""Exercise the real page + controller with in-memory telemetry and camera data."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from communication.mock_client import MockClient
from control.line_follow import LineConfig, detect_line
from control.line_trial import LineTrial
from control.motion import DEFAULT_PROFILES, ZERO
from control.safety import Controller, State
from tests.test_line_follow import frame_at
from tests.test_track_lines import track_frame
from tests.test_track_turns import turn_frame
from ui.main_window import MainWindow


class TrialFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.now = 20.
        for module in ("ui.main_window", "ui.line_follow", "ui.line_trial", "ui.video"):
            mocked = patch(module + ".monotonic", side_effect=lambda: self.now)
            mocked.start()
            self.addCleanup(mocked.stop)
        keyboard = Mock()
        keyboard.read.return_value = set()
        w = self.w = MainWindow(keyboard=keyboard, profile_path=Path(tmp.name)/"profiles.json",
                              log_directory=Path(tmp.name))
        w.timer.stop()
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        w.foreground = Mock(return_value=True)
        c = self.client = MockClient()
        c.real = True
        c.thread = None
        self.stream = c.video = SimpleNamespace(available=True, enabled=True, generation=3,
                                                frame=None, message="实时画面", request=Mock())
        self.guard = c.avoidance = SimpleNamespace(enabled=True, ready=False, claimed=False,
                                                   wanted=False, action="")

        def claim(action):
            self.assertIn(action, ("接管", "手动接管"))
            self.guard.wanted = self.guard.claimed = True
            return True

        def release():
            self.guard.wanted = self.guard.ready = self.guard.claimed = False

        self.guard.request = Mock(side_effect=claim)
        self.guard.relinquish = Mock(side_effect=release)
        w.controller = self.control = Controller(c, w.log)
        self.control.connect(self.now)
        self.control.tick(self.now, set())
        w.navigate(1)
        self.p = w.line_page
        self.ui = w.trials
        self.app.processEvents()
        self.stream.frame = frame_at(stamp=self.now)
        w.step(self.now, set())
        self.p.sample(LineConfig().color)
        self.pic = frame_at(.51, stamp=self.now)
        self.result = detect_line(self.pic, self.p.tracker.config)
        for _ in range(4):
            self.advance()

    def advance(self, keys=(), *, dt=.05, fresh=True, focused=True, **changes):
        self.now += dt
        if fresh:
            t = self.p.tracker
            self.stream.frame = t._frame = t.result_frame = replace(self.pic, received=self.now)
            t.result = replace(self.result, received=self.now, **changes)
        self.w.step(self.now, set(keys), focused)

    def starting(self):
        moves = self.client.moves
        self.assertTrue(self.ui.start.isEnabled())
        QTest.mouseClick(self.ui.start, Qt.LeftButton)
        self.assertIsNotNone(self.ui.trial)
        self.guard.request.assert_called_once_with("接管")
        self.assertEqual(self.control.state, State.STARTING)
        self.assertFalse(self.ui.start.isEnabled())
        self.assertFalse(self.ui.start.isDown())
        self.assertEqual(self.client.moves, moves)

    def walking(self):
        moves = self.client.moves
        self.starting()
        self.advance()
        self.assertEqual(self.client.moves, moves)
        self.guard.ready = True
        self.advance()
        self.assertEqual(self.control.state, State.MOVING)
        self.assertLessEqual(self.client.velocity.vx, self.control.speeds.forward)
        self.assertGreater(self.client.velocity.vx, 0)
        self.assertEqual(self.client.velocity.vy, 0)
        self.assertLessEqual(abs(self.client.velocity.yaw), self.control.speeds.turn)

    def stopped(self):
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertIsNone(self.ui.trial)
        self.assertIsNone(self.control.following)
        self.assertFalse(self.control.authorized)
        self.assertFalse(self.guard.wanted)
        self.assertEqual(self.client.velocity, ZERO)


class FieldTests(TrialFixture):
    def track_step(self, *, click=False, missing=False, offset=.54, bend=None):
        self.now += .04
        self.stream.frame = (track_frame(stamp=self.now, center=offset, others=(.45,), missing=missing)
                             if bend is None else turn_frame(stamp=self.now, direction=bend,
                                                            neighbour=True, missing=missing))
        self.w.step(self.now, set())
        if click:
            rect = self.p.source.image_rect()
            pos = QPoint(rect.left() + round(offset * rect.width()), rect.top() + round(.86 * rect.height()))
            QTest.mouseClick(self.p.source, Qt.LeftButton, pos=pos)
        for _ in range(3):
            job = self.p.tracker._job
            if job is None:
                break
            job.result(timeout=2)
            self.now += .002
            self.w.step(self.now, set())

    def test_actual_white_click_enables_trial_and_loss_stops_before_lane_swap(self):
        self.track_step(click=True)
        self.assertAlmostEqual(self.p.tracker.config.anchor[0], .54, delta=.006)
        self.assertEqual(self.p.valid_count, 1)
        self.assertFalse(self.ui.start.isEnabled())
        self.track_step()
        self.track_step()
        self.assertEqual(self.p.valid_count, 3)
        self.assertTrue(self.p.source.result.track.others)
        self.assertGreater(self.p.source.result.points[0][0], .53)
        self.starting()
        self.guard.ready = True
        self.track_step()
        self.assertGreater(self.client.velocity.vx, 0)
        self.track_step(missing=True)
        self.stopped()
        self.assertIn("白线", self.ui.notice)
        self.assertFalse(self.ui.start.isEnabled())
        self.assertIsNone(self.p.live_sample)
        moves = self.client.moves
        for _ in range(4):
            self.track_step()
        self.assertEqual(self.client.moves, moves)
        self.assertFalse(self.ui.start.isEnabled())
        self.assertEqual(self.p.valid_count, 0)
        self.track_step(click=True)
        self.assertEqual(self.p.valid_count, 1)

    def test_corner_uses_profile_preview_and_stops_on_loss_before_distance_finish(self):
        self.track_step(click=True, offset=.5, bend=-1)
        for _ in range(3):
            self.track_step(bend=-1)
        self.assertEqual(self.p.source.result.track.fit_kind, "corner")
        self.assertEqual(self.p.source.config.turn_limit, self.control.speeds.turn)
        self.assertGreater(self.p.mask.guidance[1], 0.)
        self.assertEqual(self.client.moves, 0)
        self.starting()
        trial = self.ui.trial
        self.guard.ready = True
        for _ in range(18):
            self.track_step(bend=-1)
        self.assertGreater(self.client.velocity.yaw, 0.)
        self.assertAlmostEqual(self.client.velocity.yaw, self.p.mask.guidance[1], delta=.01)
        self.assertLess(self.client.velocity.vx, self.control.speeds.forward)
        self.track_step(bend=-1, missing=True)
        self.stopped()
        self.assertIsNone(trial.finish)
        self.assertIsNone(self.p.mask.guidance)
        self.assertEqual(self.client.stops, 1)

    def test_controls_and_stream_changes_require_fresh_white_click(self):
        for change in ("roi", "generation", "expired"):
            self.track_step(click=True)
            self.track_step()
            self.track_step()
            self.assertTrue(self.ui.start.isEnabled())
            if change == "roi":
                self.p.roi_top.setValue(64)
            elif change == "generation":
                self.stream.generation += 1
            else:
                self.now += .35
                self.w.step(self.now, set())
            for _ in range(4):
                self.track_step()
            self.assertIsNone(self.p.live_sample)
            self.assertFalse(self.ui.start.isEnabled())
            self.assertEqual(self.p.valid_count, 0)
            self.assertEqual(self.client.moves, 0)

    def test_only_live_sample_can_start_and_offline_geometry_is_restored(self):
        self.assertTrue(self.p.tracker.config.trapezoid)
        self.assertEqual(self.p.tracker.config.roi_top, .6)
        self.assertTrue(self.p.play_button.isHidden())
        self.p.trapezoid.setChecked(False)
        self.assertFalse(self.p.tracker.config.trapezoid)
        self.p.live_sample = None
        self.ui.start_walk()
        self.assertIsNone(self.ui.trial)
        self.stream.enabled = False
        self.advance()
        self.assertTrue(self.ui.start.isHidden())
        self.assertFalse(self.p.play_button.isHidden())
        self.assertEqual(self.p.tracker.config.roi_top, .45)
        self.assertFalse(self.p.tracker.config.trapezoid)

    def test_repeated_frame_and_gap_do_not_enable_start(self):
        self.p.sample(LineConfig().color)
        self.advance()
        for _ in range(4):
            self.advance(dt=0)
        self.assertEqual(self.p.valid_count, 1)
        self.assertFalse(self.ui.start.isEnabled())
        self.advance()
        self.advance(dt=.4)
        self.assertEqual(self.p.valid_count, 1)
        self.advance()
        self.assertFalse(self.ui.start.isEnabled())
        self.advance()
        self.assertTrue(self.ui.start.isEnabled())
        self.assertEqual(self.client.moves, 0)
        self.guard.request.assert_not_called()

    def test_conditions_rechecked_at_click(self):
        for invalid in ("feedback", "stopping", "busy", "off", "focus", "key", "age", "generation"):
            with self.subTest(invalid=invalid):
                self.client.feedback_missing = invalid == "feedback"
                self.client.stopping = invalid == "stopping"
                self.guard.action = "查询" if invalid == "busy" else ""
                self.guard.enabled = invalid != "off"
                self.w.foreground.return_value = invalid != "focus"
                self.w.keyboard.read.return_value = {"W"} if invalid == "key" else set()
                if invalid == "age":
                    self.now += .4
                if invalid == "generation":
                    self.stream.generation += 1
                self.ui.start_walk()
                self.assertIsNone(self.ui.trial)
                self.guard.request.assert_not_called()
                self.assertEqual(self.client.moves, 0)

    def test_disallow_duplicate_click_and_raw_tracker(self):
        self.assertFalse(self.control.start_following(self.p.tracker, self.now))
        self.starting()
        trial = self.ui.trial
        self.ui.start_walk()
        self.ui.start.click()
        self.assertIs(self.ui.trial, trial)
        self.guard.request.assert_called_once()
        self.assertEqual(self.client.moves, 0)

    def test_generation_change_during_claim_aborts(self):
        self.starting()
        self.stream.generation += 1
        self.guard.ready = True
        self.advance()
        self.stopped()
        self.assertEqual(self.client.moves, 0)

    def test_manual_direction_cancels_walk_but_needs_release_to_drive(self):
        self.walking()
        self.advance({"W"})
        self.stopped()
        self.advance({"W"})
        self.guard.request.assert_called_once()
        self.advance()
        self.advance({"W"})
        self.assertEqual(self.guard.request.call_count, 2)
        self.guard.ready = True
        self.advance({"W"})
        self.assertEqual(self.client.velocity, self.control.speeds.command({"W"}))
        self.assertIn("手动驾驶中", self.p.replay_status.text())
        self.advance()
        self.assertEqual(self.client.velocity, ZERO)
        self.assertTrue(self.control.manual_control)
        self.w.stop_button.click()
        self.stopped()

    def test_walk_reuses_idle_manual_grant_and_releases_on_stop(self):
        self.advance({"W"})
        self.guard.ready = True
        self.advance({"W"})
        self.advance()
        self.assertTrue(self.control.manual_control)
        self.assertTrue(self.ui.start.isEnabled())
        self.ui.start.click()
        self.advance()
        self.assertIsNotNone(self.ui.trial)
        self.assertIs(self.control.following, self.ui.trial)
        self.assertFalse(self.control.manual_control)
        self.assertEqual(self.control.state, State.MOVING)
        self.guard.request.assert_called_once_with("手动接管")
        self.w.stop_button.click()
        self.stopped()

    def test_manual_claim_uses_current_keys_even_across_pages(self):
        self.advance({"W"})
        for _ in range(11):
            self.advance({"W"}, dt=.1)
        self.w.navigate(2)
        self.advance({"W", "S"})
        self.assertEqual(self.client.moves, 0)
        self.guard.ready = True
        self.advance({"S", "J"})
        self.assertEqual(self.client.velocity, self.control.speeds.command({"S", "J"}))
        self.w.navigate(0)
        self.advance({"A"})
        self.assertEqual(self.client.velocity, self.control.speeds.command({"A"}))
        self.guard.request.assert_called_once_with("手动接管")
        self.assertEqual(self.client.stops, 0)
        self.advance({"SPACE"})
        self.stopped()

    def test_manual_claim_cancels_on_stall_or_stop(self):
        for reason in ("stall", "space"):
            with self.subTest(reason=reason):
                self.advance()
                self.advance({"W"})
                self.assertTrue(self.guard.wanted)
                if reason == "space":
                    self.advance({"W", "SPACE"})
                else:
                    self.guard.ready = True
                    self.advance({"W"}, dt=.3)
                self.stopped()
                self.advance({"W"})
                self.assertFalse(self.guard.wanted)
                self.assertEqual(self.client.moves, 0)

    def test_idle_manual_grant_lost_never_resumes_a_held_key(self):
        self.advance({"W"})
        self.guard.ready = True
        self.advance({"W"})
        self.advance()
        self.assertTrue(self.control.manual_control)
        self.guard.ready = False
        self.guard.enabled = None
        self.advance({"A"})
        self.stopped()
        self.assertFalse(self.control.manual_control)
        self.guard.enabled = True
        self.advance({"A"})
        self.guard.request.assert_called_once()
        self.stopped()
        self.advance()
        self.advance({"A"})
        self.assertEqual(self.guard.request.call_count, 2)
        self.guard.ready = True
        self.advance({"A"})
        self.assertEqual(self.client.velocity, self.control.speeds.command({"A"}))

    def test_manual_driving_independent_of_preview(self):
        for end in ("stale", "closed", "new generation"):
            with self.subTest(end=end):
                self.stream.enabled = True
                self.advance()
                self.advance({"W"})
                self.guard.ready = True
                self.advance({"W"})
                self.assertGreater(self.client.velocity.vx, 0)
                if end == "stale":
                    self.stream.frame = replace(self.pic, received=self.now - 2.)
                elif end == "closed":
                    self.stream.enabled = False
                else:
                    self.stream.generation += 1
                self.advance({"W"}, fresh=False)
                self.assertEqual(self.client.velocity, self.control.speeds.command({"W"}))
                self.stream.enabled = True
                self.advance({"A"})
                self.assertEqual(self.client.velocity, self.control.speeds.command({"A"}))
                self.advance({"SPACE"})
                self.stopped()

    def test_controller_cancels_pending_on_direction_key(self):
        self.starting()
        self.control.tick(self.now + .01, {"W"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        self.assertEqual(self.client.moves, 0)
        self.advance({"W"})
        self.stopped()

    def test_lost_avoidance_stops_walking(self):
        self.walking()
        self.guard.ready = False
        self.advance()
        self.stopped()

    def test_frame_loss_at_first_tick_blocks_all_motion(self):
        self.starting()
        self.guard.ready = True
        self.advance(valid=False, message="丢线")
        self.stopped()
        self.assertIn("丢线", self.ui.notice)
        self.assertEqual(self.client.moves, 0)

    def test_takeover_timeout_rejects_late_grant(self):
        self.starting()
        for _ in range(11):
            self.advance(dt=.1)
        self.stopped()
        self.assertIn("超时", self.ui.notice)
        self.guard.ready = True
        self.advance()
        self.assertEqual(self.client.moves, 0)

    def test_parameter_change_while_waiting_cancels(self):
        self.starting()
        self.p.tolerance.setValue(25)
        self.guard.ready = True
        self.advance()
        self.stopped()
        self.assertEqual(self.client.moves, 0)

    def test_single_click_keeps_walking_until_emergency_stop(self):
        self.walking()
        for _ in range(10):
            self.advance()
        self.assertGreater(self.client.moves, 5)
        self.assertIsNotNone(self.p.source.target)
        self.assertGreater(len(self.p.plot.samples), 0)
        self.assertIn("急停", self.w.stop_button.text())
        QTest.mousePress(self.w.stop_button, Qt.LeftButton)
        self.stopped()
        self.assertIn("急停", self.ui.notice)
        self.assertEqual(self.client.stops, 1)
        self.assertIsNone(self.p.source.target)
        self.advance()
        self.assertFalse(self.ui.start.isEnabled())
        QTest.mouseRelease(self.w.stop_button, Qt.LeftButton)
        moves = self.client.moves
        self.advance()
        self.assertEqual(self.client.moves, moves)
        self.assertTrue(self.ui.start.isEnabled())

    def test_emergency_stop_while_waiting_is_final_for_this_request(self):
        self.starting()
        trial = self.ui.trial
        self.w.stop_button.click()
        self.stopped()
        self.assertTrue(trial.closed)
        self.guard.ready = True
        self.advance()
        self.assertFalse(self.control.start_following(trial, self.now))
        self.assertEqual(self.client.moves, 0)

    def test_software_stop_cancels_mouse_down_before_click_completes(self):
        QTest.mousePress(self.ui.start, Qt.LeftButton)
        self.assertTrue(self.ui.start.isDown())
        QTest.keyClick(self.w, Qt.Key_Space)
        self.advance()
        QTest.mouseRelease(self.ui.start, Qt.LeftButton)
        self.advance()
        self.guard.request.assert_not_called()
        self.stopped()

    def test_space_escape_and_video_off_stop_before_next_frame(self):
        for stop in ("SPACE", "ESC", "video"):
            with self.subTest(stop=stop):
                self.guard.request.reset_mock()
                self.walking()
                moves = self.client.moves
                if stop == "video":
                    self.p.toggle.click()
                else:
                    self.advance({stop})
                self.stopped()
                self.assertEqual(self.client.moves, moves)
                self.advance()

    def test_lost_line_in_motion_stops_and_does_not_resume(self):
        self.walking()
        self.advance(valid=False, message="标线分叉")
        self.stopped()
        self.assertIn("分叉", self.ui.notice)
        moves = self.client.moves
        for _ in range(6):
            self.advance()
        self.assertEqual(moves, self.client.moves)
        self.guard.request.assert_called_once()

    def test_walk_has_no_duration_limit_but_emergency_stop_still_works(self):
        self.walking()
        trial = self.ui.trial
        self.assertIsNone(trial.config.duration)
        self.assertIsNone(self.client.motion_timeout)
        # Cross the old walk deadline, manual timeout and the 120 s simulation limit.
        for _ in range(1210):
            self.advance(dt=.1, error=0., heading=0.)
        self.assertIs(self.ui.trial, trial)
        self.assertEqual(self.control.state, State.MOVING)
        self.assertEqual(self.client.velocity.vx, self.control.speeds.forward)
        self.assertIn("121.0 秒", self.p.replay_status.text())
        self.assertNotIn("剩余", self.p.replay_status.text())
        self.assertNotIn("/", self.w.console.duration.text())
        self.assertFalse(self.control.select_gear(2))
        self.w.stop_button.click()
        self.stopped()
        self.assertTrue(trial.closed)
        self.assertIsNone(self.client.motion_timeout)
        moves = self.client.moves
        self.advance()
        self.assertEqual(moves, self.client.moves)

    def test_console_selection_drives_real_walk_with_default_and_saved_speeds(self):
        custom = replace(DEFAULT_PROFILES[2], forward=1.87, turn=2.73)
        for profile in (*DEFAULT_PROFILES, custom, replace(custom, forward=.04, turn=.07)):
            with self.subTest(profile=profile):
                self.guard.request.reset_mock()
                self.w.navigate(0)
                self.control.profiles = (*DEFAULT_PROFILES[:2], profile if profile.gear == 3 else DEFAULT_PROFILES[2])
                self.w.console.gears[profile.gear].click()
                self.assertEqual(self.control.speeds, profile)
                self.w.navigate(1)
                self.p.sample(LineConfig().color)
                for _ in range(4):
                    self.advance()
                self.assertIn(f"{profile.forward:.2f} m/s", self.p.replay_status.text())
                self.assertIn(f"{profile.turn:.2f} rad/s", self.p.replay_status.text())
                self.walking()
                self.assertIn(f"{profile.gear} 档", self.w.console.state.text())
                self.assertEqual(self.ui.trial.config.turn_limit, profile.turn)
                for _ in range(35):
                    self.advance(dt=.1, error=0., heading=0.)
                self.assertAlmostEqual(self.client.velocity.vx, profile.forward)
                self.assertEqual(self.client.velocity.vy, 0.)
                for _ in range(12):
                    self.advance(dt=.1, error=0., heading=.4)
                self.assertAlmostEqual(self.client.velocity.yaw, -min(.85 * 1.4 * .4, profile.turn))
                self.assertLess(self.client.velocity.vx, profile.forward)
                self.w.stop_button.click()
                self.stopped()
                self.advance()

    def test_expired_frame_stops_before_next_command(self):
        self.walking()
        moves = self.client.moves
        for _ in range(4):
            self.advance(dt=.1, fresh=False)
        self.stopped()
        self.assertIsNotNone(self.p.source.stale_age_ms)
        self.advance()
        self.assertIsNone(self.ui.trial)
        self.assertLessEqual(self.client.moves - moves, 3)

    def test_focus_loss_cancels_walking(self):
        self.walking()
        self.advance(focused=False)
        self.stopped()

    def test_tab_change_stops_and_invalidates_camera_sample(self):
        self.walking()
        self.w.navigate(2)
        self.stopped()
        self.assertIsNone(self.p.live_sample)

    def test_invalid_observations_and_settings_cannot_qualify(self):
        for changes in ({"error": float("nan")}, {"heading": float("inf")}, {"error": .3},
                        {"points": ()}, {"valid": False}):
            with self.subTest(changes=changes):
                self.advance(**changes)
                with self.assertRaises(ValueError):
                    LineTrial(self.client, self.p.tracker, self.now)
        self.advance()
        t = LineTrial(self.client, self.p.tracker, self.now)
        self.p.tracker.configure(replace(self.p.tracker.config, tolerance=.21))
        with self.assertRaises(ValueError):
            t.check(self.now)
