from itertools import product
from math import hypot
import unittest
from unittest.mock import Mock

from communication.mock_client import MockClient
from control.motion import DEFAULT_PROFILES, Speeds, Velocity, ZERO
from control.safety import Controller, State


class MotionTest(unittest.TestCase):
    sample = Speeds(.45, .30, .30, .90)

    def test_six_directions(self):
        for key, velocity in zip("WSADJL", [
            Velocity(vx=.45), Velocity(vx=-.3), Velocity(vy=.3),
            Velocity(vy=-.3), Velocity(yaw=.9), Velocity(yaw=-.9)
        ]):
            self.assertEqual(self.sample.command({key}), velocity)

    def test_combinations(self):
        for bits in product([False, True], repeat=6):
            keys = {key for key, down in zip("WSADJL", bits) if down}
            v = self.sample.command(keys)
            self.assertLessEqual(hypot(v.vx, v.vy), .45)
            self.assertAlmostEqual(hypot(v.vx / (.45 if v.vx > 0 else .3), v.vy / .3),
                                   1 if bits[0] != bits[1] or bits[2] != bits[3] else 0)
            self.assertEqual(v.yaw, .9 * (bits[4] - bits[5]))
        self.assertEqual(self.sample.command(set("WSADJL")), ZERO)
        self.assertEqual(self.sample.command(set("WJ")), Velocity(.45, 0, .9))

    def test_speed_values(self):
        for speed in [0, -.01, True, 10**400, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                Speeds(forward=speed)
        for gear in (1, 2, 3):
            profile = Speeds(1.25, .02, .75, 2.4, gear)
            self.assertEqual(profile.command(set("WJ")), Velocity(1.25, 0, 2.4))
            self.assertEqual(profile.command({"S"}), Velocity(-.02))

    def test_default_gears(self):
        self.assertEqual(DEFAULT_PROFILES, (
            Speeds(.60, .50, .50, 1., 1), Speeds(1., .65, .65, 1.6, 2),
            Speeds(1.50, 1., 1., 2.5, 3)))

    def test_profile_bounds_and_diagonal_scaling(self):
        for speeds in DEFAULT_PROFILES:
            for keys in ("WAJ", "SDL", "WDL", "SAJ"):
                v = speeds.command(set(keys))
                vx = speeds.forward if "W" in keys else speeds.reverse
                self.assertAlmostEqual(hypot(v.vx / vx, v.vy / speeds.lateral), 1)
                self.assertEqual(abs(v.yaw), speeds.turn)
        for gear in (0, 4, True):
            with self.assertRaises(ValueError):
                Speeds(forward=.31, gear=gear)


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.mock = MockClient()
        self.c = Controller(self.mock)
        self.c.connect(0)
        self.now = 0

    def tick(self, keys="", focused=True, gap=.02):
        self.now += gap
        self.c.tick(self.now, set(keys), focused)

    def move(self):
        self.tick()
        self.tick("W")
        self.assertEqual(self.c.state, State.MOVING)

    def test_held_directions_on_connect_need_release_and_r_never_arms(self):
        for keys in ["W", "W", "RW", "S", "", "R"]:
            self.tick(keys)
        self.assertEqual(self.mock.moves, 0)
        self.assertEqual(self.c.state, State.LOCKED)
        self.tick("W")
        self.assertEqual(self.c.state, State.MOVING)

    def test_shift_in_motion_takes_effect_on_next_sample(self):
        self.assertTrue(self.c.select_gear(3))
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertFalse(self.c.select_gear(4))
        self.move()
        self.assertEqual(self.c.target.vx, DEFAULT_PROFILES[2].forward)
        self.assertTrue(self.c.select_gear(2))
        self.tick("W")
        self.assertEqual(self.mock.velocity.vx, DEFAULT_PROFILES[1].forward)
        self.assertEqual(self.mock.stops, 0)
        self.tick({"SPACE"})
        self.assertEqual(self.c.client.velocity, ZERO)
        self.assertEqual(self.c.state, State.LOCKED)
        self.c.client.stopping = True
        self.assertFalse(self.c.select_gear(1))
        self.c.disconnect()
        self.assertEqual(self.c.gear, 1)
        self.assertFalse(self.c.select_gear(2))

    def test_release_and_opposing(self):
        self.move()
        self.tick("WS")
        self.assertEqual(self.mock.velocity, ZERO)
        self.assertEqual(self.mock.stops, 1)
        self.tick("S")
        self.assertEqual(self.mock.velocity.vx, -self.c.speeds.reverse)
        self.tick()
        self.assertEqual(self.mock.stops, 2)
        self.assertEqual(self.mock.velocity, ZERO)
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertFalse(self.c.authorized)
        self.tick("L")
        self.tick()
        self.assertEqual(self.mock.stops, 3)

    def test_priority_and_release_before_restart(self):
        for key in ["SPACE", "ESC", "CTRL", "ALT", "SHIFT", "LWIN"]:
            self.move()
            self.tick({key, "W", "R"})
            self.tick("RW")
            self.tick("W")
            self.assertEqual(self.c.state, State.LOCKED)
            self.assertEqual(self.mock.velocity, ZERO)

    def test_focus_loss(self):
        self.move()
        self.tick("W")
        self.tick("W", False)
        self.assertEqual(self.c.measured, ZERO)
        self.tick("RW")
        self.tick("W")
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.mock.stops, 1)

    def test_loop_stall(self):
        self.tick()
        self.tick("W", gap=.3)
        self.tick("W")
        self.assertEqual(self.mock.moves, 0)
        self.move()
        self.tick("W", gap=.3)
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.mock.velocity, ZERO)

    def test_sustained_hold_and_direction_change_have_no_deadline(self):
        self.move()
        for i in range(410):
            self.tick("W" if i < 250 else "J")
        self.assertEqual(self.c.state, State.MOVING)
        self.assertEqual(self.mock.moves, 411)
        self.assertEqual(self.mock.velocity, Velocity(yaw=self.c.speeds.turn))
        self.assertEqual(self.mock.stops, 0)
        self.tick()
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.mock.stops, 1)

    def test_stale_feedback(self):
        self.move()
        self.mock.freeze_feedback = True
        for _ in range(35):
            self.tick("W")
        self.assertEqual(self.c.state, State.FAULT)
        self.assertEqual(self.mock.velocity, ZERO)

    def test_send_raises(self):
        self.move()
        self.mock.move = Mock(side_effect=ConnectionError())
        self.tick("W")
        self.assertEqual(self.c.state, State.FAULT)
        self.assertEqual(self.mock.velocity, ZERO)

    def test_connection_lost(self):
        self.move()
        self.mock.disconnect()
        self.tick("W")
        self.assertEqual(self.c.state, State.FAULT)
        self.assertIn("停止未确认", self.c.fault_reason)

    def test_stop_failure_latches_fault(self):
        self.move()
        self.mock.stop_ok = False
        self.tick()
        self.tick("R")
        self.tick("W")
        self.assertEqual(self.c.state, State.FAULT)
        self.assertEqual(self.mock.moves, 1)

    def test_disconnect_reconnect(self):
        self.move()
        self.c.disconnect()
        self.assertEqual(self.mock.stops, 1)
        self.assertEqual(self.c.state, State.OFFLINE)
        self.c.connect(self.now)
        self.tick("W")
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.mock.velocity, ZERO)
