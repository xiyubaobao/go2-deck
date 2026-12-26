"""Exercise the installed WebRTC library without creating a peer or device."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from unitree_webrtc_connect.constants import RTC_TOPIC, OBSTACLES_AVOID_API as API
from unitree_webrtc_connect.msgs.pub_sub import WebRTCDataChannelPubSub

from communication.avoidance import AVOID, GET, MOVE, SET, SOURCE
from communication.webrtc_client import WebRTCClient, LinkError
from control.motion import Velocity


class AvoidanceProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_late_reply_after_timeout_cannot_complete_another_request(self):
        sent = []
        client = WebRTCClient()
        client.pub = WebRTCDataChannelPubSub(SimpleNamespace(readyState="open", send=sent.append))
        with self.assertRaises(TimeoutError):
            await client._rpc(AVOID, GET, .03)
        self.assertFalse(client.pub.future_resolver.pending_callbacks)
        pending = asyncio.create_task(client._rpc(AVOID, GET, .5))
        await asyncio.sleep(.01)
        for raw, enabled in zip(sent, (False, True)):
            identity = json.loads(raw)["data"]["header"]["identity"]
            client.pub.run_resolve({"type": "res", "data": {
                "header": {"identity": identity, "status": {"code": 0}},
                "data": {"enable": enabled}}})
        self.assertEqual(await pending, {"enable": True})
        self.assertFalse(client.pub.future_resolver.pending_callbacks)

    async def test_sdk_roundtrip_and_motion_schema(self):
        self.assertEqual(AVOID, RTC_TOPIC["OBSTACLES_AVOID"])
        self.assertEqual((GET, SET, SOURCE, MOVE),
                         (API["SWITCH_GET"], API["SWITCH_SET"], API["USE_REMOTE_COMMAND_FROM_API"], API["MOVE"]))
        packets = []

        def send(raw):
            packet = json.loads(raw)
            packets.append(packet)
            if packet["type"] == "req":
                header = {"identity": packet["data"]["header"]["identity"], "status": {"code": 0}}
                response = {"type": "res", "data": {"header": header, "data": '{"enable":true}'}}
                asyncio.get_running_loop().call_soon(client.pub.run_resolve, response)

        client = WebRTCClient()
        client.pub = WebRTCDataChannelPubSub(SimpleNamespace(readyState="open", send=send))
        await client._rpc(AVOID, SET, 1, {"enable": True})
        self.assertTrue(await client.avoidance._read())
        await client._rpc(AVOID, SOURCE, 1, {"is_remote_commands_from_api": True})
        client._send_velocity(Velocity(.15, -.1, .2))
        self.assertEqual([p["topic"] for p in packets], [AVOID]*4)
        self.assertEqual([p["type"] for p in packets], ["req", "req", "req", "msg"])
        self.assertEqual(json.loads(packets[0]["data"]["parameter"]), {"enable": True})
        self.assertEqual(json.loads(packets[2]["data"]["parameter"]), {"is_remote_commands_from_api": True})
        self.assertTrue(packets[-1]["data"]["header"]["policy"]["noreply"])
        self.assertEqual(json.loads(packets[-1]["data"]["parameter"]),
                         {"x": .15, "y": -.1, "yaw": .2, "mode": 0})
        self.assertEqual(len({p["data"]["header"]["identity"]["id"] for p in packets}), 4)
        self.assertFalse(client.pub.future_resolver.pending_callbacks)

    async def test_motion_never_uses_expired_switch(self):
        client = WebRTCClient()
        client.connected = True
        guard = client.avoidance
        guard.wanted = guard.granted = guard.claimed = guard.enabled = True
        guard.checked = 10
        with patch("communication.avoidance.monotonic", return_value=11.2):
            self.assertFalse(guard.ready)
            with self.assertRaises(LinkError):
                client.move(Velocity(.1))
        self.assertIsNone(client._pending)
