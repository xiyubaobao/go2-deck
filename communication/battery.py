"""Occasional Go2 BMS samples on the existing WebRTC worker."""
import asyncio
from time import monotonic


LOW_STATE = "rt/lf/lowstate"
SAMPLE_INTERVAL = 60.
SAMPLE_TIMEOUT = 1.
STALE_AFTER = SAMPLE_INTERVAL + 30.


def read_soc(message):
    if not isinstance(message, dict):
        return None
    data = message.get("data", message)
    bms = data.get("bms_state") if isinstance(data, dict) else None
    soc = bms.get("soc") if isinstance(bms, dict) else None
    if type(soc) in (int, float) and 0 <= soc <= 100 and int(soc) == soc:
        return int(soc)
    return None


async def sample(pub):
    """Unsubscribe after one valid reading, including on timeout or shutdown."""
    reading = asyncio.get_running_loop().create_future()

    def receive(message):
        soc = read_soc(message)
        if soc is not None and not reading.done():
            reading.set_result((monotonic(), soc))

    try:
        pub.subscribe(LOW_STATE, receive)
        async with asyncio.timeout(SAMPLE_TIMEOUT):
            return await reading
    finally:
        # SDK 2.3.0 sends unsubscribe but retains the callback locally.
        callbacks = getattr(pub, "subscriptions", None)
        if isinstance(callbacks, dict) and callbacks.get(LOW_STATE) is receive:
            callbacks.pop(LOW_STATE)
        pub.unsubscribe(LOW_STATE)


async def monitor(client):
    """LowState also carries joint telemetry. Avoid a continuous second stream."""
    pub = client.pub
    if not callable(getattr(pub, "unsubscribe", None)):
        return
    warned = False
    while client.connected and not client._quit.is_set():
        if client.feedback_missing or client.stopping or getattr(pub.channel, "bufferedAmount", 0):
            await asyncio.sleep(1.)
            continue
        try:
            client.battery = await sample(pub)
            warned = False
        except Exception as exc:
            if not warned:
                client.log("WARN", f"未收到有效电量（{type(exc).__name__}），稍后重试")
                warned = True
        if client.connected and not client._quit.is_set():
            await asyncio.sleep(SAMPLE_INTERVAL)
