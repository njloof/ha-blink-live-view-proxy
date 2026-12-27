"""Refresh snapshot on a camera Blink streams over WebRTC.

Blink takes no picture on the Mini Pan-Tilt 2K+ (dunlin), so the proxy takes
one keyframe from a short WebRTC session, or from the live view already open,
and serves it as the camera's thumbnail. These run the real routes, devices
module and BlinkStreamBroker against blink_fakes; the WebRTC stream is faked
and hands out a real H.264 keyframe, which is decoded for real. Nothing here
contacts Blink. Run from the repo root:

    python tests/test_webrtc_still.py
"""

from __future__ import annotations

import asyncio
import io
import logging
import pathlib
import sys
import tempfile
import time
from datetime import datetime, timezone
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "proxy"))

from blink_proxy import blink as blink_mod  # noqa: E402
from blink_proxy import devices  # noqa: E402
from blink_proxy import webrtc as webrtc_mod  # noqa: E402
from blink_proxy.blink import BlinkClient, BlinkStreamBroker, LiveViewHandle  # noqa: E402
from blink_proxy.constants import LOGGER_NAME  # noqa: E402
from blink_proxy.devices import DevicePoller  # noqa: E402
from blink_proxy.ptt import liveview_session_key  # noqa: E402
from blink_proxy.routes import snapshot_handler, snapshot_refresh_handler  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from blink_fakes import FakeBlink  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    print(f"  {'PASS' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)


TOKEN = "still-test-access-token"
RING_ID = 7700123
KEYFRAME_AT = 1767000000.5
GARBAGE = webrtc_mod.NAL_START_CODE + b"\x65" + bytes(range(256)) * 4


def keyframe_320x240() -> bytes:
    """One SPS+IDR access unit from libx264, 320x240."""
    import av

    context = av.CodecContext.create("libx264", "w")
    context.width, context.height, context.pix_fmt = 320, 240, "yuv420p"
    context.time_base = Fraction(1, 24)
    context.options = {"preset": "ultrafast", "tune": "zerolatency"}
    frame = av.VideoFrame(320, 240, "yuv420p")
    base = bytes(range(256)) * 400
    for plane in frame.planes:
        plane.update(base[: plane.buffer_size])
    frame.pts = 0
    packets = list(context.encode(frame)) + list(context.encode(None))
    return bytes(packets[0])


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    import av

    try:
        container = av.open(io.BytesIO(data), format="mjpeg")
    except av.FFmpegError:
        return None
    try:
        frame = next(container.decode(video=0))
        return frame.width, frame.height
    finally:
        container.close()


class FakeStillStream:
    """Stands in for BlinkWebRtcLiveStream, with what a snapshot needs of it."""

    made: list[FakeStillStream] = []  # noqa: RUF012 - a test's record
    order: list[str] = []  # noqa: RUF012
    connect_error: Exception | None = None
    # A live view's connect (not a still's): how long it takes, and its error.
    live_connect_delay = 0.0
    live_connect_error: Exception | None = None
    first_delay = 0.0
    keyframe_data: bytes | None = None

    def __init__(self, camera: Any, **kwargs: Any) -> None:
        self.camera = camera
        self.kwargs = kwargs
        self.label = kwargs.get("label", "")
        self.outcome_sink = None
        self.server = None
        self.running = False
        self.stopped = False
        self.started = False
        self.fed = False
        self.feed_done = False
        self.keyframe_calls = 0
        self._stop = asyncio.Event()
        FakeStillStream.made.append(self)

    async def start(self, host: str = "127.0.0.1", port: int | None = None) -> None:
        self.started = True

    async def connect(self) -> None:
        self.order.append(f"connect {self.label}")
        if not self.label.endswith("(still)"):
            await asyncio.sleep(FakeStillStream.live_connect_delay)
            if FakeStillStream.live_connect_error is not None:
                raise FakeStillStream.live_connect_error
        if FakeStillStream.connect_error is not None:
            raise FakeStillStream.connect_error
        self.running = True

    async def feed(self) -> None:
        self.fed = True
        await self._stop.wait()
        self.feed_done = True

    def stop(self) -> None:
        if not self.stopped:
            self.order.append(f"stop {self.label}")
        self.stopped = True
        self.running = False
        self._stop.set()

    async def keyframe(self, *, newer_than: int = 0,
                       timeout: float) -> tuple[int, bytes, float]:
        self.keyframe_calls += 1
        wait = FakeStillStream.first_delay if newer_than == 0 else 0.05
        data = FakeStillStream.keyframe_data
        if data is None or wait > timeout:
            await asyncio.sleep(timeout)
            raise webrtc_mod.WebRtcError(f"no keyframe arrived within {timeout:g}s")
        await asyncio.sleep(wait)
        return newer_than + 1, data, KEYFRAME_AT


def reset_fake(keyframe: bytes | None, *, delay: float = 0.0,
               connect_error: Exception | None = None) -> None:
    FakeStillStream.made = []
    FakeStillStream.order = []
    FakeStillStream.keyframe_data = keyframe
    FakeStillStream.first_delay = delay
    FakeStillStream.connect_error = connect_error
    FakeStillStream.live_connect_delay = 0.0
    FakeStillStream.live_connect_error = None


class FakeBlinkApi:
    """blinkpy.api for the v4 homescreen read: lists no Ring device ids."""

    def __init__(self) -> None:
        self.gets: list[str] = []

    async def http_get(self, _blink: Any, url: str) -> Any:
        self.gets.append(url)
        return {"owls": [], "cameras": [], "doorbells": []}


class Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


async def test_refresh(keyframe: bytes, records: Records) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = {"auth_file": str(pathlib.Path(tmp) / "auth.json"), "cameras": {}}
        client = BlinkClient(config, pathlib.Path(tmp), None)
        blink = FakeBlink()
        blink.auth = SimpleNamespace(token=TOKEN, hardware_id="HARDWARE-ID",
                                     need_refresh=lambda: False)
        blink.urls = SimpleNamespace(base_url="https://rest-test.invalid")
        blink.account_id = 1001
        client.blink = blink
        client.ready = True
        camera = blink.cameras["Back Door"]
        camera.product_type = "dunlin"
        broker = BlinkStreamBroker(client)
        broker._ring_device_ids["1022965"] = RING_ID

        app = web.Application()
        app["client"] = client
        app["config"] = config
        app["proxy_token"] = "secret-token"
        app["device_poller"] = DevicePoller(lambda: app["client"])
        app["broker"] = broker
        app["active_liveviews"] = {}
        app.router.add_get("/cameras/{slug}/snapshot.jpg", snapshot_handler)
        app.router.add_post("/cameras/{slug}/snapshot", snapshot_refresh_handler)
        bearer = {"Authorization": "Bearer secret-token"}

        async with TestClient(TestServer(app)) as http:
            async def refresh(slug: str = "back_door") -> tuple[int, Any]:
                resp = await http.post(f"/cameras/{slug}/snapshot", headers=bearer)
                body = await resp.json() if resp.status == 200 else await resp.text()
                return resp.status, body

            async def served(slug: str = "back_door") -> bytes:
                resp = await http.get(f"/cameras/{slug}/snapshot.jpg", headers=bearer)
                return await resp.read()

            print("\nno live view: a short session of its own")
            reset_fake(keyframe)
            before_id = devices._snapshot_id(camera)
            status, row = await refresh()
            made = FakeStillStream.made
            check(status == 200 and len(made) == 1, f"200 from one new session ({status})")
            stream = made[0] if made else FakeStillStream(None)
            check(FakeStillStream.order == ["connect back_door (still)",
                                            "stop back_door (still)"]
                  and stream.fed and stream.feed_done,
                  "connected, fed, then stopped, and its feed awaited")
            check(stream.label == "back_door (still)" and stream.outcome_sink is None
                  and not stream.started,
                  "labelled as a still, with no outcome sink and no local endpoint")
            check(stream.kwargs.get("ring_device_id") == RING_ID
                  and stream.kwargs.get("token") == TOKEN,
                  "addressed by the camera's Ring id, with the access token")
            check(status == 200 and row["snapshot_id"] != before_id
                  and row["snapshot_id"] == devices._snapshot_id(camera),
                  "the snapshot id moves to the new picture")
            taken = datetime.fromtimestamp(KEYFRAME_AT, timezone.utc).isoformat()
            shown = row.get("snapshot_taken") if status == 200 else row
            check(status == 200 and row["snapshot_taken"] == taken,
                  f"snapshot_taken is when the keyframe arrived ({shown})")
            image = await served()
            check(image[:2] == b"\xff\xd8" and image[-2:] == b"\xff\xd9"
                  and jpeg_size(image) == (320, 240),
                  f"snapshot.jpg is the new 320x240 JPEG ({len(image)} bytes)")
            check(camera.snaps == 0, "Blink is never asked to take a picture")
            check(not broker._stills, "nothing is left in flight")

            print("\na live view already open on the camera")
            reset_fake(keyframe)
            live = FakeStillStream(None, label="back_door")
            live.running = True
            FakeStillStream.made = []
            key = liveview_session_key("back_door", "s1")
            app["active_liveviews"][key] = LiveViewHandle(
                stream=live, feed_task=None, config={})
            status, _row = await refresh()
            check(status == 200 and not FakeStillStream.made and live.keyframe_calls == 1,
                  "its latest keyframe is used, and no session is opened")
            check(not live.stopped, "and the live view carries on")
            live.running = False
            status, _row = await refresh()
            check(status == 200 and len(FakeStillStream.made) == 1,
                  "a live view that has ended is not used: a new session is")
            del app["active_liveviews"][key]

            print("\ntwo refreshes at once")
            reset_fake(keyframe, delay=0.3)
            (status_a, row_a), (status_b, row_b) = await asyncio.gather(refresh(), refresh())
            check(len(FakeStillStream.made) == 1, f"share one session "
                  f"({len(FakeStillStream.made)})")
            check(status_a == status_b == 200
                  and row_a["snapshot_id"] == row_b["snapshot_id"],
                  "and both get the same picture")

            print("\na live view asked for during a snapshot's own session")
            reset_fake(keyframe, delay=0.3)
            pending = asyncio.create_task(refresh())
            await asyncio.sleep(0.1)
            handle = await broker.start_liveview("back_door")
            status, _row = await pending
            check(status == 200, "the snapshot completes")
            check(FakeStillStream.order == ["connect back_door (still)",
                                            "stop back_door (still)",
                                            "connect back_door"],
                  f"the live view connects only once the still's session has closed "
                  f"({FakeStillStream.order})")
            check(handle.stream.outcome_sink is not None,
                  "and the live view still reports its outcome")
            await handle.close()

            print("\na refresh asked for while a live view connects")
            reset_fake(keyframe)
            FakeStillStream.live_connect_delay = 0.3
            mark = len(records.records)
            starting = asyncio.create_task(broker.start_liveview("back_door"))
            await asyncio.sleep(0.1)
            status, _row = await refresh()
            handle = await starting
            check(status == 200 and FakeStillStream.made == [handle.stream]
                  and handle.stream.keyframe_calls == 1,
                  f"it waits for the live view and takes its keyframe: one session "
                  f"({FakeStillStream.order})")
            check(not handle.stream.stopped, "and the live view carries on")
            check(any(r.levelno == logging.INFO
                      and "from the open live view" in r.getMessage()
                      for r in records.records[mark:]),
                  "the INFO line says the picture came from the open live view")
            check(not broker._webrtc_starts, "nothing is left connecting")
            await handle.close()
            reset_fake(keyframe)
            FakeStillStream.live_connect_delay = 0.3
            FakeStillStream.live_connect_error = webrtc_mod.WebRtcError(
                "Blink did not answer the WebRTC offer within 10s")
            starting = asyncio.create_task(broker.start_liveview("back_door"))
            await asyncio.sleep(0.1)
            status, _row = await refresh()
            failed = await asyncio.gather(starting, return_exceptions=True)
            check(isinstance(failed[0], webrtc_mod.WebRtcError),
                  "a live view that fails to connect fails as before")
            check(status == 200 and FakeStillStream.order == [
                      "connect back_door", "stop back_door",
                      "connect back_door (still)", "stop back_door (still)"],
                  f"the refresh then opens its own session, after the live view's "
                  f"has ended ({FakeStillStream.order})")
            check(not broker._webrtc_starts, "and nothing is left connecting")

            print("\nfailures leave the previous picture")
            webrtc_mod.STILL_KEYFRAME_TIMEOUT_SECONDS = 0.2
            image_before = await served()
            id_before = devices._snapshot_id(camera)
            failures = (
                ("Blink rate-limiting the signalling", dict(
                    keyframe=keyframe, connect_error=webrtc_mod.WebRtcError(
                        "the signalling connection was refused: HTTP 429, Blink "
                        "rate-limited it")), "429"),
                ("no keyframe", dict(keyframe=None), "no decodable keyframe within 0.2s"),
                ("a keyframe that will not decode", dict(keyframe=GARBAGE),
                 "could not be decoded"),
            )
            for label, fake, cause in failures:
                reset_fake(fake["keyframe"], connect_error=fake.get("connect_error"))
                started = time.monotonic()
                status, text = await refresh()
                waited = time.monotonic() - started
                check(status == 502 and cause in str(text),
                      f"{label}: a 502 naming the cause ({status}, {str(text).strip()})")
                streams = FakeStillStream.made
                check(len(streams) == 1 and streams[0].stopped and waited < 3,
                      f"{label}: its session is stopped ({waited:.2f}s)")
                check(await served() == image_before
                      and devices._snapshot_id(camera) == id_before,
                      f"{label}: the previous picture and snapshot id stay")
                check(not broker._stills, f"{label}: nothing is left in flight")
            print("  -- no Ring device id")
            reset_fake(keyframe)
            api = FakeBlinkApi()
            blink_mod.blink_api = api
            broker._ring_device_ids.clear()
            status, text = await refresh()
            check(status == 502 and "Ring device id" in str(text),
                  f"no Ring device id is a 502 that says so ({status})")
            check(not FakeStillStream.made and len(api.gets) == 1,
                  "after one homescreen read, and no session")
            check(await served() == image_before, "the previous picture stays")
            broker._ring_device_ids["1022965"] = RING_ID
            reset_fake(keyframe)
            status, _row = await refresh()
            check(status == 200 and len(FakeStillStream.made) == 1,
                  "the next refresh opens a new session and succeeds")

            print("\nother cameras")
            reset_fake(keyframe)
            driveway = blink.cameras["Driveway"]
            status, _row = await refresh("driveway")
            check(status == 200 and driveway.snaps == 1 and await served("driveway")
                  == b"JPEG-2", "a catalina camera still asks Blink for a picture")
            check(not FakeStillStream.made, "and opens no WebRTC session")

            async def busy() -> dict[str, Any]:
                return {"code": 307, "message": "System is busy"}

            driveway.snap_picture = busy
            status, _text = await refresh("driveway")
            check(status == 409, "Blink calling it busy is still a 409")
            status, _text = await refresh("nowhere")
            check(status == 404, "an unknown camera is a 404")
        await app["device_poller"].close()

    ours = [r for r in records.records if r.name.startswith(LOGGER_NAME)]
    lines = [r.getMessage() for r in ours]
    leaked = [line for line in lines if any(secret in line for secret in (
        TOKEN, str(RING_ID), "SERIAL-B", "127.0.0.1"))]
    check(not leaked, f"no log record carries a secret or an address ({leaked[:2]})")
    snapshot_lines = [r for r in ours if r.levelno == logging.INFO
                      and "WebRTC snapshot for back_door" in r.getMessage()]
    check(any("from a new session" in r.getMessage() for r in snapshot_lines)
          and any("from the open live view" in r.getMessage() for r in snapshot_lines),
          "each snapshot logs one INFO line saying where its picture came from")
    if snapshot_lines:
        print("    " + snapshot_lines[0].getMessage())


async def run() -> None:
    real_api = blink_mod.blink_api
    real_webrtc = blink_mod.BlinkWebRtcLiveStream
    real_timeout = webrtc_mod.STILL_KEYFRAME_TIMEOUT_SECONDS
    keyframe = keyframe_320x240()
    records = Records()
    root = logging.getLogger()
    previous_level = root.level
    root.addHandler(records)
    root.setLevel(logging.DEBUG)
    blink_mod.BlinkWebRtcLiveStream = FakeStillStream
    try:
        await test_refresh(keyframe, records)
    finally:
        blink_mod.blink_api = real_api
        blink_mod.BlinkWebRtcLiveStream = real_webrtc
        webrtc_mod.STILL_KEYFRAME_TIMEOUT_SECONDS = real_timeout
        root.removeHandler(records)
        root.setLevel(previous_level)


def main() -> int:
    asyncio.run(run())
    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
