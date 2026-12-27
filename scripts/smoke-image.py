"""Run inside either proxy image; no Blink account or Supervisor is contacted."""

import asyncio
from pathlib import Path
import sys

SOURCE = Path("/opt/proxy")
if not SOURCE.exists():
    SOURCE = Path(__file__).resolve().parents[1] / "proxy"
sys.path.insert(0, str(SOURCE))

from blink_proxy.installation_test import InstallationTest  # noqa: E402


async def main():
    test = InstallationTest({}, source=SOURCE, ttl=300)
    root = None
    process = None
    try:
        await test.start(False)
        root = test.root
        async with asyncio.timeout(240):
            while test.phase not in {"ready", "failed"}:
                await asyncio.sleep(0.2)
        assert test.phase == "ready", test.status()
        assert (await test.request("GET", "health"))["ok"]
        auth = await test.request("GET", "auth/status")
        assert auth["state"] == "idle" and not auth["authenticated"]
        assert not (root / "state/blink-auth.json").exists()
        process = test._process
    finally:
        await test.discard()
    assert root is not None and not root.exists()
    assert process is not None and process.returncode is not None
    assert test._token == ""
    import shutil
    assert shutil.which("ffmpeg")
    # WebRTC live view's wheels, under the image's own interpreter: on musl
    # they come from Home Assistant's wheel index, and amd64 is only built here.
    import re
    import aiortc
    import av
    pins = dict(re.findall(r"^(aiortc|av)==([0-9.]+)", (SOURCE / "requirements.txt").read_text(), re.M))
    assert aiortc.__version__ == pins["aiortc"], aiortc.__version__
    assert av.__version__ == pins["av"], av.__version__
    # A WebRTC snapshot decodes one H.264 keyframe and encodes it as a JPEG.
    from av.codec import Codec
    Codec("h264", "r")
    Codec("mjpeg", "w")
    print("PASS: fresh venv/dependencies, health, generated token, no Blink login, process/data cleanup, "
          f"aiortc {aiortc.__version__} and av {av.__version__} import, "
          "h264 decoder and mjpeg encoder present")


asyncio.run(main())
