"""Constants for the Blink live-view proxy integration."""

from __future__ import annotations

from datetime import timedelta

from homeassistant.const import Platform

DOMAIN = "blink_liveview_proxy"

CONF_BASE_URL = "base_url"
CONF_STREAM_SECONDS = "stream_seconds"
CONF_TOKEN = "token"

DEFAULT_BASE_URL = "http://127.0.0.1:8088"
DEFAULT_SCAN_INTERVAL = timedelta(seconds=30)
DEFAULT_STREAM_SECONDS = 60

# Identity of the proxy "hub" device that per-camera devices link to via
# via_device_id. Defined here because it is registered in two places
# (__init__.py registers it early; binary_sensor.py attaches to it) and the
# values must not drift apart.
HUB_NAME = "Blink Liveview Proxy"
HUB_MANUFACTURER = "Local"

PLATFORMS = [Platform.CAMERA, Platform.BINARY_SENSOR]
