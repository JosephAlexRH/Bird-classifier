"""Skip saving polled frames while a camera's scene is dark (hub side).

Collection mode saves every polled frame, and in December about 14 of every 24
hours are dark: the frames are black, nothing is studied at night, and they filled
the USB drive at the daytime rate (7 Dec 2026: ~230 MB/h around the clock). The hub
measures each polled JPEG's brightness inside the camera's analysis area, the same
way the camera's own darkness gate does (80x60 grey, mean 0-255), and stops saving
while it stays below ``skip_dark_below`` for ``HOLD_SECONDS``. While dark it polls
every ``DARK_POLL_SECONDS`` only to notice the light coming back, which also needs
``HOLD_SECONDS`` above the limit plus ``HYSTERESIS``.

This works for every camera, including Pi-owned ones whose own detector (and so
their darkness gate) is off.
"""
from __future__ import annotations

import io
from typing import Any

from PIL import Image

HOLD_SECONDS = 60.0
HYSTERESIS = 8.0
DARK_POLL_SECONDS = 30.0


def roi_luma(jpeg: bytes, roi: Any = None) -> float:
    """Mean brightness (0-255) of the analysis area of a JPEG, on an 80x60 grey copy."""
    with Image.open(io.BytesIO(jpeg)) as image:
        image.draft("L", (80, 60))  # the JPEG decoder scales down: cheap on a Pi
        grey = image.convert("L").resize((80, 60))
    if isinstance(roi, dict):
        try:
            x, y = float(roi["x"]), float(roi["y"])
            left, top = int(max(0, min(79, x * 80))), int(max(0, min(59, y * 60)))
            right = int(max(left + 1, min(80, round((x + float(roi["width"])) * 80))))
            bottom = int(max(top + 1, min(60, round((y + float(roi["height"])) * 60))))
            grey = grey.crop((left, top, right, bottom))
        except (KeyError, TypeError, ValueError):
            pass
    pixels = grey.tobytes()
    return sum(pixels) / len(pixels)


class DarkGate:
    """Same rule as the firmware's include/dark_gate.h, in seconds."""

    def __init__(self) -> None:
        self.dark = False
        self._since: float | None = None

    def update(self, luma: float, limit: float, now: float, hold: float = HOLD_SECONDS,
               hysteresis: float = HYSTERESIS) -> str | None:
        """Returns "dark" or "light" when the state changes, else None."""
        if limit <= 0:
            changed = self.dark
            self.dark, self._since = False, None
            return "light" if changed else None
        crossing = luma > limit + hysteresis if self.dark else luma < limit
        if not crossing:
            self._since = None
            return None
        if self._since is None:
            self._since = now
        if now - self._since < hold:
            return None
        self._since = None
        self.dark = not self.dark
        return "dark" if self.dark else "light"
