"""Locate the black number diamonds, independent of the 3-D dice skin."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Die:
    value: int
    x: int
    y: int
    selected: bool
    invalid: bool


@lru_cache(None)
def _digits():
    path = Path(__file__).parent / "assets" / "dice" / "values.png"
    atlas = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
    return tuple(t[2:-2, 2:-2].copy() for t in np.hsplit(atlas, 6))


def read_dice(frame):
    if frame.shape[:2] != (1440, 2560):
        return ()
    strip = frame[732:834, 655:1905]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    # Number background has a solid black diamond with an external white,
    # turquoise or red rim. Fill small breaks from the anti-aliased glyph.
    inside = cv2.inRange(gray, 0, 34)
    contours = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    centers = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 55 <= w <= 74 and 55 <= h <= 74 and abs(y + h / 2 - 51) <= 6:
            centers.append(round(x + w / 2))
    centers.sort()
    n = len(centers)
    if not 1 <= n <= 8:
        return ()
    # Require a complete, equally spaced, centered row. Never play a fragment.
    if any(abs(x - 625 - (i - (n - 1) / 2) * 135.5) > 7 for i, x in enumerate(centers)):
        return ()
    dice = []
    for x in centers:
        roi = gray[28:74, x - 16 : x + 16]
        sims = [
            cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED))[1] for t in _digits()
        ]
        best, second = sorted(sims, reverse=True)[:2]
        if best < 0.70 or best - second < 0.065:
            return ()
        b, g, r = np.percentile(strip[33:69, x - 12 : x + 12].reshape(-1, 3), 94, axis=0)
        invalid = r - g > 30
        selected = invalid or g - r > 30
        dice.append(Die(sims.index(best) + 1, x + 655, 656, bool(selected), bool(invalid)))
    return tuple(dice)
