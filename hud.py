"""Digit silhouettes from the dice table font. Reject ambiguous or partial numbers."""

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np


@lru_cache(None)
def _atlas(hp):
    path = Path(__file__).parent / "assets" / "hud" / "numbers.png"
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
    # The third row includes the HP font's small upper loop on 8.
    # Round scores keep their original two sets of glyphs.
    if not hp:
        raw = raw[: 2 * 44]
    return (
        np.array(
            [np.hsplit(row, 10) for row in np.vsplit(raw, raw.shape[0] // 44)],
            np.float32,
        )
        / 255
    )


def _number(mask, hp):
    boxes = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (
            (29 <= h <= 39 and 11 <= w <= 29)
            if hp
            else (76 <= h <= 89 and 27 <= w <= 62)
        ):
            boxes.append((x, y, w, h))
    boxes.sort()
    if not 1 <= len(boxes) <= 5:
        return None
    if hp and abs(boxes[0][0] - 10) > 7:
        return None
    if not hp and abs(boxes[0][0] + boxes[-1][0] + boxes[-1][2] - 400) > 18:
        return None
    value = 0
    for i, (x, y, w, h) in enumerate(boxes):
        if abs(y - boxes[0][1]) > 4 or (
            i and abs((x - boxes[i - 1][0]) - (24 if hp else 56)) > (7 if hp else 14)
        ):
            return None
        glyph = (
            cv2.resize(
                mask[y : y + h, x : x + w], (28, 44), interpolation=cv2.INTER_AREA
            )
            / 255
        )
        error = np.mean(np.abs(_atlas(hp) - glyph), axis=(2, 3)).min(axis=0)
        first, second = error.argsort()[:2]
        if error[first] > 0.24 or error[second] - error[first] < 0.027:
            return None
        value = 10 * value + int(first)
    return value


def enemy_hp(frame):
    roi = frame[371:419, 1830:1970]
    return _number(cv2.inRange(roi, (155, 155, 155), (255, 255, 255)), True) or None


@lru_cache(None)
def _hearts():
    path = Path(__file__).parent / "assets" / "hud" / "hearts.png"
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    plain, two = np.hsplit(raw, 2)
    # The tutorial heart is about 42 px tall, the board heart about 45 px.
    return ((1, plain), (2, two), (2, cv2.resize(two, (52, 49))))


def _heart(roi):
    if roi.shape[:2] != (64, 64):
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    for lives, ref in _hearts():
        corr = cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(corr)
        if score < 0.90:
            continue
        heart = gray[y : y + ref.shape[0], x : x + ref.shape[1]]
        # A blurred badge can look like an unmarked heart.
        if heart.std() < 45 or cv2.Laplacian(heart, cv2.CV_32F)[1:-1, 1:-1].std() < 10:
            continue
        # Check the numeral separately. The silver outline is common to all counts.
        iy, ix = ref.shape[0] // 2 - 15, ref.shape[1] // 2 - 9
        core = cv2.matchTemplate(
            heart[iy - 2 : iy + 26, ix - 2 : ix + 19],
            ref[iy : iy + 24, ix : ix + 17],
            cv2.TM_CCOEFF_NORMED,
        )
        if core.max() >= (0.94 if lives == 1 else 0.84):
            return lives
    return None


def enemy_lives(frame) -> int | None:
    """Read the heart by the enemy's HP on a normalized 2560×1440 board."""
    return _heart(frame[364:428, 1769:1833])


def _board_frame(frame):
    return (
        isinstance(frame, np.ndarray)
        and frame.shape == (1440, 2560, 3)
        and frame.dtype == np.uint8
    )


def player_hp(frame) -> int | None:
    """Read right-aligned HP. The heart moves left by one cell per digit."""
    if not _board_frame(frame):
        return None
    for digits in (4, 3, 2, 1, 5):
        x = 641 + (4 - digits) * 24
        if _heart(frame[1228:1292, x - 32 : x + 32]) is None:
            continue
        roi = frame[1232:1280, x + 29 : 779]
        value = _number(cv2.inRange(roi, (155,) * 3, (255,) * 3), True)
        # Missing end digits must not turn 1800 into a plausible 180.
        return value if value and len(str(value)) == digits else None
    return None


def _bar_ratio(strip) -> float | None:
    """A 405 px gauge with a bright rim, dark inset and a single pointed fill."""
    gray = strip.min(axis=2)
    # Ignore the tapered ends when checking the two long edges.
    body = gray[:, 8:-8]
    for border, inset in ((body[:2], body[3]), (body[-2:], body[-4])):
        rim = border.max(axis=0)
        if rim.min() < 65 or rim.mean() < 110 or rim.mean() - inset.mean() < 35:
            return None

    # In both views the fill now starts on the left. Reject holes, multiple
    # segments, black masks, and a cut edge masquerading as missing HP.
    # The first column blends with the inset on a downscaled full bar.
    core = gray[8:16, 1:]
    filled = core > 155
    if core.min() < 15 or np.any(filled[:, 1:] & ~filled[:, :-1]):
        return None
    widths = filled.sum(axis=1)
    end = int(widths.max())
    if end < 8 or not 1 <= np.ptp(widths) <= 7:
        return None
    if core[:, : end - 6].min() < 165:
        return None
    if end + 4 < core.shape[1] and core[:, end + 4 :].max() > 110:
        return None
    # Add the skipped column and the two pixels under the dark inner border.
    return min(1.0, (end + 3) / gray.shape[1])


def player_ratio(frame) -> float | None:
    """Estimate current HP fraction only with a readable player HUD."""
    if player_hp(frame) is None:
        return None
    return _bar_ratio(frame[1283:1306, 378:783])


def enemy_ratio(frame) -> float | None:
    """Estimate the current enemy bar only, independent of remaining lives."""
    if not _board_frame(frame) or not enemy_lives(frame) or not enemy_hp(frame):
        return None
    return _bar_ratio(frame[420:443, 1775:2180][:, ::-1])


def round_score(frame):
    green = frame[1040:1206, 1070:1490, 1]
    return _number(cv2.inRange(green, 102, 255), False)
