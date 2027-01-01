"""Compare a selector's flat badge with the tilted editor and the player's HUD."""

import base64

import cv2
import numpy as np

from assistant_data import DATA, _json, _write
from planner import ITEMS
from vision import template


DEFAULT = "命运徽记"
BUILTIN = {DEFAULT: "base", "深岩徽记": "rock", "聚响徽记": "echo"}


def selector_icon(frame):
    # Interior only. Excludes text, surrounding card, player and UI animations.
    return cv2.cvtColor(frame[264:365, 2169:2287], cv2.COLOR_BGR2GRAY)


def icon_area(frame, *, hud=False):
    # Inverse of the two UI transforms, relative to a 166px square on
    # the selector. Slight translation differences are handled by matching.
    if hud:
        roi = frame[1060:1360, 110:410]
        affine = [[0.916, 0, 75.42], [0, 0.914, 59.74]]
    else:
        roi = frame[320:620, 2210:2510]
        affine = [[1.414, -0.321, 56.03], [0.168, 1.331, 37.43]]
    return cv2.warpAffine(
        cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY),
        np.float32(affine),
        (166, 166),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )


def icon_match(area, ref):
    if ref.std() < 15 or area.std() < 15:
        return 0.0
    roi = area[10:135, 12:154]
    return cv2.minMaxLoc(cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED))[1]


def identify_icon(area, icons):
    scores = sorted(
        ((icon_match(area, ref), n) for n, ref in icons.items()), reverse=True
    )
    if not scores or scores[0][0] < 0.82:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.10:
        return None
    return scores[0][1]


def save_badges(levels, icons):
    # Only templates from a verified editor round trip. No full screenshots.
    data = {
        name: [level, base64.b64encode(icons[name].tobytes()).decode("ascii")]
        for name, level in levels.items()
    }
    _write(DATA / "徽记图标.json", data)


def resume_badge(frame):
    """Never infer the equipped badge from a previous recommendation."""
    icons = {n: template("badge_icon_" + tag) for n, tag in BUILTIN.items()}
    levels = {}
    for name, entry in _json(DATA / "徽记图标.json", {}).items():
        if ITEMS.get(name, {}).get("kind") != "emblem":
            continue
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        level, raw = entry
        if type(level) is not int or not 1 <= level <= 3 or not isinstance(raw, str):
            continue
        try:
            ref = np.frombuffer(base64.b64decode(raw, validate=True), np.uint8).reshape(
                101, 118
            )
        except ValueError:
            continue
        if (
            name in icons
            and cv2.matchTemplate(ref, icons[name], cv2.TM_CCOEFF_NORMED)[0, 0] < 0.82
        ):
            continue
        icons[name] = ref
        levels[name] = level
    name = identify_icon(icon_area(frame, hud=True), icons)
    return (name, levels.get(name, 1)) if name else None
