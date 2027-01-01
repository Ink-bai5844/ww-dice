"""Read the Chinese emblem carousel without selecting or unlocking items."""

import re
import unicodedata

import cv2

from planner import ITEMS
from readtext import line
from vision import similarity, template


def badges(im):
    return (
        im.shape[:2] == (1440, 2560)
        and similarity(im, "gear_panel", 65, 44) > 0.83
        and similarity(im, "gear_choose", 293, 133) > 0.86
        and similarity(im, "gear_next", 2201, 1240) > 0.84
    )


def badge_pages(frame):
    if frame.shape[:2] != (1440, 2560):
        return ()
    strip = cv2.cvtColor(frame[1022:1070, 660:1204], cv2.COLOR_BGR2GRAY)
    # Downsampling to 720p can break a thin white ring into several pieces.
    # Match both appearances and search only the centered even/odd layouts.
    maps = [
        cv2.matchTemplate(strip, template(tag), cv2.TM_CCOEFF_NORMED)
        for tag in ("badge_dot", "badge_selected")
    ]
    centers = []
    for half_step in range(-6, 7):
        left = 932 + round(half_step * 39.5) - 660 - 14
        peaks = [cv2.minMaxLoc(scores[6:13, left - 5 : left + 6]) for scores in maps]
        _, value, _, (x, y) = max(peaks, key=lambda result: result[1])
        if value > 0.63:
            centers.append((660 + left - 5 + x + 14, 1022 + 6 + y + 15))
    n = len(centers)
    # Do not infer a shorter inventory from a missing or obscured end dot.
    if not 1 <= n <= 7 or any(
        abs(x - (932 + (i - (n - 1) / 2) * 79)) > 5 for i, (x, _) in enumerate(centers)
    ):
        return ()
    return tuple(centers)


def active_page(frame):
    pages = badge_pages(frame)
    active = []
    for i, (x, y) in enumerate(pages):
        light = frame[y - 5 : y + 5, x - 5 : x + 5].min(axis=2).mean()
        if light > 214:
            active.append(i)
        elif light > 175:
            return None
    if len(active) != 1:
        return None
    return active[0]


def read_badge(frame):
    if not badges(frame):
        return None
    name, confidence = line(frame[146:218, 1765:1970])
    name = name.replace(" ", "")
    if confidence < 0.90 or ITEMS.get(name, {}).get("kind") != "emblem":
        return None
    title, confidence = line(frame[214:270, 1760:2011])
    level = re.fullmatch(
        r"当前等级:([123])", unicodedata.normalize("NFKC", title).replace(" ", "")
    )
    if not level or confidence < 0.90:
        return None
    return name, int(level[1])
