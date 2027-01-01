"""Read visible cards on the normalized 2560 x 1440 equipment editor."""

from dataclasses import dataclass

import cv2
import numpy as np

from planner import ITEMS
from readtext import line
from vision import similarity


@dataclass(frozen=True)
class Card:
    x: int
    y: int
    name: str | None
    equipped: bool
    index: int
    blocked: bool = False


def _center(index, offset=0):
    row, col = divmod(index, 4)
    return 202 + col * 175, 397 + row * 218 - offset


def blocked(frame, index, offset=0):
    """The crossed circle is a temporary restriction, not an empty slot."""
    x, y = _center(index, offset)
    return similarity(frame, "gear_blocked", x - 73, y - 93) > 0.83


def _bright(label):
    return np.count_nonzero(label[7:37].min(axis=2) > 155) >= 100


def clickable(frame, card):
    """Recheck the live marker and caption after any card reordering."""
    x, y = card.x, card.y
    return (
        not card.blocked
        and not blocked(frame, card.index, _center(card.index)[1] - y)
        and _bright(frame[y + 57 : y + 98, x - 80 : x + 80])
    )


def equipped(frame, index, offset=0):
    """Require a white horizontal minus and a rim. Hover alone lights the rim."""
    x, y = _center(index, offset)
    if index < 0 or not 380 <= y <= 1125 or frame.shape[:2] != (1440, 2560):
        return False
    mark = frame[y - 102 : y - 71, x + 58 : x + 79].min(axis=2)
    bar = mark[10:21].mean(axis=1).max()
    surround = max(mark[:6].mean(), mark[-6:].mean())
    rim = frame[y - 73 : y + 75, x - 87 : x - 75, 1].max(axis=1)
    return bool(bar > 195 and bar - surround > 90 and rim.mean() > 175)


def _retry_curio(label, initial):
    """Recheck a full right-aligned caption without the rim or rarity stripe."""
    if initial in ITEMS and ITEMS[initial]["kind"] != "curio":
        return None
    if "…" in initial or "." in initial:
        return None
    region = label[3:36, 7:157]
    white = region.min(axis=2) > 155
    cols = np.flatnonzero(white.sum(axis=0) >= 3)
    rows = np.flatnonzero(white.sum(axis=1) >= 5)
    if not len(cols) or not len(rows) or not 137 <= cols[-1] <= 148:
        return None
    text = region[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    h, w = text.shape[:2]
    if not 18 <= h <= 29:
        return None
    # Tightly spaced glyphs such as 摹 and 噩 benefit from a small horizontal
    # reduction before the line recognizer normalizes them to 48 pixels high.
    padded = cv2.copyMakeBorder(text, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(45,) * 3)
    compact = cv2.resize(padded, None, fx=0.9, fy=1)
    name, score = line(compact)
    # A normal caption occupies about 25 pixels per Han character. A partial
    # read or a truncated long name still needs the independent detail scan.
    if (
        score < 0.90
        or ITEMS.get(name, {}).get("kind") != "curio"
        or abs(w - 25 * len(name)) > 9
        or (initial in ITEMS and initial != name)
    ):
        return None
    check, score = line(255 - compact)
    return name if check == name and score >= 0.90 else None


def grid(frame, kind="dice", *, offset=0, start=0):
    """Only complete slots. Unknown labels stay selectable for a detail scan."""
    expected = {"dice": "die", "curios": "curio"}[kind]
    if frame.shape[:2] != (1440, 2560):
        raise ValueError("需要已归一化的装备画面")
    cards = []
    for index in range(start, start + 16):
        x, y = _center(index, offset)
        if y > 1125:
            break
        if y < 380:
            continue
        label = frame[y + 57 : y + 98, x - 80 : x + 80]
        # A purple rarity stripe has very little green contrast. Compare
        # stripe and caption in the same channel, then use the strongest.
        band = frame[y + 49 : y + 68, x - 72 : x + 72].mean(axis=1)
        contrast = band[:10].max(axis=0) - band[10 : 17 if offset else 14].min(axis=0)
        if contrast.max() < 55:
            continue
        disabled = blocked(frame, index, offset)
        if not disabled and not _bright(label):
            continue
        name, confidence = line(label)
        if disabled:
            # Do not turn arbitrary dim text or a partial title into inventory.
            check, score = line(cv2.convertScaleAbs(label, alpha=1.85))
            if (
                min(confidence, score) < 0.90
                or check != name
                or ITEMS.get(name, {}).get("kind") != expected
            ):
                name = None
        elif confidence < 0.87 or ITEMS.get(name, {}).get("kind") != expected:
            name = _retry_curio(label, name) if expected == "curio" else None
        cards.append(Card(x, y, name, equipped(frame, index, offset), index, disabled))
    return cards
