"""Read the special effect shown above the opponent on a challenge preview."""

import cv2
import numpy as np

from readtext import line


def _glyph(mask, *, narrow_v=False):
    h, w = mask.shape
    if not narrow_v and 2 <= w <= 6 and mask.mean() > 0.65:
        return "I"
    if narrow_v:
        if not 0.45 <= w / h < 0.62:
            return None
    elif not 0.62 <= w / h <= 1.12:
        return None
    # V and X have two arms at the top. Only X crosses in the middle.
    cells = cv2.resize(mask.astype(np.float32), (3, 3), interpolation=cv2.INTER_AREA)
    if min(cells[0, 0], cells[0, 2]) < 0.14:
        return None
    center, base = cells[1, 1], cells[2, 1]
    if narrow_v and (cells[0, 1] > 0.24 or base < 0.75):
        return None
    if center > 0.45 and base < 0.34 and min(cells[2, 0], cells[2, 2]) > 0.14:
        return "X"
    if base > 0.48 and base - center > 0.21 and max(cells[2, 0], cells[2, 2]) < 0.28:
        return "V"
    return None


def _intact_stem(box):
    _, y, w, h, area = box
    return 7 <= y <= 10 and 21 <= h <= 24 and 3 <= w <= 5 and area >= 0.90 * w * h


def _suffix(gray, threshold, *, separate=False, compact=False):
    mask = (gray >= threshold).astype(np.uint8)
    if separate or compact:
        # Below 1440p the top of V may touch the following I. Clear only a
        # short bridge above an otherwise empty column before a full stem.
        counts = mask.sum(axis=0)
        bridges = (counts[:-1] <= 4) & (counts[1:] >= 19) & ~mask[12:, :-1].any(axis=0)
        if compact:
            # In a downscaled VIII the first stem can have a faint left edge.
            bridges[:-1] |= (
                (counts[:-2] <= 4)
                & (counts[1:-1] > 4)
                & (counts[2:] >= 19)
                & ~mask[12:, :-2].any(axis=0)
            )
        mask[:, np.flatnonzero(bridges)] = 0
    boxes = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    dots = [
        x + w // 2
        for x, y, w, h, area in boxes
        if 80 <= x <= 131
        and 14 <= y <= 21
        and 3 <= w <= 8
        and 3 <= h <= 8
        and area >= 9
    ]
    if len(dots) != 1:
        return None
    dot = dots[0]
    suffix = sorted(box for box in boxes if box[0] > dot + 5 and box[4] >= 4)
    # I and II are centred in the same cell. Keep their exceptions local:
    # widening the generic first gap can turn a damaged IX into X.
    if not compact and len(suffix) == 1:
        if 28 <= suffix[0][0] - dot <= 31 and _intact_stem(suffix[0]):
            return dot, "I"
    if not compact and len(suffix) == 2 and all(box[2] <= 6 for box in suffix):
        if not all(_intact_stem(box) for box in suffix):
            return None
        first, last = suffix
        if abs(first[1] - last[1]) > 1 or abs(first[3] - last[3]) > 1:
            return None
        a, b = (x + w / 2 - dot for x, _, w, _, _ in suffix)
        center = (a + b) / 2
        # Missing either outside stroke of a centred III shifts its centre
        # by half a stroke interval. The old left-aligned II is narrower.
        if (30 <= center <= 33 and 8.5 <= b - a <= 11) or (
            21 <= center <= 24 and 7 <= b - a <= 8.5
        ):
            return dot, "II"
        return None
    letters = []
    previous_stem = None
    right = dot
    for x, y, w, h, area in suffix:
        # Reject a broken stroke or a missing initial I rather than reading IX as X.
        gap = (1, 9) if letters else (15, 23)
        if not gap[0] <= x - right <= gap[1] or not (6 <= y <= 12 and 19 <= h <= 26):
            return None
        glyph = mask[y : y + h, x : x + w]
        letter = _glyph(glyph, narrow_v=compact and not letters)
        if not letter:
            return None
        if compact and letters:
            # Only accept a compressed V with all three intact, evenly spaced I's.
            if letter != "I" or glyph.sum(axis=0).max() < 19:
                return None
            if previous_stem is not None and not 5 <= x - previous_stem <= 7:
                return None
            previous_stem = x
        letters.append(letter)
        right = x + w
    level = "".join(letters)
    if compact and level != "VIII":
        return None
    return (dot, level) if level else None


def read_preview(frame) -> str | None:
    """Read a normalized 16:9 BGR frame. No rule is inferred from missing text."""
    from assistant_data import EFFECTS

    if frame is None or frame.shape != (1440, 2560, 3):
        return None
    strip = frame[114:153, 1780:2010]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    low = _suffix(gray, 155)
    high = _suffix(gray, 175)
    if not low or not high:
        # A high threshold can also erase the right arm of a narrow V.
        # Require two matching parses and no conflict with either original.
        a = _suffix(gray, 150, separate=True)
        b = _suffix(gray, 160, separate=True)
        if not a or not b:
            if any(old and old[1] != "VIII" for old in (a, b)):
                return None
            a = _suffix(gray, 155, compact=True)
            b = _suffix(gray, 165, compact=True)
        if not a or not b or not a[1].startswith("VI"):
            return None
        if any(old and old[1] != a[1] for old in (low, high)):
            return None
        low, high = a, b
    if low[1] != high[1] or abs(low[0] - high[0]) > 2:
        return None
    dot, level = low
    label = strip[:, max(0, dot - 85) : dot - 11]
    family, score = line(label)
    name = family + "·" + level
    if level == "VIII" and name in EFFECTS and 0.75 <= score < 0.88:
        # Suppress the textured background. Require the same family at full
        # confidence on the enhanced crop, never infer it from the level.
        text = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY).astype(np.int16)
        enhanced = np.clip((text - 140) * 3, 0, 255).astype(np.uint8)
        check, score = line(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR))
        if check != family:
            return None
    return name if score >= 0.88 and name in EFFECTS else None
