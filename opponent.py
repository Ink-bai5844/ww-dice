"""Read a rival's equipment list in the normalized Chinese challenge UI."""

import re
import unicodedata

import cv2
import numpy as np

from planner import ITEMS
from readtext import line
from vision import similarity, template


def opponent_page(im):
    return (
        im.shape[:2] == (1440, 2560)
        and similarity(im, "gear_panel", 65, 44) > 0.83
        and similarity(im, "opponent_loadout", 154, 530) > 0.84
        and similarity(im, "opponent_emblem", 2270, 222) > 0.81
        and similarity(im, "opponent_curios", 2185, 622) > 0.81
    )


def closable_opponent(frame):
    return (
        opponent_page(frame)
        and not badge_info_open(frame)
        and max(
            similarity(frame, name, 2378, 51)
            for name in ("gear_close", "gear_close_hover")
        )
        > 0.83
    )


def badge_info_open(frame):
    return (
        opponent_page(frame)
        and similarity(frame, "opponent_badge_info", 930, 473) > 0.80
    )


def read_badge_info(frame):
    if not badge_info_open(frame):
        return None
    name, prob = line(frame[210:262, 920:1100])
    name = name.replace(" ", "")
    if prob < 0.90 or ITEMS.get(name, {}).get("kind") != "emblem":
        return None
    levels = set()
    for top, bottom, right in ((513, 555, 1023), (512, 557, 1025), (509, 556, 1017)):
        value, prob = line(frame[top:bottom, 925:right])
        match = re.fullmatch(
            r"等级([123])", unicodedata.normalize("NFKC", value).replace(" ", "")
        )
        if match and prob > 0.88:
            levels.add(int(match[1]))
    return (name, levels.pop()) if len(levels) == 1 else None


def _clean(text):
    return (
        unicodedata.normalize("NFKC", text)
        .replace(" ", "")
        .replace("・", "·")
        .replace(".", "·")
    )


def _letter_ink(crop):
    """Separate the pale text from the warm, sometimes very bright, books."""
    blue, _, red = cv2.split(crop.astype(np.int16))
    return np.clip((2 * blue - red - 90) * 4, 0, 255).astype(np.uint8)


def _counterfeit_star(frame, y):
    """Check all four glyphs together and individually, at the same offset."""
    ref = template("opponent_counterfeit_star")
    h, w = ref.shape
    region = _letter_ink(frame[y - 24 : y + 24, 286:452])
    _, score, _, (x, dy) = cv2.minMaxLoc(
        cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    )
    if score < 0.87:
        return False
    live = region[dy : dy + h, x : x + w]
    # The last three characters alone can give a strong whole-line match.
    # Reject a missing or substituted first glyph even in that case.
    if not all(
        cv2.matchTemplate(part, glyph, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.80
        for part, glyph in zip(np.hsplit(live, 4), np.hsplit(ref, 4))
    ):
        return False
    # Read the unambiguous suffix separately from the troublesome first glyph.
    tail = region[2:-2, x + w // 4 - 4 :]
    value, confidence = line(cv2.cvtColor(255 - tail, cv2.COLOR_GRAY2BGR))
    return confidence >= 0.90 and _clean(value) == "作星声"


def row_name(frame, y):
    # Always try the full name first. Short crops may omit a numbered variant.
    matches = set()
    candidates = set()
    numbered = False
    star_reads = 0
    for left, right, h in (
        (282, 552, 23),
        (290, 587, 26),
        (283, 545, 21),
        (285, 451, 21),
    ):
        value, confidence = line(frame[y - h : y + h, left:right])
        name = _clean(value)
        numbered |= "·" in name
        # PP-OCRv4 drops 赝 or substitutes a different glyph over a book.
        # A repeated suffix only triggers verification, never infers the name.
        if confidence >= 0.75 and re.fullmatch(".?作星声", name):
            star_reads += 1
        if confidence >= 0.80 and name in ITEMS:
            if right < 500 and (
                "·" in name or any(n.startswith(name + "·") for n in ITEMS)
            ):
                continue
            candidates.add(name)
            if confidence >= 0.89:
                matches.add(name)
    if star_reads >= 2 or "赝作星声" in candidates:
        if (
            star_reads >= 2
            and not (candidates - {"赝作星声"})
            and _counterfeit_star(frame, y)
        ):
            return "赝作星声"
        return None
    if matches:
        return matches.pop() if len(matches) == 1 else None
    # Book edges immediately after a numbered die can look like an extra
    # glyph. Keep the entire suffix and check two margins before trusting it.
    if numbered:
        variants = set()
        for left, right, h in ((280, 505, 22), (285, 510, 23)):
            value, confidence = line(frame[y - h : y + h, left:right])
            value = _clean(value)
            if "·" not in value or value not in ITEMS or confidence < 0.90:
                break
            variants.add(value)
        else:
            return variants.pop() if len(variants | candidates) == 1 else None
    # A bright book can show through the beige lettering. Require a complete
    # catalogue name from the raw crop and two independent high-confidence
    # reads after suppressing the warm background. Never infer a suffix.
    if len(candidates) != 1:
        return None
    name = candidates.pop()
    short = len(name) <= 4 and not any(n.startswith(name + "·") for n in ITEMS)
    crop = frame[y - 21 : y + 21, 285 : 451 if short else 565]
    gray = cv2.cvtColor(255 - _letter_ink(crop), cv2.COLOR_GRAY2BGR)
    hits = 0
    for width in (0.90, 0.80, 0.85, 1.0, 0.74):
        value, confidence = line(cv2.resize(gray, None, fx=width, fy=1))
        seen = _clean(value)
        if confidence >= 0.89 and seen in ITEMS:
            if seen != name:
                return None
            hits += 1
    return name if hits >= 2 else None


def quantity(frame, y):
    # Hovering widens a row. Anchor the number to the multiplication sign.
    gray = cv2.cvtColor(frame[y - 27 : y + 27, 790:871], cv2.COLOR_BGR2GRAY)
    _, strength, _, (x, dy) = cv2.minMaxLoc(
        cv2.matchTemplate(gray, template("opponent_multi"), cv2.TM_CCOEFF_NORMED)
    )
    if strength < 0.51:
        # A visible but unreadable numeral must not silently become a single.
        return None if np.sum(gray[13:41, 20:78] > 174) > 40 else 1
    if strength < 0.76:
        return None
    left, center = 790 + x + 22, y - 27 + dy + 14
    raw, confidence = line(frame[center - 20 : center + 20, left : left + 31])
    digit = _clean(raw)
    if confidence >= 0.89 and re.fullmatch("[2-6]", digit):
        return int(digit)
    return None


def thumb(frame):
    """Bounds of the continuous cyan scroll thumb, absent on short lists."""
    strip = frame[590:1290, 911:919].astype(np.float32).mean(axis=1)
    mask = (strip[:, 1] - strip[:, 2] > 50) & (strip[:, 0] - strip[:, 2] > 50)
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    for start, end in runs:
        if end - start >= 300:
            return int(590 + start), int(589 + end)
    return None


def at_bottom(position):
    """At 1269 the last card still has a clipped bottom edge."""
    return position is not None and position[1] >= 1272


def row_centers(frame, *, bottom=False):
    """Locate the repeated pair of horizontal borders between adjacent rows."""
    if not bottom:
        return range(655, 655 + 5 * 129, 129)
    position = thumb(frame)
    if not at_bottom(position):
        return ()
    # One wheel step moves the list by 35 px, not a divisor of the row pitch.
    # Median across five rows suppresses hover highlighting and book edges.
    gray = cv2.cvtColor(frame[600:1270, 289:852], cv2.COLOR_BGR2GRAY)
    edges = cv2.absdiff(gray[1:], gray[:-1]).mean(axis=1)
    band = np.convolve(edges, np.ones(3), mode="same")
    centers = np.arange(1230, 1286)
    top = centers - 61 - 600 - 129 * np.arange(5)[:, None]
    scores = np.median(np.minimum(band[top], band[top - 9]), axis=0)
    if scores.max() >= 20:
        last = int(centers[scores.argmax()])
    else:
        # Only the two previously verified short layouts can be read when
        # the frame contains labels but no usable separators.
        height = position[1] - position[0]
        if 630 <= height <= 642:
            last = 1265
        elif 533 <= height <= 548:
            last = 1254
        else:
            return ()
    return range(last - 4 * 129, last + 1, 129) if last <= 1270 else ()


def read_rows(frame, *, bottom=False):
    if not opponent_page(frame):
        return None
    # At most 10 separate entries (one emblem, three curios, six dice).
    # Use the five unclipped rows at each endpoint, never a partial caption.
    rows = []
    dice = 0
    centers = row_centers(frame, bottom=bottom)
    if not centers:
        return None
    for y in centers:
        name = row_name(frame, y)
        if not name:
            return None
        count = quantity(frame, y)
        if count is None or any(n == name for n, _ in rows):
            return None
        kind = ITEMS[name]["kind"]
        if kind == "die":
            dice += count
        elif count != 1 or dice:
            return None
        rows.append((name, count))
        if not bottom and dice == 6:
            break
    return tuple(rows)


def merge_rows(top, bottom=()):
    """Merge overlap by item identity, preserving only explicit multiplicities."""
    if not top or len(top) > 5 or len(bottom) > 5:
        raise ValueError("无法确认对手装备列表")
    rows = tuple(top)
    if bottom:
        bottom = tuple(bottom)
        overlap = max(
            (
                k
                for k in range(1, min(len(rows), len(bottom)) + 1)
                if rows[-k:] == bottom[:k]
            ),
            default=0,
        )
        rows += bottom[overlap:]
    dice, curios, seen = [], [], set()
    for i, (name, count) in enumerate(rows):
        if name in seen or type(count) is not int or not 1 <= count <= 6:
            raise ValueError("对手装备有重复行或数量不符")
        seen.add(name)
        kind = ITEMS.get(name, {}).get("kind")
        if not i:
            if kind != "emblem" or count != 1:
                raise ValueError("未确认对手残象徽记")
        elif kind == "curio" and not dice and count == 1 and len(curios) < 3:
            curios.append(name)
        elif kind == "die":
            dice.extend([name] * count)
        else:
            raise ValueError("对手装备的种类或顺序不明确")
    if len(dice) != 6:
        raise ValueError(f"应有六颗对手方块，实际读到 {len(dice)} 颗")
    return dict(badge=rows[0][0], dice=dice, curios=curios)
