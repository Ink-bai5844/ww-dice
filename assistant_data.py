"""Recognition, loadout preferences and reports. Nothing here captures a window."""

from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from planner import ITEMS, recommend
from readtext import line, recognize
from vision import ABUNDANCE_IX, ABUNDANCE_V, BURN_I, START, scene, similarity

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "WWDice"
EFFECTS = {
    d["name"]: d
    for d in json.loads((ROOT / "catalog_effects.json").read_text("utf-8-sig"))
}
EXACT = {BURN_I: "焚燃·I", ABUNDANCE_V: "丰饶·V", ABUNDANCE_IX: "丰饶·IX"}
SIDES = {"self": "我方", "enemy": "对方", "both": "双方", "varies": "依界面而定"}
NAMES = re.compile(
    r"(丰饶|焚燃|衡平|律令|倾覆)[·.・:•\-]?([IVXⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ1|]+)(?![A-Z0-9])"
)


def _json(path, default):
    try:
        obj = json.loads(path.read_text("utf-8-sig"))
        if isinstance(obj, dict):
            return obj
    except (FileNotFoundError, ValueError):
        pass
    return default


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _clean(data):
    stock = data.get("inventory")
    if stock is not None:
        if not isinstance(stock, dict):
            raise ValueError("库存需要按装备名记录数量。")
        stock = {
            n: min(6, v)
            for n, v in stock.items()
            if n in ITEMS and isinstance(v, int) and v > 0
        }
    emblem = data.get("emblem")
    if ITEMS.get(emblem, {}).get("kind") != "emblem":
        emblem = None
    return dict(
        inventory=stock, slots=max(0, min(3, int(data.get("slots", 3)))), emblem=emblem
    )


def save_profile(profile):
    _write(DATA / "loadout.json", _clean(profile))


def load_profile():
    return _clean(_json(DATA / "loadout.json", {}))


def latest_scan():
    return _json(DATA / "scan.json", {})


def _normalize(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).upper()


def _roman(strip):
    """Read white Roman glyphs after the separator. OCR often drops the I in IX."""
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    level = _roman_at(gray, 185)
    if level in ("I", "II", "VIII") and _roman_at(gray, 165) != level:
        return ""
    return level


def _roman_at(gray, threshold):
    bright = cv2.inRange(gray, threshold, 255)
    rects = cv2.connectedComponentsWithStats(bright)[2][1:]
    dots = [
        x
        for x, y, w, h, _ in rects
        if 176 < x < 300 and 28 <= y <= 38 and 6 <= w <= 13 and 6 <= h <= 13
    ]
    if not dots:
        return ""
    letters = []
    compact = False
    first_gap = None
    stems = []
    verticals = []
    dot = last = max(dots)
    for x, y, w, h, area in sorted(rects.tolist()):
        if x <= dot + 13 or area < 25 or (w <= 8 and h <= 8):
            continue
        # A partly hidden I used to disappear silently, turning IX into X
        # or VIII into VII. Keep the separator gap distinct from letter gaps.
        if not 32 <= h <= 44 or not 10 <= y <= 23:
            return ""
        if not letters and not 25 <= x - last <= (57 if w <= 12 else 43):
            return ""
        if not letters:
            first_gap = x - last
        if letters and not 0 <= x - last <= 14:
            return ""
        last = x + w
        glyph = bright[y : y + h, x : x + w] > 0
        if 3 <= w <= 12:
            verticals.append((x, y, w, h, area))
            if compact:
                if w > 8 or glyph.mean() < 0.80 or not glyph.any(axis=1).all():
                    return ""
                stems.append(x + w / 2)
            letters.append("I")
        elif not letters and 0.40 <= w / h <= 0.60 and w < 24:
            # The four-letter VIII uses a condensed V (19x38 at 1440p).
            # Its two upper arms converge to a single central foot.
            cells = cv2.resize(
                glyph.astype(np.float32), (3, 3), interpolation=cv2.INTER_AREA
            )
            if (
                min(cells[0, 0], cells[0, 2]) < 0.32
                or cells[0, 1] > 0.32
                or cells[2, 1] < 0.68
                or max(cells[2, 0], cells[2, 2]) > 0.35
            ):
                return ""
            compact = True
            letters.append("V")
        elif 24 <= w <= 44:
            # A V joined to the first I must not turn VIII into VII.
            if compact or glyph[:, -w // 4 :].mean(axis=0).max() > 0.88:
                return ""
            # V has only one central stroke at its base, X has two outer strokes.
            bottom = bright[y + h - 6 : y + h, x : x + w]
            letters.append("V" if bottom[:, w // 3 : 2 * w // 3].mean() > 60 else "X")
        else:
            return ""
    if compact and (len(stems) != 3 or not all(8 <= d <= 12 for d in np.diff(stems))):
        return ""
    level = "".join(letters)
    if level in ("I", "II"):
        # I and II are centred in the same cell. The first II stroke starts
        # 44-45 px after the dot, but a single I starts 52 px after it.
        # A missing outer stroke of III must not pass as a shifted pair.
        if any(
            not (5 <= w <= 9 and 34 <= h <= 41 and area >= 0.88 * w * h)
            for x, y, w, h, area in verticals
        ):
            return ""
        middle = sum(x + w / 2 for x, _, w, _, _ in verticals) / len(verticals)
        # Some single-I dialogs (丰饶·I) put the dot 18 px further
        # right while the I stays put. Do not accept an off-centre half
        # of II, or a stray I at the end of a damaged IX.
        narrow_i = (
            level == "I"
            and 277 <= dot <= 282
            and 314 <= middle <= 319
            and 35 <= middle - dot <= 40
        )
        if not narrow_i and not 53 <= middle - dot <= 58:
            return ""
        if level == "II":
            (a, top, w, h, _), (b, top2, w2, h2, _) = verticals
            if (
                not 14 <= b - a <= 18
                or abs(top - top2) > 2
                or abs(w - w2) > 2
                or abs(h - h2) > 2
            ):
                return ""
        return level
    if len(letters) > 1 and first_gap > 43:
        return ""
    return level


def title_rule(full):
    """Keep family OCR independent from the narrow Roman numerals."""
    strip = full[839:907, 1040:1520]
    level = _roman(strip)
    if not level:
        return None
    bright = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), 190, 255)
    # Four lit pixels in a column can be just one spark. Locate a real
    # character stroke near the expected left edge of the centred title.
    stats = cv2.connectedComponentsWithStats(bright)[2][1:]
    xs = [x for x, _, _, h, area in stats if 90 <= x <= 200 and h >= 10 and area >= 68]
    if not xs:
        return None
    left = min(xs)
    crop = strip[:, max(0, left - 7) : left + 108]
    family, confidence = line(crop)
    if confidence < 0.90:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ink = cv2.multiply(cv2.subtract(gray, 140), 3)
        other, quality = line(cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR))
        if quality >= 0.90:
            if confidence >= 0.75 and family != other:
                return None
            family, confidence = other, quality
    name = family + "·" + level
    if confidence >= 0.75 and name in EFFECTS:
        return name
    return None


def abundance_one_text(full):
    """The pointer can touch the last zero. Read digits above its tip."""
    if similarity(full, "effect_both", 1148, 916) <= 0.88:
        return False
    amount, confidence = line(full[1019:1050, 1440:1506])
    if _normalize(amount) != "200" or confidence < 0.92:
        return False
    body, confidence = line(full[1007:1068, 472:2075])
    body = _normalize(body)
    return confidence >= 0.90 and all(
        part in body
        for part in (
            "每回合首次选取",
            "对子",
            "三对",
            "同点",
            "额外获得",
            "分数",
            "双方",
        )
    )


def equilibrium_two_text(full):
    """Require the two-sided scope, the turn-end trigger and the 10% penalty."""
    if similarity(full, "effect_both", 1148, 916) <= 0.88:
        return False
    amount, confidence = line(full[1007:1068, 1370:1470])
    if _normalize(amount) != "10%" or confidence < 0.92:
        return False
    body, confidence = line(full[1007:1068, 702:1830])
    body = _normalize(body)
    return confidence >= 0.90 and all(
        part in body for part in ("行动阶段结束后", "自身损失", "生命值", "10%", "双方")
    )


def popup_problem(full):
    """Only emit diagnostic categories and catalog names, never arbitrary OCR text."""
    if similarity(full, "effect_prompt", 1150, 1310) <= 0.81:
        return "未确认弹窗底部的继续提示"
    level = _roman(full[839:907, 1040:1520])
    if not level:
        return "罗马数字未通过笔画或间距校验"
    name = title_rule(full)
    if not name:
        return f"等级 {level} 已读出，效果名称未通过核验"
    return f"{name} 的生效范围或正文未通过核验"


def _cropped_level(frame, records):
    # A cropped card has no fixed title coordinates. Normalize a single line
    # by the height of the two Chinese characters, preserving the letter widths.
    possible = [
        r
        for r in records
        if re.fullmatch(
            r"(丰饶|焚燃|衡平|律令|倾覆)[·.・:•\-]?[IVX1|]*", _normalize(r[0])
        )
    ]
    if len(possible) != 1:
        return ""
    _, _, x, y, w, h = possible[0]
    if h < 15 or w / h < 1.9 or w / h > 7:
        return ""
    margin = round(0.4 * h)
    im = frame[y : y + h, max(0, x - margin) : x + w + margin]
    ys = np.flatnonzero((cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 185).sum(axis=1) >= 3)
    if len(ys) < 10:
        return ""
    im = im[ys[0] : ys[-1] + 1]
    width = round(47 * im.shape[1] / im.shape[0])
    if not 105 < width < 476:
        return ""
    strip = np.zeros((68, 480, 3), dtype=np.uint8)
    left = (480 - width) // 2
    strip[12:59, left : left + width] = cv2.resize(im, (width, 47))
    return _roman(strip)


def _read_names(records, numerals=""):
    hits, equipment = set(), {}
    for text, prob, *_ in records:
        norm = _normalize(text)
        if prob < 0.65:
            continue
        for m in NAMES.finditer(norm):
            level = numerals or m[2].replace("1", "I").replace("|", "I")
            name = f"{m[1]}·{level}"
            if name in EFFECTS:
                hits.add(name)
        if numerals and re.match("^(丰饶|焚燃|衡平|律令|倾覆)", norm):
            name = f"{norm[:2]}·{numerals}"
            if name in EFFECTS:
                hits.add(name)
        if prob >= 0.80:
            clean = re.sub(r"[.·・•]", "", norm)
            for item in ITEMS:
                if item.replace("·", "") in clean:
                    equipment[item] = None
    return (hits.pop() if len(hits) == 1 else None), list(equipment)


def _label_retries(frame, records):
    """Retry short clipped equipment labels. Only accept confirmed full names."""
    for text, prob, x, y, w, h in records:
        if text in ITEMS or not 3 <= len(text) <= 9 or prob < 0.70:
            continue
        if not any(text[:3] in name or text[-3:] in name for name in ITEMS):
            continue
        pad = max(3, round(h * 0.2))
        crop = frame[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        alternative, confidence = line(crop)
        if alternative in ITEMS and confidence > 0.85:
            yield alternative, confidence


def analyze(frame):
    """Inspect a screenshot or a cropped equipment card. Mentions do not prove ownership."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("需要彩色截图。")
    h, w = frame.shape[:2]
    popup, preview, name, roman = False, False, None, ""
    if abs(w / h - 16 / 9) < 0.01 and h >= 600:
        full = cv2.resize(frame, (2560, 1440)) if (w, h) != (2560, 1440) else frame
        popup = similarity(full, "effect_title", 1153, 41) > 0.80
        if popup:
            name = EXACT.get(scene(full)) or title_rule(full)
            roman = _roman(full[839:907, 1040:1520])
            frame = full[812:1264, 245:2315]
        elif scene(full) == START:
            from challenge_ocr import read_preview

            preview = True
            name = read_preview(full)
    records = recognize(frame, max_side=1696 if popup else 1440)
    if not roman:
        roman = _cropped_level(frame, records)
    retry = [] if popup else list(_label_retries(frame, records))
    found, items = _read_names([*records, *retry], roman)
    if not name and not preview and not popup:
        name = found
    text = [s for s, prob, *_ in records if prob >= 0.65]
    return dict(effect=name, items=items, text=text, popup=popup)


def format_plans(scan, profile):
    from effect_policy import PLAY_NOTES

    effect = EFFECTS.get(scan.get("effect"))
    plans = recommend(effect, **profile)
    lines = []
    if effect:
        lines.append(
            f"{effect['name']}  {SIDES.get(effect['side'], '依界面而定')}生效  {effect['effect']}"
        )
        if effect["name"] in PLAY_NOTES:
            lines.append("实战策略  " + PLAY_NOTES[effect["name"]])
    else:
        lines.append("未确认单一特殊效果，按常规规则推荐。")
    if scan.get("items"):
        lines.append("画面中提到的物品（未计入库存）  " + "、".join(scan["items"]))
    mode = (
        "按登记库存" if profile["inventory"] is not None else "目标方案，尚未核实库存"
    )
    lines.append(f"{mode}  ·  收藏槽 {profile['slots']}  ·  仅建议，不自动更换")
    if not plans:
        lines.append("没有满足条件的完整方案，请核对可用徽记和六颗方块的数量。")
    for i, p in enumerate(plans, 1):
        dice = "、".join(
            f"{v}×{n}" if n > 1 else v for v, n in Counter(p["dice"]).items()
        )
        lines.extend(
            [
                f"{i}. {p['emblem']}  ·  {p['style']}",
                "  " + dice,
                "  收藏品  " + ("、".join(p["curios"]) or "空"),
                "  " + p["reason"],
            ]
        )
    return lines


def record_scan(scan, log):
    # Keep only catalog names and suggestions. Never save raw OCR of nicknames or IDs.
    profile = load_profile()
    lines = format_plans(scan, profile)
    clean = {
        "effect": scan.get("effect"),
        "items": scan.get("items", []),
        "text": [],
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    _write(DATA / "scan.json", clean)
    (DATA / "配装建议.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    for entry in lines:
        log(entry)


def read_file(path):
    return analyze(
        cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    )
