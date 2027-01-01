"""Recognize only the dice table and its own controls in a normalized BGR frame."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Target:
    name: str
    x: int
    y: int


ROLL = Target("投掷", 2084, 1200)
START = Target("开始挑战", 1280, 1315)
STAGE_TUTORIAL = Target("教学·挑战赛选手", 1280, 1315)
REROLL = Target("重投", 1804, 1200)
BANK = Target("结算", 2084, 1200)
# The dark footer is a description panel and consumes clicks. Use open space on the left.
DISMISS = (470, 675)
BURN_I = Target("焚燃·I 双方空掷自伤 500，收起说明", *DISMISS)
ABUNDANCE_V = Target("丰饶·V 双方开局各加一颗苍白方块，收起说明", *DISMISS)
ABUNDANCE_IX = Target("丰饶·IX 双方每回合首投转换一颗为 5，收起说明", *DISMISS)


@lru_cache(None)
def template(name):
    data = (Path(__file__).parent / "assets" / "ui" / (name + ".png")).read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def similarity(frame, name, x, y, margin=8):
    ref = template(name)
    h, w = ref.shape
    roi = frame[y - margin : y + h + margin, x - margin : x + w + margin]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.minMaxLoc(cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED))[1]


def effect_popup(frame):
    """Check level, players affected, trigger and outcome before dismissing."""
    if similarity(frame, "effect_prompt", 1150, 1310) <= 0.81:
        return None
    if (
        similarity(frame, "burn_name", 1152, 838) > 0.90
        and similarity(frame, "burn_bust", 715, 1008) > 0.85
        and similarity(frame, "burn_damage", 1207, 1013) > 0.91
    ):
        return BURN_I
    if similarity(frame, "effect_both", 1148, 916) <= 0.88:
        return None
    if (
        similarity(frame, "ix_name", 1165, 841) > 0.86
        and similarity(frame, "ix_first", 563, 1010) > 0.86
        and similarity(frame, "ix_source", 985, 1010) > 0.86
        and similarity(frame, "ix_five", 1365, 1010) > 0.86
    ):
        return ABUNDANCE_IX
    if (
        similarity(frame, "v_name", 1170, 841) > 0.86
        and similarity(frame, "v_start", 866, 1010) > 0.86
        and similarity(frame, "v_extra", 1270, 1010) > 0.86
    ):
        return ABUNDANCE_V
    return None


def highlighted(frame):
    """Tutorial only. Require a white instruction bubble and a gold frame around a known target."""
    small = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    white = cv2.inRange(small, (220, 220, 220), (255, 255, 255))
    bubbles = cv2.connectedComponentsWithStats(white)[2][1:]
    if not any(w > 125 and 24 <= h <= 92 and area > 2300 for _, _, w, h, area in bubbles):
        return None
    mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (17, 96, 202), (31, 255, 255))
    candidates = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(candidates, key=cv2.contourArea, reverse=True):
        left, top, w, h = cv2.boundingRect(contour)
        if min(w, h) < 59 or cv2.contourArea(contour) < 0.8 * w * h:
            continue
        x, y = left * 2 + w, top * 2 + h
        for tx, ty, name in (
            (249, 255, "计分规则"),
            (1804, 1200, "重投"),
            (2084, 1200, "右侧操作"),
        ):
            if abs(x - tx) < 17 and abs(y - ty) < 17 and 75 <= w <= 160 and abs(h - w) < 10:
                return Target("教学·" + name, tx, ty)
        if 780 <= x <= 1780 and abs(y - 662) < 16 and w <= 114 and abs(h - w) < 10:
            return Target("教学·选骰", round(x / 10) * 10, 662)
        if abs(x - 550) < 20 and abs(y - 498) < 20 and 230 < w < 295 and 330 < h < 390:
            return Target("教学·计分表", 550, 498)
        if abs(x - 648) < 28 and 202 < y < 620 and 68 < w < 160 and 70 < h < 475:
            return Target("教学·已计分方块", 648, 196)
        if abs(x - 1280) < 20 and abs(y - 1135) < 75 and 345 < w < 460 and 90 < h < 162:
            return Target("教学·回合得分", 1278, 1110)
    return None


def _stage_confirm_visible(frame):
    """Check both sides of the bright button independently of its hover outline."""
    if similarity(frame, "stage_confirm", 1234, 1290) < 0.80:
        return False
    for x in (1115, 1340):
        # The label alone may outlive the button during a transition.
        inner = frame[1295:1335, x : x + 100].mean()
        edges = frame[[1260, 1370], x : x + 100].mean()
        if inner < 195 or inner - edges < 85:
            return False
    return True


def scene(frame):
    """Return a safe button, 'pick' for a stationary player row, or None to wait."""
    # Clipboard captures can omit the final column and row of the game window.
    if frame.shape == (1439, 2559, 3):
        frame = cv2.copyMakeBorder(frame, 0, 1, 0, 1, cv2.BORDER_REPLICATE)
    if frame.shape != (1440, 2560, 3):
        return None
    if similarity(frame, "stage_title", 188, 432) > 0.88:
        if (
            similarity(frame, "stage_life", 219, 629) > 0.86
            and _stage_confirm_visible(frame)
        ):
            return STAGE_TUTORIAL
        return None
    # Use the full description, never infer a level from the corner icon.
    if similarity(frame, "effect_title", 1153, 41) > 0.83:
        return effect_popup(frame)
    if (
        similarity(frame, "result", 1040, 521, 15) > 0.82
        and similarity(frame, "stats", 1680, 520, 15) > 0.82
    ):
        return "finished"
    if (
        similarity(frame, "challenge", 50, 52) > 0.83
        and similarity(frame, "start", 1190, 1288, 16) > 0.78
        and similarity(frame, "vs", 1120, 203) > 0.70
    ):
        return START
    if similarity(frame, "model", 1880, 492) > 0.88 and similarity(frame, "table", 827, 212) > 0.82:
        if similarity(frame, "bonus", 1863, 80) > 0.87:
            return Target("教学·收藏品说明", 2140, 490)
        if frame[64:109, 2272:2318].mean() > 130:
            return Target("教学·收起说明", 1280, 935)
        return None
    if similarity(frame, "info", 2268, 60) < 0.78:
        if (
            similarity(frame, "bust", 1180, 634) > 0.86
            and similarity(frame, "bust_tip", 757, 146) > 0.82
        ):
            return Target("教学·空掷", 1280, 680)
        return None
    if similarity(frame, "rule", 204, 204) < 0.72 and similarity(frame, "table", 827, 212) < 0.76:
        return None
    if similarity(frame, "combo_tip", 769, 310) > 0.87:
        return Target("教学·连击提示", 941, 659)
    light = frame[64:109, 2272:2318].mean()
    if light < 118:
        if similarity(frame, "collect_tip", 110, 1141) > 0.87:
            return Target("教学·收藏品", 260, 1290)
        return highlighted(frame)
    if max(similarity(frame, t, 2010, 1126) for t in ("roll", "roll_hover")) > 0.79:
        return ROLL
    if similarity(frame, "hold_tip", 741, 479) > 0.89:
        return Target("教学·方块特性", 941, 659)
    if similarity(frame, "pairs_tip", 769, 310) > 0.87:
        return Target("教学·三对提示", 941, 659)
    if (
        similarity(frame, "prompt", 1085, 303) > 0.74
        and similarity(frame, "bank", 2010, 1126) > 0.74
        and similarity(frame, "reroll", 1732, 1126) > 0.67
    ):
        return "pick"
    return None
