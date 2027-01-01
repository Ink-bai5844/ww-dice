"""One-shot equipment management for the Chinese 16:9 dice menu."""

import time
import cv2
import numpy as np
from collections import Counter
from dataclasses import replace

from assistant_data import DATA, EFFECTS, _json, _write, load_profile
from badge_icons import DEFAULT, icon_area, identify_icon, save_badges, selector_icon
from badge_vision import active_page, badge_pages, badges, read_badge
from equip_plan import choose, _check
from gear_grid import clickable, grid, equipped, _center
from gear_scroll import travel
from readtext import line
from planner import ITEMS
from pending_loadout import checked_pending
from counter_plan import explain_opponent
from opponent import (
    at_bottom,
    badge_info_open,
    closable_opponent,
    merge_rows,
    opponent_page,
    quantity,
    read_badge_info,
    read_rows,
    row_centers,
    row_name,
    thumb,
)
from challenge_ocr import read_preview
from rival_title import same_title
from vision import START, scene, similarity


class Stop(Exception):
    pass


class UnclearSlot(Stop):
    """An inconsistent card can be reread without moving the pointer."""


def challenge(im):
    return scene(im) == START and similarity(im, "gear_challenge", 122, 895) > 0.82


class Challenge:
    """Bind the equipment round trip to this opponent and this visible effect."""

    def __init__(self, im):
        if not challenge(im):
            raise Stop("未确认挑战详情和装备调整入口")
        self.rule = read_preview(im)
        self.title = cv2.cvtColor(im[675:723, 1642:2050], cv2.COLOR_BGR2GRAY)
        self.regions = []
        for x, y, w, h in ((1635, 670, 245, 63), (1610, 757, 568, 121)):
            ref = cv2.cvtColor(im[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
            if ref.std() < 14:
                raise Stop("对手资料不完整")
            self.regions.append((x, y, w, h, ref))
        # The same opponent may use the same dice with a different passive.
        emblem = cv2.cvtColor(im[675:887, 2210:2422], cv2.COLOR_BGR2GRAY)
        if emblem.std() > 14:
            self.regions.append((2210, 675, 212, 212, emblem))

    def same_rival(self, frame):
        if not opponent_page(frame):
            return False
        label = cv2.cvtColor(frame[133:251, 160:808], cv2.COLOR_BGR2GRAY)
        return same_title(self.title, label)

    def mismatch(self, im):
        """Report the failing gate without logging an opponent's name or screenshot."""
        if not challenge(im):
            return "未识别挑战详情或装备调整入口"
        if not same_title(
            self.title, cv2.cvtColor(im[669:729, 1636:2056], cv2.COLOR_BGR2GRAY)
        ):
            return "对手名称未核实"
        for label, (x, y, w, h, ref) in zip(
            ("对手名称", "对方方块", "对方徽记和收藏品"), self.regions
        ):
            roi = cv2.cvtColor(
                im[y - 6 : y + h + 6, x - 6 : x + w + 6], cv2.COLOR_BGR2GRAY
            )
            score = cv2.minMaxLoc(cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED))[1]
            if score < 0.88:
                return f"{label}匹配度 {score:.3f}，要求 0.880"
        seen = read_preview(im)
        if seen != self.rule:
            return f"特殊效果预期 {self.rule or '无预览'}，当前 {seen or '未读出'}"
        return None

    def matches(self, im):
        return self.mismatch(im) is None


def closable_panel(im):
    return (
        panel(im)
        and max(similarity(im, t, 2378, 51) for t in ("gear_close", "gear_close_hover"))
        > 0.83
    )


def home(frame):
    return (
        similarity(frame, "gear_title", 68, 49) > 0.86
        and similarity(frame, "gear_enter", 1927, 844) > 0.84
        and similarity(frame, "gear_catalog", 2145, 575) > 0.80
    )


def panel(im):
    return (
        similarity(im, "gear_panel", 65, 44) > 0.83
        # The button shifts when the new-item badge disappears after a save.
        and similarity(im, "gear_edit", 2009, 1222, margin=48) > 0.82
        and similarity(im, "gear_active", 1042, 178) > 0.76
    )


def editing(im):
    return (
        similarity(im, "gear_panel", 65, 44) > 0.83
        and similarity(im, "gear_done", 1962, 1211) > 0.77
        and similarity(im, "gear_preset", 1470, 1122) > 0.74
    )


def dice_tab(im):
    return (
        editing(im)
        and similarity(im, "gear_dice", 205, 171) > 0.84
        and similarity(im, "gear_bag", 556, 171) > 0.84
    )


def bag_tab(im):
    return (
        editing(im)
        and similarity(im, "gear_dice2", 205, 171) > 0.84
        and similarity(im, "gear_bag2", 556, 171) > 0.84
    )


def can_change_badge(im):
    # Hover enlarges the arrows between pointing and the final click guard.
    return (dice_tab(im) or bag_tab(im)) and (
        similarity(im, "gear_badge", 2340, 570) > 0.81
        or similarity(im, "gear_badge_hover", 2354, 586) > 0.90
    )


TABS = {"dice": dice_tab, "curios": bag_tab}
LABELS = {"dice": "方块", "curios": "收藏品"}


def detail_name(im, kind):
    tag = "gear_die_text" if kind == "dice" else "gear_curio_text"
    if similarity(im, tag, 857, 470) < 0.80:
        return None
    title = im[206:256, 849 : 1090 if kind == "dice" else 1160]
    raw, confidence = line(title)
    name = raw.replace(" ", "").replace("・", "·").replace(".", "·")
    want = "die" if kind == "dice" else "curio"
    if confidence > 0.89 and ITEMS.get(name, {}).get("kind") == want:
        return name
    if kind == "curios":
        return _curio_title(title, name)
    return None


def _curio_title(title, initial):
    """Verify the full gold title, including the first and last glyphs."""
    ys, xs = np.where(title[:, :, 0] > 135)
    if not len(xs) or not 8 <= xs.min() <= 18 or not 27 <= np.ptp(ys) <= 36:
        return None
    crop = title[:, : xs.max() + 12]
    compact = cv2.resize(crop, None, fx=0.80, fy=1)
    name, score = line(compact)
    if (
        score < 0.90
        or ITEMS.get(name, {}).get("kind") != "curio"
        or (initial in ITEMS and initial != name)
        or abs(np.ptp(xs) + 1 - len(name) * 33) > 9
    ):
        return None
    check, score = line(cv2.resize(255 - crop, None, fx=0.75, fy=1))
    return name if check == name and score >= 0.90 else None


def locks(im):
    second = similarity(im, "gear_lock", 2207, 943)
    third = similarity(im, "gear_lock3", 2174, 1083)
    if second > 0.82 and third > 0.82:
        return 1
    if second < 0.56 and third > 0.82:
        return 2
    if second < 0.56 and third < 0.56:
        return 3
    raise Stop("收藏品锁定状态不明确")


def patch(im, c):
    # Exclude quantity badge, selection frame, and 'new' marker.
    return cv2.resize(
        im[c.y - 44 : c.y + 39, c.x - 47 : c.x + 47],
        (32, 32),
        interpolation=cv2.INTER_AREA,
    )


def same(a, b):
    return np.mean(cv2.absdiff(a, b)) < 8


def marked(im, card):
    return similarity(im, "gear_minus", card.x + 49, card.y - 104, 12) > 0.80


def counts(cards, only_equipped=False):
    return Counter(c.name for c in cards if c.equipped or not only_equipped)


def usable(cards):
    """A second legendary may become available after removing the active one."""
    active = {
        c.name for c in cards if c.equipped and "legendary" in ITEMS[c.name]["tags"]
    }
    return Counter(
        c.name
        for c in cards
        if not c.blocked
        or (active and c.name not in active and "legendary" in ITEMS[c.name]["tags"])
    )


def display(build):
    return (
        build["badge"]
        + " / "
        + "、".join(build["dice"])
        + " / "
        + ("、".join(build["curios"]) or "空")
    )


def _gear_names(build):
    """Preserve equipped copies, excluding the badge handled by the player."""
    if "dice" not in build or "curios" not in build:
        return ()
    return (*build["dice"], *build["curios"])


def plan_difference(baseline, target):
    """Compare multisets: a change in display order is not a new build."""
    changes = []
    if baseline["badge"] != target["badge"]:
        changes.append(baseline["badge"] + " → " + target["badge"])
    for kind in TABS:
        before, after = Counter(baseline[kind]), Counter(target[kind])
        if before != after:
            lost = "、".join((before - after).elements()) or "空"
            gained = "、".join((after - before).elements()) or "空"
            changes.append(f"{LABELS[kind]} {lost} → {gained}")
    return "，".join(changes) or "与仅按本局规则和库存计算的首选方案相同"


def recovery_plan(record, current, stock, slots):
    """Only allow the last changed set or an interrupted subset of the same edits."""
    # Older versions only recorded the default emblem, even if more were owned.
    visible = stock
    if "levels" not in record and current.get("badge") == DEFAULT:
        visible = {
            k: v
            for k, v in stock.items()
            if k == DEFAULT or ITEMS[k]["kind"] != "emblem"
        }
    if (
        record.get("visible") != visible
        or record.get("slots") != slots
        or record.get("restored")
        or not record.get("before")
        or not record.get("target")
    ):
        raise Stop("未找到与当前库存、槽位匹配的换装记录")
    old, target = record["before"], record["target"]
    for build in (old, target):
        if not isinstance(build, dict):
            raise Stop("原方案的记录不完整")
        _check(build, stock, slots)
    if current["badge"] not in (old["badge"], target["badge"]):
        raise Stop("当前徽记已另行修改，无法自动恢复")
    for kind in TABS:
        original, goal, now = map(Counter, (old[kind], target[kind], current[kind]))
        minimum = min(original.total(), goal.total()) - 1
        # A batch can release several slots before moving down the list.
        # Only allow extra empty slots for an exact, observed interruption.
        partial = record.get("batch_partial")
        if record.get("verified") is False and isinstance(partial, dict):
            saved = partial.get(kind)
            if (
                isinstance(saved, list)
                and all(isinstance(n, str) for n in saved)
                and Counter(saved) == now
            ):
                minimum = 0
        if not (original & goal) <= now <= (original | goal) or not (
            minimum <= now.total() <= max(original.total(), goal.total())
        ):
            raise Stop("当前方案已另行修改，无法自动恢复")
    return old


def next_visible_change(cards, worn, want):
    """Choose one operation from a freshly verified viewport, including copies."""
    drops = worn - want
    adds = want - worn
    remove = [c for c in reversed(cards) if c.equipped and drops[c.name]]
    equip = [c for c in cards if not c.equipped and adds[c.name]]

    def legendary(c):
        return "legendary" in ITEMS[c.name]["tags"]

    rare = next((c for c in remove if legendary(c)), None)
    if rare:
        return rare
    if worn.total() < want.total() and equip:
        # A legendary elsewhere in the inventory must be removed first.
        if any("legendary" in ITEMS[n]["tags"] for n in drops):
            equip = [c for c in equip if not legendary(c)]
        if equip:
            return min(equip, key=lambda c: (c.blocked, not legendary(c)))
    if remove:
        return remove[0]
    return None


class Session:
    def __init__(self, game, screen, keys, log):
        self.game, self.screen, self.keys, self.log = game, screen, keys, log
        self.deadline = time.monotonic() + 180
        self.clicks = 0
        self.icons = []
        self.stock = {}
        self.inventory_cards = {}
        self.batch_partial = {}
        self.changed = False
        self.badge = DEFAULT
        self.levels = {}
        self.badge_icons = {}
        self.page_names = {}
        self.badge_override = None
        self.opponent = None
        self.verified_gear: tuple[str, ...] = ()

    @property
    def badge_level(self):
        return self.levels.get(self.badge, 1)

    def frame(self, delay=0):
        time.sleep(delay)
        if not self.keys.poll() or time.monotonic() > self.deadline:
            raise Stop("暂停或换装已超时")
        im = self.screen.grab()
        if im is None:
            raise Stop("游戏失去焦点或窗口变化")
        return im

    def tap(self, name, x, y, guard, delay=0.47):
        if self.clicks >= 90 or not guard(self.frame(0.08)):
            raise Stop("无法复核操作前画面，停止于 " + name)
        bounds = self.screen.bounds
        if not self.game.point(bounds, x, y):
            raise Stop("焦点或鼠标位置变化")
        check = self.frame()
        if not guard(check) or not self.game.click(bounds, x, y):
            self.log.save(check)
            raise Stop("点击前复核未通过 " + name)
        self.clicks += 1
        self.log(f"{name} ({x},{y})")
        im = self.frame(delay)
        self.log.save(im)
        return im

    def hover(self, x, y, guard):
        if not guard(self.frame()) or not self.game.point(self.screen.bounds, x, y):
            raise Stop("无法确认物品位置")
        im = self.frame(0.6)
        if not guard(im) or not self.game.on_target(self.screen.bounds, x, y):
            raise Stop("查看物品时焦点或画面变化")
        self.log.save(im)
        return im

    def switch(self, kind):
        im = self.frame()
        if TABS[kind](im):
            return im
        other = bag_tab if kind == "dice" else dice_tab
        x = 292 if kind == "dice" else 635
        im = self.tap("查看" + LABELS[kind], x, 202, other, 0.55)
        if not TABS[kind](im):
            raise Stop("切换标签未生效")
        return im

    def open_inspection(self, im):
        detail = Challenge(im)
        self.tap("挑战详情·装备调整", 220, 919, self.detail_guard(detail), 1.8)
        im = self.tap("编辑当前方案", 2055, 1250, panel, 1.05)
        if not can_change_badge(im):
            raise Stop("未确认装备编辑入口")
        return detail

    def inspect_curios(self):
        """Inspect labels and hover titles only. Never click a card or save."""
        detail = self.open_inspection(self.frame(0.3))
        cards = self.read("curios")
        if not cards:
            raise Stop("未发现可核对的收藏品")
        for card in cards:
            _, name = self.hover_title(card, "curios")
            self.log(
                f"收藏品第 {card.index + 1} 格  {card.name}  详情 {name or '未读清'}"
            )
            if name != card.name:
                raise Stop("收藏品详情未通过复核，未修改装备")
        self.log("已核对可见收藏品，未修改装备")
        self.exit_inspection(detail, "curios")

    def inspect_inventory(self):
        """Exercise the same two-tab checks as a loadout, without applying it."""
        im = self.frame(0.3)
        detail = None if can_change_badge(im) else self.open_inspection(im)
        current, _, _ = self.read_inventory()
        if len(current["dice"]) != 6:
            raise Stop("未核实已装备的六个方块")
        if counts(self.read("dice"), True) != Counter(current["dice"]):
            raise Stop("切回方块页后已装备物品变化")
        self.log("切回方块页复核一致，未修改装备")
        self.log("核实装备  " + " / ".join("、".join(current[k]) for k in TABS))
        if detail is None:
            self.log("保留原先打开的编辑页")
            return
        self.exit_inspection(detail, "dice")

    def inventory_step(self, kind, down):
        x, y = 465, 783
        bounds = self.screen.bounds
        wheel = self.game.wheel_down if down else self.game.wheel_up
        if not (TABS[kind](self.frame()) and self.game.point(bounds, x, y)):
            raise Stop("未确认库存滚动区域，停止检查")
        for i in range(8):
            if i % 4 == 0 and not TABS[kind](self.frame()):
                raise Stop("滚动时库存标签变化")
            if not wheel(bounds, x, y):
                raise Stop("未确认库存滚动位置")
            time.sleep(0.04)
        im = self.frame(0.42)
        if not TABS[kind](im) or not self.game.on_target(bounds, x, y):
            raise Stop("滚动时页面或鼠标位置变化")
        self.log.save(im)
        return im

    def lower_rows(self, kind, original, target=None):
        """Follow overlapping rows. A stored slot is never a click coordinate."""
        im = original
        offset = 0
        extra = []
        for step in range(16):
            after = self.inventory_step(kind, True)
            move = travel(im, after)
            if move is None:
                raise Stop("向下滚动时无法核实重叠行，停止操作")
            im = after
            if not move:
                if target:
                    raise Stop("未在下方找到待换物品 " + target.name)
                if offset and (
                    not extra or abs(_center(extra[-1].index, offset)[1] - 1104) > 10
                ):
                    raise Stop("未核实库存底行，停止操作")
                break
            offset += move
            start = 16 + len(extra)
            if _center(start, offset)[1] > 1125:
                continue
            fresh = self.read_rows(kind, im, start, offset)
            extra.extend(fresh)
            if target and target.index < 16 + len(extra):
                live = extra[target.index - 16]
                if (
                    live.name != target.name
                    or live.equipped != target.equipped
                    or live.blocked
                ):
                    raise Stop("滚动后目标物品名称或状态已变化")
                self.toggle(kind, live)
                im = self.frame(0.15)
                break
        else:
            raise Stop("未找到库存末尾")
        if offset:
            for _ in range(step + 4):
                after = self.inventory_step(kind, False)
                if travel(original, after) == 0:
                    break
                if not travel(im, after, False):
                    raise Stop("未能核实库存回到顶部")
                im = after
            else:
                raise Stop("库存复位超时")
        if extra and not target:
            self.log(LABELS[kind] + "第 17 格起  " + "、".join(c.name for c in extra))
        return extra

    def read_rows(self, kind, im, start, offset):
        previous = None
        for attempt in range(4):
            if attempt:
                im = self.frame(0.15)
            if not TABS[kind](im):
                raise Stop("下方库存标签变化")
            cards = grid(im, kind, offset=offset, start=start)
            if not cards or any(c.index != start + i for i, c in enumerate(cards)):
                previous = None
                continue
            try:
                result = self.identify(im, cards, kind)
            except UnclearSlot:
                previous = None
                continue
            if result == previous:
                return result
            previous = result
        raise Stop(f"{LABELS[kind]}第 {start + 1} 格起未能连续核实")

    def exit_inspection(self, detail, kind):
        def can_exit(frame):
            return (
                TABS[kind](frame)
                and max(
                    similarity(frame, t, 2378, 51)
                    for t in ("gear_close", "gear_close_hover")
                )
                > 0.83
            )

        im = self.tap(f"退出{LABELS[kind]}检查，不保存", 2412, 86, can_exit, 1.5)
        if closable_panel(im):
            im = self.back()
        self.wait_detail(detail, im)
        self.log("已返回同一挑战详情")

    def read_inventory(self):
        current, stock, available = {}, Counter(), Counter()
        for kind in TABS:
            cards = self.read(kind)
            self.inventory_cards[kind] = cards
            self.stock[kind] = counts(cards)
            stock.update(self.stock[kind])
            available.update(usable(cards))
            for c in cards:
                if c.blocked:
                    self.log(
                        f"{LABELS[kind]}第 {c.index + 1} 格  {c.name} 当前禁用，已计入库存"
                    )
            current[kind] = [c.name for c in cards if c.equipped]
            self.log(
                f"核实{LABELS[kind]} {len(cards)} 格，已装备 {len(current[kind])} 件"
            )
        return current, stock, available

    def read(self, kind):
        """Establish stock twice. On a bad frame resample the same tab, never the click."""
        im = self.switch(kind)
        expected = self.stock.get(kind)
        previous = None
        previous_slots = None
        last_reason = ""
        for attempt in range(6):
            if attempt:
                im = self.frame(0.16)
                if not TABS[kind](im):
                    raise Stop("复核库存时标签页变化")
            cards = grid(im, kind)
            slots = tuple(c.index for c in cards)
            if kind == "curios" and slots != previous_slots:
                # The last row animates in after the tab is already selected.
                previous_slots, previous = slots, None
                continue
            missing = next((i + 1 for i, c in enumerate(cards) if c.index != i), None)
            if missing:
                reason = f"第 {missing} 格缺失，后方仍有物品"
            elif kind == "dice" and not cards:
                reason = "未读到方块"
            elif (
                expected is not None
                and len(cards) != min(16, expected.total())
                and any(not c.name for c in cards)
            ):
                # Never hover a truncated caption while the last row is loading.
                reason = f"当前 {len(cards)} 格，预期 {min(16, expected.total())} 格"
            else:
                try:
                    result = self.identify(im, cards, kind)
                except UnclearSlot as exc:
                    reason = str(exc)
                else:
                    actual = counts(result)
                    if (
                        expected is None
                        or actual == expected
                        or (len(result) == 16 and actual <= expected)
                    ):
                        signature = tuple(
                            (c.index, c.name, c.equipped, c.blocked) for c in result
                        )
                        if (
                            expected is not None and not attempt and len(result) < 16
                        ) or signature == previous:
                            if len(result) == 16:
                                result += self.lower_rows(kind, im)
                                actual = counts(result)
                                if expected is not None and actual != expected:
                                    raise Stop(
                                        f"{LABELS[kind]}全表复核未通过，少 {dict(expected - actual)}，多 {dict(actual - expected)}"
                                    )
                            if last_reason:
                                self.log(LABELS[kind] + "库存复核恢复一致")
                            return result
                        previous = signature
                        continue
                    reason = (
                        f"少 {dict(expected - actual)}，多 {dict(actual - expected)}"
                    )
            previous = None
            if reason != last_reason:
                self.log(LABELS[kind] + "库存重读  " + reason)
            last_reason = reason
        self.log.save(im)
        raise Stop(
            f"{LABELS[kind]}库存复核未通过，放弃保存  {last_reason or '画面不稳定'}"
        )

    def hover_title(self, card, kind):
        """Wait for title rendering at the same position without moving again."""
        guard = TABS[kind]
        frame = self.hover(card.x, card.y, guard)
        for attempt in range(4):
            if attempt:
                frame = self.frame(0.14)
                if not guard(frame) or not self.game.on_target(
                    self.screen.bounds, card.x, card.y
                ):
                    raise Stop("复核物品说明时页面或鼠标位置变化")
            name = detail_name(frame, kind)
            if name:
                return frame, name
        self.log.save(frame)
        raise Stop(f"无法核实{LABELS[kind]}第 {card.index + 1} 格名称，悬停说明未读清")

    def identify(self, im, cards, kind):
        for c in cards:
            if c.blocked and (c.equipped or marked(im, c)):
                raise UnclearSlot(
                    f"{LABELS[kind]}第 {c.index + 1} 格禁用和装备标记冲突"
                )
            if c.blocked and not c.name:
                raise UnclearSlot(f"无法核实禁用{LABELS[kind]}第 {c.index + 1} 格名称")
        result = []
        for c in cards:
            icon = patch(im, c)
            name = c.name
            if not name:
                known = {n for tab, n, p in self.icons if tab == kind and same(icon, p)}
                if len(known) == 1:
                    name = known.pop()
                else:
                    hover, name = self.hover_title(c, kind)
                    if np.mean(cv2.absdiff(icon, patch(hover, c))) > 22:
                        raise Stop(
                            f"无法核实{LABELS[kind]}第 {c.index + 1} 格名称，图标变化"
                        )
                    self.icons.append((kind, name, icon))
                    self.log("悬停确认  " + name)
            # Hover over the removal button dims its white bar. A normalized
            # match of the button outline remains visible in the dim state.
            result.append(replace(c, name=name, equipped=c.equipped or marked(im, c)))
        return result

    def toggle(self, kind, card):
        guard = TABS[kind]
        if card.blocked:
            raise Stop(f"{card.name} 当前禁用，未点击")
        im, name = self.hover_title(card, kind)
        if name != card.name:
            raise Stop(f"物品详情与预期不符，未点击 {card.name}")
        icon = patch(im, card)

        def confirm(frame):
            # The hover animation may briefly obscure the title or the minus.
            # Retry observations only, with the original icon, slot and state.
            for attempt in range(4):
                if attempt:
                    frame = self.frame(0.12)
                if not guard(frame):
                    return False
                if not clickable(frame, card):
                    problem = "禁用标记或标题亮度变化"
                elif not same(icon, patch(frame, card)):
                    problem = "图标变化"
                elif marked(frame, card) != card.equipped or (
                    not card.equipped
                    and equipped(frame, card.index, _center(card.index)[1] - card.y)
                ):
                    problem = "装备标记变化"
                else:
                    title = detail_name(frame, kind)
                    if title == card.name:
                        return True
                    problem = "详情读为 " + (title or "未知")
                    if title:
                        break
            self.log.save(frame)
            self.log(f"{card.name} 第 {card.index + 1} 格复核失败，{problem}")
            return False

        x, y = (card.x + 67, card.y - 87) if card.equipped else (card.x, card.y)
        im = self.tap(
            ("卸下 " if card.equipped else "装备 ") + card.name, x, y, confirm, 0.58
        )
        self.changed = True
        if not guard(im):
            raise Stop("物品点击后未能确认编辑页")

    def batch_view(self, kind, im, offset, stock, worn, seen, after_click=False):
        """Read just the complete rows at a measured offset. Never replay a click."""
        indexes = [
            i for i in range(stock.total()) if 380 <= _center(i, offset)[1] <= 1125
        ]
        if not indexes:
            raise Stop("滚动后没有可核实的完整库存行")
        old = [seen[i] for i in indexes] if after_click else []
        previous = None
        reason = "可见行不稳定"
        for attempt in range(6):
            if attempt:
                im = self.frame(0.15)
            if not TABS[kind](im):
                raise Stop("批量换装时库存标签变化")
            rows = grid(im, kind, offset=offset, start=indexes[0])
            if [c.index for c in rows] != indexes:
                previous = None
                reason = f"当前可见 {len(rows)} 格，预期 {len(indexes)} 格"
                continue
            try:
                live = self.identify(im, rows, kind)
            except UnclearSlot as exc:
                previous = None
                reason = str(exc)
                continue
            if previous != live:
                previous = live
                continue
            # A click can reorder the page. Compare multiplicities, then use
            # the NEW positions. Across a wheel step, overlapping slots must
            # still refer to exactly the same items.
            if after_click:
                if counts(live) != counts(old) or counts(live, True) != counts(
                    old, True
                ):
                    reason = "点击后未核实可见物品或装备状态"
                    continue
            elif any(
                c.index in seen
                and (c.name, c.equipped) != (seen[c.index].name, seen[c.index].equipped)
                for c in live
            ):
                reason = "滚动后重叠行物品名称或装备状态变化"
                continue
            combined = {**seen, **{c.index: c for c in live}}
            active = counts(combined.values(), True)
            loose = counts(combined.values()) - active
            if not active <= worn or not loose <= stock - worn:
                reason = "可见库存数量或装备状态变化"
                continue
            seen.update((c.index, c) for c in live)
            return im, live
        self.log.save(im)
        raise Stop(f"{LABELS[kind]}批量复核未通过，未保存  {reason}")

    def batch_reconcile(self, kind, baseline, before, want):
        """Process each visible group in place and make at most one trip down and up."""
        stock = counts(baseline)
        label = LABELS[kind]
        seen = {}
        offset = 0
        im, live = self.batch_view(kind, self.switch(kind), offset, stock, before, seen)
        # Normally all equipped cards are pinned at the top on tab entry.
        # A partially equipped page left open by the user can be unsorted.
        if counts(live, True) != before:
            if any(
                (baseline[c.index].name, baseline[c.index].equipped)
                != (c.name, c.equipped)
                for c in live
            ):
                raise Stop("已装备物品与初始记录不同")
            seen.update({c.index: c for c in baseline[len(live) :]})
        changes = (before - want).total() + (want - before).total()
        self.log(f"批量调整{label}  共 {changes} 次改选，同屏连续处理")
        down = True
        steps = 0
        while True:
            # Keep empty slots short-lived when possible. If additions are
            # on later rows, release their slots together before scrolling.
            while before != want:
                change = next_visible_change(live, before, want)
                if change is None:
                    break
                if change.blocked:
                    for _ in range(3):
                        im, live = self.batch_view(
                            kind, self.frame(0.15), offset, stock, before, seen
                        )
                        change = next_visible_change(live, before, want)
                        if change and not change.blocked:
                            break
                    else:
                        raise Stop(
                            f"{change.name if change else label} 仍处于禁用状态，未点击"
                        )
                self.toggle(kind, change)
                before[change.name] += -1 if change.equipped else 1
                seen[change.index] = replace(change, equipped=not change.equipped)
                im, live = self.batch_view(
                    kind, self.frame(), offset, stock, before, seen, after_click=True
                )
                self.batch_partial[kind] = list(before.elements())
            if before == want or live[-1].index + 1 == stock.total():
                down = False
            if not down and not offset:
                break
            if steps >= 36:
                raise Stop("批量换装库存定位超时")
            after = self.inventory_step(kind, down)
            steps += 1
            move = travel(im, after, down)
            if not move:
                raise Stop("批量换装滚动时无法核实重叠行或位移")
            offset += move if down else -move
            if offset < -4:
                raise Stop("批量换装未核实库存回到顶部")
            if offset <= 4:
                offset = 0
            im = after
            # When returning with no work left, just track overlap until
            # the first row. Saving still requires the full two-tab check.
            if before == want and offset:
                continue
            im, live = self.batch_view(kind, im, offset, stock, before, seen)
        if before != want:
            raise Stop(f"{label}批量改选未完成，未保存  仍缺 {dict(want - before)}")
        self.log(f"{label}批量改选完成  {changes} 次改选，滚动 {steps} 次")

    def reconcile(self, kind, original, target):
        # Full stock was established by read_inventory(). A badge or tab
        # change may reorder the list, so never click a cached coordinate.
        cached = self.inventory_cards.get(kind, ())
        cards = cached if len(cached) >= 16 else self.read(kind)
        if kind in self.stock and counts(cards) != self.stock[kind]:
            raise Stop("批量换装前库存数量与记录不符")
        before = counts(cards, True)
        if before != Counter(original):
            raise Stop("已装备物品与初始记录不同")
        want = Counter(target)
        if want - usable(cards):
            raise Stop("目标物品缺失或禁用，未调整" + LABELS[kind])
        if before.total() > want.total() and kind == "dice":
            raise Stop("拒绝清空原有方块槽")
        if len(cards) >= 16:
            return self.batch_reconcile(kind, cards, before, want)
        drops = list((before - want).elements())
        adds = list((want - before).elements())
        # Replace a legendary first so that there are never two equipped.
        drops.sort(key=lambda n: "legendary" not in ITEMS[n]["tags"])
        adds.sort(key=lambda n: "legendary" not in ITEMS[n]["tags"])
        for i in range(max(len(drops), len(adds))):
            operations = []
            if i < len(drops):
                operations.append((drops[i], True))
            if i < len(adds):
                operations.append((adds[i], False))
            for name, remove in operations:
                # Reordering and the temporary lock can settle on different
                # frames. Retry observations only, never a removal or click.
                for attempt in range(4):
                    if attempt:
                        self.frame(0.15)
                        cards = self.read(kind)
                        if counts(cards, True) != +before:
                            raise Stop("等待物品解禁时装备状态变化")
                    matches = [
                        c for c in cards if c.name == name and c.equipped == remove
                    ]
                    if not matches:
                        raise Stop("找不到待更换物品 " + name)
                    matches = [c for c in matches if not c.blocked]
                    if matches:
                        break
                else:
                    raise Stop(f"{name} 仍处于禁用状态，未点击")
                chosen = matches[-1] if remove else matches[0]
                if chosen.index >= 16:
                    self.lower_rows(kind, self.frame(), target=chosen)
                else:
                    self.toggle(kind, chosen)
                before[name] += -1 if remove else 1
                cards = self.read(kind)
                if counts(cards, True) != +before:
                    raise Stop("点击后未核实装备状态 " + name)
        if counts(cards, True) != want:
            raise Stop("换装结果与方案不一致")

    def verify(self, target):
        for kind in TABS:
            cards = self.read(kind)
            if counts(cards, True) != Counter(target[kind]):
                raise Stop("复核未通过 " + LABELS[kind])
            self.inventory_cards[kind] = cards
        if not self.matches_edit(self.frame()):
            raise Stop("徽记或收藏槽发生变化")

    def matches_edit(self, im):
        return (
            can_change_badge(im)
            and identify_icon(icon_area(im), self.badge_icons) == self.badge
            and locks(im) == self.slots
        )

    def finish(self):
        im = self.tap("完成调整", 2060, 1250, self.matches_edit, 1.45)
        if not panel(im):
            im = self.frame(0.8)
            if not panel(im):
                raise Stop("完成调整后未核实方案总览")
        if similarity(im, "gear_saved", 1150, 258) > 0.84:
            self.log("游戏提示  方案保存成功")

    def apply(self, current, target):
        self.changed = current["badge"] != target["badge"]
        self.select_badge(target["badge"])
        for kind in TABS:
            if Counter(current[kind]) != Counter(target[kind]):
                self.reconcile(kind, current[kind], target[kind])
        self.save_verified(target)

    def save_verified(self, target):
        self.verify(target)
        self.finish()
        if self.changed:
            self.log("重新进入当前方案验证持久化结果")
            im = self.tap("核验已保存方案", 2055, 1254, panel, 1.1)
            if not self.matches_edit(im):
                raise Stop("重新进入后徽记或收藏槽与目标不一致")
            self.icons.clear()
            self.verify(target)
            self.log("重新读取一致  " + display(target))
            self.finish()

    def back(self):
        im = self.tap("返回挑战详情", 2412, 86, closable_panel, 1.6)
        end = time.monotonic() + 4
        while not challenge(im):
            if time.monotonic() >= end:
                raise Stop("未返回挑战详情，停止操作")
            im = self.frame(0.16)
        return im

    def wait_detail(self, detail, im):
        # Controls may reappear before the opponent row and rule caption settle.
        # Retry observations only. Never repeat an equipment or start click.
        end = time.monotonic() + 6
        stable = 0
        failures = 0
        last_problem = None
        while True:
            reason = detail.mismatch(im)
            if reason:
                failures += 1
                if failures == 1:
                    self.log("等待挑战详情稳定  " + reason)
                last_problem = reason
                stable = 0
            else:
                stable += 1
                if stable == 2:
                    if failures:
                        self.log(f"复核恢复正常，已跳过 {failures} 帧不匹配画面")
                    return True
            if time.monotonic() >= end:
                self.log.save(im)
                raise Stop(
                    f"返回后连续复核未通过，未开始挑战  {last_problem or '画面未稳定'}"
                )
            im = self.frame(0.18)

    def detail_guard(self, detail):
        """Recheck a transient mismatch before moving the pointer or clicking."""

        def check(im):
            return detail.matches(im) or self.wait_detail(detail, im)

        return check

    def read_rival_stable(self, detail, frame, reader, field):
        """Retry observations only. Changing pages never repeats an input."""
        previous = None
        for attempt in range(5):
            if attempt:
                frame = self.frame(0.15)
            if not detail.same_rival(frame):
                previous = None
                continue
            value = reader(frame)
            if value and value == previous:
                return value, frame
            previous = value
        self.log.save(frame)
        if not opponent_page(frame):
            reason = "未识别对手详情页"
        elif not detail.same_rival(frame):
            reason = "未能匹配同一对手的名称"
        elif field in ("装备构成", "装备末尾"):
            reason = "装备列表连续读取不一致"
            centers = row_centers(frame, bottom=field == "装备末尾")
            if not centers:
                reason = "列表末尾未对齐"
            for i, y in enumerate(centers):
                if not row_name(frame, y):
                    reason = f"可见第 {i + 1} 行名称未确认"
                    break
                if quantity(frame, y) is None:
                    reason = f"可见第 {i + 1} 行数量未确认"
                    break
        else:
            reason = "徽记说明未读清"
        raise Stop(f"未核实同一对手的{field}，{reason}，未调整装备或开始挑战")

    def return_from_opponent(self, original):
        """After an interrupted inspection, rebind the list to its challenge."""
        if not closable_opponent(original):
            raise Stop("请先收起物品说明，回到对手详情页")
        im = self.tap("从对手详情返回核实挑战", 2412, 86, closable_opponent, 1.5)
        end = time.monotonic() + 4
        while time.monotonic() < end:
            if challenge(im):
                detail = Challenge(im)
                if detail.same_rival(original):
                    self.wait_detail(detail, im)
                    return im
            im = self.frame(0.18)
        self.log.save(im)
        raise Stop("从对手详情返回后未能核实同一对手，未换装或开局")

    def inspect_opponent(self, detail=None, rule=None):
        if detail is None:
            im = self.frame(0.3)
            if opponent_page(im):
                im = self.return_from_opponent(im)
            elif closable_panel(im):
                im = self.back()
            detail = Challenge(im)
            self.log("挑战预览  " + (detail.rule or "未读到效果"))
            self.log.save(im)

        def ready(frame):
            return (
                detail.matches(frame)
                and similarity(frame, "opponent_button", 2220, 898) > 0.80
            )

        im = self.tap("查看对手详情", 2315, 920, ready, 1.1)
        top, im = self.read_rival_stable(detail, im, read_rows, "装备构成")
        position = thumb(im)
        if (position and position[0] > 613) or ITEMS[top[0][0]]["kind"] != "emblem":
            raise Stop("未确认对手装备列表顶部，未换装")
        name = top[0][0]

        def badge_row(frame):
            return (
                detail.same_rival(frame)
                and not badge_info_open(frame)
                and row_name(frame, 655) == name
            )

        im = self.tap("查看对手徽记说明", 420, 655, badge_row, 0.7)
        badge, im = self.read_rival_stable(
            detail, im, read_badge_info, "徽记名称和等级"
        )
        if badge[0] != name:
            raise Stop("对手徽记与说明不符，未换装")
        im = self.tap(
            "收起徽记详情",
            1570,
            1190,
            lambda f: detail.same_rival(f) and read_badge_info(f) == badge,
            0.5,
        )
        if not detail.same_rival(im) or badge_info_open(im):
            raise Stop("未返回同一对手的装备构成")
        bottom = ()
        if position:
            for _ in range(16):
                if at_bottom(position):
                    break
                im = self.scroll_opponent(detail)
                after = thumb(im)
                if not after or after[1] <= position[1] + 2:
                    raise Stop("对手装备滚动位置不明确，未换装")
                position = after
            if not at_bottom(position):
                raise Stop("未读到对手装备末尾，未换装")
            bottom, im = self.read_rival_stable(
                detail, im, lambda f: read_rows(f, bottom=True), "装备末尾"
            )
        try:
            rival = merge_rows(top, bottom)
        except ValueError as exc:
            raise Stop(f"{exc}，未换装") from exc
        rival["level"] = badge[1]
        self.log("对手装备  " + display(rival))
        effect = rule or detail.rule
        if isinstance(effect, str):
            effect = EFFECTS.get(effect)
        self.log("配装依据  " + explain_opponent(rival, effect))
        im = self.tap(
            "返回挑战详情",
            2412,
            86,
            lambda f: detail.same_rival(f) and closable_opponent(f),
            1.4,
        )
        self.wait_detail(detail, im)
        self.log("已核对对手信息和本局预览")
        return rival

    def scroll_opponent(self, detail):
        x, y = 710, 985
        bounds = self.screen.bounds
        if (
            not detail.same_rival(self.frame())
            or not self.game.point(bounds, x, y)
            or not detail.same_rival(self.frame())
            or not self.game.wheel_down(bounds, x, y)
        ):
            raise Stop("无法确认对手装备列表或鼠标位置")
        self.log("向下查看对手装备")
        im = self.frame(0.6)
        self.log.save(im)
        if not detail.same_rival(im) or not self.game.on_target(bounds, x, y):
            raise Stop("查看对手装备时窗口或鼠标已变化")
        return im

    def prepare(self, im, rule=None, test_restore=False, restore=False):
        self.verified_gear = ()
        detail = Challenge(im)
        self.log.save(im)
        self.log("挑战预览  " + (detail.rule or "未读到效果，先按常规规则配装"))
        self.opponent = None
        if not restore:
            self.opponent = self.inspect_opponent(detail, rule)
            self.deadline = time.monotonic() + 180
        im = self.tap("挑战详情·装备调整", 220, 919, self.detail_guard(detail), 1.8)
        if not (panel(im) or editing(im)):
            raise Stop("未确认挑战内的装备调整页")
        result = self.run(rule or detail.rule, test_restore, restore)
        # Do not carry an otherwise valid build into a different challenge.
        gear = self.verified_gear
        self.verified_gear = ()
        self.log(result)
        im = self.back()
        self.wait_detail(detail, im)
        self.log("已核对同一对手和预览效果")
        self.verified_gear = gear
        return detail, result

    def open_badges(self):
        im = self.frame(0.3)
        if can_change_badge(im):
            self.log.save(im)
            im = self.tap("查看残象徽记", 2378, 606, can_change_badge, 1.25)
        if not badges(im):
            raise Stop("未确认残象徽记选择页")
        return im

    def at_page(self, im, page):
        return (
            badges(im)
            and len(badge_pages(im)) == self.page_count
            and active_page(im) == page
        )

    def read_page(self, im, page):
        previous = None
        for attempt in range(6):
            if attempt:
                im = self.frame(0.12)
            item = read_badge(im) if self.at_page(im, page) else None
            if item and item == previous:
                name, level = item
                for tag, x, y, expected in (
                    ("badge_left", 259, 652, page > 0),
                    ("badge_right", 1556, 650, page < self.page_count - 1),
                ):
                    if (similarity(im, tag, x, y) > 0.76) != expected:
                        raise Stop("徽记箭头与页码不符，未确认选择")
                icon = selector_icon(im)
                if icon.std() < 15:
                    raise Stop("徽记图标不完整，未确认选择")
                if page in self.page_names:
                    if (
                        self.page_names[page] != name
                        or self.levels[name] != level
                        or not same(icon, self.badge_icons[name])
                    ):
                        raise Stop("徽记页内容发生变化，未确认选择")
                elif name in self.levels:
                    raise Stop("徽记名称重复，未确认选择")
                else:
                    self.page_names[page] = name
                    self.levels[name] = level
                    self.badge_icons[name] = icon
                    self.log(f"徽记 {page + 1}/{self.page_count}  {name}  等级 {level}")
                return im
            previous = item
        self.log.save(im)
        raise Stop(f"未能核实第 {page + 1} 枚徽记、等级或页码，未确认选择")

    def goto_page(self, im, goal):
        pos = active_page(im)
        if pos not in self.page_names or not 0 <= goal < self.page_count:
            raise Stop("徽记页码不明确")
        while pos != goal:
            delta = 1 if goal > pos else -1
            x, y, ref = (
                (1556, 650, "badge_right") if delta > 0 else (259, 652, "badge_left")
            )

            def arrow(frame):
                return (
                    self.at_page(frame, pos)
                    and similarity(frame, ref, x, y) > 0.76
                    and same(
                        selector_icon(frame), self.badge_icons[self.page_names[pos]]
                    )
                )

            im = self.tap(
                "下一枚徽记" if delta > 0 else "上一枚徽记", x + 30, 696, arrow, 0.65
            )
            pos += delta
            im = self.read_page(im, pos)
        return im

    def scan_badges(self):
        im = self.open_badges()
        self.log.save(im)
        self.page_count = len(badge_pages(im))
        first = active_page(im)
        if not 1 <= self.page_count <= 7 or first not in range(self.page_count):
            raise Stop("徽记分页数量或选中位置不明确")
        im = self.read_page(im, first)
        end = self.page_count - 1
        for page in (0, end) if first <= end // 2 else (end, 0):
            im = self.goto_page(im, page)
        if len(self.levels) != self.page_count:
            raise Stop("徽记列表未核实完整")
        return self.page_names[first]

    def select_badge(self, name):
        if name not in self.levels:
            raise Stop("未确认指定徽记可用  " + name)
        page = next(i for i, v in self.page_names.items() if v == name)
        im = self.open_badges()
        self.goto_page(im, page)

        def selected(frame):
            return (
                self.at_page(frame, page)
                and read_badge(frame) == (name, self.levels[name])
                and same(selector_icon(frame), self.badge_icons[name])
            )

        im = self.tap("确认徽记  " + name, 2270, 1268, selected, 1.10)
        self.badge = name
        for _ in range(5):
            if (
                can_change_badge(im)
                and identify_icon(icon_area(im), self.badge_icons) == name
            ):
                self.log(f"编辑页已核实  {name}  等级 {self.badge_level}")
                return
            im = self.frame(0.17)
        self.log.save(im)
        raise Stop("编辑页徽记图标与所选徽记不一致，未保存")

    def inspect_badges(self):
        im = self.frame()
        original = icon_area(im) if can_change_badge(im) else None
        first = self.scan_badges()
        name = self.badge_override or (
            first if original is None else identify_icon(original, self.badge_icons)
        )
        if not name:
            raise Stop("无法核实原徽记")
        self.select_badge(name)
        self.log("检查完毕，停在装备编辑页，未保存")

    def validate_pending(self, im):
        """Rebuild the inventory and verify the interrupted target before any save."""
        record = _json(DATA / "换装记录.json", {})
        if (
            not can_change_badge(im)
            or not isinstance(record, dict)
            or record.get("verified") is not False
            or record.get("restored") is not False
            or not record.get("opponent")
        ):
            raise Stop("未找到中断的挑战配装，请返回挑战详情按 F8")
        self.slots = locks(im)
        target = record.get("target")
        if not isinstance(target, dict) or self.slots != record.get("slots"):
            raise Stop("中断记录或收藏槽位不匹配，未保存")
        original = icon_area(im)
        self.log("接续中断的配装，核实完整库存和已装备物品")
        current, _, _ = self.read_inventory()
        if any(
            not isinstance(target.get(k), list)
            or not all(isinstance(n, str) for n in target[k])
            or Counter(current[k]) != Counter(target[k])
            for k in TABS
        ):
            raise Stop("当前装备与上次目标不符，未保存，请返回挑战详情")
        self.scan_badges()
        self.badge = current["badge"] = identify_icon(original, self.badge_icons)
        if not self.badge:
            raise Stop("无法核实编辑页原徽记，未保存")
        self.select_badge(self.badge)
        validated = checked_pending(
            record, current, self.inventory_cards, self.levels, self.slots
        )
        self.log("中断记录与当前装备一致  " + display(current))
        return validated

    def resume_editor(self, im):
        """F8 only. Finish an exact pending build, never infer an unfinished swap."""
        self.verified_gear = ()
        validated = self.validate_pending(im)
        self.changed = True
        self.save_verified(validated["target"])
        self.remember_badges()
        _write(DATA / "换装记录.json", dict(validated, verified=True))
        detail = Challenge(self.back())
        if detail.rule != validated["rule"]:
            raise Stop("返回后预览效果已变化，未开始挑战")
        if self.inspect_opponent(detail) != validated["opponent"]:
            raise Stop("对手装备与中断记录不符，未开始挑战")
        self.log("中断方案已保存并重读，对手及预览均已复核")
        self.verified_gear = _gear_names(validated["target"])
        return detail

    def run(self, rule, test_restore=False, restore=False):
        self.verified_gear = ()
        im = self.frame(0.45)
        if not (home(im) or panel(im) or editing(im)):
            raise Stop("请打开命运博弈首页、当前方案 01 或装备编辑页")
        self.log.save(im)
        if home(im):
            im = self.tap("进入装备", 2008, 866, home, 1.85)
        if panel(im):
            im = self.tap("编辑当前方案", 2055, 1250, panel, 1.05)
        if not can_change_badge(im):
            raise Stop("请打开命运博弈首页、当前方案 01 或装备编辑页")
        self.slots = locks(im)
        original = icon_area(im)
        current, stock, available = self.read_inventory()
        self.scan_badges()
        badge = identify_icon(original, self.badge_icons)
        if not badge:
            raise Stop("原装备图标与徽记列表不符，未更换")
        self.badge = current["badge"] = badge
        stock.update(self.levels.keys())
        available.update(self.levels.keys())
        self.log("可见库存  " + str(dict(stock)))
        self.log("原方案  " + display(current))
        basis = "上次记录" if restore else (rule or "常规规则")
        self.log(f"已开放 {self.slots} 个收藏槽，依据 " + basis)
        path = DATA / "换装记录.json"
        previous = _json(path, {})
        try:
            if restore:
                target = recovery_plan(previous, current, stock, self.slots)
            else:
                locked = self.badge_override or load_profile()["emblem"]
                target = choose(
                    current,
                    available,
                    rule,
                    self.slots,
                    locked,
                    levels=self.levels,
                    opponent=self.opponent,
                )
                if self.opponent:
                    baseline = choose(
                        current, available, rule, self.slots, locked, levels=self.levels
                    )
                    self.log("考虑对手后  " + plan_difference(baseline, target))
        except (Stop, ValueError):
            self.select_badge(badge)
            raise
        if restore:
            self.log("恢复原方案  " + display(target))
            self.apply(current, target)
            self.remember_badges()
            _write(path, dict(previous, restored=True))
            self.verified_gear = _gear_names(target)
            return "已核对并恢复原方案  " + display(target)
        self.log("目标  " + display(target))
        if badge == target["badge"] and all(
            Counter(current[k]) == Counter(target[k]) for k in TABS
        ):
            self.apply(current, target)
            self.remember_badges()
            self.verified_gear = _gear_names(target)
            return "已核对原方案已符合，无需更换  " + display(target)
        record = dict(
            rule=rule,
            opponent=self.opponent,
            before=current,
            target=target,
            visible=stock,
            full_inventory=True,
            levels=self.levels,
            slots=self.slots,
            verified=False,
            restored=False,
        )
        _write(path, record)
        self.batch_partial.clear()
        try:
            self.apply(current, target)
        except Stop:
            if self.batch_partial:
                _write(path, dict(record, batch_partial=self.batch_partial))
            raise
        self.remember_badges()
        record["verified"] = True
        _write(path, record)
        if test_restore:
            self.log("目标复核完成，开始恢复原方案")
            self.deadline = time.monotonic() + 180
            self.tap("打开当前方案", 2055, 1254, panel, 1.15)
            self.verify(target)
            self.apply(target, current)
            _write(path, previous or dict(record, restored=True))
            self.verified_gear = _gear_names(current)
            return "已核对目标且恢复原方案  " + display(current)
        self.verified_gear = _gear_names(target)
        return "已核对保存后的装备  " + display(target)

    def remember_badges(self):
        try:
            save_badges(self.levels, self.badge_icons)
        except OSError as exc:
            self.log(f"无法保存接管用的徽记图标  {exc}")


def adjust(
    game,
    screen,
    keys,
    log,
    rule=None,
    test_restore=False,
    restore=False,
    *,
    fallback_rule=None,
    badge=None,
):
    try:
        session = Session(game, screen, keys, log)
        session.badge_override = badge
        im = session.frame()
        if not restore and opponent_page(im):
            im = session.return_from_opponent(im)
        if challenge(im):
            return session.prepare(im, rule, test_restore, restore)[1]
        return session.run(rule or fallback_rule, test_restore, restore)
    except (Stop, ValueError) as exc:
        return str(exc)
