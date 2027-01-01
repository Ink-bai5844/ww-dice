"""鸣潮 · 命运博弈。F6 换装，F7 只读识别，F8 启停，F10 退出。"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import time
import traceback

import windows as win  # sets physical pixel coordinates before loading the capture library
import cv2
import numpy as np

from player import ABUNDANCE_X, BURN_VIII, ORDER_III, Player, observe
from effect_policy import PHASES, PLAY_NOTES, POLICIES, TURN_RULES
from equipment import (
    Challenge,
    Session,
    Stop,
    TABS,
    LABELS,
    adjust,
    badges,
    challenge,
    can_change_badge,
    closable_panel,
    panel,
)
from badge_icons import resume_badge
from challenge_ocr import read_preview
from opponent import (
    at_bottom,
    opponent_page,
    read_rows,
    thumb,
    badge_info_open,
    read_badge_info,
)
from badge_vision import read_badge, active_page, badge_pages
from planner import ITEMS
from gear_grid import grid
from vision import ROLL, REROLL, BANK, START, DISMISS, STAGE_TUTORIAL, scene, similarity
from assistant_data import (
    EFFECTS,
    EXACT,
    analyze,
    title_rule,
    abundance_one_text,
    equilibrium_two_text,
    popup_problem,
    format_plans,
    load_profile,
    read_file,
    record_scan,
)

STRATEGIES = {name: target for target, name in EXACT.items()}
STRATEGIES[ABUNDANCE_X] = ABUNDANCE_X
STRATEGIES[BURN_VIII] = BURN_VIII
STRATEGIES[ORDER_III] = ORDER_III
STRATEGIES["倾覆·IV"] = "倾覆·IV"
STRATEGIES.update({name: name for name in POLICIES})


class Record:
    def __init__(self, trace):
        self.root = (
            Path(trace) if trace else Path(os.getenv("LOCALAPPDATA", ".")) / "WWDice"
        )
        self.root.mkdir(exist_ok=True, parents=True)
        self.file = self.root / "last.log"
        self.file.write_text("", encoding="utf-8")
        self.trace = trace
        self.count = 0

    def __call__(self, text):
        line = datetime.now().strftime("%H:%M:%S.%f")[:-3] + "  " + text
        print(line, flush=True)
        with self.file.open("a", encoding="utf-8") as f:
            print(line, file=f)

    def save(self, frame):
        if self.trace and frame is not None:
            self.count += 1
            data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
            (self.root / f"{self.count:03}.png").write_bytes(data.tobytes())


def scan_game(log):
    """A user-initiated one-frame analysis. Never moves the pointer or starts play."""
    game = win.game_window()
    if not game or not game.foreground():
        log("请在鸣潮前台按 F7 查看方案。")
        return
    screen = win.Screen(game)
    try:
        frame = screen.grab()
    finally:
        screen.close()
    if frame is not None:
        scan = analyze(frame)
        record_scan(scan, log)
        log("已生成配装建议，保持暂停。可在配装助手中读取本次结果。")
        return scan.get("effect")


def popup_rule(frame):
    """Require the dialog heading, the continue prompt, and a recognized title."""
    if (
        similarity(frame, "effect_title", 1153, 41) <= 0.83
        or similarity(frame, "effect_prompt", 1150, 1310) <= 0.81
    ):
        return None
    known = EXACT.get(scene(frame))
    if known:
        return known
    name = title_rule(frame)
    if name == "丰饶·I" and not abundance_one_text(frame):
        return None
    if name == "衡平·II" and not equilibrium_two_text(frame):
        return None
    if name == BURN_VIII:
        if (
            similarity(frame, "effect_both", 1148, 916) <= 0.88
            or similarity(frame, "burn_viii_one", 1175, 1011) <= 0.90
            or similarity(frame, "burn_viii_damage", 1444, 1011) <= 0.90
        ):
            return None
    # A known rule with a conflicting or incomplete description must not
    # downgrade to the less strict title-only path.
    return name if name not in EXACT.values() else None


def resume_label(frame):
    """A tier cannot be inferred from the shared family icon."""
    return similarity(frame, "effect_label", 184, 100) > 0.89


def apply_rule(player, rule, log):
    player.set_effect(STRATEGIES.get(rule))
    # Keep the workbench's recent scan separate from the inventory used to equip.
    try:
        record_scan({"effect": rule}, lambda line: None)
    except OSError as exc:
        log(f"未能更新工作台记录  {exc}")
    if player.effect == "倾覆·IV":
        log("倾覆·IV  忽略徽记加成，按基础组合选骰")
    elif player.effect == BURN_VIII:
        log("焚燃·VIII  单取一颗会自伤 300，优先选择可得分的多颗组合")
    elif player.effect == ORDER_III:
        log("律令·III  每次最多选 4 颗，按当前徽记选骰，超出时先撤回多选")
    elif rule in POLICIES:
        log(f"本局专用策略  {rule}  {POLICIES[rule]}")
    elif player.effect:
        log("本局专用策略  " + rule)
    elif rule:
        log("本局效果  " + rule + "，按徽记的常规组合选骰")
    else:
        log("未检测到特殊效果，使用常规策略")


def play(game, screen, keys, log, timeout, *, from_detail=False):
    try:
        return play_round(game, screen, keys, log, timeout, from_detail)
    except (Stop, ValueError) as exc:
        return str(exc)


def play_round(game, screen, keys, log, timeout, from_detail):
    player = Player()
    previous = None
    last_click = None
    repeats = 0
    active_since = last_progress = time.monotonic()
    stable_since = active_since
    can_click = active_since + 0.28
    waiting = False
    in_game = False
    started = False
    preview = None
    popup = None
    popup_clicks = 0
    confirmed_board = False
    checking_rule = False
    tutorial_closed = False
    stage_prompts = set()
    last_lives = None
    # Explicit F8/--play can resume a save interrupted on the overview.
    # Launching the application itself is strictly gated on challenge details.
    first = screen.grab()
    if first is None:
        return "游戏失焦"
    if from_detail and not challenge(first):
        return "挑战详情已变化"
    resumed_rival = not from_detail and opponent_page(first)
    pending = None
    if resumed_rival:
        Session(game, screen, keys, log).return_from_opponent(first)
        from_detail = True
    elif not from_detail and closable_panel(first):
        Session(game, screen, keys, log).back()
        from_detail = True
    elif not from_detail and can_change_badge(first):
        session = Session(game, screen, keys, log)
        pending = session.resume_editor(first)
        from_detail = True
        last_progress = time.monotonic()
    while keys.poll():
        if not game.foreground():
            return "游戏失焦"
        now = time.monotonic()
        if now < can_click:
            time.sleep(0.025)
            continue
        frame = screen.grab()
        if frame is None:
            return "窗口失焦、移动或尺寸变化"
        board = observe(frame)
        if board.phase == "finished":
            log.save(frame)
            return "已到对局结果页"
        if board.phase == START and (in_game or started):
            if started and not in_game and now - last_progress < 6:
                time.sleep(0.15)
                continue
            return "已返回挑战详情"
        if now - last_progress > timeout or now - active_since > 1200:
            log.save(frame)
            return "长时间未发现可安全执行的操作"
        if from_detail and not started and board.phase != START:
            return "未稳定识别挑战详情"
        if board.phase in EXACT or (
            board.phase is None
            and similarity(frame, "effect_title", 1153, 41) > 0.83
            and similarity(frame, "effect_prompt", 1150, 1310) > 0.81
        ):
            name = popup_rule(frame)
            if previous != ("popup", name):
                previous = ("popup", name)
                stable_since = now
                time.sleep(0.24)
                continue
            if not name:
                if now - stable_since < 2:
                    time.sleep(0.12)
                    continue
                log.save(frame)
                return "特殊效果未核实，" + popup_problem(frame) + "，保留弹窗"
            # A new bar can repeat the same tier once after banking. An
            # unreadable first heart on the three-stage rule is possible.
            remaining = last_lives
            if remaining is None and name in PHASES and player.history.stage:
                remaining = PHASES[name] + 1 - player.history.stage
            stage_prompt = (
                confirmed_board
                and name in PHASES
                and player.effect == name
                and remaining in (2, 3)
                and remaining <= PHASES[name]
                and remaining not in stage_prompts
                and last_click is not None
                and last_click[1] == BANK
            )
            # The prompt may render before the opening animation accepts input.
            # Only retry the very same dialog once, never click through to the table.
            if (confirmed_board and not stage_prompt) or (
                not confirmed_board and popup and (popup != name or popup_clicks >= 2)
            ):
                return "特殊效果弹窗发生变化或未能收起，停止操作"
            if now - stable_since < (1.25 if popup else 0.85):
                time.sleep(0.08)
                continue
            log.save(frame)
            event = "接管时核实特殊效果" if checking_rule else "开局特殊效果弹窗"
            if stage_prompt:
                event = "复核阶段效果"
            elif popup:
                event = "再次确认弹窗"
            log(event + "  " + name)
            if preview and name != preview:
                log("与预览 " + preview + " 不同，以开局弹窗为准")
            Session(game, screen, keys, log).tap(
                "收起特殊效果", *DISMISS, lambda im: popup_rule(im) == name, 0.85
            )
            popup = name
            checking_rule = False
            popup_clicks += 1
            if stage_prompt:
                stage_prompts.add(remaining)
                player.history.next_stage(PHASES[name] + 2 - remaining)
                last_click = None
            else:
                apply_rule(player, name, log)
            in_game = True
            last_progress = time.monotonic()
            previous = None
            continue
        if checking_rule:
            if now - last_progress > 4:
                log.save(frame)
                return "无法从当前棋盘核实特殊效果，已停止，未投掷"
            time.sleep(0.12)
            continue
        if board.phase is None or board.key != previous:
            previous = board.key
            stable_since = now
            time.sleep(0.105)
            continue
        if board.phase == STAGE_TUTORIAL:
            if tutorial_closed:
                if now - last_progress < 3:
                    time.sleep(0.15)
                    continue
                return "挑战赛选手教学未关闭，未重复确认"
            if now - stable_since < 0.4:
                time.sleep(0.1)
                continue
            Session(game, screen, keys, log).tap(
                STAGE_TUTORIAL.name,
                STAGE_TUTORIAL.x,
                STAGE_TUTORIAL.y,
                lambda im: scene(im) == STAGE_TUTORIAL,
                0.85,
            )
            tutorial_closed = in_game = True
            previous = None
            last_progress = time.monotonic()
            continue
        if board.phase == START:
            if resumed_rival and not Challenge(frame).same_rival(first):
                return "返回时对手发生变化，未调整装备或开始挑战"
            if pending is not None:
                detail = pending
                if not detail.matches(frame):
                    return "接续换装后挑战详情变化，未开局"
            else:
                session = Session(game, screen, keys, log)
                detail, _ = session.prepare(frame)
            player.set_badge(session.badge, session.badge_level)
            player.gear = session.verified_gear
            log(f"本局已装备  {player.badge}  等级 {player.badge_level}")
            preview = detail.rule
            session.tap(
                START.name, START.x, START.y, session.detail_guard(detail), 0.65
            )
            started = True
            previous = None
            last_progress = time.monotonic()
            log("等待开局特殊效果或可操作棋盘")
            continue
        if not confirmed_board and board.phase in (ROLL, "pick"):
            if not popup:
                if now - stable_since < 0.65:
                    time.sleep(0.06)
                    continue
                if not started and resume_label(frame):
                    # F8 midway through a match. Do not inherit another match's scan.
                    Session(game, screen, keys, log).tap(
                        "接管棋盘·查看特殊效果",
                        246,
                        63,
                        lambda im: resume_label(im) and observe(im).key == board.key,
                        0.7,
                    )
                    checking_rule = True
                    previous = None
                    last_progress = time.monotonic()
                    continue
            if not started:
                found = resume_badge(frame)
                if not found:
                    if now - stable_since < 2.0:
                        time.sleep(0.13)
                        continue
                    return (
                        "接管时未识别我方徽记，请从挑战详情或装备页先读取徽记，未投掷"
                    )
                player.set_badge(*found)
                log(
                    f"棋盘识别  {player.badge}  按最近核实等级或默认 1 级估算，本次取 {player.badge_level} 级"
                )
            if not popup:
                log("棋盘已就绪，未见开局弹窗" + ("，沿用本局预览" if preview else ""))
                apply_rule(player, preview, log)
            if not started:
                player.history.resume()
                if player.effect in TURN_RULES:
                    log("中途接管无法核实此前回合数，不假定奇偶次序或限时剩余回合")
            confirmed_board = True
            in_game = True
        if board.lives and board.lives != last_lives:
            if last_lives == 2 and board.lives == 1:
                log("对手进入最后一条血，继续当前对局")
            if player.effect == ABUNDANCE_X:
                log(
                    "丰饶·X  "
                    + (
                        "第二阶段，保留首次组合加分，连击后本回合加成 15%"
                        if board.lives == 1
                        else "第一阶段，每回合首次指定组合加 100"
                    )
                )
            elif board.lives == 2:
                log("对手剩余两条血，按当前血条选择结算时机")
            last_lives = board.lives
        # A natural 5 can be present even before the first-roll conversion.
        # Require the whole row to settle, restarting the timer on any change.
        # Wait for the newly calculated bonus and health readout before banking.
        settle = (
            0.5
            if player.awaiting_conversion
            else (0.23 if player.effect == ABUNDANCE_X else 0)
        )
        if (player.effect == ORDER_III or player.effect in POLICIES) and board.selected:
            settle = 0.35
        if player.effect == "衡平·VI" and board.phase == "pick":
            settle = max(settle, 0.45)
        if board.phase == "pick" and now - stable_since < settle:
            time.sleep(0.05)
            continue
        target = player.action(board)
        if target is None:
            if not waiting:
                log("等待可确认的得分组合  " + board.description)
                log.save(frame)
                waiting = True
            time.sleep(0.17)
            continue
        waiting = False
        identity = board.key, target
        if last_click == identity:
            if now - last_progress < 1.65:
                time.sleep(0.1)
                continue
            if repeats >= 1:
                log.save(frame)
                return "点击后画面未变化"
        if not keys.poll():
            break
        if not game.point(screen.bounds, target.x, target.y):
            return "鼠标被接管、窗口失焦或用户暂停"
        # The cursor itself can change the highlight. Verify the row again after hovering.
        current = screen.grab()
        if current is None:
            return "游戏窗口变化"
        check = observe(current)
        if check.key != board.key or player.action(check) != target:
            previous = None
            time.sleep(0.17)
            continue
        if not game.click(screen.bounds, target.x, target.y):
            return "点击前复核未通过或用户暂停"
        repeats = repeats + 1 if last_click == identity else 0
        last_click = identity
        last_progress = time.monotonic()
        can_click = last_progress + (
            1.15
            if target in (ROLL, REROLL, BANK)
            else 0.65
            if target.name.startswith("教学")
            else 0.27
        )
        info = "  " + board.description if board.phase == "pick" else ""
        if player.effect in POLICIES and target in (BANK, REROLL):
            info += "  " + player.reason
        log(f"{target.name} ({target.x},{target.y})" + info)
        log.save(frame)
        if not repeats or target != ROLL:
            player.clicked(target, board)
        if target == ROLL and player.effect in POLICIES:
            history = player.history
            stage = f"  第 {history.stage} 阶段" if history.stage else ""
            log(f"{player.effect}  我方回合 {history.turn or '未知'}{stage}")
        in_game = True
        previous = None
    return "用户暂停"


def replay(directory):
    """Offline smoke test for the packaged build. Never enumerates windows or sends input."""
    files = sorted(p for p in Path(directory).glob("*.png") if p.stem.isdigit())
    if not files:
        raise ValueError("目录内没有编号 PNG。")
    player = Player()
    for p in files:
        frame = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"图片读取失败 {p.name}")
        if badges(frame):
            print(p.name, "徽记选择页", read_badge(frame) or "无法确认")
            continue
        board = observe(frame)
        if board.phase in ("pick", ROLL):
            found = resume_badge(frame)
            if found and found != (player.badge, player.badge_level):
                player.set_badge(*found)
                print(p.name, "棋盘徽记", *found)
        if board.phase is None:
            name = popup_rule(frame)
            if name:
                player.set_effect(STRATEGIES.get(name))
                print(p.name, "特殊效果", name, "=> 收起说明")
                continue
        target = player.action(board)
        print(p.name, board.description, "=>", target.name if target else "等待或结束")
        if target is not None:
            player.clicked(target, board)
    return 0


def wait_for_challenge(keys, log):
    """Arm once on launch, then disarm even if the user navigates elsewhere."""
    log("请在 25 秒内切回鸣潮的挑战详情。已就绪时会自动换装并开始本局，F8 取消。")
    deadline = time.monotonic() + 25
    keys.paused = False
    handed_back = False
    while keys.poll() and time.monotonic() < deadline:
        game = win.game_window()
        if game:
            if not handed_back:
                win.yield_console(game)
                handed_back = True
            if game.foreground():
                screen = win.Screen(game)
                try:
                    # Allow focus transition and release of launch/Alt+Tab keys.
                    for _ in range(12):
                        time.sleep(0.08)
                        if not keys.poll() or not game.foreground():
                            return False
                    frame = screen.grab()
                    return frame is not None and challenge(frame) and keys.poll()
                finally:
                    screen.close()
        time.sleep(0.16)
    return False


def main():
    if sys.stdout is not None and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--manual", action="store_true", help="启动后暂停，等待热键")
    modes.add_argument(
        "--rules", action="store_true", help="离线列出特殊效果和实战策略"
    )
    modes.add_argument(
        "--equip", action="store_true", help="仅在命运博弈中调整一次装备，不开始对局"
    )
    modes.add_argument(
        "--play",
        action="store_true",
        help="仅当前台是鸣潮时立即开始，暂停或对局结束后退出",
    )
    parser.add_argument(
        "--trace", metavar="DIR", help="仅调试时使用，保存点击前的游戏画面与日志"
    )
    parser.add_argument(
        "--timeout", type=float, default=90, help="无操作自动暂停时间，单位秒"
    )
    parser.add_argument("--inspect", action="store_true", help="只读当前帧，不发送输入")
    parser.add_argument("--replay", metavar="DIR", help="离线回放编号 PNG，不发送输入")
    parser.add_argument("--studio", action="store_true", help="离线配装与库存窗口")
    parser.add_argument(
        "--scan", metavar="IMAGE", help="离线读取游戏截图，识别规则和道具"
    )
    parser.add_argument(
        "--recommend", metavar="RULE", help="按效果名称输出方案，例如 丰饶·IX"
    )
    parser.add_argument(
        "--equip-rule", choices=sorted(EFFECTS), help="指定一次换装使用的效果"
    )
    parser.add_argument(
        "--equip-badge",
        choices=[n for n, v in ITEMS.items() if v["kind"] == "emblem"],
        help="仅本次指定已解锁的徽记，配合 --badges 只预览不保存",
    )
    extras = parser.add_mutually_exclusive_group()
    extras.add_argument(
        "--opponent", action="store_true", help="仅从挑战详情查看对手装备，不换装或开局"
    )
    extras.add_argument(
        "--curios",
        action="store_true",
        help="核对收藏品和悬停说明后退出编辑，不保存或开局",
    )
    extras.add_argument(
        "--inventory", action="store_true", help="仅核对方块与收藏品库存，不保存或开局"
    )
    extras.add_argument(
        "--check-pending",
        action="store_true",
        help="在编辑页核实中断方案，不保存或开局",
    )
    extras.add_argument(
        "--badges", action="store_true", help="只检查编辑页可用徽记，不保存方案"
    )
    extras.add_argument(
        "--test-restore", action="store_true", help="换装实测并在验证后恢复原方案"
    )
    extras.add_argument("--restore", action="store_true", help="从最近一次换装记录恢复")
    args = parser.parse_args()
    if (
        args.test_restore
        or args.restore
        or args.badges
        or args.opponent
        or args.curios
        or args.inventory
        or args.check_pending
    ) and not args.equip:
        parser.error("换装测试和恢复需与 --equip 一起使用")
    if args.restore and args.equip_rule:
        parser.error("恢复原装备时不能指定特殊效果")
    if (args.opponent or args.curios or args.inventory or args.check_pending) and (
        args.equip_badge or args.equip_rule
    ):
        parser.error("仅查看装备时不能指定我方徽记或特殊效果")
    if args.equip_badge and (not args.equip or args.restore):
        parser.error("指定徽记仅可用于 --equip，不能用于恢复")
    if args.equip_rule and not args.equip:
        parser.error("--equip-rule 需与 --equip 一起使用")
    cv2.setNumThreads(2)
    if args.rules:
        for name in EFFECTS:
            print(name, " ", PLAY_NOTES[name] if name in STRATEGIES else "未接入")
        return 0 if set(PLAY_NOTES) == set(STRATEGIES) == set(EFFECTS) else 2
    if args.studio:
        from studio import run

        run()
        return 0
    if args.scan or args.recommend:
        if args.recommend and args.recommend not in EFFECTS:
            raise ValueError("效果名称未收录，请在配装助手中查看可选效果。")
        scan = read_file(args.scan) if args.scan else {"effect": args.recommend}
        for line in format_plans(scan, load_profile()):
            print(line)
        return 0
    if args.replay:
        return replay(args.replay)
    if args.inspect:
        game = win.game_window()
        if not game or not game.foreground():
            print("鸣潮未在前台")
            return 1
        screen = win.Screen(game)
        try:
            frame = screen.grab()
            if frame is not None:
                if similarity(frame, "effect_title", 1153, 41) > 0.83:
                    print(
                        "特殊效果弹窗",
                        popup_rule(frame) or popup_problem(frame) + "，保留弹窗",
                    )
                    return 0
                if opponent_page(frame):
                    if badge_info_open(frame):
                        print("对手徽记说明", read_badge_info(frame) or "未核实")
                    else:
                        pos = thumb(frame)
                        print(
                            "对手详情",
                            pos,
                            read_rows(
                                frame,
                                bottom=at_bottom(pos),
                            )
                            or "未核实完整行",
                        )
                    return 0
                if challenge(frame):
                    print(
                        "挑战详情  本局预览",
                        read_preview(frame) or "无预览或文字未核实",
                    )
                    return 0
                if badges(frame):
                    page = active_page(frame)
                    print(
                        "徽记选择页",
                        read_badge(frame),
                        "页码",
                        page + 1 if page is not None else "?",
                        "/",
                        len(badge_pages(frame)),
                    )
                    return 0
                if panel(frame):
                    print("装备调整·当前方案 01")
                    return 0
                for kind, guard in TABS.items():
                    if guard(frame):
                        cards = grid(frame, kind)
                        print(f"{LABELS[kind]}页  识别 {len(cards)} 格（只读，不悬停）")
                        for card in cards:
                            state = "（当前禁用）" if card.blocked else ""
                            print(
                                f"第 {card.index + 1} 格  {card.name or '需悬停确认'}{state}"
                            )
                        return 0
                board = observe(frame)
                player = Player()
                if board.phase in (ROLL, "pick"):
                    found = resume_badge(frame)
                    print("我方徽记", found or "未读出")
                    if not found:
                        return 0
                    player.set_badge(*found)
                    if resume_label(frame):
                        print(board.description, "需先核实本局特殊效果，未推测操作")
                        return 0
                print(board.description, player.action(board))
        finally:
            screen.close()
        return 0
    if not win.admin():
        win.relaunch_admin()
        return 0
    mutex = win.single_instance()
    log = Record(args.trace)
    keys = win.Hotkeys()
    keys.paused = not (args.play or args.equip)
    try:
        log("鸣潮 · 命运博弈    F8 开始或暂停    F10 退出")
        log(
            "F7 仅识别画面并生成配装建议"
            if 0x76 in keys.registered
            else "F7 被占用，请使用离线配装助手。"
        )
        log("切出游戏自动暂停。程序只打当前一局，不会点击结果页。")
        log(
            "F6 仅换装。挑战详情页会先查看对手装备，再按我方库存搭配。"
            if 0x75 in keys.registered
            else "F6 被占用，自动换装不可用。"
        )
        log(
            "F9 恢复上一次换装前的搭配。"
            if 0x78 in keys.registered
            else "F9 被占用，无法使用恢复热键。"
        )
        scanned_rule, scanned_at = None, 0
        auto_start = False
        if not (args.manual or args.play or args.equip):
            try:
                auto_start = wait_for_challenge(keys, log)
            except (OSError, ValueError) as exc:
                log(str(exc))
            keys.paused = not auto_start
            if not auto_start and not keys.quit:
                log("自动开局未触发。回到挑战详情后可按 F8。")
        while not keys.quit:
            active = keys.poll()
            launching, auto_start = auto_start and active, False
            if keys.quit:
                break
            if (args.equip or args.play) and not active:
                return 2
            if keys.scan:
                keys.scan = False
                scanned_rule = None
                try:
                    scanned_rule = scan_game(log)
                    scanned_at = time.monotonic()
                except Exception:
                    log(traceback.format_exc())
                continue
            equip_now = keys.equip or args.equip
            restore_now = args.restore or (keys.equip and keys.restore)
            if keys.equip:
                keys.equip = keys.restore = keys.paused = False
            if not active and not equip_now:
                time.sleep(0.045)
                continue
            game = win.game_window()
            if not game or not game.foreground():
                log("请先将鸣潮切到前台，再按相应快捷键。")
                if args.play or args.equip:
                    return 1
            else:
                game.hotkeys = keys
                screen = None
                try:
                    screen = win.Screen(game)
                    log(f"开始  {screen.bounds[2]}×{screen.bounds[3]}")
                    if equip_now:
                        try:
                            if (
                                args.opponent
                                or args.badges
                                or args.curios
                                or args.inventory
                                or args.check_pending
                            ):
                                try:
                                    session = Session(game, screen, keys, log)
                                    session.badge_override = args.equip_badge
                                    if args.opponent:
                                        session.inspect_opponent()
                                    elif args.curios:
                                        session.inspect_curios()
                                    elif args.inventory:
                                        session.inspect_inventory()
                                    elif args.check_pending:
                                        validated = session.validate_pending(
                                            session.frame(0.3)
                                        )
                                        session.verify(validated["target"])
                                        log("接续检查通过，已保留编辑页，未保存或开局")
                                    else:
                                        session.inspect_badges()
                                    return 0
                                except (Stop, ValueError) as exc:
                                    log("装备检查停止  " + str(exc))
                                    return 2
                            result = adjust(
                                game,
                                screen,
                                keys,
                                log,
                                args.equip_rule,
                                args.test_restore,
                                restore_now,
                                badge=args.equip_badge,
                                fallback_rule=scanned_rule
                                if time.monotonic() - scanned_at < 300
                                else None,
                            )
                            log("换装结束  " + result)
                            if args.equip:
                                return 0 if result.startswith("已核对") else 2
                        finally:
                            keys.paused = True
                        continue
                    reason = play(
                        game,
                        screen,
                        keys,
                        log,
                        max(5, args.timeout),
                        from_detail=launching,
                    )
                    log(f"停止操作  {reason}")
                    if args.play or (not args.manual and reason == "已到对局结果页"):
                        return 0 if reason == "已到对局结果页" else 2
                except Exception:
                    log(traceback.format_exc())
                    if args.play or args.equip:
                        return 1
                finally:
                    if screen is not None:
                        screen.close()
            keys.paused = True
        return 0
    finally:
        keys.close()
        win.kernel.CloseHandle(win.w.HANDLE(mutex))
        log("已退出")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as e:
        print(e)
        if getattr(sys, "frozen", False):
            time.sleep(4)
        sys.exit(1)
