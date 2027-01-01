"""Windows game window, physical-pixel capture and scoped input."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as w
from pathlib import Path
import subprocess
import sys
import time

user = ct.WinDLL("user32", use_last_error=True)
kernel = ct.WinDLL("kernel32", use_last_error=True)
shell = ct.WinDLL("shell32", use_last_error=True)
user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))

import cv2  # noqa: E402 - enable physical DPI before capture libraries
import mss  # noqa: E402
import numpy as np  # noqa: E402

user.GetForegroundWindow.restype = w.HWND
user.GetAsyncKeyState.restype = ct.c_short
kernel.OpenProcess.restype = w.HANDLE
shell.ShellExecuteW.restype = ct.c_void_p


class MouseInput(ct.Structure):
    _fields_ = [
        ("dx", w.LONG),
        ("dy", w.LONG),
        ("mouseData", w.DWORD),
        ("dwFlags", w.DWORD),
        ("time", w.DWORD),
        ("extra", ct.c_size_t),
    ]


class Input(ct.Structure):
    _fields_ = [("type", w.DWORD), ("mi", MouseInput)]


def key_down(code):
    return bool(user.GetAsyncKeyState(code) & 0x8000)


def admin():
    return bool(shell.IsUserAnAdmin())


def relaunch_admin():
    prefix = [] if getattr(sys, "frozen", False) else [str(Path(sys.argv[0]).resolve())]
    args = subprocess.list2cmdline([*prefix, *sys.argv[1:]])
    # Don't let the elevated diagnostic console take focus from the game.
    show = 0 if "--trace" in sys.argv and "--manual" not in sys.argv else 1
    result = shell.ShellExecuteW(
        None, "runas", sys.executable, args, str(Path.cwd()), show
    )
    if not result or result <= 32:
        raise OSError("无法以管理员权限启动。")


def single_instance():
    kernel.CreateMutexW.restype = w.HANDLE
    handle = kernel.CreateMutexW(None, False, "Local\\WWDice.Player")
    if not handle or ct.get_last_error() == 183:
        raise RuntimeError("已有一个程序在运行。请先按 F10 退出原程序。")
    return handle


def yield_console(game):
    """Only hand the foreground back from our own new console, never another app."""
    kernel.GetConsoleWindow.restype = w.HWND
    owner = kernel.GetConsoleWindow()
    processes = (w.DWORD * 4)()
    if (
        owner
        and user.GetForegroundWindow() == owner
        and 0
        < kernel.GetConsoleProcessList(processes, len(processes))
        <= (2 if getattr(sys, "frozen", False) else 1)
        and not user.IsIconic(game.hwnd)
    ):
        user.SetForegroundWindow(game.hwnd)


class Hotkeys:
    """Queue short key taps even while a full screen capture is in progress."""

    def __init__(self):
        self.paused = True
        self.quit = False
        self.scan = False
        self.equip = False
        self.restore = False
        self.registered = []
        for key in (0x77, 0x79):
            if not user.RegisterHotKey(None, key, 0x4000, key):
                self.close()
                raise RuntimeError(f"无法注册 F{key - 111}，请关闭占用此热键的程序。")
            self.registered.append(key)
        # Scanning is optional. Keep F8/F10 usable even if another app owns F7.
        for key in (0x75, 0x76, 0x78):
            if user.RegisterHotKey(None, key, 0x4000, key):
                self.registered.append(key)

    def poll(self):
        msg = w.MSG()
        while user.PeekMessageW(ct.byref(msg), None, 0x0312, 0x0312, 1):
            if msg.wParam == 0x79:
                self.quit = True
            elif msg.wParam == 0x76:
                self.equip = False
                self.scan = self.paused = True
            elif msg.wParam in (0x75, 0x78):
                # During any active operation, both keys stop rather than queue a change.
                self.equip = self.paused and not self.equip and not self.scan
                self.restore = self.equip and msg.wParam == 0x78
                self.paused = True
            elif msg.wParam == 0x77 and not self.scan and not self.equip:
                self.paused = not self.paused
        return not self.quit and not self.paused

    def close(self):
        for key in self.registered:
            user.UnregisterHotKey(None, key)
        self.registered.clear()


def executable(pid):
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return ""
    try:
        buf = ct.create_unicode_buffer(1024)
        length = w.DWORD(len(buf))
        if kernel.QueryFullProcessImageNameW(
            w.HANDLE(handle), 0, buf, ct.byref(length)
        ):
            return Path(buf.value).name.lower()
        return ""
    finally:
        kernel.CloseHandle(w.HANDLE(handle))


def game_window():
    found = []

    @ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def visitor(hwnd, _):
        if user.IsWindowVisible(hwnd):
            title = ct.create_unicode_buffer(160)
            name = ct.create_unicode_buffer(64)
            user.GetWindowTextW(hwnd, title, len(title))
            if title.value.strip() in ("鸣潮", "Wuthering Waves"):
                user.GetClassNameW(hwnd, name, len(name))
                pid = w.DWORD()
                user.GetWindowThreadProcessId(hwnd, ct.byref(pid))
                if name.value == "UnrealWindow" and executable(pid.value) in (
                    "client-win64-shipping.exe",
                    "client-win64-shippingprotected.exe",
                ):
                    found.append((hwnd, pid.value))
        return True

    user.EnumWindows(visitor, 0)
    if len(found) == 1:
        return Game(*found[0])
    return None


user.WindowFromPoint.argtypes = [w.POINT]
user.WindowFromPoint.restype = w.HWND


class Game:
    def __init__(self, hwnd, pid):
        self.hwnd, self.pid = hwnd, pid
        self.hotkeys = None

    def foreground(self):
        pid = w.DWORD()
        user.GetWindowThreadProcessId(self.hwnd, ct.byref(pid))
        focused = (
            user.GetForegroundWindow() == self.hwnd
            and self.pid == pid.value
            and not user.IsIconic(self.hwnd)
        )
        if not focused and self.hotkeys:
            self.hotkeys.paused = True
        return focused

    def bounds(self):
        r, p = w.RECT(), w.POINT()
        if not (
            user.GetClientRect(self.hwnd, ct.byref(r))
            and user.ClientToScreen(self.hwnd, ct.byref(p))
        ):
            raise OSError("游戏窗口已关闭")
        return p.x, p.y, r.right, r.bottom

    def ready(self):
        return self.foreground() and not any(
            key_down(vk)
            for vk in (
                0x12,
                0x11,
                0x5B,
                0x5C,
                0x1B,
                0x75,
                0x76,
                0x77,
                0x78,
                0x79,
                0x01,
                0x02,
            )
        )

    def click(self, bounds, x, y):
        if (self.hotkeys and not self.hotkeys.poll()) or not self.on_target(
            bounds, x, y
        ):
            return False
        packet = (Input * 2)(
            *(Input(0, MouseInput(0, 0, 0, flag, 0, 0)) for flag in (2, 4))
        )
        sent = user.SendInput(2, packet, ct.sizeof(Input))
        if sent != 2:
            if sent:
                user.SendInput(1, ct.byref(packet[1]), ct.sizeof(Input))
            raise OSError("Windows 拒绝了鼠标输入，请检查游戏与程序的权限。")
        return True

    def wheel_down(self, bounds, x, y):
        return self.wheel(bounds, x, y, -120)

    def wheel_up(self, bounds, x, y):
        return self.wheel(bounds, x, y, 120)

    def wheel(self, bounds, x, y, delta):
        """One notch within a previously confirmed game list."""
        if (self.hotkeys and not self.hotkeys.poll()) or not self.on_target(
            bounds, x, y
        ):
            return False
        packet = Input(0, MouseInput(0, 0, delta, 0x0800, 0, 0))
        if user.SendInput(1, ct.byref(packet), ct.sizeof(Input)) != 1:
            raise OSError("游戏未接受滚轮输入")
        return True

    def point(self, bounds, x, y):
        if (
            (self.hotkeys and not self.hotkeys.poll())
            or not self.ready()
            or bounds != self.bounds()
        ):
            return False
        left, top, width, height = bounds
        px, py = left + round(x * width / 2560), top + round(y * height / 1440)
        if not (
            0 < x < 2560
            and 0 < y < 1440
            and user.WindowFromPoint(w.POINT(px, py)) == self.hwnd
        ):
            return False
        if not user.SetCursorPos(px, py):
            return False
        time.sleep(0.065)
        return self.on_target(bounds, x, y)

    def on_target(self, bounds, x, y):
        p = w.POINT()
        left, top, width, height = bounds
        return (
            self.ready()
            and self.bounds() == bounds
            and user.GetCursorPos(ct.byref(p))
            and abs(p.x - left - round(x * width / 2560)) < 4
            and abs(p.y - top - round(y * height / 1440)) < 4
            and user.WindowFromPoint(p) == self.hwnd
        )


class Screen:
    def __init__(self, game):
        self.game = game
        self.bounds = game.bounds()
        _, _, width, height = self.bounds
        if height < 720 or abs(width / height - 16 / 9) > 0.005:
            raise ValueError("请使用 16:9 的游戏窗口，建议 2560×1440，至少 1280×720。")
        self.capture = mss.mss()

    def close(self):
        self.capture.close()

    def grab(self):
        if not self.game.foreground() or self.game.bounds() != self.bounds:
            return None
        left, top, width, height = self.bounds
        box = (left, top, left + width, top + height)
        image = np.asarray(self.capture.grab(box))
        if not self.game.foreground() or self.bounds != self.game.bounds():
            return None
        frame = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if (width, height) != (2560, 1440):
            frame = cv2.resize(frame, (2560, 1440))
        return frame
