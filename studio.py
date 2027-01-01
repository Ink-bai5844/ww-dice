"""Optional offline equipment planner. Importing this module never creates Tk."""

from collections import Counter
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from planner import ITEMS, recommend
from effect_policy import PLAY_NOTES


KINDS = {"die": "方块", "emblem": "残象徽记", "curio": "收藏品"}
SIDES = {"both": "双方", "self": "我方", "enemy": "对方", "varies": "按阶段或条件生效"}


def _count(name, value):
    item = ITEMS[name]
    limit = item.get("limit", 6) if item["kind"] == "die" else 1
    return max(0, min(int(value), limit))


def _list_items(names):
    return "  ·  ".join(
        name if count == 1 else f"{name} ×{count}"
        for name, count in Counter(names).items()
    )


def _matches(item, query, kind, stock, owned):
    return (
        (not owned or stock.get(item["name"], 0) > 0)
        and (kind == "全部" or kind == KINDS[item["kind"]])
        and query.strip() in item["name"] + item["effect"]
    )


def _read_image(path, analyze):
    import cv2
    import numpy as np

    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if frame is None:
        raise ValueError("图片为空或无法解码，请使用 PNG、JPEG 或 WebP 截图。")
    return analyze(frame)


def run():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from assistant_data import EFFECTS, analyze, latest_scan, load_profile, save_profile

    root = tk.Tk()
    root.title("命运博弈   /   配装工作台")
    scale = max(1, root.winfo_fpixels("1i") / 96)

    def px(n):
        return round(n * scale)

    width = min(px(1120), root.winfo_screenwidth() - px(48))
    height = min(px(760), root.winfo_screenheight() - px(110))
    root.geometry(f"{width}x{height}")
    root.minsize(min(width, px(890)), min(height, px(585)))
    bg, panel, row = "#101820", "#1B2834", "#243745"
    ink, mute, mint, gold = "#F0F5F6", "#AEC1CF", "#79E0C6", "#F4D29B"
    root.configure(bg=bg)
    font = "Microsoft YaHei UI"
    body = (font, 10)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=body)
    style.configure("TNotebook", background=bg, borderwidth=0)
    style.configure(
        "TNotebook.Tab",
        padding=(px(20), px(9)),
        foreground=mute,
        background=bg,
        borderwidth=0,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", panel), ("active", row)],
        foreground=[("selected", mint), ("active", ink)],
    )
    for key, base, text, hover in [
        ("TButton", row, ink, "#385368"),
        ("Go.TButton", mint, bg, "#AEF3DB"),
    ]:
        style.configure(
            key,
            foreground=text,
            background=base,
            padding=(px(11), px(6)),
            borderwidth=0,
            relief="flat",
        )
        style.map(
            key,
            background=[("disabled", row), ("active", hover)],
            foreground=[("disabled", "#8296A3")],
        )
    style.configure(
        "Treeview",
        fieldbackground=panel,
        background=panel,
        rowheight=px(33),
        foreground=ink,
        borderwidth=0,
    )
    style.map(
        "Treeview", background=[("selected", "#285D60")], foreground=[("selected", ink)]
    )
    style.configure("Treeview.Heading", background=row, foreground=mute, borderwidth=0)
    style.map("Treeview.Heading", background=[("active", row)])
    style.configure("TCombobox", padding=px(4), arrowsize=px(15))
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", row)],
        foreground=[("readonly", ink)],
        selectbackground=[("readonly", row)],
        selectforeground=[("readonly", ink)],
    )
    root.option_add("*TCombobox*Listbox.font", body)

    def box(parent, color=None):
        return tk.Frame(parent, bg=color or parent.cget("bg"))

    def label(parent, text, size=10, color=ink, bold=False, wrap=False):
        opts = (
            {"textvariable": text} if isinstance(text, tk.StringVar) else {"text": text}
        )
        w = tk.Label(
            parent,
            bg=parent.cget("bg"),
            fg=color,
            anchor="w",
            justify="left",
            font=(font, size, "bold" if bold else "normal"),
            **opts,
        )
        if wrap:
            w.configure(width=1, wraplength=px(235))
            w.bind(
                "<Configure>", lambda e: w.configure(wraplength=max(1, e.width - px(6)))
            )
        return w

    def button(parent, text, command, primary=False):
        return ttk.Button(
            parent,
            text=text,
            command=command,
            style="Go.TButton" if primary else "TButton",
        )

    def combo(parent, var, values, size=16):
        return ttk.Combobox(
            parent,
            textvariable=var,
            values=tuple(values),
            font=body,
            state="readonly",
            width=size,
        )

    def table(parent, columns, multi=False):
        area = box(parent)
        area.pack(fill="both", expand=True)
        view = ttk.Treeview(
            area,
            columns=[col[0] for col in columns],
            show="headings",
            selectmode="extended" if multi else "browse",
            height=5,
        )
        for key, title, length, stretch in columns:
            view.heading(key, text=title, anchor="w")
            view.column(key, width=px(length), stretch=stretch)
        bar = ttk.Scrollbar(area, command=view.yview)
        view.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        view.pack(fill="both", expand=True)
        view.tag_configure("registered", foreground=mint)
        return view

    def scroll_area(parent):
        canvas = tk.Canvas(parent, bg=bg, borderwidth=0, highlightthickness=0, width=1)
        scrollbar = ttk.Scrollbar(parent, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)
        content = box(canvas, bg)
        window = canvas.create_window(0, 0, anchor="nw", window=content)
        canvas.bind(
            "<Configure>", lambda e: canvas.itemconfigure(window, width=e.width)
        )
        content.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        def wheel(event):
            if (
                str(event.widget).startswith(str(canvas))
                and canvas.bbox("all")[3] > canvas.winfo_height()
            ):
                canvas.yview_scroll(-int(event.delta / 120), "units")

        root.bind("<MouseWheel>", wheel, add="+")
        return content

    profile = load_profile()
    existing = profile.get("inventory")
    stock = {k: _count(k, v) for k, v in (existing or {}).items() if k in ITEMS and v}
    registered = existing is not None
    dirty = False
    badges = [k for k, v in ITEMS.items() if v["kind"] == "emblem"]
    initial = profile.get("emblem")
    badge = tk.StringVar(value=initial if initial in badges else "自动选择")
    slots = tk.StringVar(value=str(profile.get("slots", 3)))
    mode = tk.StringVar(value="已拥有" if registered else "目标搭配")
    effect = tk.StringVar(value="通用搭配")
    summary, tip = tk.StringVar(), tk.StringVar()
    status = tk.StringVar(value="仅在本地分析截图和搭配装备。目标搭配不代表实际拥有。")

    def save():
        nonlocal dirty
        try:
            save_profile(
                {
                    "inventory": dict(stock) if registered else None,
                    "slots": int(slots.get()),
                    "emblem": badge.get() if badge.get() in badges else None,
                }
            )
        except Exception as exc:
            messagebox.showerror("无法保存", str(exc), parent=root)
            return False
        dirty = False
        status.set("已保存。自动换装会使用这里的徽记偏好，库存和槽位以游戏画面为准。")
        return True

    def close():
        if dirty:
            choice = messagebox.askyesnocancel(
                "退出配装工作台", "保存库存和配装偏好后退出吗？", parent=root
            )
            if choice is None or (choice and not save()):
                return
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    header = box(root)
    header.pack(fill="x", padx=px(22), pady=px(13))
    label(header, "命运博弈", 17, ink, True).pack(side="left")
    label(header, "  /  配装工作台", 11, mint).pack(side="left")
    button(header, "保存到本机", save, True).pack(side="right")
    label(header, summary, 10, mute).pack(side="right", padx=px(18))
    label(root, status, 9, mute).pack(side="bottom", fill="x", padx=px(22), pady=px(10))
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True, padx=px(20))
    plans, library, scans = [box(tabs, bg) for _ in range(3)]
    for tab, title in [(plans, "配装推荐"), (library, "装备库存"), (scans, "截图识别")]:
        tabs.add(tab, text=title)

    controls = box(plans, panel)
    controls.pack(side="left", fill="y", padx=(0, px(14)))
    settings = scroll_area(controls)
    settings.master.configure(width=px(278))
    for title, var, options in [
        ("搭配范围", mode, ["目标搭配", "已拥有"]),
        ("本场效果", effect, ["通用搭配", *EFFECTS]),
        ("指定徽记", badge, ["自动选择", *badges]),
        ("收藏品槽位", slots, ["0", "1", "2", "3"]),
    ]:
        label(settings, title, 10, mute).pack(
            fill="x", padx=px(12), pady=(px(13), px(4))
        )
        combo(settings, var, options).pack(fill="x", padx=px(12))
    label(settings, tip, 10, gold, wrap=True).pack(fill="x", padx=px(12), pady=px(18))
    button(settings, "从截图识别", lambda: tabs.select(scans)).pack(
        fill="x", padx=px(12), pady=px(8)
    )
    results = scroll_area(plans)

    def explain(rule):
        if not rule:
            return "选择对局效果后，会按生效对象调整装备建议。"
        return f"{SIDES.get(rule.get('side'), '对局效果')}  ·  {rule['effect']}"

    def refresh(*_):
        current = EFFECTS.get(effect.get())
        summary.set(f"已登记 {len(stock)} 种  /  图鉴 {len(ITEMS)} 种")
        tip.set(explain(current))
        owned = mode.get() == "已拥有"
        builds = recommend(
            current,
            stock if owned else None,
            int(slots.get()),
            badge.get() if badge.get() in badges else None,
        )
        for child in results.winfo_children():
            child.destroy()
        intro = "按登记数量搭配" if owned else "按图鉴规划，未核实持有情况"
        label(results, f"{intro}    ·    {len(builds)} 套建议", 10, mute).pack(
            fill="x", pady=px(8)
        )
        if current and current["name"] in PLAY_NOTES:
            label(
                results,
                "实战策略    " + PLAY_NOTES[current["name"]],
                10,
                gold,
                wrap=True,
            ).pack(fill="x", pady=(0, px(10)))
        if not builds:
            label(results, "暂无可用搭配", 15, ink, True).pack(fill="x", pady=px(15))
            label(
                results,
                "请确认有可用徽记和六颗可搭配的方块。传说限一颗，双骰联动需要两颗。"
                "也可以取消指定徽记或切换到目标搭配。",
                color=mute,
                wrap=True,
            ).pack(fill="x")
            button(results, "核对库存", lambda: tabs.select(library)).pack(
                anchor="w", pady=px(14)
            )
        for i, build in enumerate(builds, 1):
            card = box(results, panel)
            card.pack(fill="x", pady=(0, px(10)))
            strip = box(card, mint if i == 1 else row)
            strip.configure(width=px(4))
            strip.pack(side="left", fill="y")
            body_area = box(card)
            body_area.pack(fill="x", expand=True, padx=px(16), pady=px(12))
            label(
                body_area,
                f"0{i}   {build['emblem']}    /    {build['style']}",
                12,
                mint if i == 1 else ink,
                True,
            ).pack(fill="x")
            for title, names in [("方块", build["dice"]), ("藏品", build["curios"])]:
                label(
                    body_area, f"{title}    {_list_items(names) or '未配置'}", wrap=True
                ).pack(fill="x", pady=px(2))
            label(body_area, build["reason"], 9, mute, wrap=True).pack(
                fill="x", pady=(px(4), 0)
            )

    def preference(*_):
        nonlocal dirty
        dirty = True
        refresh()

    for var in [badge, slots]:
        var.trace_add("write", preference)
    for var in [mode, effect]:
        var.trace_add("write", refresh)

    query, category = tk.StringVar(), tk.StringVar(value="全部")
    only_owned = tk.BooleanVar()
    toolbar = box(library)
    toolbar.pack(fill="x", pady=px(12))
    label(toolbar, "名称或效果", color=mute).pack(side="left")
    ttk.Entry(toolbar, textvariable=query, font=body, width=23).pack(
        side="left", padx=px(10)
    )
    combo(toolbar, category, ["全部", *KINDS.values()], 10).pack(side="left")
    tk.Checkbutton(
        toolbar,
        text="只看已拥有",
        variable=only_owned,
        font=body,
        fg=ink,
        bg=bg,
        selectcolor=row,
        activeforeground=mint,
        activebackground=bg,
    ).pack(side="left", padx=px(10))
    button(toolbar, "查看我的搭配", lambda: show_plans()).pack(side="right")
    editor = box(library, panel)
    editor.pack(fill="x", side="bottom", pady=(px(8), 0))
    detail = tk.StringVar()
    label(editor, detail, color=gold, wrap=True).pack(fill="x", padx=px(12), pady=px(8))
    editbar = box(editor)
    editbar.pack(fill="x", padx=px(12), pady=(0, px(10)))
    grid = table(
        library,
        [
            ("name", "装备名称", 168, False),
            ("kind", "类别", 90, False),
            ("qty", "已拥有", 80, False),
            ("effect", "装备效果", 290, True),
        ],
    )

    def show_plans():
        mode.set("已拥有")
        tabs.select(plans)

    def selected_name():
        selection = grid.selection()
        return selection[0] if selection else None

    def describe(*_):
        name = selected_name()
        if not name:
            detail.set("选中装备后可登记数量。图鉴与识别结果均不会自动加入库存。")
            return
        item = ITEMS[name]
        extra = "  ·  获取途径待核实" if "unconfirmed" in item["tags"] else ""
        detail.set(f"{name} ×{stock.get(name, 0)}{extra}    {item['effect']}")

    def filter_items(*_):
        old = selected_name()
        grid.delete(*grid.get_children())
        for name, item in ITEMS.items():
            if not _matches(item, query.get(), category.get(), stock, only_owned.get()):
                continue
            grid.insert(
                "",
                "end",
                iid=name,
                values=(name, KINDS[item["kind"]], stock.get(name, 0), item["effect"]),
                tags=("registered",) if name in stock else (),
            )
        if old and grid.exists(old):
            grid.selection_set(old)
            grid.see(old)
        describe()

    def update_stock(changes):
        nonlocal registered, dirty
        for name, qty in changes.items():
            amount = _count(name, qty)
            if amount:
                stock[name] = amount
            else:
                stock.pop(name, None)
        registered = dirty = True
        filter_items()
        mode.set("已拥有")
        status.set("库存已更新并切到已拥有搭配。点击右上角保存到本机。")

    def edit(delta):
        name = selected_name()
        if name:
            update_stock({name: stock.get(name, 0) + delta if delta else 0})

    def starter():
        update_stock({"命运徽记": 1, "苍白方块": 6})

    label(editbar, "登记数量", color=mute).pack(side="left", padx=(0, px(8)))
    button(editbar, "− 1", lambda: edit(-1)).pack(side="left")
    button(editbar, "＋ 1", lambda: edit(1), True).pack(side="left", padx=px(6))
    button(editbar, "清除此项", lambda: edit(0)).pack(side="left")
    button(editbar, "登记初始六骰和命运徽记", starter).pack(side="left", padx=px(6))
    label(editbar, "徽记、收藏品和传说方块最多登记 1 件", 9, mute).pack(side="right")
    grid.bind("<<TreeviewSelect>>", describe)
    for var in [query, category, only_owned]:
        var.trace_add("write", filter_items)

    scanbar = box(scans)
    scanbar.pack(fill="x", pady=px(12))
    scan_status = tk.StringVar(value="选择本地图片，或读取主程序最近一次扫描。")
    label(scanbar, scan_status, color=mute).pack(side="right")
    ruleline = box(scans, panel)
    ruleline.pack(fill="x", pady=(0, px(10)))
    scan_tip = tk.StringVar(value="识别出的对局效果将显示在这里。")
    matched = None

    def use_effect():
        if matched:
            effect.set(matched)
            tabs.select(plans)

    apply_rule = button(ruleline, "应用效果", use_effect)
    apply_rule.pack(side="right", padx=px(12), pady=px(12))
    label(ruleline, scan_tip, color=gold, wrap=True).pack(
        side="left", fill="x", expand=True, padx=px(12)
    )
    actions = box(scans)
    actions.pack(side="bottom", fill="x", pady=px(10))
    label(
        actions,
        "按住 Ctrl 可多选。仅将已确认拥有的物品加入库存，已有数量保持不变。",
        9,
        mute,
    ).pack(side="left")
    scan_table = table(
        scans,
        [
            ("name", "识别到的装备", 170, False),
            ("kind", "类别", 92, False),
            ("effect", "效果摘要", 300, True),
        ],
        multi=True,
    )

    def add_checked():
        picked = scan_table.selection()
        if not picked:
            status.set("请先在识别表中选中已拥有的装备。")
            return
        update_stock({name: max(1, stock.get(name, 0)) for name in picked})
        query.set("")
        category.set("全部")
        only_owned.set(True)
        tabs.select(library)
        grid.selection_set(picked[0])
        grid.see(picked[0])

    add_button = button(actions, "选中项加入库存", add_checked, True)
    add_button.pack(side="right")

    def show_scan(result):
        nonlocal matched
        scan_table.delete(*scan_table.get_children())
        matched = result.get("effect")
        if matched not in EFFECTS:
            matched = None
        apply_rule.configure(state="normal" if matched else "disabled")
        scan_tip.set(
            f"{matched}    {explain(EFFECTS[matched])}"
            if matched
            else "未确认对局效果，可在推荐页手动选择。"
        )
        names = [n for n in dict.fromkeys(result.get("items", [])) if n in ITEMS]
        for name in names:
            item = ITEMS[name]
            scan_table.insert(
                "", "end", iid=name, values=(name, KINDS[item["kind"]], item["effect"])
            )
        add_button.configure(state="normal" if names else "disabled")
        if result.get("time"):
            when = str(result["time"]).replace("T", " ")[:19]
            scan_status.set(f"{when}    ·    匹配 {len(names)} 种装备")
        elif result:
            scan_status.set(
                f"识别 {len(result.get('text', []))} 行文字，匹配 {len(names)} 种装备"
            )
        else:
            scan_status.set("暂无主程序扫描记录，可导入本地截图。")

    def recent():
        try:
            show_scan(latest_scan() or {})
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc), parent=root)

    def import_image():
        path = filedialog.askopenfilename(
            parent=root,
            title="导入游戏截图",
            filetypes=[("截图", "*.png *.jpg *.jpeg *.webp *.bmp")],
        )
        if not path:
            return
        messages = Queue()
        show_scan({})
        scan_status.set("正在本机识别截图…")
        for widget in (pick_image, load_recent):
            widget.configure(state="disabled")

        def recognize():
            # All Tk reads and writes stay on the main thread.
            try:
                messages.put(_read_image(path, analyze))
            except Exception as exc:
                messages.put(exc)

        def poll():
            try:
                response = messages.get_nowait()
            except Empty:
                root.after(100, poll)
                return
            for widget in (pick_image, load_recent):
                widget.configure(state="normal")
            if isinstance(response, Exception):
                scan_status.set("识别失败，可重新选择图片。")
                messagebox.showerror("识别失败", str(response), parent=root)
            else:
                show_scan(response)

        Thread(target=recognize, daemon=True).start()
        root.after(100, poll)

    pick_image = button(scanbar, "导入本地截图", import_image, True)
    pick_image.pack(side="left")
    load_recent = button(scanbar, "读取最近扫描", recent)
    load_recent.pack(side="left", padx=px(8))
    apply_rule.configure(state="disabled")
    add_button.configure(state="disabled")
    filter_items()
    refresh()
    root.mainloop()


if __name__ == "__main__":
    import ctypes

    if hasattr(ctypes, "windll"):
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    run()
