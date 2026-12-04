"""Desktop interface. Worker threads never access Tk widgets."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from .engine import build_problem, search, ValidationError

BG = "#f2f5fa"
INK = "#182b46"
BLUE = "#265dde"
MUTED = "#62748c"


def dollars(cents):
    return f"${cents // 100:,}.{cents % 100:02d}"


class PlannerApp:
    def __init__(self, root):
        self.root = root
        root.title("Trade Planner · Search Lab")
        root.geometry("1240x900")
        root.minsize(1060, 820)
        root.configure(bg=BG)
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.running = False
        self.results = []
        self.rows = {"current": [], "goal": []}
        self.variables = {name: tk.StringVar(value=value) for name, value in {
            "cash": "100.00", "fee": "5.00", "mode": "Exact", "tolerance": "5",
            "algorithm": "A*", "limit": "250000", "example": "Sell before buying"}.items()}
        self.settings_path = Path(__file__).resolve().parent.parent / ".trade-planner-settings.json"
        try:
            self.dark = json.loads(self.settings_path.read_text()).get("dark", False) is True
        except (OSError, ValueError, AttributeError):
            self.dark = False
        self.setup_style()
        self.build()
        self.apply_theme()
        self.variables["mode"].trace_add("write", lambda *_: self.update_tolerance())
        self.load_example()
        root.after(100, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def setup_style(self):
        self.colors = ({
            "bg": "#101820", "surface": "#19242e", "field": "#131e27", "ink": "#edf1f4",
            "muted": "#a8b6c3", "border": "#344553", "accent": "#a7c8f0", "button": "#293c4d",
            "hover": "#354e63", "primary": "#345d86", "stripe": "#1e2d39", "buy": "#86d2bb",
            "sell": "#e0bf8b", "disabled": "#738494", "selection": "#354e63",
        } if self.dark else {
            "bg": "#f3f2ee", "surface": "#ffffff", "field": "#fafaf8", "ink": "#203345",
            "muted": "#647482", "border": "#dce1e3", "accent": "#345d86", "button": "#e7ecef",
            "hover": "#d7e2e9", "primary": "#244866", "stripe": "#f4f7f8", "buy": "#17735d",
            "sell": "#916222", "disabled": "#8a969e", "selection": "#dce9f0",
        })
        c = self.colors
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=("Helvetica", 11), foreground=c["ink"], background=c["bg"])
        style.configure("TFrame", background=c["bg"])
        style.configure("Card.TFrame", background=c["surface"])
        for name, background, foreground, font in (
            ("TLabel", "bg", "ink", ("Helvetica", 11)),
            ("Card.TLabel", "surface", "ink", ("Helvetica", 11)),
            ("CardMuted.TLabel", "surface", "muted", ("Helvetica", 10)),
            ("Muted.TLabel", "bg", "muted", ("Helvetica", 10)),
            ("Accent.TLabel", "bg", "accent", ("Helvetica", 11)),
            ("Title.TLabel", "bg", "ink", ("Helvetica", 26, "bold")),
            ("Heading.TLabel", "surface", "ink", ("Helvetica", 13, "bold")),
            ("Metric.TLabel", "surface", "ink", ("Helvetica", 22, "bold")),
            ("Placeholder.TLabel", "surface", "muted", ("Helvetica", 12)),
        ):
            style.configure(name, background=c[background], foreground=c[foreground], font=font)
        style.configure("TButton", padding=(13, 8), relief="flat", borderwidth=0,
                        background=c["button"], foreground=c["ink"], focusthickness=0,
                        bordercolor=c["button"], lightcolor=c["button"], darkcolor=c["button"])
        style.map("TButton", background=[("disabled", c["field"]), ("active", c["hover"])],
                  foreground=[("disabled", c["disabled"])], relief=[("pressed", "flat")])
        style.configure("Primary.TButton", background=c["primary"], foreground="white",
                        font=("Helvetica", 11, "bold"), bordercolor=c["primary"],
                        lightcolor=c["primary"], darkcolor=c["primary"])
        style.map("Primary.TButton", background=[("disabled", c["button"]), ("active", "#3f678b")],
                  foreground=[("disabled", c["disabled"]), ("!disabled", "white")])
        for name in ("TEntry", "TCombobox"):
            style.configure(name, padding=7, relief="flat", borderwidth=1,
                            fieldbackground=c["field"], background=c["field"], foreground=c["ink"],
                            insertcolor=c["ink"], bordercolor=c["border"], lightcolor=c["border"],
                            darkcolor=c["border"], arrowcolor=c["muted"])
            style.map(name, fieldbackground=[("disabled", c["bg"]), ("readonly", c["field"])],
                      background=[("readonly", c["field"]), ("active", c["hover"])],
                      foreground=[("disabled", c["disabled"]), ("readonly", c["ink"])],
                      bordercolor=[("focus", c["accent"])], lightcolor=[("focus", c["accent"])],
                      darkcolor=[("focus", c["accent"])])
        style.configure("Treeview", rowheight=35, background=c["surface"], fieldbackground=c["surface"],
                        foreground=c["ink"], borderwidth=0, relief="flat", bordercolor=c["surface"],
                        lightcolor=c["surface"], darkcolor=c["surface"])
        style.configure("Treeview.Heading", font=("Helvetica", 10, "bold"), padding=10,
                        relief="flat", background=c["button"], foreground=c["muted"],
                        borderwidth=0, bordercolor=c["button"], lightcolor=c["button"], darkcolor=c["button"])
        style.map("Treeview.Heading", background=[("active", c["button"])], relief=[("active", "flat")])
        style.map("Treeview", background=[("selected", c["selection"])], foreground=[("selected", c["ink"])])
        style.configure("TNotebook", background=c["bg"], borderwidth=0, tabmargins=(0, 0, 0, 6))
        style.configure("TNotebook.Tab", padding=(16, 9), background=c["bg"], foreground=c["muted"],
                        borderwidth=0, lightcolor=c["bg"], darkcolor=c["bg"], bordercolor=c["bg"])
        style.map("TNotebook.Tab", background=[("selected", c["surface"]), ("active", c["button"])],
                  foreground=[("selected", c["accent"])], lightcolor=[("selected", c["surface"])],
                  darkcolor=[("selected", c["surface"])], bordercolor=[("selected", c["surface"])])
        style.configure("Vertical.TScrollbar", background=c["border"], troughcolor=c["bg"],
                        borderwidth=0, relief="flat", bordercolor=c["bg"], lightcolor=c["bg"],
                        darkcolor=c["bg"], arrowcolor=c["muted"], arrowsize=11)
        style.map("Vertical.TScrollbar", background=[("active", c["hover"])])
        self.root.option_add("*TCombobox*Listbox.background", c["surface"])
        self.root.option_add("*TCombobox*Listbox.foreground", c["ink"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", c["selection"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", c["ink"])

    def apply_theme(self):
        self.setup_style()
        self.root.configure(bg=self.colors["bg"])
        self.portfolio_canvas.configure(bg=self.colors["bg"])
        self.theme_button.configure(text="☀  Light mode" if self.dark else "☾  Dark mode")
        for tree in self.empty_labels:
            tree.tag_configure("even", background=self.colors["stripe"])
            tree.tag_configure("BUY", foreground=self.colors["buy"])
            tree.tag_configure("SELL", foreground=self.colors["sell"])
        # Existing dropdown popups are created lazily by Tk; update those already open once.
        def update_popups(widget):
            if isinstance(widget, ttk.Combobox):
                popup = str(widget) + ".popdown.f.l"
                if self.root.tk.call("winfo", "exists", popup):
                    self.root.tk.call(popup, "configure", "-background", self.colors["surface"],
                                      "-foreground", self.colors["ink"], "-selectbackground", self.colors["selection"],
                                      "-selectforeground", self.colors["ink"])
            for child in widget.winfo_children():
                update_popups(child)
        update_popups(self.root)

    def toggle_theme(self):
        self.dark = not self.dark
        self.apply_theme()
        try:
            self.settings_path.write_text(json.dumps({"dark": self.dark}))
        except OSError:
            pass  # Appearance still works if the project folder is read-only.

    def update_tolerance(self):
        self.tolerance_entry.configure(state="disabled" if self.running or self.variables["mode"].get() == "Exact" else "normal")

    def build(self):
        shell = ttk.Frame(self.root, padding=24)
        shell.pack(fill="both", expand=True)
        header = ttk.Frame(shell)
        header.pack(fill="x")
        title = ttk.Frame(header)
        title.pack(side="left")
        ttk.Label(title, text="Trade Planner", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title, text="P O R T F O L I O   S T R A T E G Y   /   SEARCH LAB", style="Muted.TLabel").pack(anchor="w", pady=(5, 14))
        self.theme_button = ttk.Button(header, text="Dark mode", command=self.toggle_theme)
        self.theme_button.pack(side="right", padx=(12, 0))
        right = ttk.Frame(header)
        right.pack(side="right")
        ttk.Combobox(right, textvariable=self.variables["example"], values=("Sell before buying", "Overshoot saves trades", "Tolerance shortcut", "Impossible after fees"), state="readonly", width=21).pack(side="left", padx=5)
        ttk.Button(right, text="Load example", command=self.load_example).pack(side="left", padx=5)
        ttk.Button(right, text="Clear", command=self.clear).pack(side="left")
        self.header_controls = right
        ttk.Label(shell, text="Fixed prices. Legal trades. The fewest fees.", style="Muted.TLabel").pack(anchor="w", pady=(0, 16))

        form_area = ttk.Frame(shell)
        form_area.pack(fill="x")
        canvas = self.portfolio_canvas = tk.Canvas(form_area, height=220, bg=self.colors["bg"], highlightthickness=0)
        scroll = ttk.Scrollbar(form_area, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="x", expand=True)
        self.form = ttk.Frame(canvas)
        window = canvas.create_window(0, 0, window=self.form, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        def fit_portfolios(event):
            canvas.configure(scrollregion=canvas.bbox("all"), height=min(250, max(140, event.height)))
        self.form.bind("<Configure>", fit_portfolios)
        self.form.columnconfigure(0, weight=1)
        self.form.columnconfigure(1, weight=1)
        for col, (kind, title, subtitle) in enumerate([
            ("current", "01   Current portfolio", "What you own now · prices in USD per share"),
            ("goal", "02   Goal portfolio", "Omitted stocks target zero · new symbols need a price")]):
            card = ttk.Frame(self.form, style="Card.TFrame", padding=16)
            card.grid(row=0, column=col, sticky="nsew", padx=(0, 8) if col == 0 else (8, 0))
            ttk.Label(card, text=title, style="Heading.TLabel").pack(anchor="w")
            ttk.Label(card, text=subtitle, style="CardMuted.TLabel").pack(anchor="w", pady=(5, 10))
            frame = ttk.Frame(card, style="Card.TFrame")
            frame.pack(fill="x")
            headers = ("Symbol", "Shares", "Price ($)", "Permissions") if kind == "current" else ("Symbol", "Target", "Price ($)")
            for i, label in enumerate(headers):
                ttk.Label(frame, text=label, style="CardMuted.TLabel").grid(row=0, column=i, sticky="w", padx=3)
                frame.columnconfigure(i, weight=1)
            setattr(self, kind + "_frame", frame)
            ttk.Button(card, text="+ Add stock", command=lambda k=kind: self.add_row(k)).pack(anchor="w", pady=(10, 0))
        settings = self.settings = ttk.Frame(shell, style="Card.TFrame", padding=14)
        settings.pack(fill="x", pady=(14, 0))
        for i, (key, label, values, width) in enumerate([
            ("cash", "Cash on hand ($)", None, 14), ("fee", "Fee per trade ($)", None, 12),
            ("mode", "Goal mode", ("Exact", "Tolerance"), 12), ("tolerance", "Tolerance (%)", None, 10),
            ("algorithm", "Search", ("A*", "BFS"), 8), ("limit", "State limit", None, 12)]):
            cell = ttk.Frame(settings, style="Card.TFrame")
            cell.grid(row=0, column=i, padx=(0, 16), sticky="w")
            ttk.Label(cell, text=label, style="CardMuted.TLabel").pack(anchor="w", pady=(0, 5))
            if values:
                widget = ttk.Combobox(cell, textvariable=self.variables[key], values=values, state="readonly", width=width)
            else:
                widget = ttk.Entry(cell, textvariable=self.variables[key], width=width)
            widget.pack(anchor="w")
            if key == "tolerance":
                self.tolerance_entry = widget
        ttk.Label(settings, text="LOTS  1 · 10 · 100 shares     |     Whole shares only     |     Cash and holdings stay ≥ 0", style="CardMuted.TLabel").grid(row=1, column=0, columnspan=6, sticky="w", pady=(12, 0))

        actions = ttk.Frame(shell)
        actions.pack(fill="x", pady=16)
        self.run_button = ttk.Button(actions, text="Find optimal plan  →", style="Primary.TButton", command=self.run)
        self.run_button.pack(side="left")
        self.compare_button = ttk.Button(actions, text="Compare BFS + A*", command=lambda: self.run(True))
        self.compare_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(actions, text="Stop search", command=self.cancel.set, state="disabled")
        self.stop_button.pack(side="left")
        self.export_button = ttk.Button(actions, text="Export plan CSV", command=self.export, state="disabled")
        self.export_button.pack(side="right")
        self.status = tk.StringVar(value="Ready to plan")
        ttk.Label(shell, textvariable=self.status, wraplength=1140, style="Accent.TLabel").pack(anchor="w", pady=(0, 10))
        self.summary = tk.StringVar(value="")
        self.metrics = {}
        metrics = ttk.Frame(shell)
        metrics.pack(fill="x", pady=(0, 12))
        for col, (key, title) in enumerate((("trades", "OPTIMAL TRADES"), ("fees", "TOTAL FEES"),
                                            ("cash", "ENDING CASH"), ("explored", "STATES EXPLORED"))):
            metrics.columnconfigure(col, weight=1, uniform="metric")
            card = ttk.Frame(metrics, style="Card.TFrame", padding=(16, 10))
            card.grid(row=0, column=col, sticky="ew", padx=(0, 8) if col < 3 else 0)
            ttk.Label(card, text=title, style="CardMuted.TLabel").pack(anchor="w")
            self.metrics[key] = tk.StringVar(value="—")
            ttk.Label(card, textvariable=self.metrics[key], style="Metric.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Label(shell, textvariable=self.summary, style="Muted.TLabel").pack(anchor="w", pady=(0, 8))
        self.tabs = ttk.Notebook(shell)
        self.tabs.pack(fill="both", expand=True)
        self.empty_labels = {}
        self.trade_table = self.table("Trade sequence", ("#", "Action", "Symbol", "Shares", "Price", "Value", "Fee", "Cash after"), (45, 75, 85, 75, 95, 110, 80, 120))
        self.compare_table = self.table("Search comparison", ("Algorithm", "Status", "Trades", "Fees", "Explored", "Generated", "Max frontier", "Time (s)"), (85, 95, 60, 90, 95, 95, 100, 95))
        self.holdings_table = self.table("Final holdings", ("Symbol", "Start", "Goal range", "Final", "Within goal"), (120, 120, 160, 120, 150))
        help_frame = ttk.Frame(self.tabs, padding=18)
        self.tabs.add(help_frame, text="How it works")
        text = ("THE SEARCH PROBLEM\n\n"
                "A state is a share count for each stock plus cash. Each action buys or sells 1, 10, or 100 shares.\n"
                "Every action costs one trade; a minimum-trade plan therefore has minimum total fees.\n\n"
                "BFS explores by trade count. A* prioritizes trades so far plus a lower bound on remaining trades.\n"
                "The heuristic solves each stock independently, temporarily ignoring cash and intermediate holdings.\n"
                "It includes overshoots: buying 100 and selling 1 can be cheaper than buying 99 in small lots.\n\n"
                "Tolerance uses inclusive integer bounds: ceil(target × (1 − p/100)) through floor(target × (1 + p/100)).\n"
                "A zero target stays zero. Exact mode ignores the tolerance field. Goal cash is unrestricted.\n\n"
                "Prices never change. Sale proceeds are reduced by the fee, even for tiny sales.\n"
                "State limits keep the desktop responsive. A stopped/limited search does not prove impossibility.\n"
                "See README.md for the heuristic proof, safe pruning and implementation details.")
        ttk.Label(help_frame, text=text, justify="left", wraplength=1060).pack(anchor="w")
        ttk.Label(shell, text="Educational planning model  •  No predictions or live market data  •  Money calculated in integer cents", style="Muted.TLabel").pack(anchor="w", pady=(12, 0))

    def table(self, title, columns, widths):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=7)
        for name, width in zip(columns, widths):
            tree.heading(name, text=name)
            tree.column(name, width=width, minwidth=45, anchor="e" if name in ("Shares", "Price", "Value", "Fee", "Cash after", "Fees", "Explored", "Generated", "Max frontier", "Time (s)") else "center")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        tree.tag_configure("even", background="#f0f5fc")
        empty_text = {
            "Trade sequence": "Your plan starts here\n\nSet your portfolios above, then select Find optimal plan.",
            "Search comparison": "Compare two paths to the same optimum\n\nRun Compare BFS + A* to see measured search performance.",
            "Final holdings": "A clear view of where you finish\n\nFinal quantities and accepted goal ranges will appear here.",
        }
        placeholder = ttk.Label(tree, text=empty_text[title], justify="center", anchor="center",
                                style="Placeholder.TLabel")
        placeholder.place(relx=.5, rely=.55, anchor="center")
        self.empty_labels[tree] = placeholder
        return tree

    def add_row(self, kind, data=None):
        if self.running:
            return
        data = data or {}
        frame = getattr(self, kind + "_frame")
        variables = {k: tk.StringVar(value=str(data.get(k, ""))) for k in ("symbol", "quantity", "price")}
        widgets = []
        for i, key in enumerate(variables):
            entry = ttk.Entry(frame, textvariable=variables[key], width=10)
            widgets.append(entry)
        if kind == "current":
            variables["permission"] = tk.StringVar(value="Sell only" if data.get("sell_only") else "Buy / sell")
            widgets.append(ttk.Combobox(frame, textvariable=variables["permission"], values=("Buy / sell", "Sell only"), width=11, state="readonly"))
        row = (variables, widgets)
        widgets.append(ttk.Button(frame, text="×", width=2, command=lambda: self.remove_row(kind, row)))
        self.rows[kind].append(row)
        self.layout_rows(kind)

    def layout_rows(self, kind):
        for r, (_, widgets) in enumerate(self.rows[kind], 1):
            for col, widget in enumerate(widgets):
                widget.grid(row=r, column=col, padx=3, pady=4, sticky="ew")

    def remove_row(self, kind, row):
        if self.running:
            return
        for widget in row[1]:
            widget.destroy()
        self.rows[kind].remove(row)
        self.layout_rows(kind)

    def clear(self):
        if self.running:
            return
        for kind in self.rows:
            for row in self.rows[kind][:]:
                self.remove_row(kind, row)
        self.variables["cash"].set("0.00")
        self.variables["fee"].set("5.00")
        self.variables["mode"].set("Exact")
        self.variables["tolerance"].set("5")
        self.reset_results()

    def reset_results(self):
        self.results = []
        for tree in (self.trade_table, self.compare_table, self.holdings_table):
            tree.delete(*tree.get_children())
            self.empty_labels[tree].place(relx=.5, rely=.55, anchor="center")
        self.empty_labels[self.trade_table].configure(text="Your plan starts here\n\nSet your portfolios above, then select Find optimal plan.")
        self.status.set("Ready · define your portfolio and goal, then find an optimal plan.")
        self.summary.set("Results will appear after a completed search.")
        for value in self.metrics.values():
            value.set("—")
        self.export_button.configure(state="disabled")

    def load_example(self):
        if self.running:
            return
        choice = self.variables["example"].get()
        self.clear()
        if choice == "Sell before buying":
            self.variables["cash"].set("100.00")
            self.add_row("current", dict(symbol="AAPL", quantity=12, price="180.00"))
            self.add_row("goal", dict(symbol="AAPL", quantity=2))
            self.add_row("goal", dict(symbol="MSFT", quantity=10, price="150.00"))
        elif choice == "Overshoot saves trades":
            self.variables["cash"].set("105.00")
            self.variables["fee"].set("1.00")
            self.add_row("goal", dict(symbol="DEMO", quantity=99, price="1.00"))
        elif choice == "Tolerance shortcut":
            self.variables["cash"].set("2000.00")
            self.variables["mode"].set("Tolerance")
            self.add_row("goal", dict(symbol="JNJ", quantity=99, price="10.00"))
        else:
            self.variables["cash"].set("180.00")
            self.add_row("goal", dict(symbol="AAPL", quantity=1, price="180.00"))

    def read_rows(self, kind):
        result = []
        for variables, _ in self.rows[kind]:
            row = {key: value.get() for key, value in variables.items()}
            row["sell_only"] = row.get("permission") == "Sell only"
            result.append(row)
        return result

    def set_busy(self, busy):
        self.running = busy
        def visit(widget):
            for child in widget.winfo_children():
                if isinstance(child, (ttk.Button, ttk.Entry, ttk.Combobox)):
                    child.configure(state="disabled" if busy else "readonly" if isinstance(child, ttk.Combobox) else "normal")
                visit(child)
        visit(self.form)
        visit(self.settings)
        visit(self.header_controls)
        self.run_button.configure(state="disabled" if busy else "normal")
        self.compare_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.update_tolerance()

    def run(self, compare=False):
        if self.running:
            return
        try:
            problem = build_problem(self.read_rows("current"), self.read_rows("goal"), self.variables["cash"].get(), self.variables["fee"].get(), self.variables["tolerance"].get() if self.variables["mode"].get() == "Tolerance" else "0")
            limit = int(self.variables["limit"].get())
            if not 1 <= limit <= 2_000_000:
                raise ValidationError("State limit must be a whole number from 1 to 2,000,000.")
        except (ValidationError, ValueError) as exc:
            self.status.set(f"Check your input: {exc}")
            return
        self.reset_results()
        self.problem = problem
        self.tabs.select(1 if compare else 0)
        self.cancel = threading.Event()
        self.set_busy(True)
        algorithms = ("A*", "BFS") if compare else (self.variables["algorithm"].get(),)
        self.status.set("Searching… using a snapshot of the portfolios above.")
        def worker():
            try:
                for algorithm in algorithms:
                    if self.cancel.is_set():
                        break
                    self.events.put(("status", f"Running {algorithm}…"))
                    result = search(problem, algorithm, cancel=self.cancel, max_states=limit,
                                    progress=lambda n, f, a=algorithm: self.events.put(("status", f"{a} · {n:,} states explored · peak frontier {f:,}")))
                    self.events.put(("result", result))
            except Exception as exc:
                self.events.put(("error", f"Search failed: {exc}"))
            finally:
                self.events.put(("done", None))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status" or kind == "error":
                    self.status.set(value)
                elif kind == "result":
                    self.results.append(value)
                    self.render_result(value)
                elif kind == "done":
                    self.set_busy(False)
                    optimal = next((r for r in self.results if r.status == "optimal"), None)
                    if optimal:
                        self.status.set(optimal.message + (" Comparison complete; see Search comparison for each outcome." if len(self.results) > 1 else ""))
                    elif self.results:
                        self.status.set(self.results[-1].message)
                    if self.cancel.is_set():
                        self.status.set("Search stopped. Any completed results remain available below.")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def render_result(self, result):
        valid = result.status == "optimal"
        self.empty_labels[self.compare_table].place_forget()
        self.compare_table.insert("", "end", values=(result.algorithm, result.status.title(), len(result.trades) if valid else "—", dollars(len(result.trades) * self.problem.fee) if valid else "—", f"{result.explored:,}", f"{result.generated:,}", f"{result.max_frontier:,}", f"{result.seconds:.4f}"))
        self.status.set(result.message)
        if not valid:
            if not any(r.status == "optimal" for r in self.results):
                self.summary.set(f"{result.status.title()}   ·   {result.explored:,} states explored   ·   {result.seconds:.3f}s")
            return
        # Keep the first completed optimal plan visible during comparison.
        if sum(r.status == "optimal" for r in self.results) > 1:
            return
        self.displayed = result
        for key, value in {"trades": str(len(result.trades)), "fees": dollars(len(result.trades) * self.problem.fee),
                           "cash": dollars(result.final.cash), "explored": f"{result.explored:,}"}.items():
            self.metrics[key].set(value)
        self.empty_labels[self.holdings_table].place_forget()
        if result.trades:
            self.empty_labels[self.trade_table].place_forget()
        else:
            self.empty_labels[self.trade_table].configure(text="Already at your goal\n\nNo trades or fees are needed.")
        self.summary.set(f"{result.algorithm} optimal plan   ·   Starting cash {dollars(self.problem.start.cash)}   ·   Search completed in {result.seconds * 1000:.2f} ms")
        for i, trade in enumerate(result.trades, 1):
            self.trade_table.insert("", "end", values=(i, trade.side, trade.stock.symbol, trade.shares, dollars(trade.stock.price), dollars(trade.value), dollars(trade.fee), dollars(trade.cash_after)), tags=(("even",) if i % 2 == 0 else ()) + (trade.side,))
        for stock, start, lo, hi, final in zip(self.problem.stocks, self.problem.start.holdings, self.problem.goal.lower, self.problem.goal.upper, result.final.holdings):
            self.holdings_table.insert("", "end", values=(stock.symbol, start, str(lo) if lo == hi else f"{lo}–{hi}", final, "Yes"))
        self.export_button.configure(state="normal")

    def export(self):
        path = filedialog.asksaveasfilename(title="Export trade plan", defaultextension=".csv", initialfile="trade-plan.csv", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("Trade", "Action", "Symbol", "Shares", "Price USD", "Value USD", "Fee USD", "Cash after USD"))
                for i, t in enumerate(self.displayed.trades, 1):
                    writer.writerow((i, t.side, t.stock.symbol, t.shares, dollars(t.stock.price)[1:].replace(",", ""), dollars(t.value)[1:].replace(",", ""), dollars(t.fee)[1:].replace(",", ""), dollars(t.cash_after)[1:].replace(",", "")))
            self.status.set(f"Plan exported to {path}")
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc))

    def close(self):
        self.cancel.set()
        self.root.destroy()


def main():
    root = tk.Tk()
    PlannerApp(root)
    root.mainloop()
