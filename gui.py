"""Class Project — one window, whole pipeline. Worker threads never touch Tk; they post to a queue."""
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import pandas as pd
from picker import data, market, pipeline as PL, llm as L

DATA_DIR = Path(__file__).resolve().parent / 'data'

BG = '#0c1421'; PANEL = '#142235'; PANEL2 = '#1a2d45'; FG = '#e8eff9'; MUTED = '#96abc4'; GREEN = '#62e0b1'
RED = '#f07178'; AMBER = '#e6b450'; BLUE = '#6cb6ff'
FONT = 'Helvetica'


def pct(v): return '—' if v != v else f'{v:.2%}'


class App:
    def __init__(self, root):
        self.root = root
        self.prices = self.news = None
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.running = False
        self.history = []
        self.result = None
        root.title('Class Project · Stock Picker + Trade Planner')
        root.geometry('1380x960'); root.minsize(1180, 800); root.configure(bg=BG)
        self.style()
        self.build()
        self.dl = None
        root.report_callback_exception = lambda et, ev, tb: (__import__('traceback').print_exception(et, ev, tb), messagebox.showerror('Unexpected error', f'{et.__name__}: {ev}'))
        self.try_autoload()
        root.after(60, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)

    # ------------------------------------------------------------ widgets
    def style(self):
        s = ttk.Style(); s.theme_use('clam')
        s.configure('Treeview', background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=26, borderwidth=0, font=(FONT, 11))
        s.configure('Treeview.Heading', background='#21344d', foreground=FG, font=(FONT, 10, 'bold'), relief='flat')
        s.map('Treeview', background=[('selected', '#286254')])
        s.configure('TNotebook', background=BG, borderwidth=0)
        s.configure('TNotebook.Tab', background=PANEL, foreground=MUTED, padding=(16, 8), font=(FONT, 11, 'bold'), borderwidth=0)
        s.map('TNotebook.Tab', background=[('selected', PANEL2)], foreground=[('selected', GREEN)])
        s.configure('TFrame', background=BG)

    def label(self, parent, text, size=11, color=FG, bold=False):
        return tk.Label(parent, text=text, bg=parent['bg'], fg=color, font=(FONT, size, 'bold' if bold else 'normal'), anchor='w', justify='left')

    def button(self, parent, text, cmd, color=GREEN):
        return tk.Button(parent, text=text, command=cmd, bg=color, fg='#10251f', activebackground=color, font=(FONT, 11, 'bold'),
                         relief='flat', padx=12, pady=6, highlightthickness=0, bd=0)

    def field(self, parent, key, title, value, width=9):
        box = tk.Frame(parent, bg=BG); box.pack(side='left', padx=(0, 12))
        self.label(box, title.upper(), 8, MUTED).pack(anchor='w')
        e = tk.Entry(box, width=width, bg=PANEL, fg=FG, insertbackground=FG, relief='flat', font=(FONT, 12), highlightthickness=0)
        e.insert(0, value); e.pack(ipady=5, pady=3); self.inputs[key] = e
        return e

    def table(self, parent, cols, widths, height=10, anchors=None):
        frame = tk.Frame(parent, bg=BG)
        t = ttk.Treeview(frame, columns=[c[0] for c in cols], show='headings', height=height)
        for i, (k, title) in enumerate(cols):
            t.heading(k, text=title); t.column(k, width=widths[i], anchor=(anchors or {}).get(k, 'center'), stretch=True)
        sb = ttk.Scrollbar(frame, orient='vertical', command=t.yview); t.configure(yscrollcommand=sb.set)
        t.pack(side='left', fill='both', expand=True); sb.pack(side='right', fill='y')
        t.tag_configure('buy', foreground=GREEN); t.tag_configure('sell', foreground=AMBER); t.tag_configure('pick', foreground=GREEN)
        return frame, t

    def text(self, parent, height=6, fg=FG, size=11):
        t = tk.Text(parent, height=height, bg=PANEL, fg=fg, relief='flat', font=(FONT, size), wrap='word', padx=12, pady=10,
                    insertbackground=FG, highlightthickness=0)
        return t

    def set_text(self, t, s):
        t.configure(state='normal'); t.delete('1.0', 'end'); t.insert('1.0', s); t.configure(state='disabled')

    def build(self):
        r = self.root; self.inputs = {}
        top = tk.Frame(r, bg=BG); top.pack(fill='x', padx=24, pady=(14, 4))
        self.label(top, '◈  CLASS PROJECT', 22, GREEN, True).pack(side='left')
        self.label(top, 'STOCK PICKER   /   predict  →  read the news  →  allocate  →  plan trades  →  explain', 10, MUTED).pack(side='right')

        row = tk.Frame(r, bg=PANEL); row.pack(fill='x', padx=24, pady=4)
        self.button(row, 'Load price history…', self.load_prices).pack(side='left', padx=(12, 6), pady=10)
        self.button(row, 'Load news…', self.load_news).pack(side='left', padx=6)
        self.button(row, 'Download real data…', self.download_dialog, BLUE).pack(side='left', padx=6)
        info = tk.Frame(row, bg=PANEL); info.pack(side='left', padx=14, fill='x', expand=True)
        self.price_info = self.label(info, 'Prices: not loaded  (CSV: date, symbol, close, volume)', 10, MUTED); self.price_info.pack(anchor='w')
        self.news_info = self.label(info, 'News: not loaded  (CSV: date, symbol, headline)', 10, MUTED); self.news_info.pack(anchor='w')
        for w in (self.price_info, self.news_info): w.configure(bg=PANEL)

        f1 = tk.Frame(r, bg=BG); f1.pack(fill='x', padx=24, pady=(8, 0))
        self.field(f1, 'val', 'Validation starts', '2023-01-01', 12)
        self.field(f1, 'test', 'Test starts', '2024-01-01', 12)
        self.field(f1, 'layers', 'Hidden layers', '32,16', 9)
        self.field(f1, 'lr', 'Learning rate', '0.001', 8)
        self.field(f1, 'epochs', 'Epochs', '40', 6)
        self.field(f1, 'trees', 'Trees', '100', 6)
        self.field(f1, 'depth', 'Depth', '8', 5)
        f2 = tk.Frame(r, bg=BG); f2.pack(fill='x', padx=24, pady=(2, 0))
        self.field(f2, 'weight', 'Sentiment weight', '0.5', 8)
        self.field(f2, 'topn', 'Stocks to pick', '5', 6)
        self.field(f2, 'cash', 'Cash ($)', '10000', 9)
        self.field(f2, 'fee', 'Fee per trade ($)', '5', 7)
        self.field(f2, 'days', 'News window (days)', '30', 7)
        self.field(f2, 'hold', 'Current holdings (optional)', '', 20)
        self.field(f2, 'tol', 'Goal tolerance %', '0', 6)

        f3 = tk.Frame(r, bg=BG); f3.pack(fill='x', padx=24, pady=(4, 0))
        self.use_llm = tk.BooleanVar(value=True)
        tk.Checkbutton(f3, text='Use LLM (local Phi-3 model)', variable=self.use_llm, command=self.llm_state, bg=BG, fg=FG,
                       selectcolor=PANEL, activebackground=BG, activeforeground=FG, font=(FONT, 12, 'bold'), highlightthickness=0).pack(side='left')
        self.label(f3, '  MODEL', 8, MUTED).pack(side='left')
        self.model = tk.Entry(f3, width=34, bg=PANEL, fg=FG, insertbackground=FG, relief='flat', font=(FONT, 11), highlightthickness=0)
        self.model.insert(0, L.local_model_name()); self.model.pack(side='left', ipady=4, padx=6)
        self.llm_status = self.label(f3, '', 10, MUTED); self.llm_status.pack(side='left', padx=8)
        self.stop = self.button(f3, 'Stop', self.stop_run, AMBER); self.stop.pack(side='right'); self.stop.config(state='disabled')
        self.runbtn = self.button(f3, 'Run whole pipeline  ▶', self.run); self.runbtn.pack(side='right', padx=8)
        self.llm_state()

        self.status = self.label(r, 'Click “Download real data…” (or load your own CSVs), then run.', 10, GREEN)
        self.status.pack(anchor='w', padx=24, pady=(8, 4))

        nb = ttk.Notebook(r); nb.pack(fill='both', expand=True, padx=24, pady=(0, 10)); self.nb = nb
        # 1 data & split
        t1 = tk.Frame(nb, bg=BG); nb.add(t1, text='1  Data · Split · Normalize')
        self.label(t1, 'Chronological split (rows purged so every 20-session label window closes before the next boundary)', 10, MUTED).pack(anchor='w', padx=8, pady=(10, 2))
        fr, self.t_split = self.table(t1, [('set', 'SET'), ('from', 'FROM'), ('to', 'TO'), ('rows', 'ROWS'), ('note', 'NOTE')], [100, 120, 120, 100, 520], 4)
        fr.pack(fill='x', padx=8)
        self.label(t1, 'Normalization: mean / std computed on TRAIN only, applied to all three sets', 10, MUTED).pack(anchor='w', padx=8, pady=(12, 2))
        fr, self.t_norm = self.table(t1, [('feat', 'FEATURE'), ('mean', 'TRAIN MEAN (raw)'), ('std', 'TRAIN STD (raw)')], [200, 200, 200], 6)
        fr.pack(fill='x', padx=8)
        fr, self.t_proof = self.table(t1, [('set', 'SET (after scaling)'), ('mean', 'MAX |FEATURE MEAN|'), ('std', 'AVG FEATURE STD'), ('rows', 'ROWS')], [200, 200, 200, 120], 3)
        fr.pack(fill='x', padx=8, pady=(8, 0))
        self.proof_note = self.label(t1, '', 10, MUTED); self.proof_note.pack(anchor='w', padx=8, pady=6)
        # 2 training
        t2 = tk.Frame(nb, bg=BG); nb.add(t2, text='2  Network training')
        self.canvas = tk.Canvas(t2, bg=PANEL, highlightthickness=0, height=330); self.canvas.pack(fill='both', expand=True, padx=8, pady=(10, 4))
        self.canvas.bind('<Configure>', lambda e: self.draw_loss())
        self.train_note = self.label(t2, 'Loss = MSE on standardized returns (1.0 means no better than predicting the training mean).', 10, MUTED)
        self.train_note.pack(anchor='w', padx=8, pady=4)
        # 3 comparison
        t3 = tk.Frame(nb, bg=BG); nb.add(t3, text='3  Model comparison (test set)')
        cols = [('m', 'MODEL'), ('rmse', 'RMSE'), ('mae', 'MAE'), ('dir', 'DIRECTION ACC'), ('sp', 'RANK CORR (per date)'), ('top', 'TOP-N AVG 20-SESSION RETURN')]
        fr, self.t_cmp = self.table(t3, cols, [250, 110, 110, 150, 190, 260], 6, {'m': 'w'}); fr.pack(fill='x', padx=8, pady=(14, 6))
        self.cmp_note = self.text(t3, 6, MUTED, 11); self.cmp_note.pack(fill='x', padx=8, pady=6)
        # 4 predictions + sentiment
        t4 = tk.Frame(nb, bg=BG); nb.add(t4, text='4  Predictions · Sentiment · Ranking')
        cols = [('rank', '#'), ('sym', 'SYMBOL'), ('price', 'PRICE'), ('pred', 'PREDICTED RETURN'), ('sent', 'SENTIMENT'), ('nh', 'HEADLINES'),
                ('fin', 'FINAL SCORE'), ('src', 'SENTIMENT SOURCE'), ('pick', 'PICKED')]
        fr, self.t_pred = self.table(t4, cols, [40, 90, 90, 150, 110, 90, 110, 200, 80], 12); fr.pack(fill='x', padx=8, pady=(12, 4))
        self.t_pred.bind('<<TreeviewSelect>>', self.show_reason)
        self.reason = self.text(t4, 8, FG, 11); self.reason.pack(fill='both', expand=True, padx=8, pady=6)
        self.set_text(self.reason, 'Select a stock to see the one-line reason and the headlines that were scored.')
        # 5 portfolio + trades
        t5 = tk.Frame(nb, bg=BG); nb.add(t5, text='5  Goal portfolio · Trade plan')
        self.goal_head = self.label(t5, 'GOAL PORTFOLIO', 11, GREEN, True); self.goal_head.pack(anchor='w', padx=8, pady=(10, 2))
        cols = [('sym', 'SYMBOL'), ('price', 'PRICE'), ('shares', 'GOAL SHARES'), ('cost', 'COST'), ('w', 'WEIGHT OF CASH')]
        fr, self.t_goal = self.table(t5, cols, [120, 120, 140, 140, 140], 5); fr.pack(fill='x', padx=8)
        self.trade_head = self.label(t5, 'TRADE SEQUENCE (Assignment 1 planner, A*)', 11, GREEN, True); self.trade_head.pack(anchor='w', padx=8, pady=(10, 2))
        cols = [('n', '#'), ('side', 'SIDE'), ('sym', 'SYMBOL'), ('qty', 'SHARES'), ('val', 'TRADE VALUE'), ('fee', 'FEE'), ('cash', 'CASH AFTER')]
        fr, self.t_trades = self.table(t5, cols, [50, 90, 110, 100, 140, 90, 150], 9); fr.pack(fill='both', expand=True, padx=8)
        self.plan_note = self.label(t5, '', 11, FG); self.plan_note.pack(anchor='w', padx=8, pady=6)
        # 6 explanation
        t6 = tk.Frame(nb, bg=BG); nb.add(t6, text='6  Explanation')
        self.expl_head = self.label(t6, 'Explanation', 11, GREEN, True); self.expl_head.pack(anchor='w', padx=8, pady=(10, 2))
        cols = tk.Frame(t6, bg=BG); cols.pack(fill='both', expand=True, padx=8, pady=4)
        left = tk.Frame(cols, bg=BG); left.pack(side='left', fill='both', expand=True, padx=(0, 6))
        right = tk.Frame(cols, bg=BG); right.pack(side='left', fill='both', expand=True, padx=(6, 0))
        self.label(left, 'WRITTEN BY THE LANGUAGE MODEL', 9, MUTED).pack(anchor='w')
        self.expl = self.text(left, 12, FG, 12); self.expl.pack(fill='both', expand=True)
        self.label(right, 'RAW PROMPT (every number comes from code)', 9, MUTED).pack(anchor='w')
        self.prompt = self.text(right, 12, MUTED, 10); self.prompt.pack(fill='both', expand=True)
        self.check = self.label(t6, '', 10, GREEN); self.check.pack(anchor='w', padx=8, pady=6)

    # ------------------------------------------------------------ data
    def llm_state(self):
        if self.use_llm.get():
            msg = 'runs on this machine, no API key; first run downloads it. For speed on CPU try Qwen/Qwen2.5-1.5B-Instruct'
        else:
            msg = 'LLM off: keyword sentiment + template explanation (no model, no network)'
        self.llm_status.config(text=msg)

    def after_prices(self):
        d = self.prices.date.sort_values().unique()
        for k, frac in (('val', .6), ('test', .8)):
            self.inputs[k].delete(0, 'end'); self.inputs[k].insert(0, str(d[int(len(d) * frac)])[:10])
        self.price_info.config(text='Prices: ' + data.price_info(self.prices), fg=FG)

    def load_prices(self):
        if self.running: return
        p = filedialog.askopenfilename(title='Price history CSV', filetypes=[('CSV', '*.csv')])
        if not p: return
        try: self.prices = data.load_prices(p); self.after_prices(); self.status.config(text='Prices loaded.')
        except Exception as e: messagebox.showerror('Invalid price file', str(e))

    def load_news(self):
        if self.running: return
        p = filedialog.askopenfilename(title='News CSV', filetypes=[('CSV', '*.csv')])
        if not p: return
        try: self.news = data.load_news(p); self.news_info.config(text='News: ' + data.news_info(self.news), fg=FG); self.status.config(text='News loaded.')
        except Exception as e: messagebox.showerror('Invalid news file', str(e))

    def try_autoload(self):
        """Re-use the last download so the app opens ready to run."""
        pp, npth = DATA_DIR / 'prices.csv', DATA_DIR / 'news.csv'
        try:
            if pp.exists():
                self.prices = data.load_prices(pp); self.after_prices()
                if npth.exists(): self.news = data.load_news(npth); self.news_info.config(text='News: ' + data.news_info(self.news), fg=FG)
                self.status.config(text=f'Loaded saved data from {DATA_DIR.name}/ (last close {self.prices.date.max():%Y-%m-%d}). Download again for fresh prices and headlines.')
        except Exception as e:
            self.status.config(text=f'Could not reuse saved data ({e}).')

    def download_dialog(self):
        if self.running or getattr(self, 'dl', None): return
        w = tk.Toplevel(self.root); w.title('Download real data'); w.configure(bg=BG); w.geometry(f'660x470+{self.root.winfo_rootx() + 260}+{self.root.winfo_rooty() + 140}'); w.transient(self.root)
        self.label(w, 'Download real market data', 15, GREEN, True).pack(anchor='w', padx=18, pady=(14, 2))
        self.label(w, 'Daily prices + volume (adjusted) and the latest Yahoo Finance headlines, via yfinance. Needs internet.', 10, MUTED).pack(anchor='w', padx=18)
        w.winfo_children()[-1].config(wraplength=620)
        self.label(w, 'TICKERS (space or comma separated, 6–60)', 8, MUTED).pack(anchor='w', padx=18, pady=(12, 2))
        t = tk.Text(w, height=5, bg=PANEL, fg=FG, insertbackground=FG, relief='flat', font=(FONT, 12), wrap='word', highlightthickness=0, padx=8, pady=6)
        t.insert('1.0', market.DEFAULT_TICKERS); t.pack(fill='x', padx=18)
        row = tk.Frame(w, bg=BG); row.pack(fill='x', padx=18, pady=10)
        self.label(row, 'YEARS OF HISTORY  ', 8, MUTED).pack(side='left')
        yrs = tk.Entry(row, width=4, bg=PANEL, fg=FG, insertbackground=FG, relief='flat', font=(FONT, 12), highlightthickness=0); yrs.insert(0, '5'); yrs.pack(side='left', ipady=4)
        self.label(w, 'Headlines: Yahoo only serves the most recent few dozen per stock, so news informs today\'s ranking only; the network trains on prices.', 9, MUTED).pack(anchor='w', padx=18)
        w.winfo_children()[-1].config(wraplength=620)
        st = self.label(w, '', 10, FG); st.config(wraplength=620); st.pack(anchor='w', padx=18, pady=10)
        b = self.button(w, 'Download', None); b.pack(anchor='w', padx=18)
        self.dl = dict(win=w, status=st, button=b)

        def go():
            try:
                tickers = market.parse_tickers(t.get('1.0', 'end')); y = float(yrs.get())
                if not 6 <= len(tickers) <= 60 or not 1 <= y <= 15: raise ValueError()
            except ValueError: return messagebox.showerror('Check settings', 'Use 6–60 tickers and 1–15 years.', parent=w)
            b.config(state='disabled'); st.config(text='Starting…')

            def worker():
                try:
                    res = market.download(tickers, y, DATA_DIR, progress=lambda i, n, sym: self.events.put(('dl_progress', (i, n, sym))))
                    self.events.put(('dl_done', res))
                except Exception as e: self.events.put(('dl_error', str(e)))
            threading.Thread(target=worker, daemon=True).start()
        b.config(command=go)

        def closed(): self.dl = None; w.destroy()
        w.protocol('WM_DELETE_WINDOW', closed); self.dl_close = closed

    # ------------------------------------------------------------ run
    def config(self):
        g = lambda k: self.inputs[k].get().strip()
        try:
            return PL.Config(val_start=g('val'), test_start=g('test'), layers=g('layers'), lr=float(g('lr')), epochs=int(g('epochs')),
                             trees=int(g('trees')), depth=int(g('depth')), sent_weight=float(g('weight')), top_n=int(g('topn')),
                             cash=float(g('cash')), fee=float(g('fee')), news_days=int(g('days')), holdings=g('hold'),
                             tolerance=float(g('tol') or 0), backend='local' if self.use_llm.get() else 'offline')
        except ValueError:
            raise ValueError('Check numeric fields: epochs, trees, depth, picks and days are integers; the rest are numbers.')

    def run(self):
        if self.running: return
        if self.prices is None: return messagebox.showinfo('Load data', 'Download real data (or load a price CSV) first.')
        try:
            c = self.config(); pd.Timestamp(c.val_start); pd.Timestamp(c.test_start); PL.validate(c)
        except Exception as e: return messagebox.showerror('Check settings', str(e))
        import os
        if self.model.get().strip(): os.environ['LOCAL_LLM_MODEL'] = self.model.get().strip()
        self.err_shown = False
        self.running = True; self.cancel.clear(); self.history = []; self.result = None; self.best = None
        self.runbtn.config(state='disabled'); self.stop.config(state='normal')
        for t in (self.t_split, self.t_norm, self.t_proof, self.t_cmp, self.t_pred, self.t_goal, self.t_trades): t.delete(*t.get_children())
        self.draw_loss(); self.nb.select(1)
        self.status.config(text='Running… building features, training the network.')
        prices, news = self.prices.copy(), self.news

        def worker():
            try:
                out = PL.run(prices, news, c, emit=lambda s, p: self.events.put((s, p)), cancel=self.cancel)
                self.events.put(('done', out))
            except InterruptedError: self.events.put(('cancelled', None))
            except Exception as e: self.events.put(('error', str(e)))
        threading.Thread(target=worker, daemon=True).start()

    def stop_run(self): self.cancel.set(); self.status.config(text='Stopping after the current step (a batch of headlines can take a minute)…')

    def finish(self):
        self.running = False; self.runbtn.config(state='normal'); self.stop.config(state='disabled')

    def poll(self):
        redraw = False
        try:
            while True:
                kind, p = self.events.get_nowait()
                try:
                    if kind == 'epoch':
                        self.history.append(p); redraw = True
                        self.status.config(text=f'Training… epoch {p[0]}  train {p[1]:.3f}  val {p[2]:.3f}')
                    else: self.handle(kind, p)
                except Exception:
                    self.display_error(kind)
        except queue.Empty: pass
        if redraw: self.draw_loss()
        self.root.after(50, self.poll)

    def display_error(self, stage):
        import traceback
        tb = traceback.format_exc(); print(tb)
        self.status.config(text=f'Display error while showing "{stage}" (the run continues). Details were printed to the terminal.', fg=RED)
        if not getattr(self, 'err_shown', False):
            self.err_shown = True
            messagebox.showerror('Display error', f'Stage "{stage}":\n\n' + tb[-900:])

    # ------------------------------------------------------------ stage display
    def handle(self, kind, p):
        if kind == 'split': self.show_split(p)
        elif kind == 'norm': self.show_norm(p)
        elif kind == 'trained':
            self.train_note.config(text=f'Best validation loss at epoch {p["best_epoch"]} (that checkpoint is used).  Loss = MSE on standardized returns; 1.0 = no better than the training mean.')
            self.status.config(text='Evaluating on the test set, scoring news…'); self.draw_loss(p['best_epoch'])
        elif kind == 'compare': self.show_compare(p)
        elif kind == 'dl_progress':
            if getattr(self, 'dl', None): self.dl['status'].config(text=f'Downloading {p[2]}  ({p[0]}/{p[1]})…')
        elif kind == 'dl_error':
            if getattr(self, 'dl', None): self.dl['status'].config(text=p, fg=RED); self.dl['button'].config(state='normal')
        elif kind == 'dl_done':
            pp, npth, rep = p
            try:
                self.prices = data.load_prices(pp); self.news = data.load_news(npth); self.after_prices()
                self.news_info.config(text='News: ' + data.news_info(self.news), fg=FG)
                msg = f'Downloaded {len(rep["ok"])} stocks, {rep["rows"]:,} price rows (last close {rep["last"]}), {rep["headlines"]} headlines.'
                if rep['failed']: msg += '  Skipped: ' + ', '.join(rep['failed'])
                self.status.config(text=msg + '  Ready to run.')
            except Exception as e: messagebox.showerror('Downloaded data invalid', str(e))
            if getattr(self, 'dl', None): self.dl_close()
        elif kind == 'llm_loading': self.status.config(text=f'Loading local model {p} (first run downloads several GB; this can take minutes). The table below already shows the network\'s predictions.')
        elif kind == 'predicted': self.show_predicted(p)
        elif kind == 'sent_progress': self.sent_progress(p)
        elif kind == 'llm_loaded': self.status.config(text=f'Model ready: {p}. Scoring headlines in batches…')
        elif kind == 'news_end': self.news_end = p
        elif kind == 'plan': self.show_plan(p)
        elif kind == 'explain_start': self.explain_start(p)
        elif kind == 'explain': self.show_explain(p)
        elif kind == 'planning': self.status.config(text='Planning trades (A* search)…')
        elif kind == 'explaining': self.status.config(text='Writing the explanation' + (' with the local model (can take a minute or more on CPU)…' if p == 'local' else '…'))
        elif kind == 'ranked': self.show_ranked(p)
        elif kind == 'done': self.show_done(p); self.finish()
        elif kind == 'cancelled': self.status.config(text='Cancelled.'); self.finish()
        elif kind == 'error': self.status.config(text='Failed.'); self.finish(); messagebox.showerror('Run failed', p)

    def show_split(self, s):
        for name, d, note in [('Train', s['train'], 'fit weights'), ('Validation', s['val'], 'pick the best epoch'), ('Test', s['test'], 'touched only for the comparison table')]:
            self.t_split.insert('', 'end', values=(name, f'{d.date.min():%Y-%m-%d}', f'{d.date.max():%Y-%m-%d}', f'{len(d):,}', note))

    def show_norm(self, n):
        for f in n['mean'].index: self.t_norm.insert('', 'end', values=(f, f'{n["mean"][f]:.5f}', f'{n["std"][f]:.5f}'))
        for name, m, sd, rows in n['proof']: self.t_proof.insert('', 'end', values=(name, f'{m:.4f}', f'{sd:.4f}', f'{rows:,}'))
        self.proof_note.config(text='Train rows scale to mean 0 / std 1 by construction. Validation and test do not: their statistics differ, which is expected and proves no future information was used.')

    def show_compare(self, rows):
        for name, m, _ in rows:
            self.t_cmp.insert('', 'end', values=(name, '—' if m['rmse'] != m['rmse'] else f'{m["rmse"]:.4f}', '—' if m['mae'] != m['mae'] else f'{m["mae"]:.4f}',
                                                 f'{m["direction"]:.1%}', '—' if m['spearman'] != m['spearman'] else f'{m["spearman"]:+.3f}', pct(m['top_n'])))
        mk = next(m['market'] for n, m, _ in rows if m['market'] == m['market'])
        reg = {n: m for n, m, _ in rows if m['rmse'] == m['rmse'] and not n.startswith('Baseline')}
        best = min(reg, key=lambda k: reg[k]['rmse'])
        rk = max(((n, m['spearman']) for n, m, _ in rows if m['spearman'] == m['spearman']), key=lambda x: x[1])
        nn = reg['Neural network']; fr = reg['Forest (regressor)']
        verdict = ('The network beat the forest on RMSE.' if nn['rmse'] < fr['rmse'] else 'The forest regressor beat the network on RMSE; on tabular data of this size that is common.')
        self.set_text(self.cmp_note,
            f'Lowest RMSE among real models: {best}. Best per-date rank correlation: {rk[0]} ({rk[1]:+.3f}). {verdict}\n'
            f'Reference: the average stock returned {mk:.2%} over 20 sessions on the test set, so the Top-N column is only meaningful relative to that.\n'
            'The A2 classifier gives no return estimate, so RMSE/MAE do not apply; it is ranked by P(up). One test split is weak evidence either way.')

    def show_predicted(self, df):
        """Predictions appear as soon as the network has produced them, before any news is read."""
        self.t_pred.delete(*self.t_pred.get_children())
        self.nb.select(3)
        for i, row in enumerate(df.itertuples(), 1):
            self.t_pred.insert('', 'end', iid=row.symbol, values=('·', row.symbol, f'{row.close:,.2f}', f'{row.pred:+.2%}', '…', '', '', 'waiting', ''))
        self.status.config(text='Network predictions ready. Now scoring news sentiment for the shortlist…')
        self.sent_t0 = __import__('time').time()

    def sent_progress(self, p):
        i, n, sym, res = p
        vals = list(self.t_pred.item(sym, 'values')); vals[4] = f'{res["score"]:+.2f}'; vals[5] = len(res['headlines']); vals[7] = res['source']
        self.t_pred.item(sym, values=vals)
        el = __import__('time').time() - getattr(self, 'sent_t0', 0)
        self.status.config(text=f'Scoring sentiment… {i}/{n} shortlisted stocks done ({el:.0f}s elapsed' + (f', about {el / i * (n - i):.0f}s left' if i < n else '') + ')')

    def show_ranked(self, r):
        self.ranked = r.set_index('symbol')
        self.t_pred.delete(*self.t_pred.get_children())
        for i, row in enumerate(r.itertuples(), 1):
            c = bool(row.cand)
            self.t_pred.insert('', 'end', iid=row.symbol, values=(i, row.symbol, f'{row.close:,.2f}', f'{row.pred:+.2%}',
                               f'{row.sent:+.2f}' if c else '—', row.n_head if c else '—', f'{row.final:+.2f}' if c else '—', row.source, ''))

    def show_reason(self, _=None):
        sel = self.t_pred.selection()
        if not sel or not hasattr(self, 'ranked'): return
        sym = sel[0]; row = self.ranked.loc[sym]
        from picker.llm import recent_headlines
        heads = recent_headlines(self.news, sym, getattr(self, 'news_end', pd.Timestamp.max), int(self.inputs['days'].get())) if (self.news is not None and row.source != 'not scored') else []
        self.set_text(self.reason, f'{sym}   sentiment {row.sent:+.2f}   ({row.source})\nReason: {row.reason}\n\nHeadlines scored:\n' + ('\n'.join('  • ' + h for h in heads) or '  (none in the news window)'))

    def show_plan(self, d):
        """Goal portfolio + trades appear as soon as the planner finishes, before the explanation is written."""
        plan, as_of = d['plan'], d['as_of']; goal = plan['goal']
        for r in goal.itertuples():
            vals = list(self.t_pred.item(r.symbol, 'values')); vals[-1] = f'✔ {int(r.shares)} sh'; self.t_pred.item(r.symbol, values=vals, tags=('pick',))
            self.t_goal.insert('', 'end', values=(r.symbol, f'{r.close:,.2f}', int(r.shares), f'{r.cost:,.2f}', f'{r.cost / self.cash_total():.1%}'))
        self.goal_head.config(text=f'GOAL PORTFOLIO   as of {as_of:%Y-%m-%d}   •   budget used {plan["budget"]:,.2f} (after fee reserve)   •   invested {goal.cost.sum():,.2f}')
        fee = float(self.inputs['fee'].get()); trades = plan['trades']
        for i, t in enumerate(trades, 1):
            self.t_trades.insert('', 'end', values=(i, t.side, t.stock.symbol, t.shares, f'{t.value / 100:,.2f}', f'{t.fee / 100:,.2f}', f'{t.cash_after / 100:,.2f}'), tags=(t.side.lower(),))
        if plan['status'] == 'optimal':
            self.plan_note.config(fg=GREEN, text=f'{len(trades)} trades (optimal, minimum count)   •   total fees ${len(trades) * fee:,.2f}   •   final cash ${(trades[-1].cash_after / 100 if trades else float(self.inputs["cash"].get())):,.2f}   •   planner attempts: {plan["attempts"]}')
        else:
            self.plan_note.config(fg=RED, text=f'Planner status: {plan["status"].upper()} after {plan["attempts"]} attempts — {plan["message"]}  Try fewer picks, more cash, or a goal tolerance %.')
        self.t_pred.selection_set(goal.symbol.iloc[0]); self.show_reason()
        self.nb.select(4)

    def explain_start(self, d):
        """Show the prompt and a template summary immediately; the model's paragraph replaces it when ready."""
        self.set_text(self.prompt, d['prompt'])
        if d['backend'] == 'local':
            self.expl_head.config(text='Explanation   —   the local model is writing it (can take a few minutes on CPU); template summary shown meanwhile')
            self.set_text(self.expl, 'Writing with the local model…\n\nTemplate summary (computed by code):\n' + d['template'])
        else:
            self.expl_head.config(text='Explanation   —   source: offline template (LLM off)')
            self.set_text(self.expl, d['template'])
        self.check.config(fg=MUTED, text='')

    def show_explain(self, e, o=None):
        self.expl_head.config(text=f'Explanation   —   source: {e["source"]}')
        self.set_text(self.expl, e['text']); self.set_text(self.prompt, e['prompt'])
        if e['source'] == 'local':
            self.check.config(fg=AMBER if e['unsupported'] else GREEN,
                              text=('Check: numbers in the response that are NOT in the prompt: ' + ', '.join(e['unsupported'])) if e['unsupported']
                              else 'Check passed: every number in the response also appears in the prompt.')
        else: self.check.config(fg=MUTED, text='Template text from code (no LLM call), so no numbers can be invented.')

    def show_done(self, o):
        self.result = o
        self.status.config(text='Complete.  ' + {'local': 'The local model read the headlines.', 'offline': 'LLM off: keyword sentiment, template explanation.'}[o['llm_mode']] + ('  ' + o['llm_note'] if o['llm_note'] else ''))

    def cash_total(self): return float(self.inputs['cash'].get())

    # ------------------------------------------------------------ loss plot
    def draw_loss(self, best=None):
        if best is not None: self.best = best
        best = getattr(self, 'best', None)
        c = self.canvas; c.delete('all'); w, h = c.winfo_width(), c.winfo_height()
        if w < 50: return
        l, r, t, b = 60, w - 150, 20, h - 40
        c.create_rectangle(l, t, r, b, outline='#2a4260')
        if not self.history:
            c.create_text((l + r) / 2, (t + b) / 2, text='Loss curves appear here while the network trains', fill=MUTED, font=(FONT, 12)); return
        n = max(len(self.history), 2)
        ys = [v for _, a, bb in self.history for v in (a, bb)]
        lo, hi = min(ys), max(ys); span = (hi - lo) or 1
        X = lambda e: l + (e - 1) / (n - 1) * (r - l)
        Y = lambda v: b - (v - lo) / span * (b - t)
        for name, idx, col in (('train', 1, BLUE), ('validation', 2, GREEN)):
            pts = [(X(e), Y(row[idx])) for e, row in zip(range(1, len(self.history) + 1), self.history)]
            if len(pts) > 1: c.create_line(*[v for p in pts for v in p], fill=col, width=2)
        for k in range(5):
            v = lo + span * k / 4; c.create_text(l - 8, Y(v), text=f'{v:.3f}', fill=MUTED, font=(FONT, 9), anchor='e')
        c.create_text((l + r) / 2, h - 12, text=f'epoch (1 – {len(self.history)})', fill=MUTED, font=(FONT, 10))
        c.create_line(r + 20, 40, r + 50, 40, fill=BLUE, width=3); c.create_text(r + 56, 40, text='train', fill=FG, anchor='w', font=(FONT, 11))
        c.create_line(r + 20, 62, r + 50, 62, fill=GREEN, width=3); c.create_text(r + 56, 62, text='validation', fill=FG, anchor='w', font=(FONT, 11))
        if best and best <= len(self.history):
            c.create_line(X(best), t, X(best), b, fill=AMBER, dash=(4, 3)); c.create_text(X(best), t + 8, text=f'best epoch {best}', fill=AMBER, font=(FONT, 10), anchor='w')

    def close(self): self.cancel.set(); self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk(); App(root); root.mainloop()
