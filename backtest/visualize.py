import sqlite3
import json
import math
import statistics
from datetime import datetime, timezone, date
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib

matplotlib.use("TkAgg")
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.dates as mdates

# ===== 字型設定，避免中文變小框框 =====
rcParams["font.family"] = ["DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

# ======================
# 資料載入 & 統計計算
# ======================


def load_backtest_rows(db_path):
    """
    從 backtest_logs 把所有紀錄載入成 list[dict]，
    並依 fill_time_ms 排序。
    同時兼容舊版（沒有 action_type / exit_source 欄位）的 DB。
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # 先看 backtest_logs 有沒有新欄位
    cur.execute("PRAGMA table_info(backtest_logs)")
    cols_info = cur.fetchall()
    col_names = {c[1] for c in cols_info}

    has_action_type = "action_type" in col_names
    has_exit_source = "exit_source" in col_names

    if has_action_type and has_exit_source:
        cur.execute(
            """
            SELECT
                id,
                decision_time_ms,
                fill_time_ms,
                symbol,
                is_long,
                reduce_only,
                size_tier,
                should_trade,
                comment,
                equity,
                wallet_balance,
                prices_at_decision,
                prices_at_fill,
                positions_json,
                action_type,
                exit_source
            FROM backtest_logs
            ORDER BY fill_time_ms ASC
            """
        )
    else:
        # 舊版 DB 沒有 action_type / exit_source
        cur.execute(
            """
            SELECT
                id,
                decision_time_ms,
                fill_time_ms,
                symbol,
                is_long,
                reduce_only,
                size_tier,
                should_trade,
                comment,
                equity,
                wallet_balance,
                prices_at_decision,
                prices_at_fill,
                positions_json
            FROM backtest_logs
            ORDER BY fill_time_ms ASC
            """
        )

    rows = []
    for r in cur.fetchall():
        if has_action_type and has_exit_source:
            (
                _id,
                decision_ms,
                fill_ms,
                symbol,
                is_long,
                reduce_only,
                size_tier,
                should_trade,
                comment,
                equity,
                wallet_balance,
                prices_dec,
                prices_fill,
                positions_json,
                action_type,
                exit_source,
            ) = r
        else:
            (
                _id,
                decision_ms,
                fill_ms,
                symbol,
                is_long,
                reduce_only,
                size_tier,
                should_trade,
                comment,
                equity,
                wallet_balance,
                prices_dec,
                prices_fill,
                positions_json,
            ) = r
            action_type = None
            exit_source = None

        # 轉成 Python 型別
        fill_dt = datetime.fromtimestamp(fill_ms / 1000, tz=timezone.utc)
        decision_dt = datetime.fromtimestamp(decision_ms / 1000, tz=timezone.utc)

        row = {
            "id": _id,
            "decision_time_ms": decision_ms,
            "fill_time_ms": fill_ms,
            "decision_time": decision_dt,
            "fill_time": fill_dt,
            "symbol": symbol,
            "is_long": None if is_long is None else bool(is_long),
            "reduce_only": None if reduce_only is None else bool(reduce_only),
            "size_tier": size_tier,
            "should_trade": bool(should_trade) if should_trade is not None else False,
            "comment": comment or "",
            "equity": float(equity) if equity is not None else math.nan,
            "wallet_balance": (
                float(wallet_balance) if wallet_balance is not None else math.nan
            ),
            "prices_at_decision": json.loads(prices_dec) if prices_dec else {},
            "prices_at_fill": json.loads(prices_fill) if prices_fill else {},
            "positions_json": json.loads(positions_json) if positions_json else {},
            # 新欄位（舊 DB 會是 None）
            "action_type": action_type,
            "exit_source": exit_source,
        }
        rows.append(row)

    conn.close()
    return rows


def compute_stats(rows):
    """
    從 rows 計算：
    - start_equity, end_equity, total_return, max_drawdown
    - mean_daily_ret, std_daily_ret, sharpe_annual
    """
    if not rows:
        return None

    # equity series
    eq_series = [r["equity"] for r in rows if not math.isnan(r["equity"])]
    if not eq_series:
        return None

    start_equity = eq_series[0]
    end_equity = eq_series[-1]
    total_return = end_equity / start_equity - 1.0

    # Max drawdown (基於 equity 曲線)
    peak = eq_series[0]
    max_dd = 0.0
    for eq in eq_series:
        if eq > peak:
            peak = eq
        dd = eq / peak - 1.0
        if dd < max_dd:
            max_dd = dd

    # 日收益 (以 fill_time date 群組)
    by_day = {}
    for r in rows:
        eq = r["equity"]
        if math.isnan(eq):
            continue
        d = r["fill_time"].date()
        # 每天取最後一筆 equity
        by_day[d] = eq

    # 按日期排序
    days_sorted = sorted(by_day.keys())
    daily_returns = []
    for i in range(1, len(days_sorted)):
        d_prev, d_now = days_sorted[i - 1], days_sorted[i]
        eq_prev, eq_now = by_day[d_prev], by_day[d_now]
        if eq_prev > 0:
            daily_returns.append(eq_now / eq_prev - 1.0)

    if len(daily_returns) >= 2:
        mean_daily = statistics.mean(daily_returns)
        std_daily = statistics.stdev(daily_returns)
        sharpe_annual = (
            (mean_daily / std_daily * math.sqrt(365)) if std_daily > 0 else 0.0
        )
    else:
        mean_daily = std_daily = sharpe_annual = float("nan")

    # 數 entries / exits
    entries = 0
    exits = 0
    for r in rows:
        if not r["should_trade"]:
            continue
        if r["reduce_only"]:
            exits += 1
        else:
            entries += 1

    return {
        "start_equity": start_equity,
        "end_equity": end_equity,
        "total_return": total_return,
        "max_drawdown": max_dd,
        "entries": entries,
        "exits": exits,
        "mean_daily": mean_daily,
        "std_daily": std_daily,
        "sharpe_annual": sharpe_annual,
    }


# ======================
# Hover / Click 管理
# ======================


class HoverManager:
    def __init__(self, ax, line, rows, symbol, rows_compare=None):
        self.ax = ax  # 這裡會是 ax_ret
        self.line = line  # 收益率線 (line_ret)
        self.rows = rows  # DB1 rows
        self.rows_compare = rows_compare or []  # DB2 rows（可能是空）
        self.symbol = symbol  # 當前圖上的 symbol

        # 用 rows 的 fill_time 轉成 matplotlib float 時間
        self.xdata = np.array(mdates.date2num([r["fill_time"] for r in rows]))
        self.ydata = np.array(line.get_ydata())

        self.annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(20, 20),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="w", alpha=0.9),
            arrowprops=dict(arrowstyle="->"),
        )
        self.annot.set_visible(False)

        fig = line.figure
        self.cid_motion = fig.canvas.mpl_connect("motion_notify_event", self.on_move)
        self.cid_click = fig.canvas.mpl_connect("button_press_event", self.on_click)

    def _nearest_index(self, event):
        """
        只看 X 方向（時間軸）的距離：
        - 找和滑鼠 xdata 最接近的點
        - 再轉成 display coord，只比較水平距離
        """
        if event.xdata is None:
            return None

        if self.xdata is None or len(self.xdata) == 0:
            return None

        x = event.xdata  # float date number

        # 先在資料座標找最近的 x
        distances = np.abs(self.xdata - x)
        idx = int(np.argmin(distances))

        # 再看「水平像素距離」是否在 threshold 內
        x_disp_point, _ = self.ax.transData.transform(
            (self.xdata[idx], self.ydata[idx])
        )
        dx = x_disp_point - event.x
        dist_px = abs(dx)
        if dist_px >= 40:  # 太遠就不顯示
            return None

        return idx

    def _compute_pos_and_chop(self, row):
        """給一筆 row，回傳 (pos_qty, chop_flag, side_txt)"""
        positions = row.get("positions_json") or {}
        pos = positions.get(self.symbol) or {}

        pos_qty = float(pos.get("qty", 0.0) or 0.0)
        side_val = (pos.get("side") or "").upper()
        if pos_qty == 0:
            side_txt = "FLAT"
        else:
            if side_val == "LONG":
                side_txt = "LONG"
            elif side_val == "SHORT":
                side_txt = "SHORT"
            else:
                side_txt = "UNKNOWN"

        chop_flag = False

        # 先從 position 裡面找 flag
        for key in ("chop", "is_chop", "chop_enabled"):
            if key in pos:
                val = pos[key]
                if isinstance(val, bool):
                    chop_flag = val
                else:
                    s = str(val).strip().lower()
                    chop_flag = s in ("1", "true", "yes", "on")
                break

        # 沒找到就從 comment 裡猜
        if not chop_flag:
            comment_upper = (row.get("comment") or "").upper()
            if "CHOP" in comment_upper:
                chop_flag = True

        return pos_qty, chop_flag, side_txt

    def _find_nearest_row_in_compare(self, dt_db1):
        """在 rows_compare 裡找到 fill_time 最接近 dt_db1 的 row"""
        if not self.rows_compare:
            return None

        target_ts = dt_db1.timestamp()
        best = None
        best_diff = None
        for r2 in self.rows_compare:
            ts2 = r2["fill_time"].timestamp()
            diff = abs(ts2 - target_ts)
            if best is None or diff < best_diff:
                best = r2
                best_diff = diff
        return best

    def update_annot(self, idx, event):
        x_num = self.xdata[idx]
        y = self.ydata[idx]  # 累積報酬率 (%)
        row = self.rows[idx]

        dt = row["fill_time"]
        eq = row["equity"]
        wb = row.get("wallet_balance", math.nan)
        symbol = row.get("symbol") or "-"
        is_long = row.get("is_long")
        reduce_only = row.get("reduce_only")
        should_trade = row.get("should_trade", False)
        action_type = row.get("action_type")
        exit_source = row.get("exit_source")
        prompt = row.get("prompt") or ""

        # ---------- DB1 的 trade type ----------
        if should_trade:
            if reduce_only:
                trade_type = "EXIT"
            else:
                trade_type = "ENTRY"
        else:
            trade_type = "NO TRADE"

        if isinstance(action_type, str) and action_type:
            trade_type = action_type

        if trade_type == "EXIT" and exit_source:
            trade_type_display = f"EXIT ({exit_source})"
        else:
            trade_type_display = trade_type

        if is_long is None:
            dir_txt = "-"
        else:
            dir_txt = "LONG" if is_long else "SHORT"

        # ---------- DB1 的倉位 & chop ----------
        pos_qty1, chop1, side1 = self._compute_pos_and_chop(row)

        # ---------- DB2：找時間最接近的一筆 + trade / exit_source ----------
        pos_qty2 = None
        chop2 = None
        side2 = None
        trade_type2_display = None
        action_type2 = None
        exit_source2 = None

        row2 = self._find_nearest_row_in_compare(dt)
        if row2 is not None:
            pos_qty2, chop2, side2 = self._compute_pos_and_chop(row2)

            should_trade2 = row2.get("should_trade", False)
            reduce_only2 = row2.get("reduce_only")
            action_type2 = row2.get("action_type")
            exit_source2 = row2.get("exit_source")

            # 和 DB1 一樣的邏輯
            if should_trade2:
                if reduce_only2:
                    trade_type2 = "EXIT"
                else:
                    trade_type2 = "ENTRY"
            else:
                trade_type2 = "NO TRADE"

            if isinstance(action_type2, str) and action_type2:
                trade_type2 = action_type2

            if trade_type2 == "EXIT" and exit_source2:
                trade_type2_display = f"EXIT ({exit_source2})"
            else:
                trade_type2_display = trade_type2

        # ---------- Comment / Prompt 截斷 ----------
        comment = (row.get("comment") or "").replace("\n", " ")
        if len(comment) > 80:
            comment = comment[:80] + "..."

        prompt_short = prompt.replace("\n", " ")
        if len(prompt_short) > 80:
            prompt_short = prompt_short[:80] + "..."

        # ---------- 組合 tooltip 文字 ----------
        text_lines = [
            f"{dt.strftime('%Y-%m-%d %H:%M UTC')}",
            f"Equity      : {eq:,.2f}",
            (f"Wallet      : {wb:,.2f}" if not math.isnan(wb) else "Wallet      : NaN"),
            f"CumRet(DB1) : {y:.2f}%",
            f"Symbol      : {symbol}",
            f"Type[DB1]   : {trade_type_display} ({dir_txt})",
            f"SizeTier    : {row.get('size_tier')}",
            f"ShouldTrade : {should_trade}  ReduceOnly : {reduce_only}",
            f"Action[DB1] : {action_type if action_type is not None else 'None'}",
            f"ExitSrc[DB1]: {exit_source if exit_source is not None else 'None'}",
            f"Pos[DB1]    : qty={pos_qty1:.4f}  side={side1}  Chop={'ON' if chop1 else 'OFF'}",
        ]

        # ⭐ 這裡加上 DB2 的 trade / exit_source / 倉位資訊
        if row2 is not None:
            text_lines.append(
                f"Type[DB2]   : {trade_type2_display if trade_type2_display is not None else 'None'}"
            )
            text_lines.append(
                f"Action[DB2] : {action_type2 if action_type2 is not None else 'None'}"
            )
            text_lines.append(
                f"ExitSrc[DB2]: {exit_source2 if exit_source2 is not None else 'None'}"
            )
            text_lines.append(
                f"Pos[DB2]    : qty={pos_qty2:.4f}  side={side2}  Chop={'ON' if chop2 else 'OFF'}"
            )

        text_lines.append(f"Comment     : {comment}")
        if prompt_short:
            text_lines.append(f"Prompt      : {prompt_short}")

        self.annot.xy = (x_num, y)
        self.annot.set_text("\n".join(text_lines))
        self.annot.get_bbox_patch().set_alpha(0.9)

    def on_move(self, event):
        # 只在這個 axes（ax_ret）上時才處理
        if event.inaxes != self.ax:
            if self.annot.get_visible():
                self.annot.set_visible(False)
                event.canvas.draw_idle()
            return

        idx = self._nearest_index(event)
        if idx is None:
            if self.annot.get_visible():
                self.annot.set_visible(False)
                event.canvas.draw_idle()
            return

        self.update_annot(idx, event)
        self.annot.set_visible(True)
        event.canvas.draw_idle()

    def on_click(self, event):
        """
        點某個時間附近的垂直線上時，跳出完整數據視窗（DB1 的 row，盡量把欄位都列出來）。
        """
        if event.inaxes != self.ax:
            return

        idx = self._nearest_index(event)
        if idx is None:
            return

        row = self.rows[idx]
        dt = row["fill_time"]
        eq = row["equity"]
        wb = row.get("wallet_balance", math.nan)
        symbol = row.get("symbol") or "-"
        is_long = row.get("is_long")
        reduce_only = row.get("reduce_only")
        should_trade = row.get("should_trade", False)
        size_tier = row.get("size_tier")
        prices_fill = row.get("prices_at_fill") or {}
        prices_dec = row.get("prices_at_decision") or {}
        positions = row.get("positions_json") or {}
        action_type = row.get("action_type")
        exit_source = row.get("exit_source")
        prompt = row.get("prompt") or ""
        comment = row.get("comment") or ""

        # 舊邏輯
        if should_trade:
            if reduce_only:
                trade_type = "EXIT"
            else:
                trade_type = "ENTRY"
        else:
            trade_type = "NO TRADE"

        # DB 有 action_type 時優先使用
        if isinstance(action_type, str) and action_type:
            trade_type = action_type

        if is_long is None:
            dir_txt = "-"
        else:
            dir_txt = "LONG" if is_long else "SHORT"

        # EXIT 類型加上來源
        if trade_type == "EXIT" and exit_source:
            trade_type_line = f"{trade_type} (exit_source={exit_source})"
        else:
            trade_type_line = trade_type

        txt_lines = [
            f"Time           : {dt.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"Equity         : {eq:,.2f}",
            (
                f"Wallet Balance : {wb:,.2f}"
                if not math.isnan(wb)
                else "Wallet Balance : NaN"
            ),
            f"Symbol         : {symbol}",
            f"Trade Type     : {trade_type_line}",
            f"Direction      : {dir_txt}",
            f"Reduce Only    : {reduce_only}",
            f"Should Trade   : {should_trade}",
            f"Size Tier      : {size_tier}",
            f"Action Type    : {action_type if action_type is not None else 'None'}",
            f"Exit Source    : {exit_source if exit_source is not None else 'None'}",
            "",
            "Prices at decision:",
            json.dumps(prices_dec, indent=2),
            "",
            "Prices at fill:",
            json.dumps(prices_fill, indent=2),
            "",
            "Positions JSON:",
            json.dumps(positions, indent=2),
            "",
            "Prompt:",
            prompt,
            "",
            "Comment:",
            comment,
        ]
        messagebox.showinfo("Point Detail", "\n".join(txt_lines))


# ======================
# Tkinter GUI
# ======================


class BacktestViewerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Backtest Viewer")
        self.geometry("1100x700")

        # 主 DB
        self.rows = []
        self.stats = None

        # ⭐ 新增：記住原始 X 範圍（全資料）
        self.orig_xlim = None

        # ⭐ 新增：記住 DB 路徑，才能 refresh
        self.db1_path = None
        self.db2_path = None

        # 比較用 DB ⭐
        self.rows_compare = []
        self.stats_compare = None

        self.line = None
        self.hover_mgr = None
        self.ax_ret = None  # 右側 Y 軸（報酬率用）

        self.symbols = []  # 可用 symbol 列表
        self.symbol_var = None  # 目前選擇的 symbol (StringVar)
        self.om_symbol = None  # OptionMenu control

        # ⭐ 新增：控制背景要用哪個 DB 的多空資訊
        #   可選 "DB1" / "DB2" / "OFF"
        self.bg_db_var = tk.StringVar(value="DB1")

        self._build_ui()

    def _build_ui(self):
        # Top control bar
        top_frame = tk.Frame(self)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)

        btn_open = tk.Button(top_frame, text="Open DB…", command=self.on_open_db)
        btn_open.pack(side=tk.LEFT)

        # ⭐ 新增：第二個 DB（比較用）
        btn_open2 = tk.Button(top_frame, text="Open DB 2…", command=self.on_open_db2)
        btn_open2.pack(side=tk.LEFT, padx=5)

        # ⭐ 新增：Refresh 按鈕
        btn_refresh = tk.Button(top_frame, text="Refresh", command=self.on_refresh)
        btn_refresh.pack(side=tk.LEFT, padx=5)

        self.lbl_db = tk.Label(top_frame, text="DB1: No DB loaded", anchor="w")
        self.lbl_db.pack(side=tk.LEFT, padx=10)

        self.lbl_db2 = tk.Label(top_frame, text="DB2: None", anchor="w")
        self.lbl_db2.pack(side=tk.LEFT, padx=10)

        # Symbol selector
        lbl_sym = tk.Label(top_frame, text="Symbol:")
        lbl_sym.pack(side=tk.LEFT, padx=5)

        self.symbol_var = tk.StringVar(value="(symbol)")
        self.om_symbol = tk.OptionMenu(top_frame, self.symbol_var, "(symbol)")
        self.om_symbol.pack(side=tk.LEFT, padx=5)

        # 當 symbol_var 改變時，重畫圖
        self.symbol_var.trace_add("write", self.on_symbol_change)

        # ⭐ 新增：背景來源切換（DB1 / DB2 / OFF）
        lbl_bg = tk.Label(top_frame, text="BG from:")
        lbl_bg.pack(side=tk.LEFT, padx=5)

        om_bg = tk.OptionMenu(top_frame, self.bg_db_var, "DB1", "DB2", "OFF")
        om_bg.pack(side=tk.LEFT, padx=5)

        # 只要背景來源改變就重畫
        self.bg_db_var.trace_add("write", lambda *args: self.update_plot())

        # Stats frame
        stats_frame = tk.Frame(self)
        stats_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)

        self.lbl_return = tk.Label(stats_frame, text="Return: -")
        self.lbl_return.pack(side=tk.LEFT, padx=10)

        self.lbl_dd = tk.Label(stats_frame, text="Max DD: -")
        self.lbl_dd.pack(side=tk.LEFT, padx=10)

        self.lbl_sharpe = tk.Label(stats_frame, text="Sharpe: -")
        self.lbl_sharpe.pack(side=tk.LEFT, padx=10)

        self.lbl_trades = tk.Label(stats_frame, text="Trades: -")
        self.lbl_trades.pack(side=tk.LEFT, padx=10)

        # Figure frame
        fig_frame = tk.Frame(self)
        fig_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8, 5), dpi=100)
        # 主軸：左 Y 軸（價格）
        self.ax = self.fig.add_subplot(111)
        # 右 Y 軸：累積報酬率 (%)
        self.ax_ret = self.ax.twinx()

        self.ax.set_title("Price + Position & Return")
        self.ax.set_xlabel("Time (UTC)")
        self.ax.set_ylabel("Price")
        self.ax_ret.set_ylabel("Cumulative Return (%)")

        self.canvas = FigureCanvasTkAgg(self.fig, master=fig_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, fig_frame)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)

        # ⭐ 滾輪縮放事件（保留）
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

        # ⭐ 用鍵盤左右方向鍵平移（不再用滑鼠拖曳）
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press_pan)

    def on_open_db(self):
        path = filedialog.askopenfilename(
            title="Select backtest SQLite DB",
            filetypes=[("SQLite DB", "*.sqlite3 *.db"), ("All Files", "*.*")],
        )
        if not path:
            return

        try:
            rows = load_backtest_rows(path)
            if not rows:
                messagebox.showwarning("Empty", "backtest_logs is empty or not found.")
                return
            stats = compute_stats(rows)
            if stats is None:
                messagebox.showwarning("Error", "Failed to compute stats.")
                return

            self.rows = rows
            self.stats = stats
            self.db1_path = path  # ⭐ 記住路徑
            self.lbl_db.config(text=f"DB1: {path}")

            # 從 DB 自動抓出所有出現過的 symbol
            symbols = set()
            for r in rows:
                if r["symbol"]:
                    symbols.add(r["symbol"])
                for sym in (r["prices_at_fill"] or {}).keys():
                    symbols.add(sym)
                for sym in (r["positions_json"] or {}).keys():
                    symbols.add(sym)

            self.symbols = sorted(symbols)
            self._update_symbol_menu()

            self.update_stats_labels()
            self.update_plot()

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def on_open_db2(self):
        """
        ⭐ 新功能：載入第二個 DB，並在同一張圖上畫它的累積報酬率線。
        """
        path = filedialog.askopenfilename(
            title="Select second backtest SQLite DB",
            filetypes=[("SQLite DB", "*.sqlite3 *.db"), ("All Files", "*.*")],
        )
        if not path:
            return

        try:
            rows2 = load_backtest_rows(path)
            if not rows2:
                messagebox.showwarning("Empty", "backtest_logs is empty or not found.")
                return
            stats2 = compute_stats(rows2)
            if stats2 is None:
                messagebox.showwarning("Error", "Failed to compute stats for DB2.")
                return

            self.rows_compare = rows2
            self.stats_compare = stats2
            self.db2_path = path  # ⭐ 記住路徑
            self.lbl_db2.config(text=f"DB2: {path}")

            # 不動主 DB 的 symbol / stats，只重畫圖，把 DB2 的報酬加上去
            self.update_plot()

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def on_refresh(self):
        """
        ⭐ Refresh：重新從目前的 DB1 / DB2 路徑讀資料，重算統計 & 重畫圖。
        """
        try:
            # 重新載入 DB1
            if self.db1_path:
                rows = load_backtest_rows(self.db1_path)
                if rows:
                    stats = compute_stats(rows)
                    if stats is not None:
                        self.rows = rows
                        self.stats = stats

            # 重新載入 DB2（如果有）
            if self.db2_path:
                rows2 = load_backtest_rows(self.db2_path)
                if rows2:
                    stats2 = compute_stats(rows2)
                    if stats2 is not None:
                        self.rows_compare = rows2
                        self.stats_compare = stats2

            # 更新統計 + 圖
            if self.stats is not None:
                self.update_stats_labels()
            self.update_plot()

        except Exception as e:
            messagebox.showerror("Refresh Error", str(e))

    def _update_symbol_menu(self):
        """
        根據 self.symbols 更新上方的 OptionMenu。
        """
        menu = self.om_symbol["menu"]
        menu.delete(0, "end")

        if not self.symbols:
            # 沒有 symbol，就顯示 placeholder
            self.symbol_var.set("(symbol)")
            menu.add_command(
                label="(symbol)",
                command=lambda value="(symbol)": self.symbol_var.set(value),
            )
            return

        # 有 symbol，填入選項
        for sym in self.symbols:
            menu.add_command(
                label=sym, command=lambda value=sym: self.symbol_var.set(value)
            )

        # 預設選第一個
        if self.symbol_var.get() not in self.symbols:
            self.symbol_var.set(self.symbols[0])

    def on_symbol_change(self, *args):
        """
        當選擇的 symbol 改變時呼叫，重畫圖。
        """
        # 只要有載入 rows，就重畫；沒載入就忽略
        if self.rows:
            self.update_plot()

    def update_stats_labels(self):
        s = self.stats
        if s is None:
            return

        total_ret_pct = s["total_return"] * 100
        max_dd_pct = s["max_drawdown"] * 100
        sharpe = s["sharpe_annual"]
        entries = s["entries"]
        exits = s["exits"]

        self.lbl_return.config(
            text=f"Total Return: {total_ret_pct:+.2f}% "
            f"(Start {s['start_equity']:.2f} → End {s['end_equity']:.2f})"
        )
        self.lbl_dd.config(text=f"Max Drawdown: {max_dd_pct:.2f}%")
        if math.isnan(sharpe):
            sharpe_txt = "Sharpe: N/A"
        else:
            sharpe_txt = f"Sharpe (annual): {sharpe:.3f}"
        self.lbl_sharpe.config(text=sharpe_txt)
        self.lbl_trades.config(text=f"Entries: {entries}  Exits: {exits}")

    def _on_scroll(self, event):
        """
        用滑鼠滾輪縮放：
        - 在圖上滾輪時，以滑鼠位置為中心「水平」放大/縮小（只動 X 軸）
        - 滾輪向上：放大 (zoom in)
        - 滾輪向下：縮小 (zoom out)
        - 縮到比全資料還大時，自動回到顯示全部（置中）
        """
        # 只在主價格圖或右側報酬軸上時才處理
        if event.inaxes not in (self.ax, self.ax_ret):
            return

        # 必須要有原始範圍（update_plot 畫過才會有）
        if self.orig_xlim is None:
            return

        cur_xlim = self.ax.get_xlim()
        if cur_xlim[0] == cur_xlim[1]:
            return

        # 滾輪縮放倍率
        base_scale = 1.2
        if event.button == "up":  # 滾輪往上 → 放大
            scale_factor = 1.0 / base_scale
        elif event.button == "down":  # 滾輪往下 → 縮小
            scale_factor = base_scale
        else:
            return

        orig_left, orig_right = self.orig_xlim
        orig_range = orig_right - orig_left

        xdata = event.xdata
        if xdata is None:
            # 如果拿不到，就用當前視窗中心
            xdata = 0.5 * (cur_xlim[0] + cur_xlim[1])

        # 目前視窗大小
        x_range = cur_xlim[1] - cur_xlim[0]
        new_x_range = x_range * scale_factor

        # 👉 若縮放後的範圍 >= 原始全資料範圍 → 直接回到顯示全部
        if new_x_range >= orig_range:
            new_left, new_right = orig_left, orig_right
        else:
            # 以滑鼠位置為中心縮放
            relx = (xdata - cur_xlim[0]) / x_range  # 滑鼠在視窗中的相對位置 (0~1)

            new_left = xdata - new_x_range * relx
            new_right = xdata + new_x_range * (1.0 - relx)

            # 限制不要超出原始資料太多：稍微 clamp 一下
            # 讓邊界不會跑到超誇張的位置
            margin = orig_range * 0.1  # 給一點額外空間
            min_left = orig_left - margin
            max_right = orig_right + margin

            if new_left < min_left:
                shift = min_left - new_left
                new_left += shift
                new_right += shift
            if new_right > max_right:
                shift = new_right - max_right
                new_left -= shift
                new_right -= shift

        # ✅ 只動 X 軸，Y 軸完全不改，避免價格線跑出畫面
        self.ax.set_xlim(new_left, new_right)
        self.ax_ret.set_xlim(new_left, new_right)

        self.fig.canvas.draw_idle()

    def _on_key_press_pan(self, event):
        """
        用鍵盤左右方向鍵平移 X 軸：
        - 左鍵：往左看（時間往過去移）
        - 右鍵：往右看（時間往未來移）
        """
        if self.orig_xlim is None:
            return

        # Matplotlib 的 key：'left', 'right', 'up', 'down', ...
        if event.key not in ("left", "right"):
            return

        cur_left, cur_right = self.ax.get_xlim()
        span = cur_right - cur_left
        if span <= 0:
            return

        # 每次平移的距離：現在視窗寬度的 20%
        step = span * 0.2
        if event.key == "left":
            new_left = cur_left - step
            new_right = cur_right - step
        else:  # 'right'
            new_left = cur_left + step
            new_right = cur_right + step

        # 限制不要跑太出原始資料（跟滾輪縮放用的邏輯一致）
        orig_left, orig_right = self.orig_xlim
        orig_range = orig_right - orig_left
        margin = orig_range * 0.1  # 多保留一點緩衝，可改成 0.0~0.2

        min_left = orig_left - margin
        max_right = orig_right + margin

        if new_left < min_left:
            shift = min_left - new_left
            new_left += shift
            new_right += shift
        if new_right > max_right:
            shift = new_right - max_right
            new_left -= shift
            new_right -= shift

        self.ax.set_xlim(new_left, new_right)
        self.ax_ret.set_xlim(new_left, new_right)
        self.fig.canvas.draw_idle()

    def update_plot(self):
        # 清掉左右兩個 y 軸
        self.ax.clear()
        self.ax_ret.clear()

        # 目前選擇的 symbol
        selected = self.symbol_var.get()
        if not selected or selected == "(symbol)":
            # 嘗試自動選第一個
            if self.symbols:
                selected = self.symbols[0]
                self.symbol_var.set(selected)
            else:
                self.canvas.draw()
                return

        self.ax.set_title(f"{selected} Price + Position & Return")
        self.ax.set_xlabel("Time (UTC)")
        self.ax.set_ylabel(f"{selected} Price")
        self.ax_ret.set_ylabel("Cumulative Return (%)")

        if not self.rows:
            self.canvas.draw()
            return

        times = []
        prices = []
        equities = []
        cum_returns = []
        pos_notionals = []
        sides = []  # "FLAT", "LONG", "SHORT"

        start_equity = None

        for r in self.rows:
            t = r["fill_time"]
            eq = r["equity"]
            prices_map = r.get("prices_at_fill") or {}
            price = prices_map.get(selected, float("nan"))

            times.append(t)
            prices.append(price)
            equities.append(eq if not math.isnan(eq) else math.nan)

            # 找第一筆非 NaN equity 當作基準
            if start_equity is None and not math.isnan(eq):
                start_equity = eq

            if start_equity is not None and not math.isnan(eq):
                cum = (eq / start_equity - 1.0) * 100.0
            else:
                cum = float("nan")
            cum_returns.append(cum)

            # 只看「這個 symbol」的持倉大小
            pos_dict = r.get("positions_json") or {}
            p = pos_dict.get(selected)

            if p is not None:
                qty = p.get("qty", 0.0)
                side_value = (p.get("side") or "").upper()  # "LONG" / "SHORT"
            else:
                qty = 0.0
                side_value = "FLAT"

            if abs(qty) > 0 and not math.isnan(price):
                notional = abs(qty) * price
            else:
                notional = 0.0

            pos_notionals.append(notional)
            if abs(qty) > 0:
                if side_value == "LONG":
                    sides.append("LONG")
                elif side_value == "SHORT":
                    sides.append("SHORT")
                else:
                    sides.append("FLAT")
            else:
                sides.append("FLAT")

        # 如果價格全部 NaN 就別畫
        if all(math.isnan(px) for px in prices):
            self.canvas.draw()
            return

        # ---- 背景顏色：依照選擇的 DB 的持倉名目大小 & LONG/SHORT ----
        bg_src = self.bg_db_var.get()
        times_bg = []
        pos_bg = []
        sides_bg = []

        if bg_src == "DB1":
            # 直接用剛剛算好的 DB1 陣列
            times_bg = times
            pos_bg = pos_notionals
            sides_bg = sides

        elif bg_src == "DB2" and self.rows_compare:
            # 重新從 DB2 算一份背景資訊
            start_equity2 = None  # 這裡其實不需要，用 price 算 notional 即可
            for r in self.rows_compare:
                t2 = r["fill_time"]
                prices_map2 = r.get("prices_at_fill") or {}
                price2 = prices_map2.get(selected, float("nan"))

                pos_dict2 = r.get("positions_json") or {}
                p2 = pos_dict2.get(selected)

                if p2 is not None:
                    qty2 = p2.get("qty", 0.0)
                    side_value2 = (p2.get("side") or "").upper()
                else:
                    qty2 = 0.0
                    side_value2 = "FLAT"

                if abs(qty2) > 0 and not math.isnan(price2):
                    notional2 = abs(qty2) * price2
                else:
                    notional2 = 0.0

                times_bg.append(t2)
                pos_bg.append(notional2)

                if abs(qty2) > 0:
                    if side_value2 == "LONG":
                        sides_bg.append("LONG")
                    elif side_value2 == "SHORT":
                        sides_bg.append("SHORT")
                    else:
                        sides_bg.append("FLAT")
                else:
                    sides_bg.append("FLAT")

        # OFF 或沒有可用資料時就不畫背景
        if times_bg and pos_bg and sides_bg:
            max_pos = max(pos_bg) if pos_bg else 0.0
            if max_pos > 0:
                norm_intensity = [p / max_pos for p in pos_bg]
            else:
                norm_intensity = [0.0 for _ in pos_bg]

            for i in range(len(times_bg) - 1):
                sz_norm = norm_intensity[i]
                if sz_norm <= 0.0:
                    continue

                side = sides_bg[i]
                if side == "LONG":
                    color = "tab:green"
                elif side == "SHORT":
                    color = "tab:red"
                else:
                    continue  # FLAT 不上色

                alpha = 0.05 + 0.25 * sz_norm  # 0.05 ~ 0.30
                self.ax.axvspan(
                    times_bg[i],
                    times_bg[i + 1],
                    facecolor=color,
                    alpha=alpha,
                    zorder=0,
                )

        # ---- 左軸：價格折線 ----
        (line_price,) = self.ax.plot(
            times,
            prices,
            linestyle="-",
            marker="o",
            markersize=3,
            color="black",
            label=f"{selected} Price",
            zorder=3,
        )

        # ---- 右軸：累積報酬率 (%) ----
        (line_ret,) = self.ax_ret.plot(
            times,
            cum_returns,
            linestyle="-",
            marker="o",  # ⭐ 加一點點
            markersize=3,
            color="tab:orange",
            label="Cumulative Return (DB1)",
            zorder=4,
        )

        # ⭐ 如果有第二個 DB，畫第二條報酬線
        line_ret2 = None
        if self.rows_compare:
            times2 = []
            cum_returns2 = []
            start_equity2 = None

            for r in self.rows_compare:
                t2 = r["fill_time"]
                eq2 = r["equity"]
                times2.append(t2)

                if start_equity2 is None and not math.isnan(eq2):
                    start_equity2 = eq2

                if start_equity2 is not None and not math.isnan(eq2):
                    cum2 = (eq2 / start_equity2 - 1.0) * 100.0
                else:
                    cum2 = float("nan")
                cum_returns2.append(cum2)

            (line_ret2,) = self.ax_ret.plot(
                times2,
                cum_returns2,
                linestyle="--",
                marker="",
                color="tab:blue",
                label="Cumulative Return (DB2)",
                zorder=3,
            )

        # X 軸時間格式
        self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
        self.fig.autofmt_xdate()

        # ⭐ Hover 綁在「右側收益率軸 self.ax_ret」上，並同時帶入 DB2 的 rows_compare
        self.hover_mgr = HoverManager(
            self.ax_ret,
            line_ret,
            self.rows,
            selected,
            self.rows_compare,
        )

        # 合併 legend（左 + 右）
        lines = [line_price, line_ret]
        labels = [l.get_label() for l in lines]
        if line_ret2 is not None:
            lines.append(line_ret2)
            labels.append(line_ret2.get_label())
        self.ax.legend(lines, labels, loc="upper left")

        self.ax.grid(True, alpha=0.3)

        # ⭐ 設定「原始 X 範圍」＝全部資料的時間區間，給滾輪縮放用
        # times 是 datetime 陣列，把它轉成 Matplotlib 的數值座標
        try:
            times_num = mdates.date2num(times)
            if len(times_num) > 0:
                xmin, xmax = float(np.nanmin(times_num)), float(np.nanmax(times_num))
                if xmin == xmax:
                    # 如果只有一個點，給一點寬度，避免 0 範圍
                    xmin -= 0.5
                    xmax += 0.5
                self.orig_xlim = (xmin, xmax)
                # 每次重畫就先回到顯示全部
                self.ax.set_xlim(self.orig_xlim)
                self.ax_ret.set_xlim(self.orig_xlim)
        except Exception:
            # 防呆：有問題就不要設 orig_xlim
            pass

        self.canvas.draw()


if __name__ == "__main__":
    app = BacktestViewerApp()
    app.mainloop()
