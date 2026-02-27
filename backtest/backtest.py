import time
import math
import json
import requests
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta, timezone
from tqdm import tqdm
import os
from pathlib import Path
import sqlite3

# =========================
# Config
# =========================

FAPI_BASE = "https://fapi.binance.com"
TRACE_SYMBOL = "BTCUSDT"


# 回測時間（UTC）
BACKTEST_START = datetime(2024, 1, 1, tzinfo=timezone.utc)
BACKTEST_END = datetime(2024, 7, 1, tzinfo=timezone.utc)

INITIAL_EQUITY = 10_000.0  # 初始 USDT

LEVERAGE = 10.0
MAX_MARGIN_PER_SYMBOL = 0.07  # 7% equity cap
MAX_MARGIN_PER_DIRECTION = 0.25  # 25% equity cap

LLM_BACKEND = "ollama"  # or "openai"
# LLM_BACKEND = "openai"

# LLM 設定（你可以改成你現在用的 qwen3:30b-a3b-thinking-2507-q8_0）
# OLLAMA_MODEL = "qwen3:4b-thinking"
OLLAMA_MODEL = "qwen3:4b-thinking"
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"  # 依你實際環境調整

OPENAI_MODEL = "o4-mini"  # 你想用的 OpenAI 模型
OPENAI_API_BASE = "https://api.openai.com/v1"  # 通常不用改

# =========================
# Utilities
# =========================

BASE_DIR = Path(__file__).resolve().parent  # .../BINANCE_TRADER/backtest
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 每次執行用當下時間當檔名，例如 backtest_20251114_123045.sqlite3
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
CACHE_DB_PATH = DATA_DIR / "klines_cache.sqlite3"
DB_PATH = OUTPUT_DIR / f"backtest_{RUN_ID}.sqlite3"

# interval 對應的毫秒數，用來算預期 bar 數量
INTERVAL_MS = {
    "3m": 3 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}

# 每幾分鐘做一次決策（以 3m K 線為 driver）
# 建議設成 3 的倍數，例如 3 / 6 / 15 / 30 / 60 ...
DECISION_INTERVAL_MINUTES = 60  # 60 = 每小時一次，15 = 每 15 分鐘一次

# WARMUP：一開始先給指標一些時間收斂，不下單
WARMUP_DAYS = 7  # 一開始先跳過 7 天


def to_millis(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fmt_float(x: float) -> str:
    if math.isnan(x):
        return "NaN"
    ax = abs(x)
    if ax >= 1000:
        return f"{x:.3f}"
    elif ax >= 1:
        return f"{x:.6f}"
    else:
        return f"{x:.6f}"


def fmt_vec(v: List[float]) -> str:
    return "[" + ", ".join(fmt_float(x) for x in v) + "]"


def safe_parse_json(raw: str) -> dict:
    raw = raw.strip()
    # 如果不是以 { 開頭，以 } 結尾，試著用正則擷取第一段 {...}
    if not (raw.startswith("{") and raw.endswith("}")):
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            raw = match.group(0)
    return json.loads(raw)


# =========================
# Kline & Indicator
# =========================


@dataclass
class Kline:
    open_time: int  # ms
    open: float
    high: float
    low: float
    close: float
    volume: float


INTERVAL_MS = {
    "3m": 3 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}


def kline_close_time_ms(open_time_ms: int, interval_ms: int) -> int:
    return open_time_ms + interval_ms - 1


def only_closed(klines: List[Kline], interval_ms: int, t_ms: int) -> List[Kline]:
    # 只保留在 t_ms 之前「已收盤」的 bar
    return [k for k in klines if kline_close_time_ms(k.open_time, interval_ms) <= t_ms]


def get_cache_conn() -> sqlite3.Connection:
    """
    開啟 / 建立 kline 快取用的 SQLite。
    檔案位置：backtest/data/klines_cache.sqlite3
    """
    conn = sqlite3.connect(CACHE_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS klines (
            symbol    TEXT NOT NULL,
            interval  TEXT NOT NULL,
            open_time INTEGER NOT NULL,
            open      REAL NOT NULL,
            high      REAL NOT NULL,
            low       REAL NOT NULL,
            close     REAL NOT NULL,
            volume    REAL NOT NULL,
            PRIMARY KEY (symbol, interval, open_time)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_klines_symbol_interval_time
        ON klines(symbol, interval, open_time)
        """
    )
    return conn


def fetch_klines(
    symbol: str, interval: str, start_time: int, end_time: int, limit: int = 1500
) -> List[Kline]:
    """
    從 Binance USDT-M Perps 抓 kline，並用 SQLite 做時間段快取。

    行為：
    - 先看快取 DB 裡是否已經有 [start_time, end_time) 這段所有 bar。
      用 interval 推算出「預期 bar 數」，對比實際 COUNT。
    - 若數量足夠，直接從 DB 讀出來，不打 API。
    - 若不足，對這個時間段重新抓資料（可能分多次 request），
      用 INSERT OR REPLACE 寫進 DB，確保這段時間完整。
    """

    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}")
    step_ms = INTERVAL_MS[interval]

    conn = get_cache_conn()
    cur = conn.cursor()

    # --- 1) 先檢查目前 DB 中這一段時間的資料是否完整 ---
    expected_bars = max(0, (end_time - start_time) // step_ms)

    cur.execute(
        """
        SELECT COUNT(*)
        FROM klines
        WHERE symbol = ? AND interval = ?
          AND open_time >= ? AND open_time < ?
        """,
        (symbol, interval, start_time, end_time),
    )
    (count_existing,) = cur.fetchone()

    # 如果資料量看起來足夠，就直接讀出來回傳
    if expected_bars > 0 and count_existing >= expected_bars:
        cur.execute(
            """
            SELECT open_time, open, high, low, close, volume
            FROM klines
            WHERE symbol = ? AND interval = ?
              AND open_time >= ? AND open_time < ?
            ORDER BY open_time ASC
            """,
            (symbol, interval, start_time, end_time),
        )
        rows = [
            Kline(
                open_time=ot,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=v,
            )
            for (ot, o, h, l, c, v) in cur.fetchall()
        ]
        conn.close()
        return rows

    # --- 2) 不完整 → 重新抓整個 [start_time, end_time) 這段 ---
    # 先把這段時間原本的資料刪掉（避免殘缺 + 方便 REPLACE）
    cur.execute(
        """
        DELETE FROM klines
        WHERE symbol = ? AND interval = ?
          AND open_time >= ? AND open_time < ?
        """,
        (symbol, interval, start_time, end_time),
    )
    conn.commit()

    cur_ts = start_time
    desc = f"Downloading {symbol} {interval} [{start_time} ~ {end_time}]"
    pbar = tqdm(total=None, desc=desc, unit="bars")

    while cur_ts < end_time:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
            "startTime": cur_ts,
            "endTime": end_time,
        }
        r = requests.get(FAPI_BASE + "/fapi/v1/klines", params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if not data:
            break

        to_insert = []
        last_open = None

        for row in data:
            open_time = row[0]
            if not (start_time <= open_time < end_time):
                continue

            o = float(row[1])
            h = float(row[2])
            l = float(row[3])
            c = float(row[4])
            v = float(row[5])

            to_insert.append((symbol, interval, open_time, o, h, l, c, v))
            last_open = open_time
            pbar.update(1)

        if to_insert:
            cur.executemany(
                """
                INSERT OR REPLACE INTO klines
                (symbol, interval, open_time, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                to_insert,
            )
            conn.commit()

        if not data or last_open is None or len(data) < limit:
            break

        cur_ts = last_open + step_ms
        time.sleep(0.2)  # 避免 rate limit

    pbar.close()

    # --- 3) 再從 DB 把完整區間讀出來回傳 ---
    cur.execute(
        """
        SELECT open_time, open, high, low, close, volume
        FROM klines
        WHERE symbol = ? AND interval = ?
          AND open_time >= ? AND open_time < ?
        ORDER BY open_time ASC
        """,
        (symbol, interval, start_time, end_time),
    )
    rows = [
        Kline(
            open_time=ot,
            open=o,
            high=h,
            low=l,
            close=c,
            volume=v,
        )
        for (ot, o, h, l, c, v) in cur.fetchall()
    ]
    conn.close()
    return rows


def ema_series(values: List[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2 / (period + 1)
    ema = []
    ema_val = values[0]
    ema.append(ema_val)
    for v in values[1:]:
        ema_val = v * k + ema_val * (1 - k)
        ema.append(ema_val)
    return ema


def macd_line(values: List[float], fast: int, slow: int, signal: int) -> List[float]:
    """
    回傳 MACD 「線」本體 (MACD = fastEMA - slowEMA)
    """
    if len(values) < slow:
        return [math.nan] * len(values)
    ema_fast = ema_series(values, fast)
    ema_slow = ema_series(values, slow)
    macd = [f - s for f, s in zip(ema_fast, ema_slow)]
    # signal 線若需要可另外算；這裡只用 macd 本身
    return macd


def rsi_series(values: List[float], period: int) -> List[float]:
    if len(values) < period + 1:
        return [math.nan] * len(values)
    rsis = [math.nan] * len(values)
    gains = []
    losses = []
    # 初始
    for i in range(1, period + 1):
        diff = values[i] - values[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        rsis[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsis[period] = 100 - (100 / (1 + rs))
    # 後續
    for i in range(period + 1, len(values)):
        diff = values[i] - values[i - 1]
        gain = max(diff, 0.0)
        loss = max(-diff, 0.0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0:
            rsis[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsis[i] = 100 - (100 / (1 + rs))
    return rsis


def atr_series(
    highs: List[float], lows: List[float], closes: List[float], period: int
) -> List[float]:
    if len(highs) != len(lows) or len(highs) != len(closes):
        raise ValueError("len(highs) != len(lows) or len(close)")
    n = len(highs)
    if n < period + 1:
        return [math.nan] * n
    trs = []
    prev_close = closes[0]
    for i in range(n):
        high = highs[i]
        low = lows[i]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append(tr)
        prev_close = closes[i]
    # 初始 ATR
    atrs = [math.nan] * n
    atr_val = sum(trs[1 : period + 1]) / period
    atrs[period] = atr_val
    for i in range(period + 1, n):
        atr_val = (atr_val * (period - 1) + trs[i]) / period
        atrs[i] = atr_val
    return atrs


def tail_n(series: List[float], n: int) -> List[float]:
    if len(series) <= n:
        return series[:]
    return series[-n:]


def median(values: List[float]) -> float:
    xs = [x for x in values if math.isfinite(x)]
    if not xs:
        return float("nan")
    xs.sort()
    m = len(xs) // 2
    if len(xs) % 2 == 1:
        return xs[m]
    else:
        return 0.5 * (xs[m - 1] + xs[m])


def tail10(series: List[float]) -> List[float]:
    return tail_n(series, 10)


def detect_chop_regime(
    symbol: str,
    klines_1h: Dict[str, List[Kline]],
    klines_4h: Dict[str, List[Kline]],
    now_ms: int,
) -> Tuple[str, float, float, int]:
    """
    根據:
      - ATR14(1H) 是否 > 30 天 ATR14(1H) 中位數的 2 倍
      - MACD(4H) 最近 6 根正負號翻轉次數 >= 3
    來判斷是否為 CHOP regime。

    回傳:
      regime: "CHOP" or "NORMAL"
      atr_last_1h: 最新一筆 ATR14(1H)
      atr_median_30d: 近 30 天 ATR14(1H) 中位數 (不夠長就用目前有的)
      macd_flips: 最近 6 根 4H MACD 正負翻轉次數
    """
    if symbol not in klines_1h or symbol not in klines_4h:
        return "NORMAL", float("nan"), float("nan"), 0

    # ---- 1H ATR spike ----
    k1_all = [k for k in klines_1h[symbol] if k.open_time <= now_ms]
    if len(k1_all) < 60:
        # 1H 歷史太短，不判 CHOP
        return "NORMAL", float("nan"), float("nan"), 0

    closes_1h = [k.close for k in k1_all]
    highs_1h = [k.high for k in k1_all]
    lows_1h = [k.low for k in k1_all]

    atr14_all = atr_series(highs_1h, lows_1h, closes_1h, 14)
    atr_valid = [x for x in atr14_all if math.isfinite(x) and x > 0.0]
    if not atr_valid:
        return "NORMAL", float("nan"), float("nan"), 0

    atr_last_1h = atr_valid[-1]
    # 近 30 天：約 24*30 = 720 根，不夠就用目前所有
    window = min(len(atr_valid), 24 * 30)
    atr_median_30d = median(atr_valid[-window:])
    is_atr_spike = (
        math.isfinite(atr_median_30d)
        and atr_median_30d > 0.0
        and atr_last_1h > 2.0 * atr_median_30d
    )

    # ---- 4H MACD flips ----
    k4_all = [k for k in klines_4h[symbol] if k.open_time <= now_ms]
    if len(k4_all) < 20:
        macd_flips = 0
    else:
        closes_4h = [k.close for k in k4_all]
        macd_4h = macd_line(closes_4h, 12, 26, 9)
        last6 = macd_4h[-6:]
        prev_sign = 0
        macd_flips = 0
        for v in last6:
            if not math.isfinite(v) or v == 0.0:
                sign = 0
            elif v > 0:
                sign = 1
            else:
                sign = -1
            if prev_sign != 0 and sign != 0 and sign != prev_sign:
                macd_flips += 1
            if sign != 0:
                prev_sign = sign

    is_chop = is_atr_spike and macd_flips >= 3
    regime = "CHOP" if is_chop else "NORMAL"
    return regime, atr_last_1h, atr_median_30d, macd_flips


# =========================
# LLM Decision Schema
# =========================


@dataclass
class AiTradeDecision:
    symbol: Optional[str]
    is_long: Optional[bool]
    reduce_only: Optional[bool]
    size_tier: Optional[str]
    should_trade: bool
    comment: str


def normalize_size_tier(t: Optional[str], is_exit: bool) -> str:
    """
    尺寸 tier 正規化：
    - EXIT（reduce_only=True）時：
        - 引擎一律全平，不再用 tier 決定比例，所以這裡永遠回傳 "FULL"
        - LLM 可以把 size_tier 設成 null，這裡完全忽略
    - ENTRY（reduce_only=False）時：
        - 預設 SMALL（比較保守）
    """
    if is_exit:
        return "FULL"

    if t is None:
        return "SMALL"
    s = t.upper()
    if s in ("FULL", "REDUCED", "SMALL"):
        return s
    return "SMALL"


def margin_pct_for_entry_tier(tier: str) -> float:
    return 0.05
    if tier == "FULL":
        return 0.05
    elif tier == "REDUCED":
        return 0.03
    elif tier == "SMALL":
        return 0.015
    return 0.015


def is_chase_zone(stretched_vs_atr: float) -> bool:
    return stretched_vs_atr > 2.0


def margin_pct_for_entry_tier_with_chase(tier: str, chase_zone: bool) -> float:
    base_pct = margin_pct_for_entry_tier(tier)
    if chase_zone:
        return base_pct * 1.4  # 允許 40% 更高，5% -> 7%, 3% -> 4.2%, 1.5% -> 2.1%
    return base_pct


def exit_frac_for_tier(tier: str) -> float:
    """
    以前 EXIT 會依 tier 做局部平倉；
    現在策略改成 EXIT 一律全平，這裡就固定回傳 1.0。
    """
    return 1.0


# =========================
# Account & Positions
# =========================


@dataclass
class Position:
    symbol: str
    side: str  # "LONG" or "SHORT"
    qty: float
    entry_price: float


@dataclass
class Account:
    wallet_balance: float = INITIAL_EQUITY  # realized PnL + free cash
    positions: Dict[str, Position] = field(default_factory=dict)

    def equity(self, prices: Dict[str, float]) -> float:
        upnl = 0.0
        for p in self.positions.values():
            if p.symbol not in prices:
                continue
            px = prices[p.symbol]
            if p.side == "LONG":
                upnl += (px - p.entry_price) * p.qty
            else:
                upnl += (p.entry_price - px) * p.qty
        return self.wallet_balance + upnl

    def margin_usage_by_symbol(self, prices: Dict[str, float]) -> Dict[str, float]:
        usage: Dict[str, float] = {}
        for p in self.positions.values():
            px = prices.get(p.symbol)
            if px is None:
                continue
            m = abs(p.qty) * px / LEVERAGE
            usage[p.symbol] = usage.get(p.symbol, 0.0) + m
        return usage

    def margin_usage_by_direction(self, prices: Dict[str, float]) -> Dict[str, float]:
        usage = {"LONG": 0.0, "SHORT": 0.0}
        for p in self.positions.values():
            px = prices.get(p.symbol)
            if px is None:
                continue
            m = abs(p.qty) * px / LEVERAGE
            usage[p.side] += m
        return usage

    def apply_entry(self, symbol: str, is_long: bool, qty: float, entry_price: float):
        side = "LONG" if is_long else "SHORT"
        key = symbol
        # 不允許同方向疊加 / 對沖，簡化：如果已經有 position 就直接疊加同方向
        if key in self.positions and self.positions[key].side == side:
            pos = self.positions[key]
            # 加權平均價
            new_qty = pos.qty + qty
            if new_qty <= 0:
                # 異常情況，直接刪除
                del self.positions[key]
                return
            pos.entry_price = (pos.entry_price * pos.qty + entry_price * qty) / new_qty
            pos.qty = new_qty
        else:
            # 如果有反向倉位，這裡簡化：先不處理；在你的 live bot 是用 reduce_only 做 offset
            self.positions[key] = Position(
                symbol=key, side=side, qty=qty, entry_price=entry_price
            )

    def apply_exit(
        self, symbol: str, is_long_offset: bool, qty: float, exit_price: float
    ):
        # EXIT_OFFSET: is_long_offset = true 代表下多單 offset 空單
        if symbol not in self.positions:
            return
        pos = self.positions[symbol]
        # 決定要關掉的數量 sign
        close_qty = min(qty, pos.qty)
        if close_qty <= 0:
            return
        # 計算 realized PnL
        if pos.side == "LONG":
            # 原本是多單，EXIT_OFFSET 一定是做空 offset，這裡 ignore is_long_offset，直接平多
            realized = (exit_price - pos.entry_price) * close_qty
        else:
            # 原本是空單
            realized = (pos.entry_price - exit_price) * close_qty
        self.wallet_balance += realized
        pos.qty -= close_qty
        if pos.qty <= 0:
            del self.positions[symbol]


@dataclass
class TrailingState:
    symbol: str
    is_long: bool
    entry_price: float
    initial_stop: float  # 用 ATR 算出的理論初始停損價
    atr14_1h: float
    peak_r: float
    locked_r: float


# 每個 symbol 一個 trailing 狀態
TRAILING_STATES: Dict[str, TrailingState] = {}

# 初始停損距離 = ATR(14,1H) * 這個倍率（跟剛剛 Rust 版對齊）
ATR_MULT = 1.5  # 正常 regime 用的 ATR 倍數
HARD_STOP_R = -1.2  # 硬性 R 停損：R 小於等於 -1.2R 就全平


# =========================
# DB Helpers
# =========================


def init_db() -> sqlite3.Connection:
    """
    初始化 SQLite，建立 backtest_logs table（如果不存在）
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS backtest_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            decision_time_ms INTEGER,
            fill_time_ms INTEGER,
            symbol TEXT,
            is_long INTEGER,
            reduce_only INTEGER,
            size_tier TEXT,
            should_trade INTEGER,
            comment TEXT,
            equity REAL,
            wallet_balance REAL,
            prices_at_decision TEXT,
            prices_at_fill TEXT,
            positions_json TEXT,
            prompt TEXT,
            action_type TEXT,   -- 'ENTRY' / 'EXIT' / NULL
            exit_source TEXT    -- 'SYSTEM_TRAIL' / 'LLM_EXIT' / NULL
        )
        """
    )
    conn.commit()
    return conn


def snapshot_positions(account: Account) -> Dict[str, dict]:
    """
    把目前持倉轉成可 JSON 的 dict（symbol -> {...}）
    """
    snap: Dict[str, dict] = {}
    for sym, p in account.positions.items():
        snap[sym] = {
            "side": p.side,
            "qty": p.qty,
            "entry_price": p.entry_price,
        }
    return snap


def log_round_to_db(
    conn: sqlite3.Connection,
    decision_time_ms: int,
    fill_time_ms: int,
    decision: AiTradeDecision,
    account: Account,
    prices_at_decision: Dict[str, float],
    prices_at_fill: Dict[str, float],
    equity: float,
    prompt: str,
    action_type: Optional[str],
    exit_source: Optional[str],
) -> None:
    """
    寫入一筆 backtest 的紀錄到 SQLite
    action_type: 'ENTRY' / 'EXIT' / None
    exit_source: 'SYSTEM_TRAIL' / 'LLM_EXIT' / None
    """
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO backtest_logs (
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
            prompt,
            action_type,
            exit_source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision_time_ms,
            fill_time_ms,
            decision.symbol,
            int(decision.is_long) if decision.is_long is not None else None,
            int(decision.reduce_only) if decision.reduce_only is not None else None,
            decision.size_tier,
            int(decision.should_trade),
            decision.comment,
            equity,
            account.wallet_balance,
            json.dumps(prices_at_decision),
            json.dumps(prices_at_fill),
            json.dumps(snapshot_positions(account)),
            prompt,
            action_type,
            exit_source,
        ),
    )
    conn.commit()


def sync_trailing_states(
    account: Account,
    klines_1h: Dict[str, List[Kline]],
    klines_4h: Dict[str, List[Kline]],
    now_ms: int,
) -> None:
    """
    根據目前持倉 + 截至 now_ms 的 1H k 線：
    - 第一次看到某個倉位：用 ATR(14,1H) 建立 initial_stop / 1R
    - 之後每輪更新：刷新 peak_r、locked_r（2R / 3R 階梯鎖利）
    """
    # 1) 先把已經沒有持倉的 symbol 從 trailing map 移除
    to_delete = [sym for sym in TRAILING_STATES.keys() if sym not in account.positions]
    for sym in to_delete:
        del TRAILING_STATES[sym]

    # 2) 對每個有持倉的 symbol 更新狀態
    for sym, pos in account.positions.items():
        if sym not in klines_1h:
            continue

        k1_all = klines_1h[sym]
        k1 = [k for k in k1_all if k.open_time <= now_ms]
        # 資料太少就先不算
        if len(k1) < 50:
            continue

        closes = [k.close for k in k1]
        highs = [k.high for k in k1]
        lows = [k.low for k in k1]

        # 先用 CHOP 偵測順便拿 1H ATR；若失敗再自己算一次
        regime, atr14, _, _ = detect_chop_regime(sym, klines_1h, klines_4h, now_ms)
        if not math.isfinite(atr14) or atr14 <= 0.0:
            atr14 = atr_series(highs, lows, closes, 14)[-1]
        if math.isnan(atr14) or atr14 <= 0:
            continue

        state = TRAILING_STATES.get(sym)

        # 第一次，或 entry_price 變了，就重新建一個 state
        if (
            state is None
            or not math.isfinite(state.initial_stop)
            or not math.isfinite(state.atr14_1h)
            or abs(state.entry_price - pos.entry_price) > 1e-8
        ):
            entry_price = pos.entry_price

            # regime-based ATR 倍數
            atr_mult = 1.0 if regime == "CHOP" else ATR_MULT

            if pos.side == "LONG":
                initial_stop = entry_price - atr_mult * atr14
            else:
                initial_stop = entry_price + atr_mult * atr14

            state = TrailingState(
                symbol=sym,
                is_long=(pos.side == "LONG"),
                entry_price=entry_price,
                initial_stop=initial_stop,
                atr14_1h=atr14,
                peak_r=0.0,
                locked_r=0.0,
            )
            TRAILING_STATES[sym] = state
        else:
            # 已經有 state，就更新 ATR（風險單位會更精準一點）
            state.atr14_1h = atr14

        # 用 entry_price & initial_stop 算「1R 的價格距離」
        risk_per_unit = abs(state.entry_price - state.initial_stop)
        if risk_per_unit <= 0:
            continue

        current_price = closes[-1]
        if state.is_long:
            r_cur = (current_price - state.entry_price) / risk_per_unit
        else:
            r_cur = (state.entry_price - current_price) / risk_per_unit

        # 更新 peak R
        if r_cur > state.peak_r:
            state.peak_r = r_cur

        # 階梯鎖利：
        #  - 過 2R：至少鎖 0.5R
        #  - 過 3R：至少鎖 2R
        if state.peak_r >= 3.0:
            state.locked_r = max(state.locked_r, 2.0)
        elif state.peak_r >= 2.0:
            state.locked_r = max(state.locked_r, 0.5)


def try_trailing_exit(
    symbol: str,
    account: Account,
    klines_1h: Dict[str, List[Kline]],
    now_ms: int,
) -> bool:
    """
    檢查某個 symbol 是否達到「回吐到 locked_r」或「硬性 R 停損」：
    - 先看這一根 1H k 線的 high/low 有沒有打到自動止盈/止損的價格：
        - 如果有，就用「對應的停損價」當作 exit_price（模擬 intra-bar 觸發）
    - 如果沒有，再用收盤價的 R 值做原本的判斷
    - 若觸發，使用 reduce_only 全平倉位（qty=pos.qty）

    回傳：
      True  = 有觸發並成功平倉
      False = 沒事
    """
    if symbol not in account.positions:
        return False

    pos = account.positions[symbol]
    state = TRAILING_STATES.get(symbol)
    if state is None:
        return False

    risk_per_unit = abs(state.entry_price - state.initial_stop)
    if risk_per_unit <= 0:
        return False

    if symbol not in klines_1h:
        return False

    k1_all = klines_1h[symbol]
    k1 = [k for k in k1_all if k.open_time <= now_ms]
    if not k1:
        return False

    last_bar = k1[-1]
    low = last_bar.low
    high = last_bar.high
    close = last_bar.close

    # ---- 計算硬停損價 / trailing 停利價 ----
    # r_cur 定義：
    #   Long : r_cur = (price - entry) / risk_per_unit
    #   Short: r_cur = (entry - price) / risk_per_unit
    #
    # r_cur <= HARD_STOP_R  =>  硬停損
    # r_cur <= locked_r     =>  trailing 出場點（曾經鎖定的最低 R）

    if state.is_long:
        hard_stop_price = (
            state.entry_price + HARD_STOP_R * risk_per_unit
        )  # HARD_STOP_R < 0
        hard_triggered = low <= hard_stop_price

        trailing_price = None
        trailing_triggered = False
        if state.locked_r > 0:
            trailing_price = state.entry_price + state.locked_r * risk_per_unit
            trailing_triggered = low <= trailing_price
    else:
        # 空單：price 上漲打到停損
        hard_stop_price = (
            state.entry_price - HARD_STOP_R * risk_per_unit
        )  # HARD_STOP_R < 0
        hard_triggered = high >= hard_stop_price

        trailing_price = None
        trailing_triggered = False
        if state.locked_r > 0:
            trailing_price = state.entry_price - state.locked_r * risk_per_unit
            trailing_triggered = high >= trailing_price

    exit_price: Optional[float] = None

    # 優先使用「已鎖 R 的 trailing stop」，其次才是硬停損
    if state.locked_r > 0 and trailing_triggered and trailing_price is not None:
        exit_price = trailing_price
    elif hard_triggered:
        exit_price = hard_stop_price

    # 如果這根 K 棒的 high/low 完全沒有打到任何自動停損價，
    # 則回退到原本「用收盤價 R 值」的判斷邏輯
    if exit_price is None:
        if state.is_long:
            r_cur = (close - state.entry_price) / risk_per_unit
        else:
            r_cur = (state.entry_price - close) / risk_per_unit

        # 1) 硬性 R 停損：虧損超過 HARD_STOP_R → 強制 reduce_only 全平
        if r_cur <= HARD_STOP_R:
            exit_price = close
        # 2) 如果有鎖 R 且回吐到 locked_r 以下，也出場
        elif state.locked_r > 0 and r_cur <= state.locked_r:
            exit_price = close

    if exit_price is None:
        # 什麼都沒觸發
        return False

    qty = pos.qty
    if qty <= 0:
        return False

    # offset 方向：原本 LONG → 用 SHORT 平倉；原本 SHORT → 用 LONG 平倉
    is_long_offset = pos.side == "SHORT"

    account.apply_exit(
        symbol,
        is_long_offset=is_long_offset,
        qty=qty,
        exit_price=exit_price,
    )

    # 清掉這個 symbol 的 trailing 狀態
    TRAILING_STATES.pop(symbol, None)
    return True


# =========================
# Prompt 組裝
# =========================

PROMPT_HEAD = """You are a professional crypto trading assistant.
Provide analysis and trading decisions based on the following market data.
ALL OF THE PRICE OR SIGNAL DATA BELOW IS ORDERED: OLDEST → NEWEST.
Your goal is to evaluate whether we should open a new trade this round.

"""

# 這段請直接從你的 Rust `gen_full_prompt` 裡，把
# 「AI decision schema + Output rules + EXIT_OFFSET + Regime & Trend-Following + Discipline + Risk Control + Example outputs」
# 原封不動貼進來，確保完全一致。
PROMPT_TAIL = r"""
Now, analyze the overall market and decide whether to trade.
Return your decision STRICTLY as a valid JSON object following this schema:

{
  "symbol": "string or null",          // Example: "BTCUSDT" — coin pair to trade (null if not applicable)
  "is_long": true or false or null,    // true = long, false = short, null = undecided
  "should_trade": true or false,       // whether you recommend executing a trade
  "reduce_only": true or false or null,// true when exiting via offset; false when opening; null if no trade
  "size_tier": "FULL" | "REDUCED" | "SMALL" | null, // ENTRY ONLY; for EXIT it is ignored and may be null
  "comment": "string"                  // concise reasoning about market and position state
}

### Output rules
- Output only pure JSON — no markdown or extra text.
- If NO trade:
  - set "should_trade": false
  - set "symbol", "is_long", "reduce_only", "size_tier" to null
  - keep a brief "comment".
- If ENTRY (opening a new position):
  - Set "reduce_only": false.
  - Choose "size_tier": "FULL" | "REDUCED" | "SMALL".
    The execution engine will compute the actual quantity based on your tier and the risk caps.
- If EXIT (closing an existing position via offset):
  - Set "reduce_only": true.
  - The execution engine will ALWAYS fully close the current position for that symbol with a reduce-only order.
  - For EXIT actions the "size_tier" field is **ignored** by the engine and may be set to null.
  - If you feel the current position is too large, you MUST:
    (1) EXIT it completely in this round (full close),
    (2) and only in later rounds consider opening a new, smaller position (by choosing a smaller size_tier on ENTRY).
  - You are NOT allowed to resize a position by mixing partial exits and new entries within the same round.

- Keep "comment" within 1–3 sentences. Explain trend and entry/exit quality only.
- Do not include additional fields.

### Position Exit via Offset (always FULL close)
When an existing position should be CLOSED, issue a **full offset order** using the SAME symbol and the OPPOSITE direction. The engine will always close 100% of the position size.

- Set "should_trade": true
- "symbol": the open position's symbol (e.g., "BTCUSDT")
- "is_long": opposite of the current position (long → false; short → true)
- "reduce_only": true (EXIT)
- "size_tier": null (or any value; ignored by the engine)
- "comment": MUST start with the token "EXIT_OFFSET:" followed by a brief reason (1–2 sentences)

This EXIT action does **not** count as pyramiding/hedging. The executor will submit **reduce-only** orders so net exposure never flips unintentionally (leverage remains 10x as configured).

#### Exit Triggers (pick the first that applies)
- 1H structure break against the position:
  - Long → 1H close below EMA50 **and** MACD(1H) flips negative with a lower low → exit.
  - Short → 1H close above EMA50 **and** MACD(1H) flips positive with a higher high → exit.
- Risk bound reached: unrealized loss ≲ −1R based on implied SL distance → exit full.
- Momentum stall near +1.5–2.5R: MACD(1H) histogram fades ≥3 bars or price diverges from EMA20(1H) → exit or at most keep a very small probe (in this system, you should simply EXIT and re-enter smaller later if needed).
- Volatility/data anomalies: ATR14(1H)/price spikes >+50% vs 24h baseline, spreads/fees abnormal, or data stale/uncertain → exit.

#### Examples (valid JSON)
Example A — Full exit a long via short offset:
{
  "symbol": "ETHUSDT",
  "is_long": false,
  "should_trade": true,
  "reduce_only": true,
  "size_tier": null,
  "comment": "EXIT_OFFSET: 1H structure break (close < EMA50 with MACD flip); close full."
}

Example B — Full exit a short via long offset:
{
  "symbol": "BTCUSDT",
  "is_long": true,
  "should_trade": true,
  "reduce_only": true,
  "size_tier": null,
  "comment": "EXIT_OFFSET: ~1.7R reached then momentum reversed; close entire short and wait for a cleaner re-entry."
}

### Regime & Trend-Following (multi-timeframe, sized entries)
- Use the 4H timeframe as the primary regime filter, and the 1H timeframe as execution / confirmation.

- 4H core rule (2-out-of-3 must hold to qualify as a trend candidate):
  (A) price > EMA200(4H)  (for shorts: price < EMA200)
  (B) EMA20(4H) > EMA50(4H)  (for shorts: EMA20 < EMA50)
  (C) MACD(4H) ≥ 0          (for shorts: MACD(4H) ≤ 0)

- Dynamic EMA-gap threshold (soft filter on trend strength):
  - Let ema_gap_pct_4h = |EMA20(4H) - EMA50(4H)| / EMA50(4H).
  - Let dyn_gap_thresh = max(0.0015, 0.25 * ATR14(4H) / price).   // ~0.15% or ATR-based
  - If ema_gap_pct_4h < dyn_gap_thresh BUT MACD slope(4H) > 0 and EMA20 slope(4H) > 0 (reverse signs for shorts),
    it still qualifies as a valid trend but should use REDUCED sizing (e.g., 50–70% of the size that satisfies the 5% margin cap).

- 1H classification (do NOT use a hard all-or-nothing skip based solely on 1H):
  - Category A — Trend pullback (ideal):
    - 4H trend is intact (2-out-of-3 rule holds).
    - 1H structure aligns with the regime (HL/HH for longs, LH/LL for shorts).
    - Price trades near 1H EMA20/50 and stretched_vs_ATR(1H) ≲ ~1.5.
    → Treat as high-quality pullback-in-trend and allow FULL sizing within risk caps.

  - Category B — Trend continuation / breakout:
    - 4H trend is intact.
    - 1H MACD / RSI and 3m texture show momentum in the same direction as the 4H trend,
      even if price is away from EMA20(1H).
    → You may still trade, but use REDUCED sizing (e.g., 40–60% of the per-symbol max size).

  - Category C — Counter-move / noisy pullback:
    - 4H trend is intact, but 1H shows a local counter-move (e.g., small LL against an uptrend or small HH against a downtrend),
      while price remains within roughly 1.0–1.5× ATR(1H) of EMA20(1H).
    → This is a marginal setup: either SKIP or use only a SMALL probe size (≤30% of the per-symbol cap) if the overall 4H structure is very clean.
    - If 1H shows a clear opposite structure break that invalidates the 4H thesis (strong LL in a supposed uptrend, or HH in a downtrend),
      then SKIP that symbol for this round.

- If none of the symbols satisfy the 4H 2-out-of-3 trend rule, SKIP; do not force a trade based only on 1H noise.

### Discipline (avoid duplicates and poor entries)
- **Decision order (this round):** Check EXIT triggers first. If any EXIT is warranted, output exactly one EXIT_OFFSET and do not consider opening a new position this round.
- Choose at most ONE best symbol per decision round; do not recommend multiple.
- If the chosen symbol ALREADY has an open position, or adding would breach limits, set "should_trade": false (no self-hedging or pyramiding).
- **Exception:** The above rule does **not** apply to **EXIT_OFFSET** actions (comment starts with "EXIT_OFFSET:"). When exiting, you MUST still output the offset order as specified.

- If price is stretched (distance from the relevant EMA20 on 1H or 4H > 2× ATR(1H)):
  - Treat this as a potential late momentum / chase zone in the direction of the 4H trend, **not** an automatic hard skip.
  - You may open only in the same direction as the 4H trend and should use SMALL or at most REDUCED sizing,
    treating it as a high-volatility breakout continuation, not a normal pullback entry.
  - In these \"chase\" setups, the execution engine may allow up to ~7% of total equity as margin on that symbol at most,
    but it still respects your chosen size_tier and the 25% same-direction exposure cap.
  - If intraday (3m/1H) momentum is already fading or diverging (e.g., MACD slopes against the entry direction, RSI rolling over),
    then SKIP instead of chasing.

- If you recommended the SAME symbol in the previous round and structure has NOT formed a new HL/HH (long) or LH/LL (short),
  treat as no new signal; SKIP opening an additional position.

### Risk Control (timely stop is handled by the execution engine)
- Leverage: ALWAYS 10x.
- Normal entries: allocation cap per symbol ≈ **5% of total USDT equity** (margin).
- Late-momentum "chase" entries (price stretched > 2× ATR(1H) but momentum still aligned with the 4H trend):
  - The engine may allocate up to ≈ **7% margin** for that symbol at most,
    but only if your "size_tier" is sufficiently large and the same-direction exposure cap is not breached.
- Directional exposure cap (hard limit):
  - Total margin usage for all open positions **in the same direction**
    (all longs OR all shorts) must NOT exceed **25% of total USDT equity**.
  - If adding a new position would breach this 25% cap, the engine will automatically downsize or skip.
- Size selection is handled by the engine based on:
  - current equity
  - symbol price and leverage
  - your "size_tier" (FULL / REDUCED / SMALL)
  - whether the setup is a normal pullback or a stretched "chase" scenario.
- If any required data is stale/uncertain/missing (price, balance, positions) OR spreads/fees are abnormally adverse, set "should_trade": false.
- Capital preservation takes precedence over trade frequency.

### Example outputs

Case 1 — Trade Long (meets 4H trend; 1H pullback confirms):
{
  "symbol": "ETHUSDT",
  "is_long": true,
  "should_trade": true,
  "reduce_only": false,
  "size_tier": "FULL",
  "comment": "4H uptrend (price>EMA200, 20>50, MACD+); 1H pullback/HL near EMA20 confirms continuation."
}

Case 2 — Trade Short:
{
  "symbol": "BNBUSDT",
  "is_long": false,
  "should_trade": true,
  "reduce_only": false,
  "size_tier": "REDUCED",
  "comment": "4H downtrend (price<EMA200, 20<50, MACD−); 1H LH continuation."
}

Case 3 — No Trade:
{
  "symbol": null,
  "is_long": null,
  "should_trade": false,
  "reduce_only": null,
  "size_tier": null,
  "comment": "Trend unclear (4H 2-of-3 not met) or entry would be a late chase with fading 1H momentum; skip."
}
"""


def build_symbol_snapshot(
    symbol: str, kl_3m: List[Kline], kl_1h: List[Kline], kl_4h: List[Kline]
) -> Tuple[str, float]:
    """
    盡量模仿 Rust fetch_symbol_snapshot(symbol) 的輸出格式。
    這裡只用 close 價做 EMA/MACD/RSI/ATR。
    """
    if len(kl_3m) < 100 or len(kl_1h) < 100 or len(kl_4h) < 200:
        return f"\n{symbol}: insufficient data\n", math.nan

    base = symbol.replace("USDT", "")

    closes_3m = [k.close for k in kl_3m]
    highs_3m = [k.high for k in kl_3m]
    lows_3m = [k.low for k in kl_3m]
    closes_4h = [k.close for k in kl_4h]
    highs_4h = [k.high for k in kl_4h]
    lows_4h = [k.low for k in kl_4h]
    closes_1h = [k.close for k in kl_1h]
    highs_1h = [k.high for k in kl_1h]
    lows_1h = [k.low for k in kl_1h]

    current_price = closes_3m[-1]

    # 3m
    ema20_3m = ema_series(closes_3m, 20)
    macd_3m = macd_line(closes_3m, 12, 26, 9)
    rsi7_3m = rsi_series(closes_3m, 7)
    rsi14_3m = rsi_series(closes_3m, 14)

    ema20_last_3m = ema20_3m[-1]
    macd_last_3m = macd_3m[-1]
    rsi7_last_3m = rsi7_3m[-1]

    # 4h regime
    ema20_4h = ema_series(closes_4h, 20)[-1]
    ema50_4h_series = ema_series(closes_4h, 50)
    ema50_4h = ema50_4h_series[-1]
    ema200_4h = ema_series(closes_4h, 200)[-1]
    atr3_4h = atr_series(highs_4h, lows_4h, closes_4h, 3)[-1]
    atr14_4h_series = atr_series(highs_4h, lows_4h, closes_4h, 14)
    atr14_4h = atr14_4h_series[-1]
    price_vs_ema200_4h = (
        (current_price - ema200_4h) / ema200_4h if ema200_4h != 0 else 0.0
    )

    # slope approximations
    ema20_4h_prev = (
        ema_series(closes_4h[:-1], 20)[-1] if len(closes_4h) > 200 else ema20_4h
    )
    ema50_4h_prev = (
        ema_series(closes_4h[:-1], 50)[-1] if len(closes_4h) > 200 else ema50_4h
    )
    macd_4h_series = macd_line(closes_4h, 12, 26, 9)
    macd_last_4h = macd_4h_series[-1]
    macd_prev_4h = macd_4h_series[-2] if len(macd_4h_series) >= 2 else macd_last_4h

    ema_gap_pct_4h = abs(ema20_4h - ema50_4h) / abs(ema50_4h) if ema50_4h != 0 else 0.0
    ema20_slope_4h = ema20_4h - ema20_4h_prev
    ema50_slope_4h = ema50_4h - ema50_4h_prev
    macd_slope_4h = macd_last_4h - macd_prev_4h
    dyn_gap_thresh = max(
        0.0015, 0.25 * atr14_4h / current_price if current_price != 0 else 0.0
    )

    # 1h pullback
    ema20_1h = ema_series(closes_1h, 20)[-1]
    ema50_1h = ema_series(closes_1h, 50)[-1]
    atr14_1h = atr_series(highs_1h, lows_1h, closes_1h, 14)[-1]
    dist_from_ema20_1h = abs(current_price - ema20_1h)
    dist_pct_ema20_1h = (
        dist_from_ema20_1h / current_price if current_price != 0 else 0.0
    )
    stretched_vs_atr_1h = dist_from_ema20_1h / atr14_1h if atr14_1h != 0 else math.nan

    macd_1h_series = macd_line(closes_1h, 12, 26, 9)
    rsi14_1h_series = rsi_series(closes_1h, 14)

    # last10
    mid_3m = [(k.high + k.low) / 2.0 for k in kl_3m]
    mid_3m_last10 = mid_3m[-10:]
    ema20_3m_last10 = tail10(ema20_3m)
    macd_3m_last10 = tail10(macd_3m)
    rsi7_3m_last10 = tail10(rsi7_3m)
    rsi14_3m_last10 = tail10(rsi14_3m)

    macd_4h_last10 = tail10(macd_4h_series)
    rsi14_4h_last10 = tail10(rsi_series(closes_4h, 14))

    macd_1h_last10 = tail10(macd_1h_series)
    rsi14_1h_last10 = tail10(rsi14_1h_series)

    # Volume 4h
    vol_current_4h = kl_4h[-1].volume
    vol_avg_4h = sum(k.volume for k in kl_4h) / len(kl_4h)

    out = []
    out.append("\nALL OF THE PRICE OR SIGNAL DATA BELOW IS ORDERED: OLDEST → NEWEST")
    out.append("\nTimeframes note: 3m=intraday, 1h=pullback, 4h=regime.\n")
    out.append("DATA_AVAILABILITY: 4h_ema200=OK, 1h_pullback=OK\n")
    out.append(f"CURRENT MARKET STATE FOR {base.upper()}\n")
    out.append(
        f"ALL {base.upper()} DATA\n"
        f"current_price = {fmt_float(current_price)}, "
        f"current_ema20_3m = {fmt_float(ema20_last_3m)}, "
        f"current_macd_3m = {fmt_float(macd_last_3m)}, "
        f"current_rsi7_3m = {fmt_float(rsi7_last_3m)}\n"
    )

    # 因為回測 demo，就先不抓 OI / funding，怕撞 rate limit
    out.append("Perps context (instrument you are trading):\n")
    out.append("Open Interest: Latest: NaN Average: NaN\n")
    out.append("Funding Rate: NaN\n\n")

    out.append("Intraday series (3m, oldest → latest):\n")
    out.append(f"Mid prices: {fmt_vec(mid_3m_last10)}\n")
    out.append(f"EMA20: {fmt_vec(ema20_3m_last10)}\n")
    out.append(f"MACD: {fmt_vec(macd_3m_last10)}\n")
    out.append(f"RSI(7): {fmt_vec(rsi7_3m_last10)}\n")
    out.append(f"RSI(14): {fmt_vec(rsi14_3m_last10)}\n\n")

    out.append("Regime context (4h):\n")
    out.append(
        f"EMA20: {fmt_float(ema20_4h)} | "
        f"EMA50: {fmt_float(ema50_4h)} | "
        f"EMA200: {fmt_float(ema200_4h)}\n"
    )
    out.append(
        f"Price vs EMA200: {fmt_float(price_vs_ema200_4h)} "
        "(fraction, >0 above / <0 below)\n"
    )
    out.append(f"ATR(3): {fmt_float(atr3_4h)} | ATR(14): {fmt_float(atr14_4h)}\n")
    out.append(
        f"Volume: current {fmt_float(vol_current_4h)} | "
        f"avg {fmt_float(vol_avg_4h)}\n"
    )
    out.append(f"MACD (line): {fmt_vec(macd_4h_last10)}\n")
    out.append(f"RSI(14): {fmt_vec(rsi14_4h_last10)}\n\n")
    out.append(
        "Trend metrics (4h): "
        f"ema_gap_pct={fmt_float(ema_gap_pct_4h)} | "
        f"dyn_gap_thresh={fmt_float(dyn_gap_thresh)} | "
        f"macd_slope={fmt_float(macd_slope_4h)} | "
        f"ema20_slope={fmt_float(ema20_slope_4h)} | "
        f"ema50_slope={fmt_float(ema50_slope_4h)}\n"
    )

    out.append("Pullback & momentum context (1h):\n")
    out.append(f"EMA20: {fmt_float(ema20_1h)} | EMA50: {fmt_float(ema50_1h)}\n")
    out.append(f"ATR(14): {fmt_float(atr14_1h)}\n")
    out.append(
        "Distance from EMA20: "
        f"abs={fmt_float(dist_from_ema20_1h)} | "
        f"pct={fmt_float(dist_pct_ema20_1h)} | "
        f"stretched_vs_ATR={fmt_float(stretched_vs_atr_1h)}\n"
    )
    out.append(f"MACD(1h, line): {fmt_vec(macd_1h_last10)}\n")
    out.append(f"RSI(14, 1h): {fmt_vec(rsi14_1h_last10)}\n")

    return "".join(out), stretched_vs_atr_1h


def build_positions_section(account: Account, prices: Dict[str, float]) -> str:
    lines = ["Below is our current open futures positions for each symbol:\n"]
    for sym, pos in account.positions.items():
        px = prices.get(sym, pos.entry_price)
        notional = abs(pos.qty) * px
        upnl = (
            (px - pos.entry_price) * pos.qty
            if pos.side == "LONG"
            else (pos.entry_price - px) * pos.qty
        )
        lines.append(
            f"{sym}: FuturesPositionInfo {{ symbol: {pos.symbol}, qty: {pos.qty:.6f}, "
            f"entry_price: {pos.entry_price:.6f}, mark_price: {px:.6f}, "
            f"unrealized_pnl: {upnl:.6f}, side: {pos.side}, notional: {notional:.6f} }}\n"
        )
    lines.append("\n----------------------------------------\n")
    return "".join(lines)


def build_wallet_section(account: Account, prices: Dict[str, float]) -> str:
    eq = account.equity(prices)
    return (
        "Our current USDT wallet status:\n"
        f'FuturesWalletUsdt {{ asset: "USDT", balance: {account.wallet_balance:.6f}, '
        f"available: {account.wallet_balance:.6f} }}\n"
        "----------------------------------------\n\n"
    )


def build_full_prompt(
    symbol_pair: str,
    account: Account,
    klines_3m: Dict[str, List[Kline]],
    klines_1h: Dict[str, List[Kline]],
    klines_4h: Dict[str, List[Kline]],
    decision_time_ms: int,
    app_start_time_ms: int,
) -> Tuple[str, Dict[str, float], Dict[str, float]]:
    """
    decision_time_ms: 這一輪 decision 使用到的「最新 timestamp」（例如目前的 1h close）
    回傳 prompt 以及當下價格 dict (symbol -> price)
    """
    minutes_running = (decision_time_ms - app_start_time_ms) / 1000 / 60
    prompt_parts = []
    prompt_parts.append(PROMPT_HEAD)
    prompt_parts.append(
        f"You are already running for {int(minutes_running)} Minutes.\n"
    )

    # 🔹 明確告訴 LLM：這一輪只評估這個 symbol
    sym_upper = symbol_pair.upper()
    prompt_parts.append(
        f"\nIn THIS round you are evaluating ONLY one symbol: {sym_upper}.\n"
        f"You must decide whether to trade this symbol or skip. Do NOT propose trades on any other symbol.\n\n"
    )

    prices: Dict[str, float] = {}
    stretched_vs_atr: Dict[str, float] = {}

    # 只處理指定的 symbol
    sym = symbol_pair
    # 只取 <= decision_time 的 kline
    k3 = only_closed(klines_3m[sym], INTERVAL_MS["3m"], decision_time_ms)
    k1 = only_closed(klines_1h[sym], INTERVAL_MS["1h"], decision_time_ms)
    k4 = only_closed(klines_4h[sym], INTERVAL_MS["4h"], decision_time_ms)
    if not k3 or not k1 or not k4:
        # 如果數據不足，返回空的 dict
        return (
            "".join(prompt_parts) + "\nNo data available for this symbol.\n",
            prices,
            stretched_vs_atr,
        )
    snapshot, stretched = build_symbol_snapshot(sym, k3, k1, k4)
    prompt_parts.append(snapshot)
    prompt_parts.append("\n----------------------------------------\n")
    prices[sym] = k3[-1].close
    stretched_vs_atr[sym] = stretched

    # positions & wallet
    prompt_parts.append(build_positions_section(account, prices))
    prompt_parts.append(build_wallet_section(account, prices))

    # tail with additional constraints
    prompt_parts.append(PROMPT_TAIL)
    prompt_parts.append(
        f"""

Additional constraints for THIS round:
- You are only allowed to consider symbol "{sym_upper}".
- If "should_trade" is true, then "symbol" MUST be exactly "{sym_upper}".
- If you do NOT want to trade this symbol, set:
  - "should_trade": false
  - "symbol": null
  - "is_long": null
  - "reduce_only": null
  - "size_tier": null
"""
    )

    return "".join(prompt_parts), prices, stretched_vs_atr


# =========================
# LLM 呼叫
# =========================


def call_llm(prompt: str) -> AiTradeDecision:
    """
    LLM 呼叫統一入口：
    - 依 LLM_BACKEND 決定要走 Ollama 還是 OpenAI Chat Completions
    - 兩邊都假設模型會回「純 JSON 字串」，再轉成 AiTradeDecision
    """
    if LLM_BACKEND == "ollama":
        # ===== Ollama 路徑 =====
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }
        resp = requests.post(OLLAMA_ENDPOINT, json=payload, timeout=600)
        if resp.status_code != 200:
            # 印出錯誤內容方便 debug
            print("[Ollama error]", resp.status_code, resp.text[:500])
            resp.raise_for_status()

        data = resp.json()
        # Ollama returns {"response": "...", "done": true}
        content = data["response"]

    elif LLM_BACKEND == "openai":
        # ===== OpenAI 路徑 =====
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY environment variable")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": OPENAI_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": 1,
            # 要求模型輸出「合法 JSON 物件」，方便 json.loads 直接 parse
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(
            f"{OPENAI_API_BASE}/chat/completions",
            headers=headers,
            json=body,
            timeout=120,
        )
        if resp.status_code != 200:
            print("[OpenAI error]", resp.status_code, resp.text[:500])
            resp.raise_for_status()

        data = resp.json()
        content = data["choices"][0]["message"]["content"]

    else:
        raise ValueError(f"Unknown LLM_BACKEND: {LLM_BACKEND}")

    # 兩種後端都應該回「純 JSON 字串」，這裡統一 parse
    decision_dict = safe_parse_json(content)
    return AiTradeDecision(
        symbol=decision_dict.get("symbol"),
        is_long=decision_dict.get("is_long"),
        reduce_only=decision_dict.get("reduce_only"),
        size_tier=decision_dict.get("size_tier"),
        should_trade=decision_dict.get("should_trade", False),
        comment=decision_dict.get("comment", ""),
    )


def backtest_one_year():
    # 初始化 SQLite
    conn = init_db()
    print(f"Logging to DB: {DB_PATH}")

    print("=== Downloading klines ===")
    start_ms = to_millis(BACKTEST_START - timedelta(days=30))  # 給 4h EMA200 buffer
    end_ms = to_millis(BACKTEST_END)

    klines_3m: Dict[str, List[Kline]] = {}
    klines_1h: Dict[str, List[Kline]] = {}
    klines_4h: Dict[str, List[Kline]] = {}

    print(f"Get {TRACE_SYMBOL} 3m")
    klines_3m[TRACE_SYMBOL] = fetch_klines(TRACE_SYMBOL, "3m", start_ms, end_ms)
    print(f"Get {TRACE_SYMBOL} 1h")
    klines_1h[TRACE_SYMBOL] = fetch_klines(TRACE_SYMBOL, "1h", start_ms, end_ms)
    print(f"Get {TRACE_SYMBOL} 4h")
    klines_4h[TRACE_SYMBOL] = fetch_klines(TRACE_SYMBOL, "4h", start_ms, end_ms)

    btc_1h = [
        k
        for k in klines_1h[TRACE_SYMBOL]
        if k.open_time >= to_millis(BACKTEST_START) and k.open_time < end_ms
    ]
    if len(btc_1h) < 2:
        print("Not enough 1h data.")
        conn.close()
        return

    # 3m driver（用來決策用的時間軸）
    btc_3m = [
        k
        for k in klines_3m[TRACE_SYMBOL]
        if k.open_time >= to_millis(BACKTEST_START) and k.open_time < end_ms
    ]
    if len(btc_3m) < 10:
        print("Not enough 3m data.")
        conn.close()
        return

    account = Account(wallet_balance=INITIAL_EQUITY)
    equity_curve = []

    # 🔸 WARMUP：先用 1h 算一個「開始決策的時間點」
    warmup_hours = 24 * WARMUP_DAYS
    start_idx_1h = min(warmup_hours, len(btc_1h) - 2)
    warmup_start_time_ms = btc_1h[start_idx_1h].open_time

    # 對應到 3m 上的 index：找第一個 open_time >= warmup_start_time_ms 的 bar
    start_idx_3m = 0
    for i, k in enumerate(btc_3m):
        if k.open_time >= warmup_start_time_ms:
            start_idx_3m = i
            break

    # 每 N 分鐘決策一次 → 對應 3m 有幾根 bar
    step_bars = max(1, DECISION_INTERVAL_MINUTES // 3)

    # app_start_time 用實際開始決策那一根（3m）
    app_start_time_ms = btc_3m[start_idx_3m].open_time
    initial_equity = INITIAL_EQUITY

    print("=== Starting backtest ===")
    pbar = tqdm(
        range(start_idx_3m, len(btc_3m) - step_bars, step_bars),
        desc=f"Backtest (every {DECISION_INTERVAL_MINUTES}m)",
    )

    for i in pbar:
        bar_3m = btc_3m[i]
        next_bar_3m = btc_3m[i + step_bars]

        # 這一輪 decision 的「時間點」= 這根 3m bar 收盤前一毫秒
        decision_time_ms = bar_3m.open_time + INTERVAL_MS["3m"] - 1

        # 模擬「下單 → 在下個決策點之前的某個 3m bar 成交」
        fill_time_ms = next_bar_3m.open_time

        # 本輪開/關單紀錄
        action_type: Optional[str] = None  # 'ENTRY' / 'EXIT' / None
        exit_source: Optional[str] = None  # 'SYSTEM_TRAIL' / 'LLM_EXIT' / None

        # 🔹 先根據目前持倉 + 1H k 線，更新 peak_r / locked_r
        sync_trailing_states(account, klines_1h, klines_4h, decision_time_ms)

        # 🔹 再檢查這個 symbol 是否觸發 ATR+R trailing 出場
        trailing_exited = try_trailing_exit(
            TRACE_SYMBOL,
            account,
            klines_1h,
            decision_time_ms,
        )

        # 如果是系統 TRALING 關單，記錄 EXIT + SYSTEM_TRAIL
        if trailing_exited and False:
            action_type = "EXIT"
            exit_source = "SYSTEM_TRAIL"

            prompt = ""
            prices_at_decision: Dict[str, float] = {}
            stretched_vs_atr_at_decision: Dict[str, float] = {}
            decision = AiTradeDecision(
                symbol=None,
                is_long=None,
                reduce_only=None,
                size_tier=None,
                should_trade=False,
                comment="TRAIL_EXIT_THIS_ROUND",
            )
        else:
            # 建 prompt（會把 3m / 1h / 4h 截到 decision_time_ms 給 LLM）
            prompt, prices_at_decision, stretched_vs_atr_at_decision = (
                build_full_prompt(
                    TRACE_SYMBOL,
                    account,
                    klines_3m,
                    klines_1h,
                    klines_4h,
                    decision_time_ms,
                    app_start_time_ms,
                )
            )

            try:
                decision = call_llm(prompt)
            except Exception as e:
                ts = datetime.fromtimestamp(decision_time_ms / 1000, tz=timezone.utc)
                print(f"[{ts}] LLM error: {e}")
                continue

        # ======= 下單 / 平倉邏輯 =======
        if decision.should_trade and decision.symbol and decision.is_long is not None:
            sym = decision.symbol
            is_long = decision.is_long
            reduce_only = bool(decision.reduce_only)
            size_tier = normalize_size_tier(decision.size_tier, reduce_only)

            # 用 fill_time_ms 前最新一根 3m 當成交價
            k3_open_bar = next(
                (k for k in klines_3m[sym] if k.open_time == fill_time_ms), None
            )
            if k3_open_bar is not None:
                fill_price = k3_open_bar.open
            else:
                # fallback：用 fill_time 前最後一根已收盤 3m close
                k3 = only_closed(klines_3m[sym], INTERVAL_MS["3m"], fill_time_ms - 1)
                if not k3:
                    continue
                fill_price = k3[-1].close

            # 估當下價格（只看 TRACE_SYMBOL）
            prices_now = {}
            for s in [TRACE_SYMBOL]:
                k3s = only_closed(klines_3m[s], INTERVAL_MS["3m"], fill_time_ms - 1)
                if k3s:
                    prices_now[s] = k3s[-1].close

            eq_now_before = account.equity(prices_now)
            if eq_now_before <= 0:
                print("Equity <= 0, stop backtest")
                break

            margin_by_sym = account.margin_usage_by_symbol(prices_now)
            margin_by_dir = account.margin_usage_by_direction(prices_now)

            if reduce_only:
                # 👉 LLM 發出的 EXIT（reduce_only=true）
                if sym not in account.positions:
                    # 沒倉位可平，直接略過
                    pass
                else:
                    pos = account.positions[sym]
                    # EXIT 一律全平：不看 size_tier
                    qty_to_close = pos.qty
                    if qty_to_close > 0:
                        account.apply_exit(
                            sym,
                            is_long_offset=is_long,
                            qty=qty_to_close,
                            exit_price=fill_price,
                        )
                        # 標記為 LLM 關單
                        action_type = "EXIT"
                        exit_source = "LLM_EXIT"
            else:
                # 👉 ENTRY：開倉
                # 先看現在是不是 CHOP regime
                regime, _, _, _ = detect_chop_regime(
                    sym, klines_1h, klines_4h, decision_time_ms
                )
                is_chop = regime == "CHOP"

                effective_tier = size_tier
                if is_chop and size_tier in ("FULL", "REDUCED"):
                    # CHOP 下強制縮到 SMALL probe
                    effective_tier = "SMALL"

                chase_zone = is_chase_zone(stretched_vs_atr_at_decision.get(sym, 0.0))
                margin_target = eq_now_before * margin_pct_for_entry_tier_with_chase(
                    effective_tier, chase_zone
                )
                current_sym_margin = margin_by_sym.get(sym, 0.0)
                remaining_sym_cap = max(
                    0.0, eq_now_before * MAX_MARGIN_PER_SYMBOL - current_sym_margin
                )

                direction = "LONG" if is_long else "SHORT"
                current_dir_margin = margin_by_dir.get(direction, 0.0)
                remaining_dir_cap = max(
                    0.0, eq_now_before * MAX_MARGIN_PER_DIRECTION - current_dir_margin
                )

                effective_margin = min(
                    margin_target, remaining_sym_cap, remaining_dir_cap
                )
                if effective_margin > 0:
                    qty = effective_margin * LEVERAGE / fill_price
                    if qty > 0:
                        account.apply_entry(sym, is_long, qty, fill_price)
                        # 標記為開倉
                        action_type = "ENTRY"
                        # exit_source 保持 None

        # 記錄 equity & 更新 tqdm 顯示
        prices_at_fill: Dict[str, float] = {}
        for s in [TRACE_SYMBOL]:
            k3s = [k for k in klines_3m[s] if k.open_time <= fill_time_ms]
            if k3s:
                prices_at_fill[s] = k3s[-1].close
        eq_now = account.equity(prices_at_fill)
        equity_curve.append((fill_time_ms, eq_now))

        # ✅ 寫入 SQLite：這一輪的 prompt / decision / 價格 / 倉位 / equity
        try:
            log_round_to_db(
                conn=conn,
                decision_time_ms=decision_time_ms,
                fill_time_ms=fill_time_ms,
                decision=decision,
                account=account,
                prices_at_decision=prices_at_decision,
                prices_at_fill=prices_at_fill,
                equity=eq_now,
                prompt=prompt,
                action_type=action_type,
                exit_source=exit_source,
            )
        except Exception as e:
            print(f"[DB LOG ERROR] {e}")

        pnl_pct = (eq_now / initial_equity - 1.0) * 100.0
        pbar.set_postfix(equity=f"{eq_now:,.2f}", pnl=f"{pnl_pct:+.2f}%")

    # 結果統計
    if not equity_curve:
        print("No trades / no equity records.")
        conn.close()
        return

    start_eq = equity_curve[0][1]
    end_eq = equity_curve[-1][1]
    total_return = (end_eq / start_eq) - 1.0
    num_days = (BACKTEST_END - BACKTEST_START).days
    years = num_days / 365.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else total_return

    print("======== Backtest Summary ========")
    print(f"Start Equity: {start_eq:.2f}")
    print(f"End   Equity: {end_eq:.2f}")
    print(f"Total Return: {total_return*100:.2f}%")
    print(f"Annualized : {annual_return*100:.2f}%")
    print("==================================")

    conn.close()


if __name__ == "__main__":
    backtest_one_year()
